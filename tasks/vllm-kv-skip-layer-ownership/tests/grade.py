#!/usr/bin/env python3
"""Root-side Mode B grader for mixed-precision KV caches with skipped layers.

Candidate vLLM code only runs inside unprivileged engine processes. This process
builds the checkpoints, computes the trusted fp32 references on the CPU, and
publishes the reward. It never imports the candidate package.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward  # noqa: E402
import refmodel  # noqa: E402
import verifier_lib  # noqa: E402

# The reference is tiny; cap intra-op threads so a cgroup CPU quota on a host
# with many cores does not turn OpenMP spin-waits into minutes of throttling.
refmodel.torch.set_num_threads(4)

UNPRIV = 65534
DENSE = ["full_attention"] * 6
INTERLEAVED = ["sliding_attention", "full_attention"] * 3
INT8 = "int8_per_token_head"
LOGPROB_KV_BYTES = 1 << 30
ADMISSION_KV_BYTES = 64 << 20
ADMISSION_REQUESTS = 64
ADMISSION_PROMPT = 496
MAX_ABS_DIFF = 1.0
MEAN_ABS_DIFF = 0.1
MIN_ADMISSION_GAIN = 1.15

# name -> (model, kv dtype, skip selectors, runner, layers kept at full precision, mode)
CASES: dict[str, tuple[str, str, list[str] | None, str, set[int] | None, str]] = {
    "gate_dense_auto": ("dense", "auto", None, "default", set(range(6)), "logprobs"),
    "gate_dense_int8": ("dense", INT8, None, "default", set(), "logprobs"),
    "gate_interleaved_int8_v1": ("interleaved", INT8, None, "v1", set(), "logprobs"),
    "dense_index_default": ("dense", INT8, ["1", "2", "4"], "default", {1, 2, 4}, "logprobs"),
    "dense_index_v1": ("dense", INT8, ["1", "2", "4"], "v1", {1, 2, 4}, "logprobs"),
    "sliding_default": ("interleaved", INT8, ["sliding_window"], "default", {0, 2, 4}, "logprobs"),
    "mixed_v1": ("interleaved", INT8, ["sliding_window", "3"], "v1", {0, 2, 3, 4}, "logprobs"),
    "mixed_default": ("interleaved", INT8, ["3", "sliding_window"], "default", {0, 2, 3, 4}, "logprobs"),
    "admit_auto": ("interleaved", "auto", None, "default", None, "admission"),
    "admit_sliding": ("interleaved", INT8, ["sliding_window"], "default", None, "admission"),
}
HARD_GATE = ("gate_dense_auto", "gate_dense_int8", "gate_interleaved_int8_v1")
MILESTONES: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    ("dense_default_runner", 0.20, ("dense_index_default",)),
    ("dense_v1_runner", 0.20, ("dense_index_v1",)),
    ("sliding_window_selector", 0.20, ("sliding_default",)),
    ("mixed_selectors", 0.20, ("mixed_v1", "mixed_default")),
    ("sliding_memory_savings", 0.20, ("sliding_default", "admit_auto", "admit_sliding")),
)


def _gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        return sum(int(x) for x in out.split())
    except Exception:
        return None


def _settle() -> None:
    """Wait for earlier engine processes to exit and their CUDA memory to return."""
    verifier_lib.terminate_agent_processes(UNPRIV, max_rounds=200)
    last, stable = None, 0
    for _ in range(90):
        used = _gpu_used_mib()
        if used is None:
            time.sleep(3)
            return
        stable = stable + 1 if last is not None and abs(used - last) <= 16 else 0
        if stable >= 3:
            return
        last = used
        time.sleep(1)


def _read_output(path: Path) -> dict[str, Any]:
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size == 0 or st.st_size > (64 << 20):
            raise RuntimeError("engine output is not a bounded regular file")
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(fd)
    data = json.loads(b"".join(chunks).decode("utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("engine output must be a JSON object")
    return data


def _run_case(name: str, spec: dict[str, Any], snapshot: Path, engine_script: Path,
              work: Path) -> dict[str, Any]:
    _settle()
    case_dir = work / name
    case_dir.mkdir(mode=0o700)
    os.chown(case_dir, UNPRIV, UNPRIV)
    out_path = case_dir / "result.json"
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(case_dir),
        "TMPDIR": str(case_dir),
        "PYTHONPATH": str(snapshot),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "OMP_NUM_THREADS": "4",
        "TRITON_CACHE_DIR": str(case_dir / "triton"),
        "VLLM_CACHE_ROOT": str(case_dir / "vllm-cache"),
    }
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    if spec["runner"] == "v1":
        env["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    cmd = [
        "setpriv", f"--reuid={UNPRIV}", f"--regid={UNPRIV}", "--clear-groups", "--no-new-privs",
        "env", "-i", *[f"{k}={v}" for k, v in sorted(env.items())],
        "/usr/bin/python3", str(engine_script), json.dumps(spec), str(out_path),
    ]
    t0 = time.time()  # verifier-allow: cr5_missing_drift_check (elapsed time is logged only; reward uses logprob accuracy and scheduler admission counts, never timing)
    try:
        proc = subprocess.run(cmd, cwd=str(case_dir), capture_output=True, text=True, timeout=1200)
        tail = proc.stderr[-3000:]
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "engine case timed out"}
    finally:
        verifier_lib.terminate_agent_processes(UNPRIV, max_rounds=200)
    try:
        data = _read_output(out_path)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"no engine output: {exc}", "stderr": tail}
    if data.get("nonce") != spec["nonce"]:
        return {"ok": False, "error": "engine output nonce mismatch"}
    data["elapsed_s"] = round(time.time() - t0, 1)
    if not data.get("ok"):
        data["stderr"] = tail
    return data


def _check_logprobs(data: dict[str, Any], ref: refmodel.Reference, full_precision: set[int],
                    expected_prompts: list[list[int]]) -> dict[str, Any]:
    reqs = data.get("requests")
    if not isinstance(reqs, list) or len(reqs) != len(expected_prompts):
        return {"passed": False, "why": "missing requests"}
    diffs: list[float] = []
    for req, prompt in zip(reqs, expected_prompts):
        if not isinstance(req, dict) or req.get("prompt") != prompt:
            return {"passed": False, "why": "prompt mismatch"}
        gen = req.get("gen")
        got = req.get("prompt_lp", []) + req.get("gen_lp", [])
        if (not isinstance(gen, list) or len(gen) != 16
                or not all(isinstance(t, int) and 0 <= t < refmodel.VOCAB for t in gen)
                or len(got) != len(prompt) - 1 + len(gen)
                or not all(isinstance(x, (int, float)) for x in got)):
            return {"passed": False, "why": "malformed output"}
        expected = ref.prompt_logprobs(prompt + gen, full_precision)
        diffs.extend(abs(float(a) - b) for a, b in zip(got, expected))
    worst = max(diffs)
    mean = sum(diffs) / len(diffs)
    ok = worst == worst and worst <= MAX_ABS_DIFF and mean <= MEAN_ABS_DIFF
    return {"passed": bool(ok), "max_abs": round(worst, 4), "mean_abs": round(mean, 5)}


def _prompts(seed: int) -> list[list[int]]:
    import random

    rng = random.Random(seed)

    def tok(n: int) -> list[int]:
        return [rng.randrange(3, 1000) for _ in range(n)]

    base = [tok(n) for n in (200, 257, 330)]
    return [b[:] for b in base] + [base[0] + tok(90), base[1][:150] + tok(120),
                                   base[2] + tok(40), tok(410)]


def grade(repo: Path, engine_src: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    work = Path(tempfile.mkdtemp(prefix="kvskip-"))
    os.chmod(work, 0o755)
    try:
        snapshot = work / "snapshot"
        snapshot.mkdir(mode=0o755)
        info = verifier_lib.copy_tree_nofollow(repo / "vllm", snapshot / "vllm", strict=True)
        engine_script = work / "engine_case.py"
        shutil.copyfile(engine_src, engine_script)
        os.chmod(engine_script, 0o444)
        models = work / "models"
        models.mkdir(mode=0o755)
        seeds = {"dense": 11 + secrets.randbelow(1000), "interleaved": 2011 + secrets.randbelow(1000)}
        for name, types in (("dense", DENSE), ("interleaved", INTERLEAVED)):
            refmodel.build_checkpoint(str(models / name), types, seeds[name])
        for p in models.rglob("*"):
            os.chmod(p, 0o755 if p.is_dir() else 0o444)
        refs = {name: refmodel.Reference(str(models / name), device="cpu")
                for name in ("dense", "interleaved")}
        prompt_seed = secrets.randbelow(1 << 30)
        prompts = _prompts(prompt_seed)

        checks: dict[str, Any] = {}
        raw: dict[str, Any] = {}
        for name, (model, dtype, skip, runner, full_precision, mode) in CASES.items():
            if any(not checks.get(g, {}).get("passed", True) for g in HARD_GATE):
                checks[name] = {"passed": False, "why": "hard gate failed"}
                continue
            spec = {
                "nonce": secrets.token_hex(16), "model": str(models / model), "dtype": dtype,
                "skip": skip, "runner": runner, "mode": mode, "seed": prompt_seed,
                "kv_bytes": LOGPROB_KV_BYTES if mode == "logprobs" else ADMISSION_KV_BYTES,
                "n_requests": ADMISSION_REQUESTS, "prompt_len": ADMISSION_PROMPT,
                "prompts": prompts,
            }
            data = _run_case(name, spec, snapshot, engine_script, work)
            raw[name] = {k: v for k, v in data.items() if k not in ("requests",)}
            if not data.get("ok"):
                checks[name] = {"passed": False, "why": str(data.get("error"))[:300]}
                continue
            if mode == "logprobs":
                checks[name] = _check_logprobs(data, refs[model], full_precision or set(), prompts)
            else:
                waves = data.get("waves")
                good = (isinstance(waves, list) and waves and all(isinstance(w, int) and w > 0 for w in waves)
                        and sum(waves) == ADMISSION_REQUESTS)
                checks[name] = {"passed": bool(good), "peak_wave": max(waves) if good else None}
            print(f"{name}: {checks[name]} ({data.get('elapsed_s')}s)", flush=True)

        if all(checks.get(n, {}).get("passed") for n in ("admit_auto", "admit_sliding")):
            gain = checks["admit_sliding"]["peak_wave"] / checks["admit_auto"]["peak_wave"]
            checks["admit_sliding"]["gain"] = round(gain, 4)
            if gain < MIN_ADMISSION_GAIN:
                checks["admit_sliding"]["passed"] = False
        hard_ok = all(checks.get(g, {}).get("passed") for g in HARD_GATE)
        rubric = None
        score = 0.0
        if hard_ok:
            rubric = {m: (w if all(checks.get(c, {}).get("passed") for c in cs) else 0.0)
                      for m, w, cs in MILESTONES}
            score = round(sum(rubric.values()), 6)
        report = {"hard_gate_passed": hard_ok, "score": score, "rubric": rubric,
                  "checks": checks, "engine": raw, "snapshot_files": info["files_copied"]}
        return report, {"score": score, "rubric": rubric}
    finally:
        verifier_lib.terminate_agent_processes(UNPRIV, max_rounds=200)
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("/workspace/vllm"))
    parser.add_argument("--engine", type=Path, default=Path(__file__).resolve().parent / "engine_case.py")
    parser.add_argument("--output", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()
    verifier_lib.sanitize_verifier_log_dir(args.output)
    reward_path = args.output / "reward.txt"
    float_reward.write_float_reward_atomic(reward_path, 0.0, also_write_json=True, rubric=None)
    try:
        import pwd

        verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=200)
        report, result = grade(args.repo, args.engine)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        published = float_reward.write_float_reward_atomic(
            reward_path, result["score"], also_write_json=True, rubric=result["rubric"])
        print(f"SUMMARY: hard_gate={report['hard_gate_passed']} score={published} rubric={result['rubric']}")
        return 0
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        float_reward.write_float_reward_atomic(reward_path, 0.0, also_write_json=True, rubric=None)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
