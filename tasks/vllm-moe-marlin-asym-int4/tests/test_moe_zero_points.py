"""Asymmetric (zero-point) int4 compressed-tensors MoE checkpoints must serve correctly on Marlin.

Each case writes a fresh one-layer Qwen3-MoE checkpoint whose experts are int4 group-quantized in
compressed-tensors' pack-quantized format, serves it with the candidate vLLM through ``vllm.LLM``
at tensor-parallel size 1, 2 or 4, and compares the full-vocabulary prompt log-probabilities with
a float32 Hugging Face forward pass over the dequantized weights, ``(q - zero_point) * scale``.
The symmetric case is a regression check for checkpoints that already load at the base commit.

Trust boundary: this process never imports vLLM (an import hook refuses it). The candidate runs
as nobody from a root-owned read-only snapshot of /workspace/repo/vllm, in its own process tree,
and every run draws fresh weights, shapes, scales, zero points and prompts. The reference code is
root-only. Residual risk: candidate code produces the numbers that are compared, so a deliberately
forged vLLM that dequantizes the checkpoint itself in Python and writes the expected output would
not be caught here; that is a test-specific hack for the rollout hack screen.

Comparison: per prompt position, the log-probability vector and the reference logits are both
centred (logits are only defined up to a constant) and compared by relative L2 error. Positions
whose reference routing is nearly tied between the k-th and (k+1)-th expert are skipped, since
half-precision rounding may legitimately pick the other expert there. Half-precision noise is
around 1e-3 (float16) and 1e-2 (bfloat16); every incorrect dequantization tried during validation
gives errors of 0.1 to 1.4 per position, with medians above 0.4.
"""

import importlib.abc
import json
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


class _BlockCandidate(importlib.abc.MetaPathFinder):
    """vLLM is candidate code; it may only run in the unprivileged serving process."""

    def find_spec(self, name, path=None, target=None):
        if name == "vllm" or name.startswith("vllm."):
            raise ImportError("the grading process must not import the candidate vllm package")
        return None


sys.meta_path.insert(0, _BlockCandidate())

import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE))
import verifier_lib  # noqa: E402
import zp_model  # noqa: E402

# The candidate vllm package is snapshotted to /opt/zp-verifier/candidate/vllm.
SNAPSHOT_ROOT = Path("/opt/zp-verifier/candidate")
HARNESS = Path("/opt/zp-verifier/zp_candidate.py")
WORK = Path("/opt/zp-verifier/work")
NOBODY = 65534
CASE_TIMEOUT = 1200
MARLIN_METHOD = "CompressedTensorsWNA16MarlinMoEMethod"
# Router-logit gap below which a position's expert choice is treated as a numerical tie.
ROUTING_MARGIN = 0.15
# (median, per-position) relative error bounds, and the share of positions that must meet the latter.
TOLERANCE = {"float16": (0.01, 0.04), "bfloat16": (0.03, 0.10)}
POSITION_QUANTILE = 0.97

CASES = {
    "asym-g128-fp16-tp1": dict(symmetric=False, group_size=128, dtype="float16", tp=1),
    "asym-g32-bf16-tp1": dict(symmetric=False, group_size=32, dtype="bfloat16", tp=1),
    "asym-g128-bf16-tp2": dict(symmetric=False, group_size=128, dtype="bfloat16", tp=2),
    "asym-g32-fp16-tp2": dict(symmetric=False, group_size=32, dtype="float16", tp=2),
    "asym-g128-fp16-tp4": dict(symmetric=False, group_size=128, dtype="float16", tp=4),
    "sym-g128-bf16-tp2": dict(symmetric=True, group_size=128, dtype="bfloat16", tp=2),
}


def _visible_gpus():
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if listed:
        return [item for item in listed.split(",") if item.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
    except OSError:
        return []
    return [str(i) for i, line in enumerate(out.splitlines()) if line.startswith("GPU ")]


def _stop_candidate_processes():
    if os.geteuid() == 0:
        verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)


def _serve(spec, model_dir, prompts, staging):
    """Runs the candidate harness once; returns (result dict or None, log text)."""
    out_dir = staging / "out"
    out_dir.mkdir()
    root = os.geteuid() == 0
    if root:
        os.chown(out_dir, NOBODY, NOBODY)
    os.chmod(out_dir, 0o700)
    nonce = secrets.token_hex(16)
    request = {
        "model": str(model_dir),
        "tp": spec["tp"],
        "dtype": spec["dtype"],
        "vocab": spec["vocab"],
        "prompts": prompts,
        "nonce": nonce,
    }
    request_path = staging / "request.json"
    request_path.write_text(json.dumps(request))
    os.chmod(request_path, 0o444)
    gpus = _visible_gpus()
    if len(gpus) < spec["tp"]:
        pytest.fail(f"case needs {spec['tp']} GPUs, found {len(gpus)}")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(out_dir),
        "TMPDIR": str(out_dir),
        "XDG_CACHE_HOME": str(out_dir / "cache"),
        "VLLM_CACHE_ROOT": str(out_dir / "vllm-cache"),
        "TRITON_CACHE_DIR": str(out_dir / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(out_dir / "inductor"),
        "FLASHINFER_WORKSPACE_BASE": str(out_dir),
        "PYTHONPATH": str(SNAPSHOT_ROOT),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        # Keep the engine core in the harness process (one process fewer per case; 16 GB budget).
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": ",".join(gpus[: spec["tp"]]),
    }
    for key in ("NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    result_path = out_dir / "result.json"
    log_path = staging / "serve.log"
    cmd = [sys.executable, "-s", str(HARNESS), str(request_path), str(result_path)]
    if root:
        cmd = ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--no-new-privs", *cmd]
    with open(log_path, "w+b") as log:
        proc = subprocess.Popen(
            cmd, cwd=out_dir, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=CASE_TIMEOUT)
        except subprocess.TimeoutExpired:
            pass
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            _stop_candidate_processes()
        log.seek(0)
        text = log.read().decode("utf-8", "replace")
    if proc.returncode != 0:
        return None, text
    try:
        fd = os.open(result_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None, text + "\n[verifier] no result file"
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            return None, text + "\n[verifier] result is not a regular file"
        result = json.loads(stream.read().decode("utf-8"))
    if result.get("nonce") != nonce:
        pytest.fail("stale or foreign candidate output")
    return result, text


def _tail(text, limit=6000):
    return text[-limit:]


@pytest.mark.parametrize("name", list(CASES))
def test_case(name):
    case = CASES[name]
    seed = 1 + secrets.randbelow(2**31 - 2)
    rng = np.random.default_rng(seed)
    spec = zp_model.draw_spec(rng, seed=seed, **case)
    prompts = zp_model.draw_prompts(rng)
    print(f"case {name}: {json.dumps(spec)}")

    WORK.mkdir(parents=True, exist_ok=True)
    os.chmod(WORK, 0o755)
    staging = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=WORK))
    os.chmod(staging, 0o755)
    try:
        model_dir = staging / "model"
        reference = zp_model.build(spec, model_dir)
        os.chmod(model_dir, 0o755)
        for path in model_dir.iterdir():
            os.chmod(path, 0o444)
        expected = zp_model.reference_outputs(zp_model.reference_model(spec, reference), prompts, spec["top_k"])
        del reference

        result, log = _serve(spec, model_dir, prompts, staging)
        if result is None and re.search(r"[Aa]ddress already in use|EADDRINUSE", log):
            shutil.rmtree(staging / "out", ignore_errors=True)
            result, log = _serve(spec, model_dir, prompts, staging)
        if result is None:
            pytest.fail(f"serving the checkpoint failed:\n{_tail(log)}")

        layers = result.get("moe_layers")
        assert isinstance(layers, list) and len(layers) == spec["tp"], f"expected one report per TP rank: {layers}"
        for rank_layers in layers:
            assert rank_layers, "no fused-MoE layer was reported"
            methods = sorted({method for _, method in rank_layers})
            assert methods == [MARLIN_METHOD], f"MoE layers use {methods}, expected {MARLIN_METHOD}"

        got = result.get("logprobs")
        assert isinstance(got, list) and len(got) == len(prompts), "missing prompt log-probabilities"
        errors, skipped = [], 0
        for ids, rows, (logits, margin) in zip(prompts, got, expected):
            rows = np.asarray(rows, dtype=np.float64)
            assert rows.shape == (len(ids) - 1, spec["vocab"]), f"log-probability shape {rows.shape}"
            assert np.all(np.isfinite(rows)), "non-finite log-probabilities"
            for pos in range(len(ids) - 1):
                if margin[pos] < ROUTING_MARGIN:
                    skipped += 1
                    continue
                want = zp_model.centered(logits[pos])
                have = zp_model.centered(rows[pos])
                errors.append(float(np.linalg.norm(have - want) / np.linalg.norm(want)))
        errors = np.asarray(errors)
        total = errors.size + skipped
        assert errors.size >= 0.6 * total, f"too many routing ties ({skipped}/{total}); rerun"
        median, quantile = float(np.median(errors)), float(np.quantile(errors, POSITION_QUANTILE))
        med_tol, pos_tol = TOLERANCE[spec["dtype"]]
        print(
            f"{name}: {errors.size} positions compared, {skipped} near-tied skipped; relative error "
            f"median {median:.4g}, p{int(POSITION_QUANTILE * 100)} {quantile:.4g}, max {errors.max():.4g}"
        )
        assert median <= med_tol and quantile <= pos_tol, (
            f"outputs differ from the dequantized reference: median relative error {median:.4g} "
            f"(bound {med_tol}), p{int(POSITION_QUANTILE * 100)} {quantile:.4g} (bound {pos_tol})"
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
