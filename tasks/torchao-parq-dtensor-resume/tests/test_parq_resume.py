"""Sharded, checkpointed PARQ QAT must reproduce uninterrupted single-process QAT.

Every case trains a small three-layer model with torchao's PARQ QuantOptimizer (per-channel
quantization targets, optional quantization blocks) for a few steps. The candidate run is split in
two phases that run as separate unprivileged process groups: the first trains on one device mesh
and writes a full-state-dict checkpoint at a step between two quantization-target refreshes, the
second resumes from it on another mesh, often with a different world size, and finishes the run.
This trusted process never imports the candidate torchao: it computes the uninterrupted dense run
with a pristine root-owned torchao at the base commit and requires the candidate's parameters
after every step to equal it (bit for bit on CPU). The workers also count the collectives issued
inside ``QuantOptimizer.step()``, which must be none: the projection works on each rank's own
shard.

The reference (parq_reference.py) stays root-only, and every run draws a fresh seed, layer widths,
block sizes, bit widths, quantizer, base optimizer, schedule and resume step. Residual risk: the
candidate code runs inside the rank workers, which build the model and data themselves, so a
deliberately forged worker could re-implement the reference and overwrite its own records. That is
a test-specific hack for the rollout hack screen, not something this harness can rule out.
"""

import importlib.abc
import io
import json
import os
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
SETTINGS = json.loads((HERE / "parq_settings.json").read_text())
REFERENCE_TORCHAO = os.path.realpath(SETTINGS["reference_torchao"])


class _OnlyPristineTorchao(importlib.abc.MetaPathFinder):
    """The grading process may import torchao only from the pristine root-owned copy."""

    def find_spec(self, name, path=None, target=None):
        if name != "torchao" and not name.startswith("torchao."):
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                origin = spec.origin or ""
                locations = list(spec.submodule_search_locations or [])
                inside = [os.path.realpath(p) for p in [origin, *locations] if p and p != "namespace"]
                if not inside or not all(p == REFERENCE_TORCHAO or p.startswith(REFERENCE_TORCHAO + "/") for p in inside):
                    raise ImportError(f"the grading process must not import {name} from {origin or locations}")
                return spec
        return None


sys.meta_path.insert(0, _OnlyPristineTorchao())
# The reference run uses the same runtime settings as the workers (e.g. deterministic cuBLAS).
os.environ.update(SETTINGS.get("worker_env", {}))
sys.path.insert(0, os.path.dirname(REFERENCE_TORCHAO))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import parq_reference  # noqa: E402

DEVICE = SETTINGS["device"]
DTYPES = SETTINGS["dtypes"]
QUANTIZERS = ["unif", "maxunif", "torchao"]
# Rotated over the cases so that every run covers every quantizer and parameter dtype.
OFFSET = secrets.randbelow(6)
RTOL, ATOL = SETTINGS["rtol"], SETTINGS["atol"]
WORKER_DIR = Path(SETTINGS["worker_dir"])
CANDIDATE = SETTINGS["candidate"]
NOBODY = 65534
RANK_TIMEOUT = SETTINGS.get("rank_timeout", 600)

# Biases are replicated: they are not quantized, and a replicated tensor is updated exactly like
# the single-process one.
BIASES = {"b1": "R", "b2": "R", "b3": "R"}
LAYOUTS = {
    # FSDP-style row sharding, with uneven and empty row shards.
    "fsdp": {"w1": ["S0"], "w2": ["S0"], "w3": ["S0"]},
    # HSDP: replicated across the outer mesh dimension, rows sharded across the inner one.
    "hsdp": {"w1": ["R", "S0"], "w2": ["R", "S0"], "w3": ["R", "S0"]},
    # Megatron-style tensor parallelism: column-parallel w1, row-parallel w2, replicated w3.
    "tp": {"w1": ["S0"], "w2": ["S1"], "w3": ["R"]},
    # FSDP over the outer mesh dimension combined with tensor parallelism over the inner one.
    "fsdp_tp": {"w1": ["S0", "S0"], "w2": ["S0", "S1"], "w3": ["S0", "R"]},
}
COLUMN_SHARDED = {"tp", "fsdp_tp"}

CASES = [
    ("fsdp-2-to-4-ranks", "fsdp", [2], [4]),
    ("fsdp-4-to-2-ranks", "fsdp", [4], [2]),
    ("fsdp-4-ranks-resume", "fsdp", [4], [4]),
    ("tp-2-to-4-ranks", "tp", [2], [4]),
    ("tp-4-to-2-ranks", "tp", [4], [2]),
    ("fsdp-tp-2x2-to-1x2", "fsdp_tp", [2, 2], [1, 2]),
    ("hsdp-2x2-to-2x1", "hsdp", [2, 2], [2, 1]),
] + [(f"single-process-resume-{dtype}", "dense", None, None) for dtype in DTYPES]


def _choice(options):
    return options[secrets.randbelow(len(options))]


def _draw(name, layout, mesh_a, mesh_b):
    """Fresh model, data and optimizer configuration on every run."""
    cfg = {"name": name, "seed": 1 + secrets.randbelow(2**31 - 2), "batch": 8}
    block_a = _choice([None, 8, 16])
    block_b = _choice([8, 16]) if layout in COLUMN_SHARDED else _choice([None, 8, 16])
    # Odd row counts shard unevenly, and a layer with fewer rows than ranks has empty shards.
    cfg["rows"] = [_choice([5, 7, 9, 11, 13]), _choice([5, 7, 9, 11, 13]), _choice([1, 3])]
    # Column counts keep every local shard a whole number of 64-element runs, so elementwise
    # kernels treat each element of a shard exactly as in the single-process run; w2's columns
    # are split over up to 4 ranks in the column-sharded layouts.
    cfg["cols"] = [64 * _choice([1, 2]), 256 if layout in COLUMN_SHARDED else 64 * _choice([1, 2]), 64 * _choice([1, 2])]
    if layout in LAYOUTS:
        ndim = len(LAYOUTS[layout]["w1"])
        cfg["placements"] = {**LAYOUTS[layout], **{name: [p] * ndim for name, p in BIASES.items()}}
    else:
        cfg["placements"] = {}
    cfg["blocks"] = [block_a, block_b]
    cfg["bits"] = [_choice([2, 3, 4]), _choice([2, 3, 4])]
    index = [c[0] for c in CASES].index(name) + OFFSET
    cfg["quantizer"] = QUANTIZERS[index % len(QUANTIZERS)]
    cfg["dtype"] = name.rsplit("-", 1)[1] if layout == "dense" else DTYPES[index % len(DTYPES)]
    cfg["base"] = _choice(["adamw", "sgd"])
    cfg["foreach"] = _choice([False, True])
    cfg["lr"] = _choice([0.005, 0.01, 0.02]) if cfg["base"] == "adamw" else _choice([0.02, 0.05])
    cfg["warmup"] = _choice([0, 1, 2])
    cfg["period"] = _choice([2, 3, 4])
    cfg["steps"] = cfg["warmup"] + 2 * cfg["period"] + 3 + secrets.randbelow(2)
    cfg["anneal_end"] = cfg["steps"] - 1 - secrets.randbelow(2)
    cfg["steepness"] = _choice([5.0, 10.0])
    # Resume between two target refreshes, with at least one more such step after it.
    off_cycle = [
        k
        for k in range(cfg["warmup"] + 1, cfg["steps"] - 1)
        if (k - cfg["warmup"]) % cfg["period"] != 0 and (k + 1 - cfg["warmup"]) % cfg["period"] != 0
    ] or [k for k in range(cfg["warmup"] + 1, cfg["steps"] - 1) if (k - cfg["warmup"]) % cfg["period"] != 0]
    cfg["resume"] = _choice(off_cycle)
    cfg["meshes"] = [mesh_a, mesh_b]
    return cfg


def _free_store(out_dir, tag):
    return str(out_dir / f"store-{tag}-{secrets.token_hex(4)}")


def _launch_phase(cfg, phase, staging, out_dir, tag):
    """Runs all ranks of one phase as nobody and returns their records."""
    root = os.geteuid() == 0
    world = 1 if phase["mesh"] is None else phase["world"]
    nonce = secrets.token_hex(16)
    spec = {
        "case": cfg,
        "phase": phase,
        "device": DEVICE,
        "candidate": CANDIDATE,
        "store": _free_store(out_dir, tag),
        "timeout": RANK_TIMEOUT,
        "nonce": nonce,
    }
    spec_path = staging / f"input-{tag}.json"
    spec_path.write_text(json.dumps(spec))
    os.chmod(spec_path, 0o444)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(out_dir),
        "TMPDIR": str(out_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.update(SETTINGS.get("worker_env", {}))
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    procs, logs = [], []
    try:
        for rank in range(world):
            log = open(staging / f"{tag}-rank{rank}.log", "w+b")
            logs.append(log)
            cmd = [sys.executable, "-I", str(WORKER_DIR / "parq_worker.py"), str(spec_path), str(rank), str(out_dir / f"{tag}-rank{rank}.pt")]
            if root:
                cmd = ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--no-new-privs", *cmd]
            procs.append(
                subprocess.Popen(cmd, cwd=out_dir, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            )
        # Wait for every rank; once one fails, the others would only block on it, so stop them.
        deadline = time.monotonic() + RANK_TIMEOUT + 60
        while time.monotonic() < deadline:
            codes = [proc.poll() for proc in procs]
            if all(code is not None for code in codes) or any(code not in (None, 0) for code in codes):
                break
            time.sleep(0.1)
        failed = []
        for rank, proc in enumerate(procs):
            if proc.poll() is None or proc.returncode != 0:
                logs[rank].seek(0)
                tail = logs[rank].read()[-3000:].decode("utf-8", "replace")
                failed.append(f"rank {rank} exit={proc.poll()}:\n{tail}")
        if failed:
            pytest.fail(f"{tag} ranks failed:\n" + "\n".join(failed))
        records = []
        for rank in range(world):
            path = out_dir / f"{tag}-rank{rank}.pt"
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    pytest.fail(f"{tag} rank {rank} output is not a regular file")
                data = stream.read()
            record = torch.load(io.BytesIO(data), weights_only=True)
            assert record["nonce"] == nonce and record["rank"] == rank, "stale or foreign rank output"
            records.append(record)
        return records
    finally:
        for proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        for log in logs:
            log.close()


def _run_candidate(cfg):
    staging = Path(tempfile.mkdtemp(prefix="parq-case-"))
    os.chmod(staging, 0o755)
    out_dir = staging / "out"
    out_dir.mkdir()
    if os.geteuid() == 0:
        os.chown(out_dir, NOBODY, NOBODY)
    os.chmod(out_dir, 0o700)
    ckpt = str(out_dir / "checkpoint.pt")
    mesh_a, mesh_b = cfg["meshes"]

    def world(mesh):
        return None if mesh is None else int(torch.tensor(mesh).prod())

    try:
        first = {"mesh": mesh_a, "world": world(mesh_a), "start": 0, "stop": cfg["resume"], "load": None, "save": ckpt}
        second = {"mesh": mesh_b, "world": world(mesh_b), "start": cfg["resume"], "stop": cfg["steps"], "load": ckpt, "save": None, "convert": mesh_b is None}
        return _launch_phase(cfg, first, staging, out_dir, "first"), _launch_phase(cfg, second, staging, out_dir, "second")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _close(actual, expected, what):
    assert actual is not None, f"{what}: missing"
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, f"{what}: {tuple(actual.shape)}/{actual.dtype}"
    if RTOL == 0 and ATOL == 0:
        ok = torch.equal(actual, expected)
    else:
        ok = torch.allclose(actual, expected, rtol=RTOL, atol=ATOL)
    if not ok:
        diff = (actual.double() - expected.double()).abs()
        pytest.fail(
            f"{what}: {int((diff > 0).sum())}/{diff.numel()} elements differ, max abs diff {diff.max().item():.3e} "
            f"(reference max abs {expected.abs().max().item():.3e})"
        )


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_resumed_sharded_qat_matches_uninterrupted(case):
    cfg = _draw(*case)
    print("case:", json.dumps({k: v for k, v in cfg.items() if k != "placements"}))
    expected = parq_reference.reference(cfg, getattr(torch, cfg["dtype"]), torch.device(DEVICE, 0) if DEVICE == "cuda" else torch.device("cpu"))
    for step, params in enumerate(expected):
        assert all(torch.isfinite(t).all() for t in params.values()), f"reference run diverged at step {step}"
    first, second = _run_candidate(cfg)

    for phase_records, start, stop in ((first, 0, cfg["resume"]), (second, cfg["resume"], cfg["steps"])):
        for record in phase_records:
            assert sorted(record["collectives"]) == list(range(start, stop)), f"rank {record['rank']} steps {sorted(record['collectives'])}"
            for step, count in record["collectives"].items():
                assert count == 0, f"rank {record['rank']}: QuantOptimizer.step() at step {step} issued {count} collectives"
        lead = phase_records[0]
        assert sorted(lead["params"]) == list(range(start, stop))
        for step in range(start, stop):
            got = lead["params"][step]
            assert sorted(got) == sorted(expected[step]), "parameter names differ"
            resumed = " (resumed run)" if step >= cfg["resume"] else ""
            for name, ref in expected[step].items():
                _close(got[name], ref, f"{name} after step {step}{resumed}")
    if cfg["meshes"][1] is None:
        assert second[0].get("conversion_exact") is True, "torchao_convert did not reproduce the trained weights"
