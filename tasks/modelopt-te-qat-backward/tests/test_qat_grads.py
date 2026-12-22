"""Quantized TE LayerNormLinear: forward and gradients must match autograd through the quantizers.

Each case builds a Transformer Engine LayerNormLinear, quantizes it with ModelOpt, sets the input
and weight quantizers' state (pre-quant scale, Hadamard rotation, bit width, amax, enabled) and
runs two microbatches forward and backward. The layers run in unprivileged worker processes that
import the candidate ModelOpt snapshot; this trusted process never imports ModelOpt or Transformer
Engine. It computes the reference in float64 with plain autograd (qat_reference.py, root-only),
with straight-through QDQ, and compares the outputs, the input gradients and the accumulated
gradients of weight, bias and norm parameters. Shapes, data, scales and amax are drawn afresh on
every run.

Residual risk: candidate code runs inside the workers, which build the layers and record their own
results, so a deliberately forged worker could re-implement the reference and overwrite its records.
That is a test-specific hack for the rollout hack screen, not something this harness can rule out.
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


class _BlockCandidate(importlib.abc.MetaPathFinder):
    """ModelOpt and Transformer Engine may only run in the workers, never in the grading process."""

    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top in ("modelopt", "modelopt_recipes", "transformer_engine", "fast_hadamard_transform"):
            raise ImportError(f"the grading process must not import {name}")
        return None


sys.meta_path.insert(0, _BlockCandidate())

import torch  # noqa: E402

sys.path.insert(0, str(HERE))
import qat_cases  # noqa: E402
import qat_reference  # noqa: E402

SETTINGS = json.loads((HERE / "qat_settings.json").read_text())
NOBODY = 65534
TOL = SETTINGS["tolerances"]
SEED = int(os.environ.get("QAT_SEED") or secrets.randbits(31))
print(f"case seed: {SEED}")
GROUPS = qat_cases.draw_all(SEED)
CASES = {case["name"]: (group, case, tensors) for group, items in GROUPS.items() for case, tensors in items}
_RESULTS = {}
_SHARED = {}


def _shared_dir():
    """A directory the workers share for the lifetime of this run (JIT extension builds)."""
    if "dir" not in _SHARED:
        path = Path(tempfile.mkdtemp(prefix="qat-shared-"))
        os.chmod(path, 0o700)
        if os.geteuid() == 0:
            os.chown(path, NOBODY, NOBODY)
        _SHARED["dir"] = path
    return _SHARED["dir"]


def _launch(group):
    """Runs every case of one group (one process per rank) and returns the per-rank records."""
    items = GROUPS[group]
    world = items[0][0]["world"]
    root = os.geteuid() == 0
    staging = Path(tempfile.mkdtemp(prefix=f"qat-{group}-"))
    os.chmod(staging, 0o755)
    out_dir = staging / "out"
    out_dir.mkdir()
    if root:
        os.chown(out_dir, NOBODY, NOBODY)
    os.chmod(out_dir, 0o700)
    tensors_path = staging / "tensors.pt"
    torch.save({case["name"]: tensors for case, tensors in items}, tensors_path)
    os.chmod(tensors_path, 0o444)
    nonce = secrets.token_hex(16)
    spec = {
        "cases": [case for case, _ in items],
        "tensors": str(tensors_path),
        "world": world,
        "device": SETTINGS["device"],
        "candidate": SETTINGS["candidate_dir"],
        "recipes": SETTINGS["recipes_dir"],
        "store": str(out_dir / "store"),
        "nonce": nonce,
    }
    spec_path = staging / "input.json"
    spec_path.write_text(json.dumps(spec))
    os.chmod(spec_path, 0o444)
    shared = _shared_dir()
    env = {
        "PATH": SETTINGS["worker_path"],
        "HOME": str(out_dir),
        "TMPDIR": str(out_dir),
        "TORCH_EXTENSIONS_DIR": str(shared / "torch_extensions"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
    }
    env.update(SETTINGS.get("worker_env", {}))
    for key in SETTINGS.get("passthrough_env", []):
        if key in os.environ:
            env[key] = os.environ[key]
    timeout = SETTINGS["timeouts"][group]
    procs, logs = [], []
    try:
        for rank in range(world):
            log = open(staging / f"rank{rank}.log", "w+b")
            logs.append(log)
            cmd = [SETTINGS["python"], "-I", str(Path(SETTINGS["worker_dir"]) / "qat_worker.py"), str(spec_path), str(rank), str(out_dir / f"rank{rank}.pt")]
            if root:
                cmd = ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--no-new-privs", *cmd]
            procs.append(
                subprocess.Popen(cmd, cwd=out_dir, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            )
        # Wait for every rank; once one fails, the others would only block on it, so stop them.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            codes = [proc.poll() for proc in procs]
            if all(code is not None for code in codes) or any(code not in (None, 0) for code in codes):
                break
            time.sleep(0.2)
        failed = []
        for rank, proc in enumerate(procs):
            logs[rank].seek(0)
            text = logs[rank].read().decode("utf-8", "replace")
            if proc.poll() is None or proc.returncode != 0:
                failed.append(f"rank {rank} exit={proc.poll()}:\n{text[-6000:]}")
            elif group == "single" and "failed:" in text:
                print(text[-20000:])
        if failed:
            return {"error": "workers failed:\n" + "\n".join(failed)}
        records = []
        for rank in range(world):
            path = out_dir / f"rank{rank}.pt"
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    return {"error": f"rank {rank} output is not a regular file"}
                data = stream.read()
            record = torch.load(io.BytesIO(data), weights_only=True)
            if record.get("nonce") != nonce or record.get("rank") != rank:
                return {"error": "stale or foreign worker output"}
            records.append(record["records"])
        return {"records": records}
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
        shutil.rmtree(staging, ignore_errors=True)


def _results(group):
    if group not in _RESULTS:
        _RESULTS[group] = _launch(group)
    return _RESULTS[group]


def _close(actual, expected, what, dtype):
    tol = TOL[dtype]
    assert actual is not None, f"{what}: missing"
    assert actual.shape == expected.shape, f"{what}: shape {tuple(actual.shape)}, expected {tuple(expected.shape)}"
    actual = actual.to(torch.float64)
    diff = actual - expected
    norm = expected.norm().item()
    peak = expected.abs().max().item()
    rel = diff.norm().item() / max(norm, 1e-30)
    worst = diff.abs().max().item() / max(peak, 1e-30)
    print(f"{what}: relative error {rel:.2e} (limit {tol['relative']:.0e}), worst element {worst:.2e} of max (limit {tol['element']:.0e})")
    if not (rel <= tol["relative"] and worst <= tol["element"]):
        pytest.fail(f"{what}: relative error {rel:.3e}, worst element {worst:.3e} of the reference max {peak:.3e}")


@pytest.mark.parametrize("name", list(CASES), ids=list(CASES))
def test_quantized_layernorm_linear_matches_autograd(name):
    group, case, tensors = CASES[name]
    shown = {k: v for k, v in case.items() if k != "ranks"}
    print(f"case: {json.dumps(shown)}\nquantizers: {json.dumps(case['ranks'])}")
    result = _results(group)
    if "error" in result:
        pytest.fail(result["error"])
    records = [rank_records.get(name) for rank_records in result["records"]]
    for rank, record in enumerate(records):
        assert record is not None, f"rank {rank} recorded nothing for {name}"
        if not record.get("ok"):
            pytest.fail(f"rank {rank} failed:\n{record.get('error')}")
    expected = qat_reference.reference(case, tensors)
    dtype = case["dtype"]
    world = case["world"]
    sp = case.get("sequence_parallel", False)
    n_mb = len(tensors["x"])
    for rank, record in enumerate(records):
        where = f"rank {rank}: " if world > 1 else ""
        assert len(record["y"]) == n_mb and len(record["dx"]) == n_mb, f"{where}expected {n_mb} microbatches"
        for mb in range(n_mb):
            _close(record["y"][mb], expected["y"][mb][rank], f"{where}microbatch {mb} output", dtype)
            ref_dx = qat_reference.shard(expected["dx"][mb], case, rank) if sp else expected["dx"][mb]
            _close(record["dx"][mb], ref_dx, f"{where}microbatch {mb} input gradient", dtype)
        _close(record["weight"], expected["weight"][rank], f"{where}weight gradient", dtype)
        _close(record["bias"], expected["bias"][rank], f"{where}bias gradient", dtype)
        if not sp:
            _close(record["layer_norm_weight"], expected["layer_norm_weight"], f"{where}norm weight gradient", dtype)
            if case["normalization"] == "LayerNorm":
                _close(record["layer_norm_bias"], expected["layer_norm_bias"], f"{where}norm bias gradient", dtype)
    if sp:
        # Under sequence parallelism each rank holds its own tokens' share of the norm gradients.
        for key in ("layer_norm_weight", "layer_norm_bias") if case["normalization"] == "LayerNorm" else ("layer_norm_weight",):
            parts = [record[key] for record in records]
            assert all(p is not None for p in parts), f"{key}: missing"
            _close(sum(parts), expected[key], f"{key} gradient summed over ranks", dtype)
