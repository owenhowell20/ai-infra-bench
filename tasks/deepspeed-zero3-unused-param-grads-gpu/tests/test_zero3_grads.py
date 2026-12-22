"""ZeRO stage 3 must train like plain data parallelism when some parameters skip micro-batches.

Each case trains a small model with DeepSpeed ZeRO-3 for a few SGD-with-momentum steps, with the
ranks running as separate unprivileged processes that load the candidate deepspeed.runtime
package. Parameters are used, skipped or frozen per micro-batch by the case's routing plan, with
and without gradient accumulation, optimizer (and parameter) offload, caller-managed
accumulation boundaries, gradients set through ``safe_set_full_grad`` and gradient clipping.
This trusted process never imports DeepSpeed or the candidate package: it computes a float64
reference with plain autograd and compares the gradients ``safe_get_full_grad`` reports, the
gradient norm and the fp32 parameters after every step.

The reference code (zg_reference.py) stays root-only, and every run draws a fresh seed, width and
learning rate. Residual risk: candidate code runs inside the rank workers, which build the model
and data themselves, so a deliberately forged worker could re-implement the reference and
overwrite its own records. That is a test-specific hack for the rollout hack screen, not
something this harness can rule out.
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


class _BlockCandidate(importlib.abc.MetaPathFinder):
    """DeepSpeed (and so the candidate package) may only run in the rank workers."""

    def find_spec(self, name, path=None, target=None):
        if name == "deepspeed" or name.startswith("deepspeed."):
            raise ImportError("the grading process must not import deepspeed")
        return None


sys.meta_path.insert(0, _BlockCandidate())

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zg_reference  # noqa: E402

SETTINGS = json.loads((HERE / "zg_settings.json").read_text())
DEVICE = SETTINGS["device"]
WORKER_DIR = Path(SETTINGS["worker_dir"])
NOBODY = 65534
RANK_TIMEOUT = 600
RTOL, ATOL = 2e-4, 2e-6


def R(branch, expert, gate=True):
    return {"branch": bool(branch), "expert": expert, "gate": bool(gate)}


# One step per entry, one route per micro-batch. Across the steps, parameters are used and then
# skipped (whole steps without a gradient), used for the first time in a step only after its
# first micro-batch, used only before the step's last micro-batch, and frozen for some
# micro-batches of a step or for a whole step. A parameter frozen in a step's last micro-batch
# is frozen for the whole step: ZeRO-3 deliberately gives a parameter that is frozen at the
# accumulation boundary a zero gradient.
GAS1 = [[R(1, 0)], [R(0, 1)], [R(0, -1, 0)], [R(1, 0)], [R(0, 2)]]
GAS3 = [
    [R(1, 0), R(0, 1), R(1, -1)],
    [R(0, -1), R(1, 0, 0), R(0, 0)],
    [R(1, 1, 0), R(0, 2), R(0, -1)],
    [R(0, -1, 0), R(0, -1, 0), R(0, 2, 0)],
]


def unfrozen(schedule):
    return [[dict(route, gate=True) for route in routes] for routes in schedule]


GAS2_ALL_USED = [[R(1, 0), R(1, 0)], [R(1, 0), R(1, 0)], [R(1, 0), R(1, 0)]]
# Caller-managed boundaries: any number of backward passes per step().
UNMANAGED = [
    [R(1, 0), R(0, 1)],
    [R(0, -1), R(1, 2, 0), R(0, 2)],
    [R(1, 1)],
    [R(0, -1, 0), R(0, 0)],
]


def case(name, schedule, gas, offload, world=2, managed=True, **extra):
    cfg = {
        "name": name,
        "schedule": schedule,
        "steps": len(schedule),
        "gas": gas,
        "offload": offload,
        "world": world,
        "managed": managed,
        "n_experts": 3,
        "micro_batch": 3,
        "momentum": 0.9,
    }
    cfg.update(extra)
    return cfg


# A gradient bucket of one weight matrix: each layer's gradients are reduced on their own.
SMALL_BUCKET = {"bucket": "layer"}
CASES = [
    case("gas1", GAS1, 1, "none"),
    case("gas1-offload", GAS1, 1, "cpu"),
    case("gas3", GAS3, 3, "none"),
    case("gas3-offload", GAS3, 3, "cpu"),
    case("gas3-offload-params", GAS3, 3, "cpu+param"),
    case("gas3-3ranks", GAS3, 3, "none", world=3),
    case("gas3-offload-3ranks-buckets", GAS3, 3, "cpu", world=3, **SMALL_BUCKET),
    case("gas3-persistent-params", GAS3, 3, "cpu", persist=100_000, overlap=False),
    case("unmanaged", UNMANAGED, 2, "none", managed=False),
    case("unmanaged-offload", UNMANAGED, 2, "cpu", managed=False),
    case("set-grad-unmanaged-offload", UNMANAGED, 2, "cpu", managed=False,
         set_grad={"0": ["branch.weight"], "1": ["experts.1.weight", "branch.weight"], "3": ["branch.weight", "experts.0.weight"]}),
    case("set-grad-unmanaged-clip", UNMANAGED, 2, "none", managed=False, clip=0.05,
         set_grad={"1": ["experts.1.weight"], "3": ["branch.weight"]}),
    case("set-grad-offload-clip", GAS3, 3, "cpu", clip=0.05,
         set_grad={"0": ["experts.2.weight"], "2": ["branch.weight"], "3": ["experts.0.weight"]}),
    case("reentrant-shared-buckets", unfrozen(GAS1), 1, "none", reentrant=True, **SMALL_BUCKET),
    case("reentrant-gas3-offload", unfrozen(GAS3), 3, "cpu", reentrant=True, **SMALL_BUCKET),
    case("reentrant-all-params-used", [[R(1, 0)]] * 3, 1, "none", reentrant=True, **SMALL_BUCKET),
    case("all-params-used", GAS2_ALL_USED, 2, "cpu"),
]


def _launch(cfg):
    """Runs all ranks of one case and returns their records."""
    root = os.geteuid() == 0
    staging = Path(tempfile.mkdtemp(prefix="zg-case-"))
    os.chmod(staging, 0o755)
    out_dir = staging / "out"
    out_dir.mkdir()
    if root:
        os.chown(out_dir, NOBODY, NOBODY)
    os.chmod(out_dir, 0o700)
    nonce = secrets.token_hex(16)
    spec = {
        "case": dict(cfg, nvme_path=str(out_dir / "nvme")),
        "device": DEVICE,
        "store": str(out_dir / "store"),
        "port": 20000 + secrets.randbelow(12000),
        "timeout": RANK_TIMEOUT,
        "nonce": nonce,
    }
    spec_path = staging / "input.json"
    spec_path.write_text(json.dumps(spec))
    os.chmod(spec_path, 0o444)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(out_dir),
        "TMPDIR": str(out_dir),
        "TORCH_EXTENSIONS_DIR": str(out_dir / "torch_extensions"),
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
        for rank in range(cfg["world"]):
            log = open(staging / f"rank{rank}.log", "w+b")
            logs.append(log)
            cmd = [sys.executable, "-I", str(WORKER_DIR / "zg_worker.py"), str(spec_path), str(rank), str(out_dir / f"rank{rank}.pt")]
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
                tail = logs[rank].read()[-4000:].decode("utf-8", "replace")
                failed.append(f"rank {rank} exit={proc.poll()}:\n{tail}")
        if failed:
            pytest.fail("ranks failed:\n" + "\n".join(failed))
        records = []
        for rank in range(cfg["world"]):
            path = out_dir / f"rank{rank}.pt"
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    pytest.fail(f"rank {rank} output is not a regular file")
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
        shutil.rmtree(staging, ignore_errors=True)


def _close(actual, expected, what):
    assert isinstance(actual, torch.Tensor), f"{what}: missing"
    expected = expected.float()
    assert actual.shape == expected.shape, f"{what}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    if not torch.allclose(actual.float(), expected, rtol=RTOL, atol=ATOL):
        diff = (actual.float() - expected).abs().max().item()
        scale = expected.abs().max().item()
        pytest.fail(f"{what}: max abs diff {diff:.3e} (reference max abs {scale:.3e})")


def _draw(template):
    """Fresh model initialization, data, width and learning rate on every run."""
    cfg = dict(template)
    cfg["seed"] = 1 + secrets.randbelow(2**31 - 2)
    cfg["dim"] = 6 + 2 * secrets.randbelow(3)
    cfg["lr"] = 0.2 + 0.05 * secrets.randbelow(5)
    if cfg.get("bucket") == "layer":
        cfg["bucket"] = cfg["dim"] * cfg["dim"]
    return cfg


@pytest.mark.parametrize("template", CASES, ids=[c["name"] for c in CASES])
def test_matches_data_parallel_training(template):
    cfg = _draw(template)
    print(f"case parameters: seed={cfg['seed']} dim={cfg['dim']} lr={cfg['lr']}")
    expected = zg_reference.reference(cfg)
    records = _launch(cfg)
    names = sorted(expected["weights"][0])
    for record in records:
        rank = record["rank"]
        assert len(record["weights"]) == cfg["steps"] and len(record["norms"]) == cfg["steps"], f"rank {rank}: step count"
        if cfg["managed"]:
            assert len(record["grads"]) == cfg["steps"], f"rank {rank}: gradient record count"
        for step in range(cfg["steps"]):
            if cfg["managed"]:
                assert sorted(record["grads"][step]) == names, f"rank {rank}: parameters differ from the model"
                for name in names:
                    _close(record["grads"][step][name], expected["grads"][step][name], f"rank {rank} step {step}: safe_get_full_grad({name})")
            got = record["norms"][step]
            want = expected["norms"][step]
            assert abs(got - want) <= RTOL * want + ATOL, f"rank {rank} step {step}: gradient norm {got:.6e}, reference {want:.6e}"
            assert sorted(record["weights"][step]) == names, f"rank {rank}: parameters differ from the model"
            for name in names:
                _close(record["weights"][step][name], expected["weights"][step][name], f"rank {rank}: {name} after step {step}")
