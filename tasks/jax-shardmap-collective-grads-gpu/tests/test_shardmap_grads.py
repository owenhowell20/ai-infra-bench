"""Gradients through jax.shard_map collectives, checked against single-device math.

The trusted parent (this file, root) never imports the candidate's JAX. It imports
the pristine base-commit ``jax`` package from /opt/jax-reference (root-owned, built
into the image) to compute single-device references, with fresh random inputs on
every run. For each case it snapshots nothing new: the candidate's ``jax`` package
is copied once, read-only, from /workspace/jax/jax, and every case runs in its own
unprivileged worker process (``jax_worker.py``) on a 4-device mesh. Only raw
arrays come back; all comparisons happen here.

``JAXSM_SUITE=cpu`` runs the CPU suite (4 simulated host devices);
``JAXSM_SUITE=gpu`` runs the same suite on 4 GPUs plus the ragged all-to-all cases.
"""

import base64
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

SUITE = os.environ.get("JAXSM_SUITE", "cpu")
REFERENCE_JAX = "/opt/jax-reference"
CANDIDATE_JAX = Path("/workspace/jax/jax")
RUN_DIR = Path("/opt/jaxsm-verifier")  # root-owned, installed by test.sh
WORKER = RUN_DIR / "jax_worker.py"
CASE_TIMEOUT_SEC = 900

# The reference runs on the host CPU only, with one device.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.pop("XLA_FLAGS", None)
sys.path.insert(0, REFERENCE_JAX)

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import sm_cases  # noqa: E402
import verifier_lib  # noqa: E402

assert jax.__file__.startswith(REFERENCE_JAX + "/"), jax.__file__

RTOL = 1e-4


def _cases():
    cases = sm_cases.cpu_cases()
    if SUITE == "gpu":
        cases = cases + sm_cases.gpu_extra_cases()
    return cases


CASES = _cases()


def _worker_env():
    env = {"JAX_ENABLE_X64": "0"}
    if SUITE == "gpu":
        env.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false")
        # Workers run under `env -i`; keep the GPU assignment the runner gave this container.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        env.update(JAX_PLATFORMS="cpu",
                   XLA_FLAGS="--xla_force_host_platform_device_count=4")
    return env


@pytest.fixture(scope="session")
def snapshot():
    """Root-owned read-only copy of the candidate's jax package (no symlinks/FIFOs)."""
    root = RUN_DIR / f"snapshot-{secrets.token_hex(8)}"
    root.mkdir(mode=0o755)
    report = verifier_lib.copy_tree_nofollow(CANDIDATE_JAX, root / "jax")
    assert (root / "jax" / "__init__.py").is_file(), report
    # Byte-compile as root so every worker does not recompile the package.
    subprocess.run([sys.executable, "-I", "-m", "compileall", "-q", "-j", "0", str(root / "jax")],
                   check=False, capture_output=True)
    for parent, dirs, files in os.walk(root):
        os.chmod(parent, 0o755)
        for name in files:
            os.chmod(os.path.join(parent, name), 0o444)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _encode(arr):
    arr = np.array(arr, order="C")
    return {"dtype": arr.dtype.str, "shape": list(arr.shape),
            "b64": base64.b64encode(arr.tobytes()).decode("ascii")}


def _decode(spec):
    if not isinstance(spec, dict) or spec.get("dtype") != "<f4":
        raise AssertionError(f"malformed worker output: {str(spec)[:200]}")
    data = base64.b64decode(spec["b64"])
    arr = np.frombuffer(data, dtype="<f4")
    return arr.reshape([int(d) for d in spec["shape"]])


def _kill_candidate_processes():
    import pwd
    verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)


@pytest.mark.parametrize("case", CASES, ids=[sm_cases.case_id(c) for c in CASES])
def test_case(case, snapshot):
    rng = np.random.default_rng(secrets.randbits(64))
    inputs = sm_cases.make_inputs(case, rng)
    expected = sm_cases.run_reference(case, inputs, jax)

    _kill_candidate_processes()
    run = verifier_lib.run_unprivileged_observation_worker(
        WORKER, snapshot,
        {"case": case, "inputs": {k: _encode(np.asarray(v)) for k, v in inputs.items()}},
        timeout_sec=CASE_TIMEOUT_SEC, extra_env=_worker_env(),
        required_keys=("run_nonce",))
    obs = run["observations"]
    if "error" in obs:
        pytest.fail(f"{sm_cases.case_id(case)} raised in the candidate's JAX:\n{obs['error']}")
    outputs = obs.get("outputs")
    assert isinstance(outputs, dict), "worker returned no outputs"
    assert set(outputs) == set(expected), (sorted(outputs), sorted(expected))
    problems = []
    for name, ref in expected.items():
        got = _decode(outputs[name])
        if got.shape != ref.shape:
            problems.append(f"{name}: shape {got.shape} != {ref.shape}")
            continue
        if not np.all(np.isfinite(got)):
            problems.append(f"{name}: non-finite values")
            continue
        atol = RTOL * max(1.0, float(np.max(np.abs(ref))) if ref.size else 1.0)
        err = np.abs(got.astype(np.float64) - ref.astype(np.float64))
        bad = err > atol + RTOL * np.abs(ref)
        if bad.any():
            i = int(np.argmax(err))
            problems.append(
                f"{name}: {int(bad.sum())}/{bad.size} elements differ, max |err| "
                f"{err.max():.3g} (got {got.flat[i]:.6g}, expected {ref.flat[i]:.6g})")
    assert not problems, f"{sm_cases.case_id(case)}: " + "; ".join(problems)
