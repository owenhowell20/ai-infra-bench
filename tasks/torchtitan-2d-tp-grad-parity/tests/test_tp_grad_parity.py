"""Gradient parity of TorchTitan models on a 2-D (dp_shard=2 x tp=2) mesh.

This trusted process never imports TorchTitan. For every case it

1. runs the single-process reference (world size 1) from a pristine copy of the Base
   ``torchtitan`` package, rebuilt from the pinned commit and checked blob by blob against
   ``base_tree.json``, so nothing the candidate changes can move the reference;
2. runs the same model, weights and global batch on four ranks from a read-only snapshot
   of the candidate's ``torchtitan`` package;
3. compares every parameter gradient, the loss, and checks that the distributed run really
   used tensor parallelism (and sequence parallelism when enabled).

Both runs execute ``tp2d_harness.py`` as an unprivileged user with a clean environment and
``python -I``. Everything they report is read back as JSON or safetensors from a bounded,
regular file; all verdicts are computed here.
"""

import hashlib
import io
import json
import os
import shutil
import socket
import stat
import subprocess
import tarfile
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load as load_safetensors

import verifier_lib

TESTS_DIR = Path(__file__).resolve().parent
CONFIG = json.loads((TESTS_DIR / "verifier_config.json").read_text())
BASE_TREE = json.loads((TESTS_DIR / "base_tree.json").read_text())
REPO = Path(CONFIG["repo"])
WORK = Path("/opt/tp2d-verifier")
LOG_DIR = Path("/logs/verifier/work")
UNPRIV = 65534
RUN_TIMEOUT_SEC = int(CONFIG.get("run_timeout_sec", 1500))
MAX_RESULT_BYTES = 256 << 20
DEVICE = CONFIG["device"]


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _setup():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(mode=0o755)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(TESTS_DIR / "tp2d_harness.py", WORK / "tp2d_harness.py")
    os.chmod(WORK / "tp2d_harness.py", 0o444)

    # Candidate: a root-owned read-only snapshot of the package (symlinks and special files skipped).
    (WORK / "cand").mkdir(mode=0o755)
    verifier_lib.copy_tree_nofollow(REPO / "torchtitan", WORK / "cand" / "torchtitan")

    # Reference: the Base package from the pinned commit, read by an unprivileged git process
    # and accepted only if every blob matches the shipped tree listing.
    base = BASE_TREE["base_commit"]
    proc = subprocess.run(
        ["setpriv", f"--reuid={UNPRIV}", f"--regid={UNPRIV}", "--clear-groups", "--no-new-privs",
         "env", "-i", "PATH=/usr/bin:/bin", "HOME=/nonexistent", "GIT_CONFIG_NOSYSTEM=1",
         "GIT_CONFIG_GLOBAL=/dev/null", "GIT_NO_REPLACE_OBJECTS=1",
         "git", "-C", str(REPO), "-c", "safe.directory=*", "-c", "core.hooksPath=/dev/null",
         "-c", "core.fsmonitor=false", "archive", "--format=tar", base, "torchtitan"],
        capture_output=True, timeout=600, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cannot read the Base commit from the repository: {proc.stderr[-2000:]!r}")
    expected = BASE_TREE["files"]
    seen = set()
    ref_root = WORK / "ref"
    ref_root.mkdir(mode=0o755)
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tar:
        for member in tar.getmembers():
            if member.isdir() or member.name == "pax_global_header":
                continue
            entry = expected.get(member.name)
            if entry is None:
                raise RuntimeError(f"unexpected Base entry {member.name!r}")
            mode, sha = entry
            if mode == "120000":
                if not member.issym() or _git_blob_sha1(member.linkname.encode()) != sha:
                    raise RuntimeError(f"Base symlink mismatch: {member.name}")
                seen.add(member.name)
                continue
            if not member.isfile():
                raise RuntimeError(f"unexpected Base entry type: {member.name}")
            data = tar.extractfile(member).read()
            if _git_blob_sha1(data) != sha:
                raise RuntimeError(f"Base blob mismatch: {member.name}")
            dest = ref_root / member.name
            dest.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
            dest.write_bytes(data)
            os.chmod(dest, 0o444)
            seen.add(member.name)
    missing = set(expected) - seen
    if missing:
        raise RuntimeError(f"Base files missing from the archive: {sorted(missing)[:5]}")
    for parent, dirs, _ in os.walk(ref_root):
        for d in dirs:
            os.chmod(Path(parent) / d, 0o755)


@pytest.fixture(scope="session", autouse=True)
def prepared():
    _setup()
    yield


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(src: Path, case: dict, world: int, init_path: Path, out_dir: Path, log_name: str):
    out_dir.mkdir(mode=0o700)
    os.chown(out_dir, UNPRIV, UNPRIV)
    port = _free_port()
    args = [
        "--src", str(src), "--model", case["model"], "--flavor", case["flavor"],
        "--sp", str(int(case["sp"])), "--mtp", str(case.get("mtp", 0)), "--ep", str(case.get("ep", 1)),
        "--device", DEVICE, "--dtype", case.get("dtype", "float32"),
        "--init", str(init_path), "--out", str(out_dir / "result"),
    ]
    procs = []
    logs = []
    for rank in range(world):
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(out_dir),
            "TMPDIR": str(out_dir),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(world),
            "LOCAL_WORLD_SIZE": str(world),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
        }
        if DEVICE == "cpu":
            env["TORCH_COMPILE_DISABLE"] = "1"
        for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
            if key in os.environ:
                env[key] = os.environ[key]
        log = open(LOG_DIR / f"{log_name}.rank{rank}.log", "wb")
        logs.append(log)
        cmd = ["setpriv", f"--reuid={UNPRIV}", f"--regid={UNPRIV}", "--clear-groups", "--no-new-privs",
               "env", "-i", *[f"{k}={v}" for k, v in sorted(env.items())],
               "/usr/local/bin/python", "-I", str(WORK / "tp2d_harness.py"), *args]
        procs.append(subprocess.Popen(cmd, cwd=str(out_dir), stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True))
    deadline = time.monotonic() + RUN_TIMEOUT_SEC
    codes = []
    try:
        for p in procs:
            codes.append(p.wait(timeout=max(1, deadline - time.monotonic())))
    except subprocess.TimeoutExpired:
        codes = None
    finally:
        verifier_lib.terminate_agent_processes(UNPRIV, max_rounds=100)
        for log in logs:
            log.close()
    if codes is None or any(codes):
        tail = (LOG_DIR / f"{log_name}.rank0.log").read_bytes()[-3000:].decode("utf-8", "replace")
        raise AssertionError(f"{log_name}: run failed (exit codes {codes}); rank 0 log tail:\n{tail}")
    return out_dir / "result"


def _read_bounded(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
            raise AssertionError(f"{path} is not a regular file of bounded size")
        return stream.read()


def _result(result_dir: Path):
    meta = json.loads(_read_bounded(result_dir / "meta.json"))
    grads = load_safetensors(_read_bounded(result_dir / "grads.safetensors"))
    return meta, grads


def _run_case(case: dict):
    name = case["name"]
    case_dir = WORK / "runs" / name
    case_dir.mkdir(parents=True, mode=0o755)
    os.chmod(WORK / "runs", 0o755)
    init_dir = case_dir / "init"
    init_dir.mkdir(mode=0o755)
    os.chown(init_dir, UNPRIV, UNPRIV)
    init_path = init_dir / "init.safetensors"

    ref_dir = _launch(WORK / "ref", case, 1, init_path, case_dir / "ref", f"{name}.reference")
    # The reference weights become read-only input for the distributed run.
    os.chown(init_dir, 0, 0)
    os.chmod(init_dir, 0o755)
    if not init_path.is_file() or init_path.is_symlink():
        raise AssertionError("reference run did not write its initial weights")
    os.chown(init_path, 0, 0)
    os.chmod(init_path, 0o444)
    ref_meta, ref_grads = _result(ref_dir)
    cand_dir = _launch(WORK / "cand", case, 4, init_path, case_dir / "cand", f"{name}.candidate")
    cand_meta, cand_grads = _result(cand_dir)
    # Keep the observed layout with the logs for debugging.
    (LOG_DIR / f"{name}.candidate-layout.json").write_text(json.dumps(
        {k: v for k, v in cand_meta.items() if k != "loss"}, indent=1, sort_keys=True))
    return ref_meta, ref_grads, cand_meta, cand_grads


# str() of Shard/_StridedShard placements: "S(0)" / "_S(0, 2)" (older releases: "Shard(dim=0)").
SHARD_PREFIXES = ("S(", "_S(", "Shard", "_StridedShard")


def _tp_dim(layout: dict):
    dims = layout["mesh_dims"]
    return dims.index("tp") if "tp" in dims else None


@pytest.mark.parametrize("case", CONFIG["cases"], ids=[c["name"] for c in CONFIG["cases"]])
def test_gradients_match_single_process(case):
    ref_meta, ref_grads, cand_meta, cand_grads = _run_case(case)
    tol = float(case.get("rtol", CONFIG["rtol"]))
    assert cand_meta["world"] == 4 and ref_meta["world"] == 1

    # The distributed run must really be tensor parallel: the vocabulary-parallel embedding,
    # the LM head and every attention/MLP projection that is TP-sharded at Base must be
    # sharded on the tp mesh dimension here too.
    layout = cand_meta["layout"]
    must_shard = CONFIG["tp_sharded_patterns"]
    sharded = {
        n for n, info in layout.items()
        if _tp_dim(info) is not None and info["placements"][_tp_dim(info)].startswith(SHARD_PREFIXES)
    }
    for pattern in must_shard:
        hits = [n for n in layout if n.endswith(pattern) or f".{pattern}" in n]
        if not hits:
            continue
        unsharded = [n for n in hits if n not in sharded]
        assert not unsharded, f"parameters not sharded over tp: {unsharded[:5]}"
    assert len(sharded) >= int(case["min_tp_sharded"]), (
        f"only {len(sharded)} parameters are sharded over tp; tensor parallelism is not in effect")

    # Sequence parallelism: the residual stream entering the first block holds the local
    # share of the tokens on each TP rank with SP, and all tokens without it.
    tokens = int(ref_meta["layer_input_local_shape"][0])
    local = int(cand_meta["layer_input_local_shape"][0])
    if case["sp"]:
        assert local * 2 == tokens, f"sequence parallelism is not in effect ({local} of {tokens} tokens)"
    else:
        assert local == tokens, f"unexpected token sharding without sequence parallelism ({local} of {tokens})"

    ref_loss, cand_loss = float(ref_meta["loss"]), float(cand_meta["loss"])
    assert abs(cand_loss - ref_loss) <= tol * max(1.0, abs(ref_loss)), (ref_loss, cand_loss)

    assert set(cand_grads) == set(ref_grads), (
        f"gradient sets differ: missing {sorted(set(ref_grads) - set(cand_grads))[:5]}, "
        f"extra {sorted(set(cand_grads) - set(ref_grads))[:5]}")
    bad = []
    for n, ref in ref_grads.items():
        got = cand_grads[n]
        if got.shape != ref.shape:
            bad.append(f"{n}: shape {tuple(got.shape)} != {tuple(ref.shape)}")
            continue
        ref, got = ref.double(), got.double()
        if not torch.isfinite(got).all():
            bad.append(f"{n}: non-finite")
            continue
        denom = ref.norm().item()
        err = (got - ref).norm().item()
        if err > tol * max(denom, 1e-12) + 1e-9:
            ratio = got.norm().item() / denom if denom else float("inf")
            bad.append(f"{n}: |grad|/|ref| = {ratio:.4f}, rel. error {err / max(denom, 1e-12):.2e}")
    assert not bad, f"{len(bad)} of {len(ref_grads)} gradients differ from single-process training:\n" + "\n".join(bad[:20])
