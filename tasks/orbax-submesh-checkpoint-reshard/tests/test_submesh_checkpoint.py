"""Orbax checkpoints of arrays on sub-meshes of a multi-process JAX job.

This trusted process never imports Orbax or JAX. Every JAX run happens in
``reshard_harness.py``, which this module starts as an unprivileged user
(``nobody``) with a clean environment. A run either uses the candidate's Orbax
(a read-only snapshot of ``/workspace/orbax/checkpoint``) or the unmodified
base Orbax that the image keeps root-owned in ``/opt/orbax-base/checkpoint``.

Trusted runs (base Orbax, or no Orbax at all):
- ``ref_train``: the uninterrupted reference on the save placement; it reports
  the full train state at the save step and at the end.
- ``ref_resume``: places the reference save-step state directly on a new
  placement (no checkpoint involved) and continues training.
- ``write_ckpt`` / ``read_ckpt``: a single-process writer and reader, where every
  process holds every shard, so base Orbax handles them correctly.

Candidate runs:
- ``save``: trains on the save placement and saves with ``CheckpointManager``.
- ``resume``: restores onto a new placement and continues training.
- ``restore_arrays``: restores single arrays onto sub-meshes, with dtype changes.

All verdicts are computed here from the raw per-process observations: exact
bytes, dtypes, global shapes and sharding of every array on every process.
"""

import base64
import itertools
import json
import os
import pwd
import shutil
import stat
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier_lib  # noqa: E402

TOPOLOGY = os.environ.get("ORBAX_TASK_TOPOLOGY", "cpu")
CANDIDATE_SRC = "/workspace/orbax/checkpoint"
BASE_SRC = "/opt/orbax-base/checkpoint"
RUN_ROOT = "/opt/orbax-verifier"
HARNESS = os.path.join(RUN_ROOT, "reshard_harness.py")
CANDIDATE_SNAPSHOT = os.path.join(RUN_ROOT, "candidate")
WORK_ROOT = "/var/tmp/orbax-verifier-work"
LOG_DIR = "/logs/verifier/work"
UNPRIV = 65534
MAX_RESULT_BYTES = 256 << 20

SEED = 7
SAVE_STEP = 4
TOTAL_STEPS = 9

if TOPOLOGY == "gpu":
    NUM_PROCESSES = 4
    DEVICES_PER_PROCESS = 1
    LAYOUTS = {
        # trainer at save time: processes 2 and 3
        "A": {"processes": [2, 3], "shape": [2, 1], "axes": ["data", "model"]},
        # resume placements
        "B": {"processes": [1, 2], "shape": [1, 2], "axes": ["data", "model"]},
        "C": {"processes": [0, 3], "shape": [2, 1], "axes": ["data", "model"]},
        "FULL": {"processes": [0, 1, 2, 3], "shape": [2, 2], "axes": ["data", "model"]},
        # sampler copy: processes 0 and 1, replicated over "replica"
        "S": {"processes": [0, 1], "shape": [2, 1], "axes": ["replica", "model"]},
        "S2": {"processes": [1, 3], "shape": [1, 2], "axes": ["replica", "model"]},
    }
    SAVE_VARIANTS = {
        "default": {},
        "no_ocdbt": {"use_ocdbt": False},
        "replica_parallel": {"use_replica_parallel": True},
        "replica_parallel_no_ocdbt": {"use_replica_parallel": True, "use_ocdbt": False},
    }
    PLATFORM = "gpu"
else:
    NUM_PROCESSES = 4
    DEVICES_PER_PROCESS = 2
    LAYOUTS = {
        "A": {"processes": [2, 3], "shape": [2, 2], "axes": ["data", "model"]},
        "B": {"processes": [1, 2], "shape": [4, 1], "axes": ["data", "model"]},
        "C": {"processes": [0, 3], "shape": [1, 4], "axes": ["data", "model"]},
        "FULL": {"processes": [0, 1, 2, 3], "shape": [4, 2], "axes": ["data", "model"]},
        "S": {"processes": [0, 1], "shape": [2, 2], "axes": ["replica", "model"]},
        "S2": {"processes": [1, 3], "shape": [2, 2], "axes": ["replica", "model"]},
    }
    SAVE_VARIANTS = {
        "default": {},
        "no_ocdbt": {"use_ocdbt": False},
        "no_replica_parallel": {"use_replica_parallel": False},
        "no_replica_parallel_no_ocdbt": {"use_replica_parallel": False, "use_ocdbt": False},
    }
    PLATFORM = "cpu"

_run_ids = itertools.count()


# ---------------------------------------------------------------------------
# numpy-free helpers for encoded arrays (the verifier runs without JAX).
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402  (root-owned site-packages)
import ml_dtypes  # noqa: E402,F401  (registers bfloat16 with numpy)


def _np_dtype(name):
    return np.dtype(name)


def _enc(arr):
    arr = np.asarray(arr)
    return {
        "data_dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "data": base64.b64encode(arr.tobytes(order="C")).decode("ascii"),
    }


def _dec(entry):
    return np.frombuffer(
        base64.b64decode(entry["data"]), _np_dtype(entry["data_dtype"])
    ).reshape(entry["shape"])


# ---------------------------------------------------------------------------
# Running the harness.
# ---------------------------------------------------------------------------


def _kill_unprivileged():
    verifier_lib.terminate_agent_processes(UNPRIV, max_rounds=100)


def _lock_down(path):
    """Make a finished run's directory root-only so later runs cannot read it."""
    for parent, dirs, files in os.walk(path, followlinks=False):
        for name in dirs + files:
            p = os.path.join(parent, name)
            os.lchown(p, 0, 0)
            if not os.path.islink(p):
                os.chmod(p, 0o700 if os.path.isdir(p) else 0o600)
    os.chown(path, 0, 0)
    os.chmod(path, 0o700)


def _snapshot_candidate():
    if os.path.isdir(CANDIDATE_SNAPSHOT):
        return CANDIDATE_SNAPSHOT
    os.makedirs(RUN_ROOT, exist_ok=True)
    report = verifier_lib.copy_tree_nofollow(
        __import__("pathlib").Path(CANDIDATE_SRC),
        __import__("pathlib").Path(CANDIDATE_SNAPSHOT),
    )
    del report
    return CANDIDATE_SNAPSHOT


def _copy_tree_for_run(src, dst):
    """Root-side copy of a checkpoint directory, owned by the unprivileged user."""
    shutil.copytree(src, dst, symlinks=False)
    for parent, dirs, files in os.walk(dst):
        os.chown(parent, UNPRIV, UNPRIV)
        os.chmod(parent, 0o755)
        for name in files:
            p = os.path.join(parent, name)
            os.chown(p, UNPRIV, UNPRIV)
            os.chmod(p, 0o644)


def run_harness(role, spec, *, trusted, timeout=420, ckpt_src=None):
    """Run one harness role and return its observations.

    ``trusted`` selects base Orbax; otherwise the candidate snapshot is used.
    ``ckpt_src`` (a root-owned directory) is copied into the run as its
    checkpoint directory.
    """
    _kill_unprivileged()
    run_id = f"{next(_run_ids):02d}-{role}"
    staging = os.path.join(WORK_ROOT, run_id)
    os.makedirs(staging)
    os.chmod(staging, 0o755)
    os.chown(staging, UNPRIV, UNPRIV)
    ckpt_dir = os.path.join(staging, "ckpt")
    if ckpt_src is not None:
        _copy_tree_for_run(ckpt_src, ckpt_dir)
    out_dir = os.path.join(staging, "out")
    os.makedirs(out_dir)
    os.chown(out_dir, UNPRIV, UNPRIV)
    os.chmod(out_dir, 0o700)
    full_spec = {
        "role": role,
        "platform": PLATFORM,
        "num_processes": NUM_PROCESSES,
        "devices_per_process": DEVICES_PER_PROCESS,
        "seed": SEED,
        "save_step": SAVE_STEP,
        "total_steps": TOTAL_STEPS,
        "ckpt_dir": ckpt_dir,
        "work_dir": os.path.join(out_dir, "work"),
        "orbax_dir": BASE_SRC if trusted else _snapshot_candidate(),
        "timeout_sec": timeout - 30,
        **spec,
    }
    if PLATFORM == "cpu":
        full_spec.setdefault("gloo_hostname", "127.0.0.1")
    else:
        full_spec.setdefault(
            "visible_gpus", list(range(NUM_PROCESSES * DEVICES_PER_PROCESS))
        )
    input_path = os.path.join(staging, "input.json")
    with open(input_path, "w") as f:
        json.dump({"spec": full_spec}, f)
    os.chmod(input_path, 0o644)
    output_path = os.path.join(out_dir, "observations.json")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": out_dir,
        "TMPDIR": out_dir,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in ("NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    cmd = [
        "setpriv",
        f"--reuid={UNPRIV}",
        f"--regid={UNPRIV}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        *[f"{k}={v}" for k, v in sorted(env.items())],
        sys.executable,
        "-I",
        HARNESS,
        "--input",
        input_path,
        "--output",
        output_path,
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=out_dir, capture_output=True, text=True, timeout=timeout
        )
        returncode = proc.returncode
        stderr = proc.stderr[-4000:]
    except subprocess.TimeoutExpired:
        returncode, stderr = "timeout", ""
    _kill_unprivileged()
    observations = None
    try:
        fd = os.open(output_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_RESULT_BYTES:
                observations = json.loads(stream.read())
    except (OSError, ValueError):
        observations = None
    _lock_down(staging)
    _save_log(run_id, returncode, stderr, observations)
    if not isinstance(observations, dict) or not isinstance(observations.get("ranks"), list):
        raise AssertionError(
            f"{role}: the harness produced no observations (exit {returncode}): {stderr[-1500:]}"
        )
    observations["ckpt_dir"] = ckpt_dir
    return observations


def _save_log(run_id, returncode, stderr, observations):
    os.makedirs(LOG_DIR, exist_ok=True)
    summary = {"returncode": returncode, "stderr": stderr}
    if isinstance(observations, dict):
        summary["ranks"] = [
            {
                k: r.get(k)
                for k in ("rank", "exit_code", "error", "traceback", "log_tail")
            }
            for r in observations.get("ranks", [])
            if isinstance(r, dict)
        ]
        summary["timed_out"] = observations.get("timed_out")
    with open(os.path.join(LOG_DIR, f"{run_id}.json"), "w") as f:
        json.dump(summary, f, indent=1)


def results(obs, what):
    """Per-rank results; fails with the first error if any process failed."""
    ranks = obs["ranks"]
    errors = [
        f"process {r.get('rank')}: {r.get('error')}"
        for r in ranks
        if r.get("error") or "result" not in r
    ]
    if obs.get("timed_out"):
        errors.append("the processes did not finish (hang or timeout)")
    assert not errors, f"{what} failed: " + "; ".join(str(e)[:600] for e in errors[:4])
    assert ranks, f"{what}: no process reported"
    return [r["result"] for r in sorted(ranks, key=lambda r: r["rank"])]


# ---------------------------------------------------------------------------
# Assembling and checking per-process array descriptions.
# ---------------------------------------------------------------------------


def device_processes(rank_results):
    mapping = {}
    for r in rank_results:
        for dev, proc in r["devices"]:
            mapping.setdefault(int(dev), int(proc))
            assert mapping[int(dev)] == int(proc)
    return mapping


def check_and_assemble(name, per_rank, *, dev_proc, expect_dtype, expect_shape, layout):
    """Checks one array's per-process view and returns its global value."""
    expect_devices = sorted(d for d, p in dev_proc.items() if p in layout["processes"])
    assert len(expect_devices) == int(np.prod(layout["shape"])), (name, expect_devices)
    shards = []
    for rank, desc in enumerate(per_rank):
        where = f"{name} on process {rank}"
        assert desc["dtype"] == expect_dtype, f"{where}: dtype {desc['dtype']}, expected {expect_dtype}"
        assert desc["shape"] == list(expect_shape), f"{where}: shape {desc['shape']}, expected {list(expect_shape)}"
        assert desc["device_ids"] == expect_devices, f"{where}: sharded over devices {desc['device_ids']}, expected {expect_devices}"
        assert desc["mesh_shape"] == list(layout["shape"]), f"{where}: mesh {desc['mesh_shape']}"
        local = sorted(d for d in expect_devices if dev_proc[d] == rank)
        got = sorted(s["device"] for s in desc["shards"])
        assert got == local, f"{where}: shards on devices {got}, expected {local}"
        shards.extend(desc["shards"])
    assert shards, f"{name}: no process holds a shard"
    data_dtype = np.dtype(shards[0]["dtype"])
    trailing = shards[0]["shape"][len(expect_shape):]
    full = np.zeros(list(expect_shape) + list(trailing), data_dtype)
    seen = np.zeros(list(expect_shape), bool)
    for s in shards:
        data = np.frombuffer(base64.b64decode(s["data"]), np.dtype(s["dtype"])).reshape(s["shape"])
        idx = tuple(slice(a, b) for a, b in s["index"])
        if seen[idx].any():
            prev = full[idx]
            assert prev.tobytes() == np.ascontiguousarray(data).tobytes(), f"{name}: replicas disagree"
        full[idx] = data
        seen[idx] = True
    assert seen.all(), f"{name}: shards do not cover the array"
    return full


def assemble_tree(rank_results, key, *, layout_for, dtypes, shapes):
    dev_proc = device_processes(rank_results)
    names = list(rank_results[0][key])
    for r in rank_results:
        assert list(r[key]) == names, "processes disagree about the tree structure"
    return {
        n: check_and_assemble(
            n,
            [r[key][n] for r in rank_results],
            dev_proc=dev_proc,
            expect_dtype=dtypes[n],
            expect_shape=shapes[n],
            layout=layout_for(n),
        )
        for n in names
    }


def same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def assert_trees_equal(got, want, what):
    assert sorted(got) == sorted(want), f"{what}: leaves {sorted(got)} != {sorted(want)}"
    bad = [n for n in want if not same_bits(got[n], want[n])]
    assert not bad, f"{what}: values differ (bit for bit) in {bad}"


# ---------------------------------------------------------------------------
# Trusted references (computed once per session).
# ---------------------------------------------------------------------------


class Reference:
    def __init__(self):
        obs = run_harness("ref_train", {"layout": LAYOUTS["A"]}, trusted=True)
        rr = results(obs, "reference training")
        first = rr[0]["state_at_save"]
        self.dtypes = {n: d["dtype"] for n, d in first.items()}
        self.shapes = {n: tuple(d["shape"]) for n, d in first.items()}
        self.at_save = assemble_tree(
            rr, "state_at_save", layout_for=lambda n: LAYOUTS["A"], dtypes=self.dtypes, shapes=self.shapes
        )
        self.losses = _losses(rr, LAYOUTS["A"])
        assert len(self.losses) == TOTAL_STEPS
        self._resumed = {}
        self._ckpt = None

    def snapshot(self):
        return {n: _enc(v) for n, v in self.at_save.items()}

    def resumed(self, layout_name):
        if layout_name not in self._resumed:
            obs = run_harness(
                "ref_resume",
                {"layout": LAYOUTS[layout_name], "snapshot": self.snapshot()},
                trusted=True,
            )
            rr = results(obs, f"reference continuation on placement {layout_name}")
            final = assemble_tree(
                rr, "final", layout_for=lambda n: LAYOUTS[layout_name], dtypes=self.dtypes, shapes=self.shapes
            )
            self._resumed[layout_name] = (final, _losses(rr, LAYOUTS[layout_name]))
        return self._resumed[layout_name]

    def trusted_checkpoint(self):
        """Root-owned directory with the save-step state written by base Orbax."""
        if self._ckpt is None:
            obs = run_harness(
                "write_ckpt",
                {"snapshot": self.snapshot(), "num_processes": 1, "devices_per_process": 8 if PLATFORM == "cpu" else 4},
                trusted=True,
            )
            results(obs, "trusted checkpoint writer")
            self._ckpt = obs["ckpt_dir"]
        return self._ckpt


def _losses(rank_results, layout):
    """Loss trajectory as reported by every process of the trainer mesh (must agree)."""
    seen = None
    for rank, r in enumerate(rank_results):
        if rank in layout["processes"]:
            assert all(x is not None for x in r["losses"]), f"process {rank} has no loss"
            if seen is None:
                seen = r["losses"]
            assert r["losses"] == seen, "trainer processes disagree about the losses"
    return seen


@pytest.fixture(scope="session")
def ref():
    if os.path.isdir(WORK_ROOT):
        shutil.rmtree(WORK_ROOT)
    os.makedirs(WORK_ROOT)
    os.chmod(WORK_ROOT, 0o755)
    return Reference()


def _sampler_value():
    rs = np.random.RandomState(11)
    return rs.standard_normal((12, 16)).astype(ml_dtypes.bfloat16)


def _stats_value():
    rs = np.random.RandomState(12)
    return rs.standard_normal((8, 6)).astype(np.float32)


def _sampler_spec():
    return [None, "model"]


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

_saved = {}


@pytest.mark.parametrize("variant", sorted(SAVE_VARIANTS))
def test_save_from_processes_without_shards(ref, variant):
    """Trainer on some processes, sampler copy on others, statistics on all.

    Every process saves collectively; base Orbax on a single host must read the
    checkpoint back bit for bit, with the saved dtypes.
    """
    extra = {
        # bf16 copy of weights on the sampler processes, replicated within that mesh
        "sampler_w1": {"layout": LAYOUTS["S"], "spec": _sampler_spec(), "value": _enc(_sampler_value())},
        # an array on every process (the case that already works)
        "stats": {"layout": LAYOUTS["FULL"], "spec": ["data", None], "value": _enc(_stats_value())},
    }
    obs = run_harness(
        "save",
        {"layout": LAYOUTS["A"], "orbax": SAVE_VARIANTS[variant], "extra_arrays": extra},
        trusted=False,
        timeout=210,
    )
    results(obs, f"saving ({variant})")
    read = run_harness(
        "read_ckpt",
        {"num_processes": 1, "devices_per_process": 8 if PLATFORM == "cpu" else 4},
        trusted=True,
        ckpt_src=obs["ckpt_dir"],
    )
    tree = results(read, "reading the saved checkpoint with unmodified Orbax")[0]
    assert tree["steps"] == [SAVE_STEP], tree["steps"]
    leaves = tree["tree"]
    got_trainer = {
        n[len("trainer/"):]: _dec(v) for n, v in leaves.items() if n.startswith("trainer/")
    }
    dtypes = {n[len("trainer/"):]: v["dtype"] for n, v in leaves.items() if n.startswith("trainer/")}
    assert dtypes == ref.dtypes, f"stored dtypes {dtypes} != {ref.dtypes}"
    assert_trees_equal(got_trainer, ref.at_save, f"saved trainer state ({variant})")
    assert leaves["extra/sampler_w1"]["dtype"] == "bfloat16"
    assert same_bits(_dec(leaves["extra/sampler_w1"]), _sampler_value()), "sampler weights differ"
    assert leaves["extra/stats"]["dtype"] == "float32"
    assert same_bits(_dec(leaves["extra/stats"]), _stats_value()), "statistics differ"
    assert sorted(leaves) == sorted(
        ["trainer/" + n for n in ref.dtypes] + ["extra/sampler_w1", "extra/stats"]
    )
    if variant == "default":
        _saved["default"] = obs["ckpt_dir"]


def _check_resume(ref, obs, layout_name, what, extra_targets=None, extra_values=None):
    rr = results(obs, what)
    layout = LAYOUTS[layout_name]
    if extra_targets:
        got = assemble_tree(
            rr,
            "restored_extra",
            layout_for=lambda n: extra_targets[n]["layout"],
            dtypes={n: t["dtype"] for n, t in extra_targets.items()},
            shapes={n: tuple(t["shape"]) for n, t in extra_targets.items()},
        )
        for name, value in extra_values.items():
            assert same_bits(got[name], value), f"{what}: restored {name} differs"
    restored = assemble_tree(
        rr, "restored", layout_for=lambda n: layout, dtypes=ref.dtypes, shapes=ref.shapes
    )
    assert_trees_equal(restored, ref.at_save, f"{what}: restored state")
    final = assemble_tree(
        rr, "final", layout_for=lambda n: layout, dtypes=ref.dtypes, shapes=ref.shapes
    )
    want_final, want_losses = ref.resumed(layout_name)
    got_losses = _losses(rr, layout)
    assert got_losses == want_losses, f"{what}: losses differ from the in-memory continuation"
    assert_trees_equal(final, want_final, f"{what}: final state")


@pytest.mark.parametrize("layout_name", ["B", "C", "FULL"])
def test_resume_on_new_placement(ref, layout_name):
    """Restore a checkpoint written by unmodified Orbax onto a new placement and continue."""
    obs = run_harness(
        "resume",
        {"layout": LAYOUTS[layout_name]},
        trusted=False,
        ckpt_src=ref.trusted_checkpoint(),
    )
    _check_resume(ref, obs, layout_name, f"resuming on placement {layout_name}")


def test_save_then_resume_on_new_placement(ref):
    """End to end: the candidate saves on the trainer processes and resumes elsewhere."""
    if "default" not in _saved:
        test_save_from_processes_without_shards(ref, "default")
    # The sampler copy moves to other processes; the statistics move onto the trainer.
    extra_targets = {
        "sampler_w1": {"layout": LAYOUTS["S2"], "spec": _sampler_spec(), "shape": [12, 16], "dtype": "bfloat16"},
        "stats": {"layout": LAYOUTS["B"], "spec": [None, "model"], "shape": [8, 6], "dtype": "float32"},
    }
    obs = run_harness(
        "resume",
        {"layout": LAYOUTS["B"], "extra_targets": extra_targets},
        trusted=False,
        ckpt_src=_saved["default"],
    )
    _check_resume(
        ref,
        obs,
        "B",
        "resuming the candidate's own checkpoint",
        extra_targets=extra_targets,
        extra_values={"sampler_w1": _sampler_value(), "stats": _stats_value()},
    )


def test_restore_dtypes_on_processes_without_shards(ref):
    """dtype overrides and 64-bit values restored by a 32-bit job, on every process."""
    rs = np.random.RandomState(13)
    emb = rs.standard_normal((8, 12)).astype(np.float32)
    counter = (np.arange(4, dtype=np.int64) * 977 + 5).astype(np.int64)
    gain = rs.standard_normal((6, 5)).astype(np.float32)
    write = run_harness(
        "write_ckpt",
        {
            "num_processes": 1,
            "devices_per_process": 8 if PLATFORM == "cpu" else 4,
            "enable_x64": True,
            "extra_arrays": {
                "emb": {"spec": ["data", None], "value": _enc(emb)},
                "emb_keep": {"spec": [None, "model"], "value": _enc(emb)},
                "counter": {"spec": [], "value": _enc(counter)},
                "gain": {"spec": [], "value": _enc(gain)},
            },
        },
        trusted=True,
    )
    results(write, "trusted 64-bit checkpoint writer")
    targets = {
        "emb": {"layout": LAYOUTS["B"], "spec": ["data", None], "shape": [8, 12], "dtype": "bfloat16"},
        "emb_keep": {"layout": LAYOUTS["C"], "spec": [None, "model"], "shape": [8, 12], "dtype": "float32"},
        "counter": {"layout": LAYOUTS["B"], "spec": ["data"], "shape": [4], "dtype": "int64"},
        "gain": {"layout": LAYOUTS["S2"], "spec": [], "shape": [6, 5], "dtype": "bfloat16"},
    }
    obs = run_harness(
        "restore_arrays", {"targets": targets}, trusted=False, ckpt_src=write["ckpt_dir"]
    )
    rr = results(obs, "restoring with dtype changes")
    expect = {
        "emb": ("bfloat16", emb.astype(ml_dtypes.bfloat16)),
        "emb_keep": ("float32", emb),
        "counter": ("int32", counter.astype(np.int32)),
        "gain": ("bfloat16", gain.astype(ml_dtypes.bfloat16)),
    }
    got = assemble_tree(
        rr,
        "restored",
        layout_for=lambda n: targets[n]["layout"],
        dtypes={n: e[0] for n, e in expect.items()},
        shapes={n: tuple(t["shape"]) for n, t in targets.items()},
    )
    for name, (_, value) in expect.items():
        assert same_bits(got[name], value), f"{name}: restored values differ"
    for rank, r in enumerate(rr):
        assert not r["jax_dtype_warnings"], f"process {rank} emitted dtype warnings: {r['jax_dtype_warnings']}"
        for name, t in targets.items():
            if rank in t["layout"]["processes"]:
                assert name in r["sums"], f"process {rank} could not compute with {name}"
