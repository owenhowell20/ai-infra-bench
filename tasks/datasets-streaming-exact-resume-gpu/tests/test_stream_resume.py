"""Exact resumption of streaming `datasets` pipelines read through torchdata's StatefulDataLoader.

This trusted process never imports the candidate's `datasets`. It writes small synthetic shards,
runs ``stream_harness.py`` (and ``train_resume.py`` under ``torch.distributed.run``) as the
unprivileged agent user, and compares what an uninterrupted run yields with what a run that is
checkpointed and restarted yields: the same batches, with the same examples in the same order, in
every epoch, on every rank. Every segment of a restarted run is a new process that restores the
checkpoint of the previous one; checkpoints go through ``torch.save`` and ``torch.load`` with its
default arguments.

Other requirements from the instruction that are checked here:
- uninterrupted runs keep producing the stream they produce today for the same seeds and files
  (digests recorded with the unmodified repository, ``test_uninterrupted_stream_unchanged``);
- a restart does not replay the stream: the rows it reads from the source files are bounded by what
  is left to yield plus the shards being read at the checkpoint
  (``test_resume_does_not_replay_consumed_shards``);
- a data-parallel training job restarted from checkpoints reproduces the losses and parameters of
  the uninterrupted job (``test_ddp_training_resume_gloo``).

Independent runs execute a few at a time; each runs in its own session, which is killed when it
ends, and every remaining agent process is killed after each test.
"""

import concurrent.futures
import hashlib
import itertools
import json
import math
import os
import pwd
import random
import shutil
import signal
import stat
import subprocess
import sys
import threading

import pytest

import verifier_lib

CANDIDATE_USER = "agent"
SRC = "/workspace/datasets/src"
RUN_DIR = os.environ.get("RESUME_VERIFIER_RUN_DIR", "/opt/datasets-verifier")
HARNESS = os.path.join(RUN_DIR, "stream_harness.py")
TRAINER = os.path.join(RUN_DIR, "train_resume.py")
LOG_DIR = os.environ.get("RESUME_VERIFIER_LOG_DIR", "/logs/verifier/work")
DEV_PYTHONPATH = os.environ.get("RESUME_VERIFIER_DEV_PYTHONPATH")  # local development only
PARALLEL_RUNS = int(os.environ.get("RESUME_VERIFIER_PARALLEL", "2"))  # each run starts up to 4 processes
CASE_TIMEOUT_SEC = 900
MAX_RESULT_BYTES = 64 << 20

_case_ids = itertools.count()
_ids_lock = threading.Lock()
# Shard sizes differ between verifier runs (except for the recorded digests), so no stream can be memorized.
_RNG = random.Random(int.from_bytes(os.urandom(8), "little"))


# ------------------------------------------------------------------ launching the candidate


def _next_id():
    with _ids_lock:
        return next(_case_ids)


def _kill_candidate_processes():
    if DEV_PYTHONPATH:
        return
    verifier_lib.terminate_agent_processes(pwd.getpwnam(CANDIDATE_USER).pw_uid, max_rounds=100)


@pytest.fixture(autouse=True)
def _cleanup_after_test():
    yield
    _kill_candidate_processes()


def _read_json(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
            raise AssertionError("the harness result is not a regular file of bounded size")
        return json.loads(stream.read())


def _agent_dir(kind, label=""):
    path = os.path.join(RUN_DIR, kind, f"{_next_id():04d}{label}")
    os.makedirs(path)
    os.chmod(path, 0o755)
    if not DEV_PYTHONPATH:
        pw = pwd.getpwnam(CANDIDATE_USER)
        os.chown(path, pw.pw_uid, pw.pw_gid)
    return path


def _launch(argv, case_dir, extra_env=None):
    """Runs argv as the agent user in a new session with a clean environment; returns the exit code."""
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, os.path.basename(case_dir) + ".log")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": DEV_PYTHONPATH or SRC,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HOME": os.path.join(case_dir, "hf-home"),
        "TMPDIR": case_dir,
        "OMP_NUM_THREADS": "1",
    }
    # The env is built from scratch; keep the GPU assignment the runner gave this container.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    if not DEV_PYTHONPATH:
        pw = pwd.getpwnam(CANDIDATE_USER)
        env.update({"HOME": pw.pw_dir, "USER": CANDIDATE_USER})
        argv = ["setpriv", f"--reuid={pw.pw_uid}", f"--regid={pw.pw_gid}", "--clear-groups", *argv]
    else:
        env["HOME"] = os.environ.get("HOME", "/tmp")
        env["HARNESS_MP_CONTEXT"] = "fork"
    env.update(extra_env or {})
    with open(log_path, "w") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                cwd=case_dir, env=env)
        try:
            return proc.wait(timeout=CASE_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            raise AssertionError(f"{os.path.basename(case_dir)} did not finish within {CASE_TIMEOUT_SEC}s")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # dataloader workers and other leftovers of this run
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()


def _log_tail(case_dir):
    try:
        return open(os.path.join(LOG_DIR, os.path.basename(case_dir) + ".log"), errors="replace").read()[-2500:]
    except OSError:
        return ""


def run_segment(spec, label, extra_env=None):
    case_dir = _agent_dir("cases", "-" + label)
    spec_path = os.path.join(case_dir, "spec.json")
    result_path = os.path.join(case_dir, "result.json")
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    os.chmod(spec_path, 0o644)
    try:
        rc = _launch([sys.executable, HARNESS, spec_path, result_path], case_dir, extra_env)
        if not os.path.exists(result_path):
            raise AssertionError(f"{case_dir} wrote no result (exit code {rc})\n{_log_tail(case_dir)}")
        result = _read_json(result_path)
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)  # later runs must not find earlier results
    if "error" in result:
        raise AssertionError(f"{case_dir}: {result['error']}\n{result.get('traceback', '')}")
    return result


def in_parallel(*calls):
    """Runs independent checks a few at a time and re-raises the first failure."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=PARALLEL_RUNS) as pool:
        futures = [pool.submit(fn, *args) for fn, *args in calls]
        for future in futures:
            future.result()


# ------------------------------------------------------------------ synthetic data


def _write_parquet_source(root, name, rows_per_shard, row_group_size, token_rng):
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(os.path.join(root, name))
    idx = 0
    for shard, rows in enumerate(rows_per_shard):
        ids = list(range(idx, idx + rows))
        idx += rows
        tokens = [[token_rng.randrange(1, 512) for _ in range(token_rng.randrange(3, 17))] for _ in ids]
        table = pa.table({"src": [name] * rows, "idx": pa.array(ids, pa.int64()),
                          "tokens": pa.array(tokens, pa.list_(pa.int32()))})
        pq.write_table(table, os.path.join(root, name, f"part-{shard:05d}.parquet"), row_group_size=row_group_size)


def _write_jsonl_source(root, name, rows_per_shard):
    os.makedirs(os.path.join(root, name))
    idx = 0
    for shard, rows in enumerate(rows_per_shard):
        with open(os.path.join(root, name, f"part-{shard:05d}.jsonl"), "w") as stream:
            for _ in range(rows):
                stream.write(json.dumps({"src": name, "idx": idx, "tokens": [1 + idx % 500, 2, 3]}) + "\n")
                idx += 1


def _make_layouts():
    tokens = random.Random(_RNG.random())
    layouts = {}
    for layout in ("fixed", "varied", "jsonl"):
        root = os.path.join(RUN_DIR, "data", layout)
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        if layout == "fixed":  # fixed shard sizes: the recorded digests depend on them
            _write_parquet_source(root, "web", [40] * 12, 16, tokens)
            _write_parquet_source(root, "code", [30] * 8, 8, tokens)
        elif layout == "varied":
            _write_parquet_source(root, "web", [_RNG.randrange(25, 56) for _ in range(12)],
                                  _RNG.choice([8, 16, 24]), tokens)
            _write_parquet_source(root, "code", [_RNG.randrange(20, 41) for _ in range(8)], _RNG.choice([8, 16]), tokens)
            _write_parquet_source(root, "books", [_RNG.randrange(30, 61) for _ in range(6)], 32, tokens)
        else:
            _write_jsonl_source(root, "logs", [20] * 48)
        for parent, _, files in os.walk(root):
            os.chmod(parent, 0o755)
            for name in files:
                os.chmod(os.path.join(parent, name), 0o644)
        layouts[layout] = root
    return layouts


_LAYOUTS = None
_layouts_lock = threading.Lock()


def data_dir(layout):
    global _LAYOUTS
    with _layouts_lock:
        if _LAYOUTS is None:
            _LAYOUTS = _make_layouts()
    return _LAYOUTS[layout]


# ------------------------------------------------------------------ uninterrupted vs restarted


def _spec(layout, pipeline, epochs, rank=0, world_size=1):
    return {"data_dir": data_dir(layout), "pipeline": pipeline, "epochs": epochs, "rank": rank,
            "world_size": world_size}


def uninterrupted(layout, pipeline, epochs=1, rank=0, world_size=1):
    result = run_segment(_spec(layout, pipeline, epochs, rank, world_size), "full")
    assert not result["stopped"]
    return result["batches"]


def restarted(layout, pipeline, stops, epochs=1, rank=0, world_size=1, last_env=None):
    """Runs one segment per checkpoint, each in a new process restoring the previous checkpoint."""
    batches, previous = [], None
    stops = list(stops) + [None]
    for i, stop in enumerate(stops):
        spec = _spec(layout, pipeline, epochs, rank, world_size)
        spec["resume_from"] = previous
        spec["stop_at"] = stop
        if stop is not None:
            spec["save_to"] = os.path.join(_agent_dir("checkpoints"), "checkpoint.pt")
        result = run_segment(spec, f"seg{i}", last_env if i == len(stops) - 1 else None)
        assert result["stopped"] == (stop is not None), f"segment {i} ended before global step {stop}"
        batches.extend(result["batches"])
        previous = spec.get("save_to")
    return batches


def _describe_mismatch(expected, actual):
    flat_e = [(epoch, x) for epoch, batch in expected for x in batch]
    flat_a = [(epoch, x) for epoch, batch in actual for x in batch]
    first = next((i for i, (a, b) in enumerate(zip(flat_e, flat_a)) if a != b), min(len(flat_e), len(flat_a)))
    counts = {}
    for x in flat_a:
        counts[x] = counts.get(x, 0) + 1
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    missing = len(set(flat_e) - set(counts))
    return (f"{len(flat_e)} examples expected, {len(flat_a)} yielded; first difference at example {first}; "
            f"{repeated} repeated, {missing} never yielded")


def assert_same_stream(expected, actual, context=""):
    assert actual == expected, f"{context}: {_describe_mismatch(expected, actual)}"


def check_resume(layout, pipeline, fractions, epochs=1, rank=0, world_size=1):
    """Checkpoints at the given fractions of the run (never on its last batch), restarting after each."""
    expected = uninterrupted(layout, pipeline, epochs, rank, world_size)
    assert len(expected) >= 4, "the uninterrupted run is too short to checkpoint"
    n = len(expected)
    stops = sorted({min(max(1, int(n * f)), n - 1) for f in fractions})
    actual = restarted(layout, pipeline, stops, epochs, rank, world_size)
    assert_same_stream(expected, actual, f"{json.dumps(pipeline)} rank {rank}/{world_size}, restarts at {stops}")


def shuffled(seed, buffer_size, **extra):
    return {"seed": seed, "buffer_size": buffer_size, **extra}


WEB_SHUFFLED = {"name": "web", "shuffle": shuffled(11, 48)}
CODE_SHUFFLED = {"name": "code", "shuffle": shuffled(5, 30)}
BOOKS_SHUFFLED = {"name": "books", "shuffle": shuffled(8, 24)}


# ------------------------------------------------------------------ tests


def test_shuffled_source_resume():
    in_parallel(*[
        (check_resume, "varied", {"sources": [WEB_SHUFFLED], "batch_size": 8, "num_workers": workers},
         [0.06, 0.45, 0.93])
        for workers in (0, 1, 2, 3)
    ])


def test_shuffled_source_resume_with_format():
    in_parallel(*[
        (check_resume, "varied", {"sources": [WEB_SHUFFLED], "batch_size": 8, "num_workers": workers, "format": fmt},
         [0.2, 0.7])
        for fmt, workers in (("torch", 2), ("numpy", 2), ("arrow", 2), ("torch", 0))
    ])


def test_shuffle_buffer_options():
    # A buffer larger than a worker's share of the data, an odd size, one input shard at a time, three, and a
    # generator source (examples instead of Arrow tables).
    in_parallel(*[
        (check_resume, layout, {"sources": [source], "batch_size": 5, "num_workers": workers}, [0.3, 0.85])
        for layout, source, workers in (
            ("varied", {"name": "code", "shuffle": shuffled(3, 400)}, 2),
            ("varied", {"name": "web", "shuffle": shuffled(9, 37, max_buffer_input_shards=1)}, 2),
            ("varied", {"name": "books", "shuffle": shuffled(21, 64, max_buffer_input_shards=3)}, 0),
            ("jsonl", {"name": "logs", "kind": "generator", "shuffle": shuffled(23, 51, max_buffer_input_shards=4)}, 3),
        )
    ])


def test_weighted_mixture_of_shuffled_sources():
    def mixture(strategy):
        return {"sources": [WEB_SHUFFLED, CODE_SHUFFLED, BOOKS_SHUFFLED], "probabilities": [0.5, 0.3, 0.2],
                "mix_seed": 42, "stopping_strategy": strategy, "batch_size": 8, "num_workers": 2}

    shuffle_after = {"sources": [{"name": "web"}, {"name": "code"}], "probabilities": [0.6, 0.4], "mix_seed": 7,
                     "shuffle": shuffled(13, 40), "batch_size": 6, "num_workers": 2}
    in_parallel((check_resume, "varied", mixture("first_exhausted"), [0.15, 0.6, 0.9]),
                (check_resume, "varied", mixture("all_exhausted"), [0.3, 0.75]),
                (check_resume, "varied", shuffle_after, [0.25, 0.75]))


def test_split_by_node():
    # The mixture has 8 shards: 2 ranks get whole shards, 3 ranks get every third example.
    mixture = {"sources": [WEB_SHUFFLED, CODE_SHUFFLED], "probabilities": [0.7, 0.3], "mix_seed": 3,
               "batch_size": 4, "num_workers": 2}
    books = {"sources": [{"name": "books", "shuffle": shuffled(4, 20)}], "batch_size": 4, "num_workers": 2}
    in_parallel((check_resume, "varied", mixture, [0.35, 0.8], 1, 1, 2),
                (check_resume, "varied", mixture, [0.4, 0.9], 1, 2, 3),
                (check_resume, "varied", books, [0.5], 1, 0, 3))


def _check_later_epochs(pipeline, where):
    expected = uninterrupted("varied", pipeline, epochs=3)
    epochs = [epoch for epoch, _ in expected]
    first = {1: epochs.index(1), 2: epochs.index(2), 3: len(expected)}
    stops = [first[epoch] + offset for epoch, offset in where]
    assert_same_stream(expected, restarted("varied", pipeline, stops, epochs=3),
                       f"{json.dumps(pipeline)}, restarts at {stops} (epochs start at {first})")


def test_resume_in_later_epochs():
    mixture = {"sources": [WEB_SHUFFLED, CODE_SHUFFLED], "probabilities": [0.6, 0.4], "mix_seed": 1,
               "batch_size": 8, "num_workers": 2}
    persistent = {"sources": [WEB_SHUFFLED], "batch_size": 8, "num_workers": 3, "persistent_workers": True,
                  "prefetch_factor": 4}
    # (epoch, offset from its first batch): inside epoch 1, at the end of epoch 1, right after epoch 2 starts,
    # and close to the end of the run.
    in_parallel((_check_later_epochs, mixture, [(1, 3), (2, -1), (2, 1), (3, -2)]),
                (_check_later_epochs, persistent, [(1, 1), (2, 2), (2, 9)]))


def test_repeated_restarts():
    in_parallel(
        (check_resume, "varied", {"sources": [WEB_SHUFFLED], "batch_size": 8, "num_workers": 0, "format": "torch"},
         [0.1, 0.12, 0.3, 0.55, 0.9]),
        (check_resume, "varied", {"sources": [WEB_SHUFFLED, CODE_SHUFFLED], "probabilities": [0.5, 0.5],
                                  "mix_seed": 6, "batch_size": 8, "num_workers": 2}, [0.0, 0.01, 0.4, 0.41], 2),
    )


def test_unshuffled_pipelines_resume_exactly():
    in_parallel(*[
        (check_resume, "varied", pipeline, pipeline.pop("fractions", [0.3, 0.8]))
        for pipeline in (
            {"sources": [{"name": "web"}], "batch_size": 8, "num_workers": 2},
            {"sources": [{"name": "web"}, {"name": "code"}], "probabilities": [0.5, 0.5], "mix_seed": 2,
             "batch_size": 8, "num_workers": 3},
            {"sources": [{"name": "code"}, {"name": "books"}], "probabilities": [0.3, 0.7], "mix_seed": 12,
             "batch_size": 8, "num_workers": 2, "fractions": [0.0, 0.5]},
            {"sources": [{"name": "books"}], "batch_size": 8, "num_workers": 0, "format": "torch"},
        )
    ])


def _check_no_replay(num_workers):
    rows_per_shard, max_input_shards = 20, 10  # 48 shards of 20 rows; the default max_buffer_input_shards
    pipeline = {"sources": [{"name": "logs", "kind": "generator", "shuffle": shuffled(17, 40)}],
                "batch_size": 8, "num_workers": num_workers}
    expected = uninterrupted("jsonl", pipeline)
    stop = int(len(expected) * 0.8)
    log = os.path.join(_agent_dir("readlogs"), "reads.log")
    actual = restarted("jsonl", pipeline, [stop], last_env={"HARNESS_READ_LOG": log})
    assert_same_stream(expected, actual, f"generator source, {num_workers} workers, restart at {stop}")
    with open(log) as stream:
        reads = sum(1 for _ in stream)
    remaining = sum(len(batch) for _, batch in expected[stop:])
    bound = remaining + max(1, num_workers) * max_input_shards * rows_per_shard
    assert reads <= bound, f"{reads} rows read after the restart, for {remaining} rows left to yield"


def test_resume_does_not_replay_consumed_shards():
    in_parallel((_check_no_replay, 0), (_check_no_replay, 2))


# sha256 of the JSON list of [epoch, ids] batches that the unmodified repository yields on the "fixed" layout.
UNINTERRUPTED_DIGESTS = {
    "few-input-shards": "13020b4fe167833d0d84a2f6465a3cc7cdcc2568161e01e830e88f201f679408",
    "mixture": "d7fcc2cf45bb3edb2c2746d0fc459ddd69eed2469c05a82a74e56fccdde26adc",
    "shuffled-python": "86d8242f4a6238844198e25af5d982297dfe122a364baf70767dfb04e74c8979",
    "shuffled-torch": "f4a40741dc40353e555e49479f18d6ee15f7643a57d2612d583e64e80bb98cd7",
}

GOLDEN_PIPELINES = {
    "shuffled-python": ({"sources": [WEB_SHUFFLED], "batch_size": 8, "num_workers": 2}, 2),
    "shuffled-torch": ({"sources": [WEB_SHUFFLED], "batch_size": 8, "num_workers": 0, "format": "torch"}, 1),
    "mixture": ({"sources": [WEB_SHUFFLED, CODE_SHUFFLED], "probabilities": [0.7, 0.3], "mix_seed": 5,
                 "batch_size": 8, "num_workers": 2}, 1),
    "few-input-shards": ({"sources": [{"name": "web", "shuffle": shuffled(2, 33, max_buffer_input_shards=4)}],
                          "batch_size": 4, "num_workers": 3}, 1),
}


def _digest(batches):
    return hashlib.sha256(json.dumps(batches, separators=(",", ":")).encode()).hexdigest()


def test_uninterrupted_stream_unchanged():
    digests = {}

    def run(name):
        pipeline, epochs = GOLDEN_PIPELINES[name]
        digests[name] = _digest(uninterrupted("fixed", pipeline, epochs))

    in_parallel(*[(run, name) for name in sorted(GOLDEN_PIPELINES)])
    print(json.dumps(digests, indent=1, sort_keys=True))
    changed = sorted(name for name in GOLDEN_PIPELINES if digests[name] != UNINTERRUPTED_DIGESTS.get(name))
    assert not changed, f"the uninterrupted stream changed for {changed}"


# ------------------------------------------------------------------ data-parallel training


def _run_training(spec, label, nproc, extra_env=None):
    case_dir = _agent_dir("cases", "-" + label)
    spec_path = os.path.join(case_dir, "spec.json")
    result_path = os.path.join(case_dir, "result.json")
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    os.chmod(spec_path, 0o644)
    port = str(_RNG.randrange(20000, 40000))
    try:
        rc = _launch([sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", str(nproc),
                      "--master-addr", "127.0.0.1", "--master-port", port, TRAINER, spec_path, result_path],
                     case_dir, extra_env)
        if rc != 0 or not os.path.exists(result_path):
            errors = [_read_json(os.path.join(case_dir, name)) for name in sorted(os.listdir(case_dir))
                      if name.startswith("result.json.rank") and name.endswith(".err")]
            raise AssertionError(f"{case_dir} failed (exit code {rc}): {errors}\n{_log_tail(case_dir)}")
        return _read_json(result_path)
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)


def _assert_close(actual, expected, exact, what, norm=False):
    assert len(actual) == len(expected), f"{what}: {len(actual)} values, expected {len(expected)}"
    if exact:
        assert actual == expected, f"the restarted job's {what} differ from the uninterrupted job's"
        return
    if norm:
        # Near-zero parameters pick up last-bit reduction noise that Adam amplifies, so compare parameters as a
        # whole (plus a per-element check with an absolute floor) instead of by worst element-wise ratio.
        diff = math.sqrt(sum((a - e) ** 2 for a, e in zip(actual, expected)))
        scale = math.sqrt(sum(e * e for e in expected))
        rel = diff / max(scale, 1e-12)
        assert rel <= 1e-4, f"the restarted job's {what} differ from the uninterrupted job's (relative norm {rel:.3g})"
        bad = sum(abs(a - e) > 1e-5 + 1e-4 * abs(e) for a, e in zip(actual, expected))
        assert bad == 0, f"the restarted job's {what} differ from the uninterrupted job's ({bad} values)"
        return
    worst = max((abs(a - e) / (1e-6 + abs(e)) for a, e in zip(actual, expected)), default=0.0)
    assert worst <= 1e-4, f"the restarted job's {what} differ from the uninterrupted job's (relative {worst:.3g})"


def check_training_resume(backend, nproc, pipeline, total_steps, stops, pin_memory=False, exact=True, extra_env=None):
    def spec(**extra):
        return {"backend": backend, "data_dir": data_dir("varied"), "pipeline": pipeline,
                "pin_memory": pin_memory, **extra}

    full = _run_training(spec(stop_at=total_steps, checkpoint_dir=_agent_dir("checkpoints")), "train-full", nproc,
                         extra_env)
    flat = [x for step in full["consumed"] for rank_ids in step for x in rank_ids]
    assert len(flat) == len(set(flat)), "ranks consumed overlapping examples in the uninterrupted run"
    ckpt = _agent_dir("checkpoints")
    losses, consumed, params = [], [], None
    for i, stop in enumerate(list(stops) + [total_steps]):
        part = _run_training(spec(stop_at=stop, checkpoint_dir=ckpt, resume=i > 0, save=stop != total_steps),
                             f"train-seg{i}", nproc, extra_env)
        losses += part["losses"]
        consumed += part["consumed"]
        params = part["params"]
    assert consumed == full["consumed"], "the restarted job consumed different examples"
    # Bitwise with two ranks on gloo; collectives over more ranks may sum in another order after a restart.
    _assert_close([float.fromhex(x) for x in losses], [float.fromhex(x) for x in full["losses"]], exact, "losses")
    _assert_close([float.fromhex(x) for x in params], [float.fromhex(x) for x in full["params"]], exact, "parameters",
                  norm=True)


# Small buffers, so that the checkpoints fall after several refills of every worker's buffers.
TRAIN_SOURCES = [{"name": "web", "shuffle": shuffled(31, 12)}, {"name": "code", "shuffle": shuffled(32, 10)},
                 {"name": "books", "shuffle": shuffled(33, 14)}]


def test_ddp_training_resume_gloo():
    pipeline = {"sources": TRAIN_SOURCES[:2], "probabilities": [0.65, 0.35], "mix_seed": 9,
                "batch_size": 4, "num_workers": 2}
    check_training_resume("gloo", 2, pipeline, total_steps=40, stops=[13, 27])
