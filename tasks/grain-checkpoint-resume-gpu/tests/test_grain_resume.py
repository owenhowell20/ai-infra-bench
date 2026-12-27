"""Exact resumption of Grain input pipelines from JSON checkpoints.

This trusted process never imports Grain. For every case it runs
``grain_harness.py`` twice as the unprivileged ``nobody`` user:

* against a read-only snapshot of the candidate's ``/workspace/grain``: the
  uninterrupted stream plus streams that were checkpointed and restored;
* against the pristine base Grain in ``/opt/grain-reference``: only the
  uninterrupted stream, which the base already produces correctly.

All expectations (stream digests, JAX losses, elastic shard positions) are
compared here. Pipeline shapes, seeds, sizes, weights and checkpoint steps are
drawn at random on every run.

Upstream anchors (google/grain): #1480 (thread prefetch with a zero buffer),
#1497 (concat-then-split packing restored from JSON) and #1512 (elastic restore
of a named mixture whose datasets changed).
"""

import collections
import json
import math
import os
import pwd
import random
import secrets
import shutil
import sys
from pathlib import Path

import pytest
import verifier_lib

CANDIDATE_SRC = Path("/workspace/grain")
REFERENCE_SRC = Path("/opt/grain-reference")
RUN_DIR = Path("/opt/grain-verifier")
HARNESS = RUN_DIR / "grain_harness.py"
SNAPSHOT = RUN_DIR / "candidate"
LOG_DIR = Path("/logs/verifier/work")
NOBODY = 65534
WORKER_TIMEOUT_SEC = int(os.environ.get("GRAIN_VERIFIER_WORKER_TIMEOUT", "900"))
TRAIN_DEVICES = int(os.environ.get("GRAIN_VERIFIER_TRAIN_DEVICES", "4"))
EXTRA_ENV = json.loads(os.environ.get("GRAIN_VERIFIER_EXTRA_ENV", "{}"))
CPU_SIMULATED_DEVICES = os.environ.get("GRAIN_VERIFIER_CPU_DEVICES", "1") == "1"
EXPECT_BACKEND = os.environ.get("GRAIN_VERIFIER_EXPECT_BACKEND", "cpu")
GPUS_PER_PROCESS = int(os.environ.get("GRAIN_VERIFIER_GPUS_PER_PROCESS", "0"))

SEED = int(os.environ.get("GRAIN_VERIFIER_SEED", secrets.randbelow(2**31)))
print(f"verifier seed {SEED}", file=sys.stderr)


def _rng(name):
  return random.Random(f"{SEED}:{name}")


def _stop_workers():
  verifier_lib.terminate_agent_processes(NOBODY, max_rounds=100)
  verifier_lib.terminate_agent_processes(
      pwd.getpwnam("agent").pw_uid, max_rounds=100
  )


@pytest.fixture(scope="session", autouse=True)
def candidate_snapshot():
  _stop_workers()
  if SNAPSHOT.exists():
    for root, dirs, _ in os.walk(SNAPSHOT):
      os.chmod(root, 0o755)
      for d in dirs:
        os.chmod(os.path.join(root, d), 0o755)
    shutil.rmtree(SNAPSHOT)
  report = verifier_lib.copy_tree_nofollow(CANDIDATE_SRC, SNAPSHOT)
  LOG_DIR.mkdir(parents=True, exist_ok=True)
  (LOG_DIR / "snapshot.json").write_text(json.dumps(report, indent=1))
  if not (SNAPSHOT / "grain" / "__init__.py").is_file():
    pytest.fail("the candidate checkout has no grain package")
  yield


_calls = collections.Counter()


def _run(mode, scenarios, *, cpu_devices=None, name="case"):
  src = SNAPSHOT if mode == "candidate" else REFERENCE_SRC
  _calls[name] += 1
  tag = f"{name}-{mode}-{_calls[name]}"
  work = LOG_DIR / tag
  if work.exists():
    shutil.rmtree(work)
  env = {"JAX_ENABLE_X64": "0", **EXTRA_ENV}
  # Workers run under `env -i`; keep the GPU assignment the runner gave this container.
  if EXPECT_BACKEND == "gpu" and "CUDA_VISIBLE_DEVICES" in os.environ:
    env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
  payload = {
      "mode": mode,
      "scenarios": scenarios,
      "snapshot_dir": str(src),
  }
  if cpu_devices and CPU_SIMULATED_DEVICES:
    payload["cpu_devices"] = cpu_devices
  try:
    result = verifier_lib.run_unprivileged_observation_worker(
        HARNESS,
        src,
        payload,
        work_dir=work,
        timeout_sec=WORKER_TIMEOUT_SEC,
        unpriv_uid=NOBODY,
        unpriv_gid=NOBODY,
        extra_env=env,
        required_keys=("results",),
    )
  except Exception as e:  # pylint: disable=broad-except
    raise AssertionError(f"{mode} harness failed: {e}") from None
  finally:
    _stop_workers()
  (LOG_DIR / f"{tag}.stderr.txt").write_text(result["stderr"][-20000:])
  results = result["observations"]["results"]
  if not isinstance(results, list) or len(results) != len(scenarios):
    raise AssertionError(f"{mode} harness returned {len(results)} results")
  return results


def _ok(result, what):
  if "error" in result:
    raise AssertionError(f"{what}: {result['error']}")
  return result


# ---------------------------------------------------------------------------
# Packed / mixed / prefetched streams restored from JSON
# ---------------------------------------------------------------------------

PACKING_CASES = {
    # name: overrides
    "single-source-batch1-save-load": dict(sources=1, batch_size=1, restore="save_load"),
    "named-mixture-handler": dict(sources=3, named=True, restore="handler"),
    "unnamed-mixture-save-load": dict(sources=2, named=False, restore="save_load"),
    "two-features-handler": dict(sources=2, named=True, two_features=True, restore="handler"),
    "live-iterator-set-state": dict(sources=2, named=True, restore="json_live"),
    "no-split-full-length": dict(sources=2, named=True, split_full=False, restore="handler"),
    "unbatched-epochs": dict(sources=2, named=True, batch_size=0, epochs=3, restore="save_load"),
    "mp-prefetch-handler": dict(sources=2, named=True, mp_workers=2, restore="handler"),
    "mp-prefetch-two-features": dict(sources=2, named=False, two_features=True, mp_workers=2, restore="save_load"),
    "thread-prefetch-zero-buffer": dict(sources=2, named=True, thread_prefetch=0, start_prefetch=True, restore="handler"),
    "thread-prefetch-buffered": dict(sources=2, named=True, thread_prefetch=3, start_prefetch=True, restore="save_load"),
    "thread-prefetch-zero-live": dict(sources=1, batch_size=1, thread_prefetch=0, start_prefetch=True, restore="json_live"),
}


def _packing_spec(name, overrides):
  r = _rng(name)
  n_sources = overrides.get("sources", 2)
  two = overrides.get("two_features", False)
  max_lens = {"tokens": r.randint(6, 12)}
  seq_lens = {"tokens": r.randint(6, 10)}
  if two:
    max_lens["targets"] = r.randint(3, 9)
    seq_lens["targets"] = r.randint(5, 8)
  batch_size = overrides.get("batch_size", r.choice([2, 3]))
  return {
      "kind": "packing",
      "seed": r.randrange(1, 10**6),
      "source_sizes": [r.randint(30, 60) for _ in range(n_sources)],
      "max_lens": max_lens,
      "seq_lens": seq_lens,
      "shuffle": True,
      "epochs": overrides.get("epochs", r.choice([1, 2])),
      "weights": [round(r.uniform(0.5, 2.0), 3) for _ in range(n_sources)],
      "named": overrides.get("named", True),
      "split_full_length_features": overrides.get("split_full", True),
      "batch_size": batch_size,
      "thread_prefetch": overrides.get("thread_prefetch"),
      "mp_workers": overrides.get("mp_workers", 0),
      "start_prefetch": overrides.get("start_prefetch", False),
      "restore": overrides["restore"],
      "slow_map_ms": (
          round(r.uniform(1.0, 3.0), 2)
          if overrides.get("thread_prefetch") is not None else 0
      ),
      "checkpoint_steps": [],
  }


@pytest.mark.parametrize("case", sorted(PACKING_CASES))
def test_packed_pipeline_resumes_exactly(case):
  spec = _packing_spec(case, PACKING_CASES[case])
  (ref,) = _run("reference", [spec], name=case)
  ref = _ok(ref, "reference")
  expected = ref["uninterrupted"]
  assert ref["uninterrupted_ended"], "reference stream did not end"
  n = len(expected)
  assert n >= 6, f"reference stream too short ({n})"
  r = _rng(case + ":steps")
  steps = {0, 1, n - 1, n} | set(r.sample(range(2, n - 1), min(4, n - 3)))
  spec["checkpoint_steps"] = sorted(steps)

  (cand,) = _run("candidate", [spec], name=case)
  cand = _ok(cand, "candidate")
  assert cand["uninterrupted"] == expected, (
      "the uninterrupted stream differs from the original Grain output"
  )
  failures = []
  for step in spec["checkpoint_steps"]:
    got = cand["resumed"][str(step)]
    if "error" in got:
      failures.append(f"checkpoint after {step} elements: {got['error']}")
      continue
    stream = got["stream"]
    if stream != expected:
      first = next(
          (i for i, (a, b) in enumerate(zip(stream, expected)) if a != b),
          min(len(stream), len(expected)),
      )
      failures.append(
          f"checkpoint after {step} elements: resumed stream diverges at"
          f" element {first} (got {len(stream)} elements, expected {n})"
      )
    elif not got["ended"]:
      failures.append(f"checkpoint after {step} elements: stream did not end")
  if cand["after_end"] != ["STOP"]:
    failures.append(
        f"state saved after the end of the stream restored to {cand['after_end'][:1]}"
    )
  assert not failures, "\n".join(failures)


# ---------------------------------------------------------------------------
# A small data-parallel JAX training loop
# ---------------------------------------------------------------------------

TRAIN_CASES = {
    "no-prefetch-buffers": (0, 0),
    "cpu-buffer-only": (3, 0),
    "device-buffer-only": (0, 2),
    "both-buffers": (4, 2),
}


def _train_spec(name, cpu_buf, dev_buf, kind="train"):
  r = _rng("train:" + name)
  spec = _packing_spec("train-src:" + name, dict(sources=2, named=True, restore="handler"))
  spec.update(
      kind=kind,
      batch_size=TRAIN_DEVICES * r.choice([1, 2]),
      epochs=None,
      max_lens={"tokens": r.randint(8, 20)},
      seq_lens={"tokens": r.choice([8, 12, 16])},
      cpu_buffer_size=cpu_buf,
      device_buffer_size=dev_buf,
      train_steps=r.randint(9, 14),
      slow_map_ms=round(r.uniform(1.0, 3.0), 2),
  )
  spec["train_checkpoint_step"] = r.randint(2, spec["train_steps"] - 2)
  return spec


def _check_train(ref, cand, what):
  ref = _ok(ref, f"reference {what}")
  cand = _ok(cand, f"candidate {what}")
  for name, obs in (("reference", ref), ("candidate", cand)):
    assert obs["backend"] == EXPECT_BACKEND, (
        f"{what}: {name} run used backend {obs['backend']}, expected {EXPECT_BACKEND}"
    )
    assert obs["device_count"] == TRAIN_DEVICES, (
        f"{what}: {name} run saw {obs['device_count']} devices, expected {TRAIN_DEVICES}"
    )
  expected = ref["uninterrupted"]
  assert cand["uninterrupted"]["batches"] == expected["batches"], (
      f"{what}: the uninterrupted run (which calls start_prefetch) fed"
      " different batches than the original Grain pipeline"
  )
  _assert_losses_match(cand["uninterrupted"]["losses"], expected["losses"],
                       f"{what}: uninterrupted run")
  resumed = cand["resumed"]
  if "error" in resumed:
    raise AssertionError(f"{what}: restore failed: {resumed['error']}")
  if resumed["batches"] != expected["batches"]:
    i = next(
        i for i, (a, b) in enumerate(zip(resumed["batches"], expected["batches"]))
        if a != b
    )
    raise AssertionError(f"{what}: resumed run fed a different batch at step {i}")
  _assert_losses_match(resumed["losses"], expected["losses"], f"{what}: resumed run")


def _assert_losses_match(got, expected, what):
  # Identical batches and programs; the tolerance only absorbs reduction-order
  # differences of accelerator kernels (CPU runs match exactly).
  got = [float.fromhex(x) for x in got]
  expected = [float.fromhex(x) for x in expected]
  assert len(got) == len(expected), f"{what}: {len(got)} losses, expected {len(expected)}"
  bad = [
      (i, g, e) for i, (g, e) in enumerate(zip(got, expected))
      if not abs(g - e) <= 1e-5 * max(1.0, abs(e))
  ]
  assert not bad, f"{what}: losses differ at (step, got, expected) {bad[:3]}"


@pytest.mark.parametrize("case", sorted(TRAIN_CASES))
def test_jax_training_resumes_exactly(case):
  spec = _train_spec(case, *TRAIN_CASES[case])
  (ref,) = _run("reference", [spec], cpu_devices=TRAIN_DEVICES, name=case)
  (cand,) = _run("candidate", [spec], cpu_devices=TRAIN_DEVICES, name=case)
  _check_train(ref, cand, case)


def test_multiprocess_jax_training_resumes_exactly():
  spec = _train_spec("multiprocess", 0, 0, kind="multiprocess")
  spec["num_processes"] = 2
  spec["cpu_devices_per_process"] = (
      max(1, TRAIN_DEVICES // 2) if CPU_SIMULATED_DEVICES else None
  )
  spec["gpu_devices_per_process"] = GPUS_PER_PROCESS or None
  spec["batch_size"] = max(1, TRAIN_DEVICES // 2) * _rng("mpb").choice([1, 2])
  spec["timeout"] = WORKER_TIMEOUT_SEC - 60
  (ref,) = _run("reference", [spec], name="multiprocess")
  (cand,) = _run("candidate", [spec], name="multiprocess")
  ref = _ok(ref, "reference")
  cand = _ok(cand, "candidate")
  assert len(ref["processes"]) == len(cand["processes"]) == 2
  for pid, (rp, cp) in enumerate(zip(ref["processes"], cand["processes"])):
    _check_train(rp, cp, f"process {pid}")


# ---------------------------------------------------------------------------
# Elastic restore of a named mixture on a different number of hosts
# ---------------------------------------------------------------------------

ELASTIC_CASES = {
    "key-added-scale-down": (("a", "b"), ("a", "b", "c"), "down"),
    "key-added-scale-up": (("a", "b"), ("a", "b", "c"), "up"),
    "key-removed-scale-down": (("a", "b"), ("a",), "down"),
    "key-removed-scale-up": (("a", "b", "c"), ("a", "c"), "up"),
    "key-replaced-scale-up": (("a", "b"), ("a", "c"), "up"),
    "keys-unchanged-scale-down": (("a", "b"), ("a", "b"), "down"),
}


def _elastic_spec(name):
  old_keys, new_keys, direction = ELASTIC_CASES[name]
  r = _rng("elastic:" + name)
  old_hosts = r.choice([4, 5])
  if direction == "down":
    new_hosts = 2
  else:
    new_hosts = 2 * old_hosts
  gbs = math.lcm(old_hosts, new_hosts) * r.choice([1, 2])
  num_shards = old_hosts * r.choice([5, 6])
  shard_len = r.choice([3, 4])
  old_w = {k: 1 for k in old_keys}
  new_w = {k: 1 for k in new_keys}
  # A restore that pairs the saved datasets with the new ones by position hands
  # the state of old_keys[i] to new_keys[i]. Make every such swap observable.
  moved = [(o, n) for o, n in zip(old_keys, new_keys) if o != n]
  for o, n in moved:
    if n in old_w:
      # A kept dataset that changes position is read more often than the one
      # whose position it takes: with that one's state it reads again elements
      # it has already read.
      old_w[n] = old_w[o] + r.choice([1, 2])
  # Read roughly a third of the data of the old datasets before the checkpoint.
  total = num_shards * shard_len * len(old_keys)
  per_round = gbs  # one batch from every host
  rounds = max(1, round(total / 3 / per_round))
  host_batch = gbs // old_hosts

  def read_per_host(key):
    return rounds * host_batch * old_w[key] // sum(old_w.values())

  # A replaced dataset stops part-way through a shard: a new dataset that takes
  # its state does not start at position 0.
  while any(
      n not in old_w and read_per_host(o) % shard_len == 0 for o, n in moved
  ):
    rounds += 1
  return {
      "kind": "elastic",
      "old_keys": list(old_keys),
      "old_weights": old_w,
      "old_hosts": old_hosts,
      "new_keys": list(new_keys),
      "new_weights": new_w,
      "new_hosts": new_hosts,
      "num_shards": num_shards,
      "shard_len": shard_len,
      "cycle_length": r.choice([1, 2, 3]),
      "global_batch_size": gbs,
      "steps_before": rounds * old_hosts,
  }


def _flatten(batches):
  out = []
  for b in batches:
    out.extend(b if isinstance(b, list) else [b])
  return out


@pytest.mark.parametrize("case", sorted(ELASTIC_CASES))
def test_elastic_restore_with_changed_named_mixture(case):
  spec = _elastic_spec(case)
  (cand,) = _run("candidate", [spec], name=case)
  cand = _ok(cand, "candidate")
  num_shards, shard_len = spec["num_shards"], spec["shard_len"]
  saved = _flatten(cand["saved"])
  restored_by_host = [_flatten(h) for h in cand["restored"]]
  restored = [e for h in restored_by_host for e in h]
  assert saved, "nothing was read before the checkpoint"

  def key_of(e):
    return "abcd"[e // 10_000 - 1]

  def position(e):
    return divmod(e % 10_000, num_shards)

  dup = [e for e, c in collections.Counter(saved + restored).items() if c > 1]
  assert not dup, f"elements read twice across the restore: {sorted(dup)[:10]}"
  assert {key_of(e) for e in saved} <= set(spec["old_keys"])
  got_keys = {key_of(e) for e in restored}
  assert got_keys == set(spec["new_keys"]), (
      f"after the restore the hosts read datasets {sorted(got_keys)}, expected"
      f" {sorted(spec['new_keys'])}"
  )
  positions = collections.defaultdict(list)
  for e in saved + restored:
    pos, shard = position(e)
    positions[(key_of(e), shard)].append(pos)
  for (key, shard), pos in sorted(positions.items()):
    assert pos == list(range(len(pos))), (
        f"dataset {key!r} shard {shard} was read at positions {pos}: a kept"
        " dataset must continue where it stopped and an added one start at"
        " its beginning"
    )
  for host, elements in enumerate(restored_by_host):
    host_shards = range(host, num_shards, spec["new_hosts"])
    counts = {
        key: sum(len(positions[(key, s)]) for s in host_shards)
        for key in spec["new_keys"]
    }
    assert shard_len * len(host_shards) in counts.values(), (
        f"host {host} stopped before any of its datasets was exhausted: {counts}"
    )
    for e in elements:
      assert position(e)[1] % spec["new_hosts"] == host, (
          f"host {host} read element {e} of another host's shard"
      )
