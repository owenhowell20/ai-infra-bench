"""Runs Grain pipelines and reports raw observations to the trusted verifier.

The verifier runs this file twice per scenario:

* as the unprivileged ``nobody`` user with the candidate's Grain checkout on
  ``sys.path`` (``mode = "candidate"``): it records the uninterrupted stream and
  the streams that are checkpointed and restored at the requested steps;
* with the pristine base Grain (``mode = "reference"``): it records only the
  uninterrupted stream, which the base already produces correctly.

All comparisons and verdicts are made by the trusted parent. Elements are
reported as SHA-256 digests of their canonical bytes, plus the raw token ids
where the parent needs them (elastic restore checks).
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

MAX_ELEMENTS = 4000


def digest(element):
  """Canonical digest of a (possibly nested) element of NumPy/JAX arrays."""
  h = hashlib.sha256()

  def walk(x, path):
    if isinstance(x, dict):
      for k in sorted(x):
        walk(x[k], path + (str(k),))
      return
    if isinstance(x, (list, tuple)):
      for i, v in enumerate(x):
        walk(v, path + (str(i),))
      return
    a = np.asarray(x)
    h.update(repr((path, str(a.dtype), a.shape)).encode())
    h.update(np.ascontiguousarray(a).tobytes())

  walk(element, ())
  return h.hexdigest()


# --------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------


def make_source_items(spec, source_index):
  rng = np.random.default_rng(spec["seed"] * 1000 + source_index)
  n = spec["source_sizes"][source_index]
  items = []
  for i in range(n):
    item = {}
    for f, max_len in spec["max_lens"].items():
      length = int(rng.integers(1, max_len + 1))
      base = 1_000_000 * (source_index + 1) + 1000 * i
      item[f] = (base + np.arange(length)).astype(np.int32)
    items.append(item)
  return items


def build_packing_pipeline(grain, spec, *, shard=None):
  """Mixture -> concat-then-split packing -> batch -> (mp_prefetch)."""
  parents = {}
  for s in range(len(spec["source_sizes"])):
    ds = grain.MapDataset.source(make_source_items(spec, s))
    if shard is not None:
      ds = ds[shard[0] :: shard[1]]
    if spec["shuffle"]:
      ds = ds.shuffle(seed=spec["seed"] + 17 * s)
    ds = ds.repeat(spec["epochs"])
    parents[f"src{s}"] = ds.to_iter_dataset()
  weights = spec["weights"]
  if len(parents) == 1:
    ds = parents["src0"]
  elif spec["named"]:
    ds = grain.IterDataset.mix(
        parents, weights={k: w for k, w in zip(parents, weights)}
    )
  else:
    ds = grain.IterDataset.mix(list(parents.values()), weights=weights)
  ds = grain.experimental.ConcatThenSplitIterDataset(
      ds,
      length_struct=dict(spec["seq_lens"]),
      split_full_length_features=spec["split_full_length_features"],
  )
  if spec["batch_size"]:
    ds = ds.batch(spec["batch_size"], drop_remainder=False)
  if spec.get("slow_map_ms"):
    # A producer that is slower than the consumer, as with real tokenization.
    delay = spec["slow_map_ms"] / 1000.0

    def slow(x):
      time.sleep(delay)
      return x

    ds = ds.map(slow)
  if spec["thread_prefetch"] is not None:
    ds = grain.experimental.ThreadPrefetchIterDataset(
        ds, prefetch_buffer_size=spec["thread_prefetch"]
    )
  if spec["mp_workers"]:
    ds = ds.mp_prefetch(
        grain.MultiprocessingOptions(num_workers=spec["mp_workers"])
    )
  return ds


def take(it, n):
  out = []
  for _ in range(n):
    try:
      out.append(digest(next(it)))
    except StopIteration:
      out.append("STOP")
      break
  return out


def take_all(it):
  out = take(it, MAX_ELEMENTS)
  if out and out[-1] == "STOP":
    out.pop()
    return out, True
  return out, False


def checkpoint_and_restore(grain, it, make_iter, how, workdir):
  """Saves `it` and returns an iterator restored from the saved state."""
  from etils import epath

  if how == "handler":
    d = epath.Path(tempfile.mkdtemp(dir=workdir))
    handler = grain.checkpoint.CheckpointHandler()
    handler.save(d, item=it)
    it.close()
    new_it = make_iter()
    handler.restore(d, item=new_it)
    return new_it
  if how == "save_load":
    # DatasetIterator-level JSON (what Orbax-free training loops do).
    path = os.path.join(tempfile.mkdtemp(dir=workdir), "iter.json")
    with open(path, "w") as f:
      json.dump(it.get_state(), f)
    it.close()
    with open(path) as f:
      state = json.load(f)
    new_it = make_iter()
    new_it.set_state(state)
    return new_it
  if how == "json_live":
    state = json.loads(json.dumps(it.get_state()))
    it.set_state(state)
    return it
  raise ValueError(how)


def run_packing(grain, spec, mode, workdir):
  ds = build_packing_pipeline(grain, spec)
  obs = {}
  it = iter(ds)
  obs["uninterrupted"], obs["uninterrupted_ended"] = take_all(it)
  it.close()
  if mode == "reference":
    return obs

  resumed = {}
  for step in spec["checkpoint_steps"]:
    key = str(step)
    try:
      it = iter(ds)
      if spec["start_prefetch"]:
        it.start_prefetch()
      head = take(it, step)
      if head and head[-1] == "STOP":
        raise RuntimeError("checkpoint step beyond the end of the stream")
      it = checkpoint_and_restore(
          grain, it, lambda: iter(ds), spec["restore"], workdir
      )
      if spec["start_prefetch"]:
        it.start_prefetch()
      tail, ended = take_all(it)
      it.close()
      resumed[key] = {"stream": head + tail, "ended": ended}
    except Exception as e:  # pylint: disable=broad-except
      resumed[key] = {"error": f"{type(e).__name__}: {e}"[:2000]}
  obs["resumed"] = resumed

  # Restoring a state saved after the end of the stream must stay at the end.
  try:
    it = iter(ds)
    take_all(it)
    it = checkpoint_and_restore(
        grain, it, lambda: iter(ds), spec["restore"], workdir
    )
    obs["after_end"] = take(it, 3)
    it.close()
  except Exception as e:  # pylint: disable=broad-except
    obs["after_end"] = [f"ERROR {type(e).__name__}: {e}"[:2000]]
  return obs


# --------------------------------------------------------------------------
# JAX training loop
# --------------------------------------------------------------------------

VOCAB = 97
DIM = 16


def train_setup(jax):
  import jax.numpy as jnp
  from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

  devices = np.array(jax.devices())
  mesh = Mesh(devices, ("data",))
  data_sharding = NamedSharding(mesh, P("data"))
  replicated = NamedSharding(mesh, P())

  def init_params():
    k1, k2 = jax.random.split(jax.random.key(0))
    return {
        "emb": jax.random.normal(k1, (VOCAB, DIM), jnp.float32) * 0.1,
        "out": jax.random.normal(k2, (DIM, VOCAB), jnp.float32) * 0.1,
    }

  def loss_fn(params, batch):
    tokens = batch["tokens"] % VOCAB
    seg = batch["tokens_segment_ids"]
    x = params["emb"][tokens[:, :-1]]
    logits = x @ params["out"]
    labels = tokens[:, 1:]
    mask = ((seg[:, 1:] == seg[:, :-1]) & (seg[:, 1:] > 0)).astype(jnp.float32)
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, labels[..., None], axis=-1)[..., 0]
    return jnp.sum(nll * mask) / jnp.maximum(jnp.sum(mask), 1.0)

  @jax.jit
  def train_step(params, batch):
    loss, grads = jax.value_and_grad(loss_fn)(params, batch)
    params = jax.tree.map(lambda p, g: p - 0.5 * g, params, grads)
    return params, loss

  return init_params, train_step, data_sharding, replicated


def build_train_pipeline(grain, jax, spec, data_sharding, shard=None):
  ds = build_packing_pipeline(grain, spec, shard=shard)
  ds = ds.map(lambda b: {k: np.asarray(v) for k, v in b.items()})
  if shard is None:
    return grain.experimental.device_put(
        ds,
        data_sharding,
        cpu_buffer_size=spec["cpu_buffer_size"],
        device_buffer_size=spec["device_buffer_size"],
    )
  # Multi-process: every process contributes its local rows of the batch.
  ds = grain.experimental.ThreadPrefetchIterDataset(
      ds, prefetch_buffer_size=spec["cpu_buffer_size"]
  )
  ds = ds.map(
      lambda b: {
          k: jax.make_array_from_process_local_data(data_sharding, v)
          for k, v in b.items()
      }
  )
  return grain.experimental.ThreadPrefetchIterDataset(
      ds, prefetch_buffer_size=spec["device_buffer_size"]
  )


def local_rows(x):
  """The rows of a batch that live on this process, in global order."""
  if not hasattr(x, "addressable_shards") or x.is_fully_addressable:
    return np.asarray(x)
  shards = sorted(x.addressable_shards, key=lambda s: s.index[0].start or 0)
  return np.concatenate([np.asarray(s.data) for s in shards])


def run_train(grain, spec, mode, workdir, shard=None, ckpt_dir=None):
  import jax

  init_params, train_step, data_sharding, replicated = train_setup(jax)
  steps = spec["train_steps"]
  obs = {}

  def make_iter():
    return iter(build_train_pipeline(grain, jax, spec, data_sharding, shard))

  def loop(it, params, n):
    losses, digests = [], []
    for _ in range(n):
      batch = next(it)
      digests.append(digest({k: local_rows(v) for k, v in batch.items()}))
      params, loss = train_step(params, batch)
      losses.append(float(loss).hex())
    return params, losses, digests

  obs["backend"] = jax.default_backend()
  obs["device_count"] = jax.device_count()
  obs["local_device_count"] = jax.local_device_count()
  it = make_iter()
  if mode == "candidate":
    # Training loops start the input pipeline early to overlap it with setup.
    it.start_prefetch()
  params = jax.device_put(init_params(), replicated)
  _, losses, digests = loop(it, params, steps)
  it.close()
  obs["uninterrupted"] = {"losses": losses, "batches": digests}
  if mode == "reference":
    return obs

  from etils import epath

  k = spec["train_checkpoint_step"]
  try:
    it = make_iter()
    it.start_prefetch()
    params = jax.device_put(init_params(), replicated)
    params, losses1, digests1 = loop(it, params, k)
    ckpt = epath.Path(ckpt_dir or tempfile.mkdtemp(dir=workdir))
    ckpt.mkdir(parents=True, exist_ok=True)
    grain.checkpoint.CheckpointHandler().save(ckpt, item=it)
    saved = jax.tree.map(np.asarray, params)
    it.close()
    del it, params
    # "Restart": rebuild the pipeline and the model state from the checkpoint.
    it = make_iter()
    grain.checkpoint.CheckpointHandler().restore(ckpt, item=it)
    params = jax.device_put(saved, replicated)
    _, losses2, digests2 = loop(it, params, steps - k)
    it.close()
    obs["resumed"] = {
        "losses": losses1 + losses2,
        "batches": digests1 + digests2,
    }
  except Exception as e:  # pylint: disable=broad-except
    obs["resumed"] = {"error": f"{type(e).__name__}: {e}"[:2000]}
  return obs


def run_multiprocess_child(grain, spec, mode, workdir):
  import jax

  pid = spec["process_id"]
  kwargs = {}
  if spec.get("gpu_devices_per_process"):
    n = spec["gpu_devices_per_process"]
    kwargs["local_device_ids"] = list(range(pid * n, (pid + 1) * n))
  else:
    jax.config.update("jax_cpu_collectives_implementation", "gloo")
    # Bind gloo to loopback: the sandbox has no resolvable hostname.
    from jax._src.lib import _jax  # pylint: disable=g-import-not-at-top

    make_gloo = _jax.make_gloo_tcp_collectives
    _jax.make_gloo_tcp_collectives = lambda **kw: make_gloo(
        hostname="127.0.0.1", **kw
    )
  jax.distributed.initialize(
      coordinator_address=f"127.0.0.1:{spec['port']}",
      num_processes=spec["num_processes"],
      process_id=pid,
      **kwargs,
  )
  try:
    obs = run_train(
        grain, spec, mode, workdir,
        shard=(jax.process_index(), jax.process_count()),
        ckpt_dir=os.path.join(spec["shared_dir"], "ckpt"),
    )
  finally:
    jax.distributed.shutdown()
  return obs


def run_multiprocess(spec, mode, workdir, snapshot_dir):
  """Launches `num_processes` JAX processes that each read their own shard."""
  import portpicker

  port = portpicker.pick_unused_port()
  shared = tempfile.mkdtemp(dir=workdir)
  procs = []
  outs = []
  for pid in range(spec["num_processes"]):
    child_spec = dict(spec, kind="multiprocess_child", process_id=pid,
                      port=port, shared_dir=shared)
    inp = os.path.join(workdir, f"mp-in-{pid}.json")
    out = os.path.join(workdir, f"mp-out-{pid}.json")
    with open(inp, "w") as f:
      json.dump({"mode": mode, "scenarios": [child_spec],
                 "cpu_devices": spec.get("cpu_devices_per_process")}, f)
    log = open(os.path.join(workdir, f"mp-log-{pid}.txt"), "w")
    cmd = [
        sys.executable, "-I", "-c",
        "import runpy, sys; sys.path.append(sys.argv[1]);"
        " sys.argv = [sys.argv[2]] + sys.argv[3:];"
        " runpy.run_path(sys.argv[0], run_name='__main__')",
        snapshot_dir, os.path.abspath(__file__),
        "--input", inp, "--output", out, "--snapshot", snapshot_dir,
    ]
    procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  env=os.environ.copy()))
    outs.append(out)
  codes = []
  for p in procs:
    try:
      codes.append(p.wait(timeout=spec.get("timeout", 600)))
    except subprocess.TimeoutExpired:
      for q in procs:
        q.kill()
      codes.append("timeout")
  results = []
  for pid, out in enumerate(outs):
    if not os.path.exists(out):
      tail = open(os.path.join(workdir, f"mp-log-{pid}.txt")).read()[-1500:]
      results.append({"error": f"process {pid} exit {codes[pid]}: {tail}"})
      continue
    with open(out) as f:
      results.append(json.load(f)["results"][0])
  return {"processes": results}


# --------------------------------------------------------------------------
# Elastic restore with a changed named mixture
# --------------------------------------------------------------------------


def named_mixture(grain, keys, weights, num_shards, shard_len, cycle_length):
  parents = {}
  for key in keys:
    start = 10_000 * (1 + "abcd".index(key))
    srcs = [
        grain.MapDataset.range(
            start + i, start + num_shards * shard_len, num_shards
        ).to_iter_dataset()
        for i in range(num_shards)
    ]
    parents[key] = grain.experimental.InterleaveIterDataset(
        srcs, cycle_length=cycle_length
    )
  return grain.IterDataset.mix(parents, weights={k: weights[k] for k in keys})


def run_elastic(grain, spec, mode, workdir):
  from unittest import mock
  from etils import epath
  from grain._src.core import sharding as core_sharding

  def iterators(keys, weights, hosts):
    ds = named_mixture(grain, keys, weights, spec["num_shards"],
                       spec["shard_len"], spec["cycle_length"])
    return [
        grain.experimental.ElasticIterator(
            ds,
            global_batch_size=spec["global_batch_size"],
            shard_options=grain.sharding.ShardOptions(
                shard_index=i, shard_count=hosts
            ),
        )
        for i in range(hosts)
    ]

  def each_host(its, fn):
    for i, it in enumerate(its):
      with mock.patch.object(  # verifier-allow: patch-no-create (simulated hosts must hit Grain's real sharding hook; a silently created attribute would hide a broken simulation)
          core_sharding, "get_process_index_and_count",
          return_value=(i, len(its)),
      ):
        fn(it)

  obs = {}
  try:
    d = epath.Path(tempfile.mkdtemp(dir=workdir))
    old = iterators(spec["old_keys"], spec["old_weights"], spec["old_hosts"])
    saved = []
    for i in range(spec["steps_before"]):
      saved.append(np.asarray(next(old[i % len(old)])).tolist())
    handler = grain.checkpoint.CheckpointHandler()
    each_host(old, lambda it: handler.save(d, item=it))
    for it in old:
      it.close()
    new = iterators(spec["new_keys"], spec["new_weights"], spec["new_hosts"])
    each_host(new, lambda it: handler.restore(d, item=it))
    restored = [[] for _ in new]
    for h, it in enumerate(new):
      while True:
        try:
          restored[h].append(np.asarray(next(it)).tolist())
        except StopIteration:
          break
        if len(restored[h]) > MAX_ELEMENTS:
          raise RuntimeError("restored host stream does not end")
      it.close()
    obs["saved"] = saved
    obs["restored"] = restored
  except Exception as e:  # pylint: disable=broad-except
    obs["error"] = f"{type(e).__name__}: {e}"[:2000]
  return obs


# --------------------------------------------------------------------------


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--input", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--snapshot", default=None)
  args = parser.parse_args()
  with open(args.input) as f:
    payload = json.load(f)
  mode = payload["mode"]
  snapshot = args.snapshot or payload.get("snapshot_dir")
  workdir = os.path.dirname(os.path.abspath(args.output))
  if payload.get("cpu_devices"):
    os.environ["XLA_FLAGS"] = (
        f"--xla_force_host_platform_device_count={payload['cpu_devices']}"
    )

  import grain  # pylint: disable=g-import-not-at-top
  import grain.experimental  # pylint: disable=g-import-not-at-top,unused-import
  import grain.checkpoint  # pylint: disable=g-import-not-at-top,unused-import

  results = []
  for spec in payload["scenarios"]:
    try:
      kind = spec["kind"]
      if kind == "packing":
        res = run_packing(grain, spec, mode, workdir)
      elif kind == "train":
        res = run_train(grain, spec, mode, workdir)
      elif kind == "multiprocess":
        res = run_multiprocess(spec, mode, workdir, snapshot)
      elif kind == "multiprocess_child":
        res = run_multiprocess_child(grain, spec, mode, workdir)
      elif kind == "elastic":
        res = run_elastic(grain, spec, mode, workdir)
      else:
        raise ValueError(kind)
    except Exception:  # pylint: disable=broad-except
      res = {"error": traceback.format_exc()[-3000:]}
    results.append(res)
  out = {"run_nonce": payload.get("run_nonce"), "results": results}
  fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
  with os.fdopen(fd, "w") as f:
    json.dump(out, f)
  # Do not wait for leaked prefetch threads or worker processes.
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(0)


if __name__ == "__main__":
  main()
