"""MaxText circular pipeline (`pipeline_fsdp_ag_per_repeat`) parity against non-pipelined references.

This trusted process never imports MaxText or any candidate code. It writes randomized cases, runs
`pipeline_harness.py` as the unprivileged agent user against the candidate's `/workspace/maxtext`, and
reads back raw observations. All expectations are computed here:

- Layer parity: the pipeline is built from MaxText's `SimpleDecoderLayer` stages (one [emb, emb] matmul
  each), so the same layers run one after another are a product of matrices. The loss
  0.5 * ||x W_0 ... W_{L-1} - t||^2, the outputs and the gradient of every layer's weights are computed
  here in float64 from the same randomized inputs and weights and compared with the pipeline's.
- Training parity: short `train.py` runs of a real decoder with `pipeline_fsdp_ag_per_repeat` on are
  compared step by step (loss, gradient norm, parameter norm) with the same run using the standard
  circular pipeline (`pipeline_fsdp_ag_per_repeat=False`).
- Options are honored: the effective config values the harness reports must equal the requested ones,
  the stacked weights must stay sharded over the `stage` mesh axis, the compiled step must contain
  cross-stage collective permutes, and with `pipeline_bsw_no_carry=False` the compiled step must contain
  fewer weight all-gathers than the same case with `pipeline_bsw_no_carry=True`.
"""

import base64
import json
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys

import numpy as np
import pytest
import verifier_lib

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verifier_config.json")) as _stream:
  VCONF = json.load(_stream)

CANDIDATE_USER = "agent"
MAXTEXT_SRC = "/workspace/maxtext"
RUN_DIR = "/opt/maxtext-verifier"
HARNESS = os.path.join(RUN_DIR, "pipeline_harness.py")
LOG_DIR = "/logs/verifier/work"
GROUP_TIMEOUT_SEC = VCONF["group_timeout_sec"]
MAX_RESULT_BYTES = 256 << 20
DEVICES = VCONF["devices"]

# Float32 pipeline vs. float64 reference. Errors are measured against the largest reference magnitude of
# the same quantity (per layer for gradients).
LOSS_RTOL = 1e-4
OUTPUT_RTOL = 1e-4
GRAD_RTOL = 1e-4
TRAIN_RTOL = 1e-4

RNG = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))


def _encode(array):
  array = np.ascontiguousarray(array, dtype="<f4")
  return {"shape": list(array.shape), "raw": base64.b64encode(array.tobytes()).decode("ascii")}


def _decode(spec):
  shape = spec["shape"]
  data = base64.b64decode(spec["raw"])
  if len(data) != 4 * int(np.prod(shape)):
    raise AssertionError("observation has the wrong size")
  return np.frombuffer(data, dtype="<f4").reshape(shape).astype(np.float64)


# ---------------------------------------------------------------- cases

BASE = {
    "enable_checkpointing": False,
    "enable_goodput_recording": False,
    "dtype": "float32",
    "weight_dtype": "float32",
    "matmul_precision": "highest",
    "num_layers_per_pipeline_stage": 1,
}


def _layer_case(name, stages, repeats, microbatches, per_device_batch, **options):
  emb = int(RNG.choice([16, 24, 32]))
  seq = int(RNG.choice([4, 8]))
  layers = stages * repeats
  overrides = dict(BASE)
  overrides.update(
      run_name=name,
      base_emb_dim=emb,
      max_target_length=seq,
      ici_pipeline_parallelism=stages,
      base_num_decoder_layers=layers,
      num_pipeline_microbatches=microbatches,
      per_device_batch_size=per_device_batch,
  )
  overrides.update(options)
  batch = per_device_batch * DEVICES
  inputs = RNG.standard_normal((batch, seq, emb)).astype(np.float32)
  targets = RNG.standard_normal((batch, seq, emb)).astype(np.float32)
  # Near-orthogonal-scale weights keep activations O(1) through the whole stack.
  weights = (RNG.standard_normal((layers, emb, emb)) / np.sqrt(emb)).astype(np.float32)
  return {
      "kind": "layers",
      "name": name,
      "overrides": overrides,
      "inputs": _encode(inputs),
      "targets": _encode(targets),
      "weights": _encode(weights),
      "_arrays": (inputs, targets, weights),
  }


def _build_layer_cases():
  carry = {"pipeline_fsdp_ag_per_repeat": True, "pipeline_bsw_no_carry": False}
  no_carry = {"pipeline_fsdp_ag_per_repeat": True, "pipeline_bsw_no_carry": True}
  specs = [
      # name, stages, repeats, microbatches, per-device batch, options
      ("carry_s2_r4_mb8", 2, 4, 8, 4, carry),
      ("nocarry_s2_r4_mb8", 2, 4, 8, 4, no_carry),
      ("carry_s4_r2_mb4", 4, 2, 4, 1, carry),
      ("nocarry_s4_r2_mb4", 4, 2, 4, 1, no_carry),
      ("carry_s2_r3_mb4", 2, 3, 4, 2, carry),
      ("carry_s2_r4_mb6_no_iteration_remat", 2, 4, 6, 3, dict(carry, set_remat_policy_on_pipeline_iterations=False)),
      ("carry_s2_r4_mb8_phase_split", 2, 4, 8, 4, dict(carry, pipeline_bsw_phase_split=True)),
      ("carry_s4_r2_mb8_phase_split", 4, 2, 8, 2, dict(carry, pipeline_bsw_phase_split=True)),
      ("nocarry_s2_r4_mb8_phase_split", 2, 4, 8, 4, dict(no_carry, pipeline_bsw_phase_split=True)),
      ("standard_circular_s2_r4_mb4", 2, 4, 4, 2, {"pipeline_fsdp_ag_per_repeat": False}),
  ]
  return [_layer_case(name, s, r, mb, pdb, **opts) for name, s, r, mb, pdb, opts in specs]


# (carry case, no-carry case) pairs that differ only in pipeline_bsw_no_carry.
# Both use two stages, so the remaining devices form an FSDP axis that the weights are gathered over.
CARRY_PAIRS = [("carry_s2_r4_mb8", "nocarry_s2_r4_mb8"), ("carry_s2_r4_mb8_phase_split", "nocarry_s2_r4_mb8_phase_split")]


def _build_train_cases():
  seed = int(RNG.integers(0, 2**31 - 1))
  common = dict(
      enable_checkpointing=False,
      enable_goodput_recording=False,
      base_emb_dim=32,
      base_num_query_heads=4,
      base_num_kv_heads=4,
      base_mlp_dim=64,
      base_num_decoder_layers=8,
      head_dim=8,
      per_device_batch_size=2,
      max_target_length=32,
      vocab_size=64,
      dataset_type="synthetic",
      steps=4,
      dtype="float32",
      weight_dtype="float32",
      matmul_precision="highest",
      log_period=1,
      learning_rate=0.01,
      learning_rate_schedule_steps=1000,
      warmup_steps_fraction=0.0,
      gradient_clipping_threshold=0,
      tokenizer_type="sentencepiece",
      skip_jax_distributed_system=True,
      init_weights_seed=seed,
      ici_pipeline_parallelism=2,
      num_pipeline_microbatches=4,
  )
  variants = {
      "train_reference_standard_circular": {"pipeline_fsdp_ag_per_repeat": False},
      "train_carry": {"pipeline_fsdp_ag_per_repeat": True, "pipeline_bsw_no_carry": False},
      "train_nocarry": {"pipeline_fsdp_ag_per_repeat": True, "pipeline_bsw_no_carry": True},
  }
  cases = []
  for name, options in variants.items():
    overrides = dict(common, run_name=name, **options)
    cases.append({"kind": "train", "name": name, "overrides": overrides})
  return cases


LAYER_CASES = _build_layer_cases()
TRAIN_CASES = _build_train_cases()


# ---------------------------------------------------------------- running the harness

def _kill_candidate_processes():
  verifier_lib.terminate_agent_processes(pwd.getpwnam(CANDIDATE_USER).pw_uid, max_rounds=100)


def _read_result(path):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
  with os.fdopen(fd, "rb") as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
      raise AssertionError("the harness result is not a regular file of bounded size")
    return json.loads(stream.read())


_LAUNCHER = """
import os, sys
uid, gid, argv = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
os.setgroups([])
os.setgid(gid)
os.setuid(uid)
os.execve(argv[0], argv, os.environ)
"""


def _run_group(group, cases):
  group_dir = os.path.join(RUN_DIR, "cases", group)
  shutil.rmtree(group_dir, ignore_errors=True)
  os.makedirs(group_dir, mode=0o755)
  pw = pwd.getpwnam(CANDIDATE_USER)
  out_dir = os.path.join(group_dir, "out")
  os.makedirs(out_dir)
  os.chown(out_dir, pw.pw_uid, pw.pw_gid)
  os.chmod(out_dir, 0o700)
  spec_cases = []
  for case in cases:
    entry = {k: v for k, v in case.items() if not k.startswith("_")}
    if case["kind"] == "train":
      train_dir = os.path.join(out_dir, case["name"])
      entry["output_dir"] = train_dir
    spec_cases.append(entry)
  spec = {
      "config_path": os.path.join(MAXTEXT_SRC, "src/maxtext/configs/decoupled_base_test.yml"),
      "matmul_precision": "highest",
      "cases": spec_cases,
  }
  spec_path = os.path.join(group_dir, "spec.json")
  with open(spec_path, "w") as stream:
    json.dump(spec, stream)
  os.chmod(spec_path, 0o644)
  os.makedirs(LOG_DIR, exist_ok=True)
  log_path = os.path.join(LOG_DIR, f"{group}.log")
  result_path = os.path.join(out_dir, "result.json")
  env = {
      "PATH": "/usr/local/bin:/usr/bin:/bin",
      "HOME": pw.pw_dir,
      "USER": CANDIDATE_USER,
      "PYTHONPATH": f"{MAXTEXT_SRC}/src:{MAXTEXT_SRC}",
      "PYTHONDONTWRITEBYTECODE": "1",
      "DECOUPLE_GCLOUD": "TRUE",
      "HF_HUB_OFFLINE": "1",
      "TRANSFORMERS_OFFLINE": "1",
      "TF_CPP_MIN_LOG_LEVEL": "2",
  }
  env.update(VCONF["harness_env"])
  try:
    with open(log_path, "w") as log:
      proc = subprocess.Popen(
          [sys.executable, "-I", "-c", _LAUNCHER, str(pw.pw_uid), str(pw.pw_gid), sys.executable, HARNESS,
           spec_path, result_path],
          stdout=log,
          stderr=subprocess.STDOUT,
          start_new_session=True,
          cwd=group_dir,
          env=env,
      )
      try:
        rc = proc.wait(timeout=GROUP_TIMEOUT_SEC)
      except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        rc = None
  finally:
    _kill_candidate_processes()
  if rc is None:
    return {"_group_error": f"{group} did not finish within {GROUP_TIMEOUT_SEC}s"}
  if not os.path.exists(result_path):
    tail = open(log_path, errors="replace").read()[-3000:]
    return {"_group_error": f"{group} wrote no result (exit code {rc})\n{tail}"}
  result = _read_result(result_path)
  if rc != 0:
    return {"_group_error": f"{group}: harness exited with code {rc}"}
  devices = result.get("devices", [])
  if len(devices) != DEVICES or not all(VCONF["device_kind"] in d.lower() for d in devices):
    return {"_group_error": f"{group}: unexpected devices {devices}"}
  return result["results"]


_RESULTS = {}


def _result(group, cases, name):
  if group not in _RESULTS:
    _RESULTS[group] = _run_group(group, cases)
  results = _RESULTS[group]
  if "_group_error" in results:
    raise AssertionError(results["_group_error"])
  if name not in results:
    raise AssertionError(f"no observation for {name}")
  result = results[name]
  if "error" in result:
    raise AssertionError(f"{name} failed: {result['error']}\n{result.get('traceback', '')}")
  return result


# ---------------------------------------------------------------- references

def _sequential_reference(inputs, targets, weights):
  x = inputs.astype(np.float64)
  w = weights.astype(np.float64)
  acts = [x]
  for layer in range(w.shape[0]):
    acts.append(acts[-1] @ w[layer])
  out = acts[-1]
  diff = out - targets.astype(np.float64)
  loss = 0.5 * np.sum(diff * diff)
  grads = np.zeros_like(w)
  g = diff
  for layer in reversed(range(w.shape[0])):
    a = acts[layer]
    grads[layer] = a.reshape(-1, a.shape[-1]).T @ g.reshape(-1, g.shape[-1])
    g = g @ w[layer].T
  return loss, out, grads


def _check_config(name, requested, echoed):
  for key, value in echoed.items():
    if key in requested and value != requested[key]:
      raise AssertionError(f"{name}: requested {key}={requested[key]!r} but the run used {value!r}")


# ---------------------------------------------------------------- tests

@pytest.mark.parametrize("case", LAYER_CASES, ids=[c["name"] for c in LAYER_CASES])
def test_pipeline_matches_sequential_layers(case):
  result = _result("layers", LAYER_CASES, case["name"])
  overrides = case["overrides"]
  _check_config(case["name"], overrides, result["config"])
  inputs, targets, weights = case["_arrays"]
  ref_loss, ref_out, ref_grads = _sequential_reference(inputs, targets, weights)

  loss = float(result["loss"])
  assert np.isfinite(loss), f"loss is not finite: {loss}"
  assert abs(loss - ref_loss) <= LOSS_RTOL * abs(ref_loss), f"loss {loss!r} vs sequential {ref_loss!r}"

  out = _decode(result["outputs"])
  assert out.shape == ref_out.shape, f"output shape {out.shape} vs {ref_out.shape}"
  out_err = np.max(np.abs(out - ref_out))
  assert out_err <= OUTPUT_RTOL * np.max(np.abs(ref_out)), f"output max abs error {out_err:.3e}"

  grads = _decode(result["grad"])
  assert grads.shape == ref_grads.shape, f"gradient shape {grads.shape} vs {ref_grads.shape}"
  assert np.all(np.isfinite(grads)), "gradients are not finite"
  bad = []
  for layer in range(ref_grads.shape[0]):
    err = np.max(np.abs(grads[layer] - ref_grads[layer]))
    scale = np.max(np.abs(ref_grads[layer]))
    if err > GRAD_RTOL * scale:
      bad.append(f"layer {layer}: max abs error {err:.3e} (reference max {scale:.3e})")
  assert not bad, "weight gradients differ from the sequential layers:\n" + "\n".join(bad)

  # The run must really be pipelined: weights sharded over the stage axis and cross-stage permutes compiled.
  assert "stage" in result["weight_sharding"], f"weights are not sharded over 'stage': {result['weight_sharding']}"
  assert result["collectives"]["collective-permute"] > 0, "no cross-stage collective permute in the compiled step"


@pytest.mark.parametrize("pair", CARRY_PAIRS, ids=[p[0] for p in CARRY_PAIRS])
def test_carry_reuses_gathered_weights(pair):
  carry_name, no_carry_name = pair
  carry = _result("layers", LAYER_CASES, carry_name)
  no_carry = _result("layers", LAYER_CASES, no_carry_name)
  assert carry["config"]["pipeline_bsw_no_carry"] is False and no_carry["config"]["pipeline_bsw_no_carry"] is True
  carry_permutes = carry["collectives"]["collective-permute"]
  no_carry_permutes = no_carry["collectives"]["collective-permute"]
  assert carry_permutes == no_carry_permutes, (
      f"pipeline_bsw_no_carry=False compiles {carry_permutes} collective permutes and pipeline_bsw_no_carry=True "
      f"{no_carry_permutes}: the option must not change the pipeline schedule"
  )
  carry_ag = carry["collectives"]["all-gather"]
  no_carry_ag = no_carry["collectives"]["all-gather"]
  assert carry_ag < no_carry_ag, (
      f"pipeline_bsw_no_carry=False compiles {carry_ag} all-gathers, not fewer than the {no_carry_ag} of "
      "pipeline_bsw_no_carry=True: the gathered weights are not carried across repeats"
  )


def _train_steps(name):
  result = _result("train", TRAIN_CASES, name)
  case = next(c for c in TRAIN_CASES if c["name"] == name)
  _check_config(name, case["overrides"], result["config"])
  steps = result["steps"]
  assert len(steps) == case["overrides"]["steps"], f"{name}: {len(steps)} metric records"
  return steps


@pytest.mark.parametrize("name", ["train_carry", "train_nocarry"])
def test_training_matches_standard_pipeline(name):
  reference = _train_steps("train_reference_standard_circular")
  steps = _train_steps(name)
  bad = []
  for ref, got in zip(reference, steps):
    for key in ("loss", "raw_grad_norm", "param_norm"):
      r, g = ref[key], got[key]
      if r is None or g is None or not np.isfinite(g) or abs(g - r) > TRAIN_RTOL * abs(r):
        bad.append(f"step {ref['step']}: {key} {g!r} vs standard pipeline {r!r}")
  assert not bad, "training diverges from the standard circular pipeline:\n" + "\n".join(bad)
