"""Runs MaxText pipeline cases with the candidate's source tree, as the unprivileged agent user.

The trusted verifier writes a spec: for "layers" cases, a MaxText config override set plus the inputs,
targets and per-layer weights (raw little-endian float32); for "train" cases, the arguments of a short
`train.py` run. This process returns raw observations only (losses, gradients, compiled-collective
counts, effective config values, training metrics). Every expected value and every pass/fail decision is
computed by the trusted parent.
"""

import base64
import json
import os
import re
import sys
import traceback

SPEC_PATH, RESULT_PATH = sys.argv[1], sys.argv[2]
with open(SPEC_PATH) as _stream:
  SPEC = json.load(_stream)

import jax  # pylint: disable=wrong-import-position

if SPEC.get("matmul_precision"):
  jax.config.update("jax_default_matmul_precision", SPEC["matmul_precision"])

import jax.numpy as jnp  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position

# Keys whose effective values the parent checks against what the case asked for.
ECHO_KEYS = (
    "ici_pipeline_parallelism",
    "ici_fsdp_parallelism",
    "num_pipeline_microbatches",
    "num_pipeline_repeats",
    "num_layers_per_pipeline_stage",
    "pipeline_fsdp_ag_per_repeat",
    "pipeline_bsw_no_carry",
    "pipeline_bsw_phase_split",
    "set_remat_policy_on_pipeline_iterations",
)


def _decode(spec):
  data = base64.b64decode(spec["raw"])
  return np.frombuffer(data, dtype="<f4").reshape(spec["shape"]).copy()


def _encode(array):
  array = np.asarray(array, dtype=np.float32)
  return {"shape": list(array.shape), "raw": base64.b64encode(array.astype("<f4").tobytes()).decode("ascii")}


# One HLO instruction: `%name = <shape or (tuple shape)> opcode(%operand, ...)`. The opcode is matched only in this
# position, so text inside attributes or metadata after the operand list is never counted.
_HLO_INSTRUCTION = re.compile(
    r"^\s*(?:ROOT\s+)?%[\w.\-]+\s*=\s*(?:\((?:[^()]|\([^()]*\))*\)|\S+)\s+(?P<op>[a-z][\w\-]*)\((?P<args>[^()]*)\)",
    re.M,
)


def _collectives(hlo_text):
  """Counts the operands of each collective in the compiled module.

  XLA:GPU combines collectives into tuple-typed instructions (`= (f32[..], f32[..]) all-gather(%a, %b)`) and emits
  async `-start`/`-done` pairs, so operands are counted on the plain and `-start` forms only. This does not depend on
  combining, and on the CPU, where every collective has a single operand, it equals the number of instructions.
  """
  counts = dict.fromkeys(("all-gather", "collective-permute", "reduce-scatter", "all-reduce", "all-to-all"), 0)
  for match in _HLO_INSTRUCTION.finditer(hlo_text):
    op = match.group("op")
    base = op[: -len("-start")] if op.endswith("-start") else op
    if base in counts:
      counts[base] += len(re.findall(r"%[\w.\-]+", match.group("args")))
  return counts


def _config_echo(config):
  return {key: getattr(config, key, None) for key in ECHO_KEYS}


def run_layers_case(case):
  """Pipeline vs. the trusted sequential reference, on SimpleDecoderLayer ([emb, emb] matmul) stages."""
  from flax import linen as nn
  from flax.linen import partitioning as nn_partitioning
  from jax.sharding import Mesh
  from maxtext.common.common_types import MODEL_MODE_TRAIN
  from maxtext.configs import pyconfig
  from maxtext.layers import initializers, nnx_wrappers, pipeline
  from maxtext.models import simple_layer
  from maxtext.utils import maxtext_utils

  overrides = dict(case["overrides"])
  config = pyconfig.initialize([sys.argv[0], SPEC["config_path"]], **overrides)
  mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  model_mode = MODEL_MODE_TRAIN

  cls = pipeline.NNXCircularPipeline if config.pipeline_fsdp_ag_per_repeat else pipeline.NNXPipeline
  linen_cls = nnx_wrappers.to_linen_class(cls, base_metadata_fn=initializers.variable_to_logically_partitioned)

  def stage_factory(stage_rngs):
    return simple_layer.SimpleDecoderLayer(config=config, mesh=mesh, model_mode=model_mode, rngs=stage_rngs)

  my_pipeline = linen_cls(config=config, stage_factory=stage_factory, mesh=mesh, remat_policy=None)

  inputs = jnp.asarray(_decode(case["inputs"]))
  targets = jnp.asarray(_decode(case["targets"]))
  layer_weights = _decode(case["weights"])  # [layers, emb, emb], layer order
  batch, seq, _ = inputs.shape
  positions = jnp.tile(jnp.arange(seq, dtype=jnp.int32), (batch, 1))
  segments = jnp.ones((batch, seq), dtype=jnp.int32)
  deterministic = True

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
    params = my_pipeline.init(jax.random.PRNGKey(0), inputs, segments, positions, deterministic, model_mode)
    logical_spec = my_pipeline.bind(params).get_weight_sharding(inputs, segments, positions, deterministic, model_mode)

    leaves = jax.tree.leaves(params)
    if len(leaves) != 1:
      raise AssertionError(f"expected one stacked weight leaf, found {len(leaves)}")
    leaf_shape = tuple(leaves[0].shape)
    if int(np.prod(leaf_shape[:-2])) != layer_weights.shape[0] or leaf_shape[-2:] != layer_weights.shape[1:]:
      raise AssertionError(f"stacked weight leaf shape {leaf_shape} does not hold {layer_weights.shape}")
    # The stacked leaf is [repeat, stage, ...] (circular) or [stage, ...]; layer l = repeat * stages + stage.
    stacked = jnp.asarray(layer_weights.reshape(leaf_shape))
    params = jax.tree.map(lambda leaf: stacked, params)
    # Place the weights the way a training state is placed: by their logical axes and the config's rules.
    logical_param_spec = nn.get_partition_spec(params)
    param_shardings = nn.logical_to_mesh_sharding(logical_param_spec, mesh, config.logical_axis_rules)
    params = jax.device_put(params, param_shardings)

    def loss_fn(p):
      outputs = my_pipeline.apply(
          p, inputs, segments, positions, deterministic, model_mode, logical_partition_spec=logical_spec
      )
      return 0.5 * jnp.sum(jnp.square(outputs.astype(jnp.float32) - targets)), outputs

    step = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
    compiled = step.lower(params).compile()
    (loss, outputs), grads = compiled(params)
    grad_leaves = jax.tree.leaves(grads)
    grad = np.asarray(jax.device_get(grad_leaves[0])).reshape(layer_weights.shape)
    weight_sharding = str(jax.tree.leaves(params)[0].sharding.spec)

  return {
      "loss": float(loss),
      "outputs": _encode(np.asarray(jax.device_get(outputs))),
      "grad": _encode(grad),
      "collectives": _collectives(compiled.as_text()),
      "config": _config_echo(config),
      "weight_sharding": weight_sharding,
      "leaf_shape": list(leaf_shape),
  }


def run_train_case(case):
  """A short MaxText train.py run; returns the per-step metrics it wrote."""
  from maxtext.configs import pyconfig
  from maxtext.trainers.pre_train.train import main as train_main

  out_dir = case["output_dir"]
  os.makedirs(out_dir, exist_ok=True)
  metrics_path = os.path.join(out_dir, "metrics.txt")
  args = [None, SPEC["config_path"], f"base_output_directory={out_dir}", f"metrics_file={metrics_path}"]
  args += [f"{key}={value}" for key, value in case["overrides"].items()]
  config = pyconfig.initialize(args)
  saved_argv = sys.argv
  sys.argv = [saved_argv[0]]
  try:
    train_main(args)
  finally:
    sys.argv = saved_argv
  steps = []
  with open(metrics_path) as stream:
    for line in stream:
      record = json.loads(line)
      steps.append(
          {
              "step": record.get("step"),
              "loss": record.get("learning/loss"),
              "raw_grad_norm": record.get("learning/raw_grad_norm"),
              "param_norm": record.get("learning/param_norm"),
          }
      )
  return {"steps": steps, "config": _config_echo(config)}


def main():
  results = {}
  for case in SPEC["cases"]:
    try:
      if case["kind"] == "layers":
        results[case["name"]] = run_layers_case(case)
      else:
        results[case["name"]] = run_train_case(case)
    except Exception as exc:  # pylint: disable=broad-except
      text = "".join(traceback.format_exception(exc))
      results[case["name"]] = {"error": f"{type(exc).__name__}: {exc}"[:2000], "traceback": text[-6000:]}
  payload = json.dumps({"devices": [str(d) for d in jax.devices()], "results": results})
  fd = os.open(RESULT_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
  with os.fdopen(fd, "w") as stream:
    stream.write(payload)


if __name__ == "__main__":
  main()
