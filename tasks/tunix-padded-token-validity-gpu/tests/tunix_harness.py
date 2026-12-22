"""End-to-end dist_rl harness: one RL program run with in-process workers.

Usage: tunix_harness.py <spec.json> <result.json>

The trusted verifier runs this script twice per scenario: once as the agent
user against the candidate checkout (pad ID equal to the EOS ID), and once as
root against the pristine base tree in /opt/tunix-reference with a pad ID no
real token uses (spec["src"]). It never decides pass/fail itself.

The spec fully describes the rollouts, models and algorithm. The harness runs
`StandardRLProgram` against a real `DistributedRLEngine` whose actor is a
`TrainerWorker` wrapping a `PeftTrainer` and whose reference is an
`InferenceWorker` wrapping the RL reference core; only rollout generation is
replaced by the fixed trajectories from the spec. It reports the microbatches
the trainer received, the parameter updates, and the program's trainer
precompile layout.
"""

import asyncio
import dataclasses
import json
import os
import sys

import numpy as np


def _arrays_layout(payload):
  layout = {}
  for f in dataclasses.fields(payload):
    v = getattr(payload, f.name)
    if v is None or isinstance(v, (str, bytes, dict, list, tuple, bool, int, float)):
      continue
    if hasattr(v, "shape") and hasattr(v, "dtype"):
      a = np.asarray(v)
      layout[f.name] = [list(a.shape), str(a.dtype)]
  return layout


def main(spec_path, out_path):
  sys.dont_write_bytecode = True
  with open(spec_path) as f:
    spec = json.load(f)
  src = spec.get("src")
  if src:
    sys.path.insert(0, src)
  import jax
  # Full float32 matmuls on every backend (A100 would otherwise use TF32).
  jax.config.update("jax_default_matmul_precision", "highest")
  import jax.numpy as jnp
  from flax import nnx
  import optax
  from tunix.dist_rl.common import datatypes
  from tunix.dist_rl.orchestrator import batch_assembly
  from tunix.dist_rl.orchestrator import distributed_rl_engine
  from tunix.dist_rl.orchestrator import rl_program
  from tunix.dist_rl.orchestrator import worker_registry
  from tunix.dist_rl.testing import worker_registry_testing
  from tunix.dist_rl.train import peft_trainer_v2
  from tunix.dist_rl.worker import inference_worker as dist_inference_worker
  from tunix.dist_rl.worker import remote_execution
  from tunix.dist_rl.worker import trainer_worker
  from tunix.models.qwen3 import model as qwen3
  from tunix.rl import algorithm_config
  from tunix.rl.inference import inference_worker as rl_inference_worker

  V = spec["vocab"]
  mcfg = qwen3.ModelConfig(
      num_layers=2, vocab_size=V, embed_dim=32, hidden_dim=64, num_heads=2,
      head_dim=16, num_kv_heads=1, rope_theta=10000, norm_eps=1e-6,
  )

  class Critic(nnx.Module):
    """Value model: a Qwen3 trunk whose logits feed a scalar head."""

    def __init__(self, seed):
      self.lm = qwen3.Qwen3(mcfg, rngs=nnx.Rngs(seed))
      self.head = nnx.Linear(V, 1, rngs=nnx.Rngs(seed + 100))

    def __call__(self, x, positions, cache, attention_mask, segment_ids=None):
      logits, _ = self.lm(x, positions, cache, attention_mask,
                          segment_ids=segment_ids)
      return self.head(logits)

  def params_of(model):
    st = nnx.state(model, nnx.Param)
    return {jax.tree_util.keystr(p): np.asarray(v)
            for p, v in jax.tree_util.tree_leaves_with_path(st)}

  def make_trainer(model, wid):
    return trainer_worker.TrainerWorker(
        trainer_factory=lambda: peft_trainer_v2.PeftTrainer(
            model, optax.sgd(spec["lr"]),
            peft_trainer_v2.TrainingConfig(
                eval_every_n_steps=10**9, max_steps=1000),
        ),
        worker_id=wid,
        logps_micro_batch_size=spec.get("logps_micro_batch_size"),
    )

  actor = qwen3.Qwen3(mcfg, rngs=nnx.Rngs(spec["actor_seed"]))
  ref_model = qwen3.Qwen3(mcfg, rngs=nnx.Rngs(spec["ref_seed"]))
  actor_init = params_of(actor)

  if spec.get("mode") == "score":
    # Unpadded per-trajectory scoring with an explicit causal mask; no tunix
    # batching or masking helpers are involved.
    def score(model, prompt, completion):
      toks = jnp.asarray([list(prompt) + list(completion)], jnp.int32)
      n = toks.shape[1]
      logits, _ = model(toks, jnp.arange(n)[None, :], None,
                        jnp.tril(jnp.ones((1, n, n), jnp.bool_)))
      logits = logits[0, len(prompt) - 1 : n - 1] / spec["temperature"]
      lp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
      return np.asarray(jnp.take_along_axis(
          lp, jnp.asarray(completion)[:, None], axis=-1)[:, 0]).tolist()
    out = {}
    for pid, grp in spec["groups"].items():
      for gi, t in enumerate(grp):
        out[f"{pid}/{gi}"] = {
            "actor": score(actor, t["prompt"], t["completion"]),
            "ref": score(ref_model, t["prompt"], t["completion"]),
        }
    with open(out_path, "w") as f:
      json.dump({"backend": jax.default_backend(), "scores": out}, f)
    return

  algo = spec["algo"]
  if algo["kind"] == "grpo":
    algo_config = algorithm_config.GRPOConfig(
        num_generations=spec["G"], beta=algo["beta"], epsilon=0.2,
        use_rollout_logps=True, sampler_is=algo.get("sampler_is"),
        loss_agg_mode=algo.get("loss_agg_mode", "sequence-mean-token-mean"),
        kl_loss_mode=algo.get("kl_loss_mode", "low_var_kl"),
    )
  else:
    algo_config = algorithm_config.PPOConfig(
        num_generations=spec["G"], beta=algo["beta"], use_rollout_logps=True,
        sampler_is=algo.get("sampler_is"),
    )

  pad_id, eos_id = spec["pad_id"], spec["eos_id"]
  trainer = make_trainer(actor, "trainer_0")
  trainer.initialize()
  ref_worker = dist_inference_worker.InferenceWorker(
      rl_inference_worker.InferenceWorker({"reference": ref_model}),
      worker_id="ref_0", pad_id=pad_id, eos_id=eos_id,
      chunk_size=spec.get("ref_chunk_size"),
  )

  def handle(inst):
    return remote_execution.InProcessActorHandle(
        remote_execution.InProcessRemoteExecutionServer(inst))

  registry = worker_registry.WorkerRegistry()
  registry.register_handle("trainer_0", [datatypes.Role.ACTOR], handle(trainer))
  registry.register_handle("ref_0", [datatypes.Role.REFERENCE],
                           handle(ref_worker))
  for wid in registry.worker_ids():
    worker_registry_testing.set_status(
        registry, wid, worker_registry.AdmissionStatus.ACTIVE)

  groups = spec["groups"]
  captured = []

  class Engine(distributed_rl_engine.DistributedRLEngine):
    """Real engine; only rollout generation is replaced by fixed trajectories."""

    def __init__(self, *a, **k):
      super().__init__(*a, **k)
      self._queue = []

    async def dispatch_rollouts(self, prompts, *, num_generations=1,
                                policy_version=0, **kw):
      ids = []
      for p in prompts:
        pid = p["prompt_id"]
        items = []
        for gi, t in enumerate(groups[pid]):
          items.append(datatypes.TrajectoryItem(
              prompt_id=pid, group_index=gi,
              traj={
                  "prompt_tokens": np.asarray(t["prompt"], np.int32),
                  "conversation_tokens": np.asarray(t["completion"], np.int32),
                  "conversation_masks": np.asarray(t["action_mask"],
                                                   np.float32),
                  "old_logprobs": np.asarray(t["old_logprobs"], np.float32),
                  "policy_versions": [policy_version],
                  "trajectory_reward": float(t["reward"]),
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "conversation_text": [{"role": "user", "content": pid}],
              },
              metadata={"prompt_id": pid, "group_index": gi},
          ))
        self._queue.append(items)
        ids.append(pid)
      return ids

    async def poll_rollouts(self, timeout_s=0.1):
      if self._queue:
        return self._queue.pop(0)
      await asyncio.sleep(0.01)
      return []

    async def prepare_rollout_policy(self, *a, **k):
      return 0

    async def train_step(self, payload, **kw):
      captured.append(payload)
      return await super().train_step(payload, **kw)

  engine = Engine(registry=registry)

  P, C = spec["P"], spec["C"]
  bc = batch_assembly.BatchConfig(
      pad_id=pad_id, eos_id=eos_id, mini_batch_size=spec["mini_batch_size"],
      train_micro_batch_size=spec["micro"], max_prompt_length=P,
      max_response_length=C,
  )
  if spec.get("packed"):
    assembler = batch_assembly.SequencePackedBatchAssembler(
        batch_size=spec["micro"], num_generations=spec["G"],
        mini_batch_size=spec["mini_batch_size"], max_packed_len=spec["packed_len"],
        pad_id=pad_id,
    )
  else:
    assembler = batch_assembly.PaddedBatchAssembler(
        batch_size=spec["micro"], max_prompt_length=P, max_response_length=C,
        pad_id=pad_id, num_generations=spec["G"],
        mini_batch_size=spec["mini_batch_size"],
    )
  rewards = {(pid, gi): t["reward"]
             for pid, g in groups.items() for gi, t in enumerate(g)}

  def reward_fn(prompts, completions, **kw):
    del prompts, completions
    return [rewards[(p, int(g))]
            for p, g in zip(kw["prompt_id"], kw["group_index"])]

  loss_fn = None
  if spec.get("custom_loss"):

    def custom_policy_loss(inputs, config):
      del config
      adv = inputs.advantages
      adv = adv if adv.ndim == 2 else adv[:, None]
      weights = (1.0 if inputs.sampler_is_weights is None
                 else inputs.sampler_is_weights)
      lp = inputs.per_token_logps
      kl = 0.0
      if inputs.ref_per_token_logps is not None:
        kl = 0.05 * (lp - inputs.ref_per_token_logps) ** 2
      per_tok = (-lp * adv * weights + kl) * inputs.completion_mask
      return algorithm_config.PolicyLossOutput(
          loss_sum=jnp.sum(per_tok),
          denominator=jnp.sum(inputs.completion_mask),
      )

    loss_fn = custom_policy_loss

  program = rl_program.StandardRLProgram(
      algo_config=algo_config,
      rollout_temperature=spec["temperature"],
      rollout_returns_routed_experts=False,
      dataset=[{"prompt": pid, "prompt_id": pid} for pid in groups],
      max_steps=spec["max_steps"],
      reward_fns=[reward_fn],
      assembler=assembler,
      batch_config=bc,
      batch_size=spec.get("batch_size"),
      sync_weights=False,
      precompile_trainer=True,
      loss_fn=loss_fn,
  )
  setup = program.trainer_setup()
  program.run(engine)

  result = {"num_train_steps": len(captured), "backend": jax.default_backend()}
  rows = []
  for payload in captured:
    for i in range(np.asarray(payload.completion_ids).shape[0]):
      row = {
          "prompt_ids": np.asarray(payload.prompt_ids[i]).tolist(),
          "completion_ids": np.asarray(payload.completion_ids[i]).tolist(),
          "completion_mask": np.asarray(payload.completion_mask[i]).tolist(),
          "advantages": np.asarray(payload.advantages[i]).reshape(-1).tolist(),
      }
      for name in ("ref_per_token_logps", "old_per_token_logps",
                   "sampler_is_weights"):
        v = getattr(payload, name, None)
        row[name] = None if v is None else np.asarray(v[i]).tolist()
      if payload.segment_ids is not None:
        row["segment_ids"] = np.asarray(payload.segment_ids[i]).tolist()
      rows.append(row)
  result["rows"] = rows
  final = params_of(actor)
  result["actor_delta"] = {k: (final[k] - actor_init[k]).tolist()
                           for k in actor_init}
  if setup.compile_dummy is not None and captured:
    result["layout"] = {
        "dummy": _arrays_layout(setup.compile_dummy),
        "real": _arrays_layout(captured[0]),
    }

  if spec.get("critic"):
    critic = Critic(spec["critic_seed"])
    critic_init = params_of(critic)
    critic_worker = make_trainer(critic, "critic_0")
    critic_worker.initialize()
    critic_worker.configure(
        algorithm_config.PPOConfig(num_generations=spec["G"]),
        role=datatypes.Role.CRITIC, pad_id=pad_id, eos_id=eos_id)
    for k, payload in enumerate(captured):
      comp = np.asarray(payload.completion_ids)
      pos = np.arange(comp.shape[1])[None, :]
      returns = np.asarray(payload.returns, np.float32)
      old_values = (returns + 0.3 * np.sin(0.7 * comp + 0.3 * pos)).astype(
          np.float32)
      critic_worker.fwd_bwd(datatypes.TrainRequest(
          request_id=f"critic_{k}",
          payload=dataclasses.replace(payload, old_values=old_values)))
      critic_worker.update()
    cfinal = params_of(critic)
    result["critic_delta"] = {k: (cfinal[k] - critic_init[k]).tolist()
                              for k in critic_init}

  tmp = out_path + ".tmp"
  with open(tmp, "w") as f:
    json.dump(result, f)
  os.replace(tmp, out_path)


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
