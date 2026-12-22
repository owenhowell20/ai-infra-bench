We train agents with Tunix's distributed RL stack in `/workspace/tunix` (`tunix/dist_rl`):
`StandardRLProgram` with the padded batch assembler (`PaddedBatchAssembler`) running on a
`DistributedRLEngine`, a `TrainerWorker` around `PeftTrainer` for the actor, and a reference-model
`InferenceWorker` around `tunix.rl.inference.inference_worker.InferenceWorker`. Our tokenizer has no
dedicated pad token, so `BatchConfig.pad_id == BatchConfig.eos_id`.

Our multi-turn rollouts end every assistant turn with EOS, so EOS also appears in the middle of
completions. Tool-observation spans (action mask 0) can contain that same token ID, and some prompts
start with a BOS token whose ID is also the pad ID.

On these runs, things go wrong exactly for the trajectories that contain such tokens:

- the KL penalty against the reference model is far larger than it should be;
- the sampler/trainer agreement metrics and the token-level truncated importance-sampling weights
  (`sampler_is="token"`) report large drift between the rollout engine and the trainer;
- the actor's parameter update differs from the update we get when we score the same trajectories one
  at a time without any padding.

The same happens with PPO, for both the policy loss and the value loss of a critic `TrainerWorker`
trained on the program's microbatches, and with a custom `PolicyLossFn` callable passed as the
program's `loss_fn`. If we use a tokenizer whose pad ID never appears as a real token, everything
matches.

Please fix Tunix so that padded dist_rl training and scoring are correct when real tokens share the
pad ID.

- In padded microbatches, every real prompt and completion token must count as part of its sequence:
  attention context, positions, and scoring. This includes a mid-completion EOS, tool-observation
  tokens (which stay excluded from the loss by the action mask), and a BOS at the start of a prompt.
  Only the padding the assembler adds may be ignored.
- This applies to the reference log-probs used for the KL penalty, the actor re-scoring that the
  program does for sampler/trainer agreement and token-level TIS, the GRPO and PPO policy losses,
  custom `PolicyLossFn` callables run by the trainer worker, and the PPO value loss.
- Results must match what the same setup produces when the pad ID matches no real token. For
  log-probs at loss (action-mask 1) positions, the tolerance is 2e-4 absolute (and 1e-3 for TIS
  weights). For parameter updates, it is 2e-3 relative (L2 norm over all parameters).
- Keep the pad ID equal to the EOS ID. Do not rewrite, drop, or remap tokens in rollouts.
- Sequence-packed microbatches (`SequencePackedBatchAssembler`) and setups whose pad ID never appears
  as a real token must behave as before.
- The dummy microbatch that the program hands the trainer for ahead-of-time compilation
  (`StandardRLProgram.trainer_setup().compile_dummy`) must keep the same array fields, shapes and
  dtypes as the real microbatches sent to the trainer.
- Existing constructors and call signatures (`StandardRLProgram`, `DistributedRLEngine`,
  `TrainerWorker`, `InferenceWorker`, `PeftTrainer`, `BatchConfig`, the batch assemblers,
  `PolicyLossFn`) must keep working unchanged.

The checks use tiny, randomly initialised Qwen3 models on the GPU and drive real program, engine and
worker objects in one process; only rollout generation is replaced by fixed trajectories.
