# Gradients are wrong on a 4-GPU FSDP x tensor-parallel mesh when sequence parallelism is off

TorchTitan is checked out at `/workspace/torchtitan`.

We train with TorchTitan on four GPUs arranged as a 2-D mesh: FSDP over `dp_shard=2` and tensor parallelism over `tp=2`. Our batch-invariant RL recipes turn sequence parallelism off (`enable_sequence_parallel=False`). They call `model.parallelize(...)` from our own training loop, not from TorchTitan's trainer, and read the gradients as soon as `loss.backward()` returns.

In that setup the gradients don't match a single-GPU run that starts from the same weights on the same global batch. The `grad_norm` we log is higher than in the single-device run, and with gradient clipping on, the two runs drift apart after the first step. With sequence parallelism on, everything matches. We see this with:

- Qwen3.5, `debugmodel` and `debugmodel_moe` flavors;
- DeepSeek-V3, `debugmodel` with multi-token prediction (`num_mtp_layers=1`).

The MoE models (`debugmodel_moe` and DeepSeek-V3) run with expert parallelism 2. The dense model runs with expert parallelism 1.

Please fix TorchTitan so that, on this 2-D mesh, every parameter gradient matches single-process training right after `loss.backward()`, for these models with sequence parallelism both off and on.

## How it will be checked

The check runs on four A100 GPUs with NCCL, one process per GPU. For each model, it runs with sequence parallelism off and then on. The exception is Qwen3.5 `debugmodel_moe`, which is checked with sequence parallelism off only: with bfloat16 and SP on, its top-k routing can flip, which makes router and expert gradients incomparable.

**Model setup**

- The config comes from `build_model_config(flavor, parallelism=ParallelismConfig(tensor_parallel_degree=2, expert_parallel_degree=EP, enable_sequence_parallel=SP), seq_len=64, attn_backend="flex")`. For DeepSeek-V3, `num_mtp_layers=1` is also passed.
- `local_compile.regions` is emptied.
- Every MoE router's auxiliary load-balancing loss is turned off (`aux_loss = None`), because the reference runs the sequences as separate microbatches.
- The vocabulary is cut to 512 entries: `vocab_size`, `tok_embeddings.num_embeddings` and `lm_head.out_features`.
- The mesh comes from `ParallelismContext(dp_replicate=1, dp_shard=2, cp=1, tp=2, pp=1, ep=EP, world_size=4, enable_sequence_parallel=SP)` and `build_mesh()` on CUDA.
- The model is built on the meta device under `activate_spmd()`. It is parallelized with `model.parallelize(...)` using `PrecisionConfig(dtype="float32", param_dtype=..., reduce_dtype="float32")`, materialized with `to_empty`, and initialized. Each rank then copies in its own slice of the single-GPU run's initial weights.
- `param_dtype` is bfloat16 for the Qwen3.5 cases and float32 for DeepSeek-V3.
- TF32 is off. Attention, Gated DeltaNet and MoE use their normal GPU kernels. Flex attention is compiled with `max_autotune` and `coordinate_descent_tuning` off.

**The step**

- Each data-parallel rank gets one 64-token sequence.
- The batch goes through `model.preprocess_inputs(...)`, the forward pass, and TorchTitan's `CrossEntropyLoss`, wrapped in `MTPLossWrapper` for DeepSeek-V3. The loss is normalized by the global token count.
- `loss.backward()` then runs under `activate_spmd()`.
- Every parameter gradient is gathered with `full_tensor()`.

**Reference and tolerance**

- The reference is the same code on one GPU (`dp_shard=1`, `tp=1`). It runs both sequences as accumulated microbatches.
- The reference always runs on an unmodified copy of the original TorchTitan package. Single-process numerics, parameter names and weight initialization must therefore stay as they are.
- Every gradient and the loss must match the reference to a relative L2 error of 6e-2 for the bfloat16 Qwen3.5 cases and 2e-2 for DeepSeek-V3.

**Parallelism has to be real**

The distributed run must actually use tensor parallelism: the embedding, the LM head and the attention and MLP projections stay sharded over the `tp` mesh dimension. With sequence parallelism on, the residual stream entering the first block is split across the TP ranks. With it off, every TP rank holds all tokens.

Rescaling gradients after `backward()` in TorchTitan's trainer doesn't fix our loop. Turning on sequence parallelism for the user doesn't either.
