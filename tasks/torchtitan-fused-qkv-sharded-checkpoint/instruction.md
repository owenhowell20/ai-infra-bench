We pretrain Qwen3-style grouped-query-attention (GQA) models with TorchTitan, checked out at `/workspace/torchtitan`. Qwen3 models fuse each attention layer's query, key and value projections into a single `wqkv` parameter (`FusedQKVLinear`, the default). Our runs start from Hugging Face weights through the checkpoint manager's HF path, write ordinary DCP checkpoints while training, sometimes resume them on a different number of ranks, and export Hugging Face safetensors at the end.

All of this works as long as the number of ranks that shard the attention weights divides the number of KV heads. When it does not, the job dies before the first step. Examples are 2 KV heads with FSDP over 4 ranks, 3 KV heads over 2 ranks, and a single KV head with 4 query heads over 4 ranks. The error is

```
RuntimeError: Cannot unflatten unevenly sharded tensor: output dimension 0 (size 2) is not evenly divisible by mesh dimension 0 (size 4). Please redistribute the tensor before this operation.
```

It fails first in weight initialization. Past that point, it also fails whenever the model's state dict is taken or loaded. As a result, the HF import, the HF export, and DCP save and resume all break.

Please fix TorchTitan so that fused-QKV Qwen3 models work end to end under FSDP in these layouts, including when TP is also used and with HSDP (replicated groups of FSDP shards, for example 2 × 2). Concretely:

- Building the model and calling `init_weights` must work. Fused-QKV initialization must also stay independent of the parallel layout, as it is today on layouts that work. Seed the RNG and call `init_states()` on an attention layer's fused projection module. The q/k/v weights this produces (as they appear in the state dict) must be identical to those from the same call with the same seed in a single process.
- Loading a Hugging Face checkpoint through `CheckpointManager.dcp_load(..., from_hf=True)` must give the same logits as `transformers`' `Qwen3ForCausalLM` with the same weights, up to normal float32 round-off (about 1e-4).
- Exporting through `CheckpointManager.dcp_save(..., to_hf=True)` must write exactly the same tensors as the source Hugging Face checkpoint.
- A DCP checkpoint saved under one layout must resume under another (for example, saved with FSDP over 2 ranks and resumed over 4, or saved over 4 and resumed with FSDP 2 or with FSDP 2 × TP 2) and give exactly the original weights. Checkpoints keep the stock `wq`/`wk`/`wv` state-dict entries.
- The fused model's state dict must also be interchangeable in memory with that of the stock, unfused model (`fuse_qkv=False`) of the same architecture, parallelized the same way. The stock model must be able to `load_state_dict` the fused model's state dict, the fused model must be able to `load_state_dict` the stock model's state dict, and both must then compute the same logits as the source weights.
- After loading, every parameter must keep the distributed layout it had before (the same DTensor placements on the same device mesh), and training must keep working. With FSDP or HSDP (no TP), one plain SGD step on cross-entropy after an HF import must update the weights the same way as the same step on the `transformers` model.
- Keep the fusion: a fused model still has exactly one `wqkv` parameter per attention layer.
- Layouts that already work must keep working.

The weights are float32, and parameters use float32 under FSDP mixed precision.

This machine has no GPU. We reproduce on CPU with the `gloo` backend and `torch.distributed.run`, using several processes. We set `torchtitan.distributed.parallel_dims.device_type = "cpu"` before building device meshes, because TorchTitan otherwise assumes CUDA.

The image has no C++ compiler for `torch.compile`, and eager flex attention has no CPU backward. Our test sequences are single causal documents, so we replace `FlexAttention._compiled_flex_attn` in `torchtitan.models.common.attention` with plain causal `scaled_dot_product_attention`. We also point `_compiled_create_block_mask` at the uncompiled `create_block_mask`.

Gloo has no `PREMUL_SUM`, so we call `set_force_sum_reduction_for_comms(True)` on the FSDP modules. TorchTitan turns off FSDP's gradient averaging and expects each rank's loss to be normalized by the global token count. In the SGD check every rank sees the same batch, so we divide the loss by the total data-parallel degree (replicate × shard) before calling `backward()`.

Small random configurations are enough to reproduce the failure. There is no network access, and no pretrained weights are available.
