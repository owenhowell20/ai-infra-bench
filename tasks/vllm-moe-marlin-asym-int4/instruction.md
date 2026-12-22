# Asymmetric int4 MoE checkpoints cannot be served on Marlin

The vLLM checkout in `/workspace/repo` (imported as `vllm` by the system Python) cannot load
mixture-of-experts checkpoints whose experts are quantized with **asymmetric** int4 weights in the
compressed-tensors format. A checkpoint produced by llm-compressor with a scheme like the one
below fails while the model is being built, on this machine's A100 GPUs, with

```
AssertionError: Only symmetric quantization is supported for MoE
```

```json
"quantization_config": {
  "quant_method": "compressed-tensors",
  "format": "pack-quantized",
  "config_groups": {"group_0": {"targets": ["Linear"], "weights": {
    "num_bits": 4, "type": "int", "symmetric": false,
    "strategy": "group", "group_size": 128, "actorder": null, "dynamic": false}}},
  "ignore": ["lm_head", "re:.*self_attn.*", "re:.*mlp\\.gate$"]
}
```

The same checkpoints with `"symmetric": true` load and run fine: on A100 their MoE layers are
served by `CompressedTensorsWNA16MarlinMoEMethod`, vLLM's Marlin MoE path.

## What is required

Asymmetric int4 compressed-tensors MoE checkpoints must load and produce correct outputs:

- Each expert projection (`gate_proj`, `up_proj`, `down_proj`) is stored the way compressed-tensors
  writes a pack-quantized Linear: `weight_packed` (int32, eight 4-bit codes per word along the
  input dimension), `weight_scale` (`[out_features, in_features / group_size]`), `weight_shape`
  and, for asymmetric schemes, `weight_zero_point` (int32, eight 4-bit zero points per word along
  the output dimension, shape `[out_features / 8, in_features / group_size]`). Codes and zero
  points are stored as unsigned nibbles, so a weight is `(q - zero_point) * scale`, with `q` and
  `zero_point` in `0..15`, and every group of `group_size` input columns has its own scale and
  zero point. (Symmetric checkpoints have no zero-point tensor and use the implicit zero point 8.)
- Served model outputs must match a float32 forward pass over those dequantized weights, up to
  normal float16/bfloat16 rounding. Group sizes 32 and 128 must work, with float16 and bfloat16
  activations, at tensor-parallel sizes 1, 2 and 4.
- The MoE layers of these checkpoints must be served by `CompressedTensorsWNA16MarlinMoEMethod` on
  A100, like symmetric checkpoints, not by a different quantization method.
- Symmetric checkpoints must keep working as before.

## How it is checked

The grader writes fresh random Qwen3-MoE checkpoints (`Qwen3MoeForCausalLM`, one decoder layer,
4 to 8 experts, top-2 routing with normalized top-k probabilities, hidden size 256 to 512, expert
intermediate size 512 to 1024 with at least two quantization groups per tensor-parallel shard,
vocabulary of 512 tokens). Only the experts are quantized; the
attention, router, norms, embeddings and `lm_head` stay in the model dtype. It serves each
checkpoint through `vllm.LLM(..., tensor_parallel_size=N, dtype=..., enforce_eager=True)` from a
copy of your `/workspace/repo/vllm` package, requests full-vocabulary prompt log-probabilities
for random token prompts, and compares them, position by position, with a float32 reference;
positions whose top-2 expert choice is a numerical tie are skipped. It also reports which
quantization method each fused-MoE layer uses. It covers asymmetric checkpoints at TP 1, 2 and 4
with both group sizes and both dtypes, and one symmetric checkpoint at TP 2.

Only the `vllm` package directory of `/workspace/repo` is used for grading. Its compiled extension
modules are prebuilt for the base commit and the image has no toolchain to rebuild them. The four
A100 GPUs, `compressed-tensors`, `transformers` and `safetensors` are available for your own
testing; there is no network access.
