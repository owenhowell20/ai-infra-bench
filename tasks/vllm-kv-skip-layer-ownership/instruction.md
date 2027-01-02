vLLM can keep attention K/V in an `int8_per_token_head` cache (`--kv-cache-dtype`), and `--kv-cache-dtype-skip-layers` (engine argument `kv_cache_dtype_skip_layers`) is supposed to keep selected attention layers in the model's own unquantized dtype. Layers can be selected by index, by the keyword `sliding_window` (every sliding-window layer), or by a mix of both. On an A100 with the Triton attention backend this does not work: an engine whose layers mix the two storage formats fails while setting up its KV cache.

Please make mixed-precision KV caches work end to end in `/workspace/vllm`. Everything that lays out, writes, reads or sizes a layer's KV cache must follow that layer's own storage format, not the process-wide `cache_dtype`:

- A skipped layer stores and reads K/V at full model precision, so its attention matches an unquantized cache (up to ordinary bf16 kernel noise). The other layers keep quantizing with per-token-head int8 scales.
- This has to hold for prefill, decode and prefix-cache hits; for dense models and for models that interleave sliding-window and full-attention layers under the hybrid KV cache manager; for all three selector styles; and with both GPU model runners (the default one and `VLLM_USE_V2_MODEL_RUNNER=0`).
- Skipping the sliding-window layers of an interleaved model must not throw away the savings of its quantized layers. With a fixed `kv_cache_memory_bytes`, such an engine must be able to schedule at least 15% more prompt tokens at once than the same model with an unquantized KV cache.

Configurations without skipped layers, whether unquantized or uniformly `int8_per_token_head`, must keep their current behaviour. How you organise the implementation is up to you.
