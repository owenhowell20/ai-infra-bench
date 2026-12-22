"""Candidate side: serve one synthetic checkpoint with the candidate vLLM and record its outputs.

Runs as nobody, with the read-only snapshot of the candidate vllm package first on PYTHONPATH.
It loads the checkpoint through the public ``vllm.LLM`` entry point at the requested tensor
parallel size, asks for the full-vocabulary prompt log-probabilities of every prompt, and reports
which quantization method each fused-MoE layer ended up with. Nothing here is trusted: the
grading process only compares the numbers it writes against its own reference.

Usage: python zp_candidate.py <input.json> <output.json>
"""

import json
import os
import sys


def describe_moe_layers(model):
    found = []
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if method is None or "FusedMoE" not in type(module).__name__:
            continue
        found.append([name, type(method).__name__])
    return found


def main():
    with open(sys.argv[1]) as stream:
        spec = json.load(stream)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    vocab = spec["vocab"]
    llm = LLM(
        model=spec["model"],
        tokenizer=spec["model"],
        tensor_parallel_size=spec["tp"],
        dtype=spec["dtype"],
        enforce_eager=True,
        max_model_len=256,
        max_num_seqs=8,
        max_logprobs=vocab,
        gpu_memory_utilization=0.35,
        enable_prefix_caching=False,
        disable_custom_all_reduce=True,
        distributed_executor_backend="mp" if spec["tp"] > 1 else None,
        seed=0,
    )
    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=vocab, detokenize=False)
    outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in spec["prompts"]], params, use_tqdm=False)
    logprobs = []
    for ids, out in zip(spec["prompts"], outputs):
        rows = []
        # prompt_logprobs[p + 1] is the distribution predicted at position p.
        for pos in range(1, len(ids)):
            entry = out.prompt_logprobs[pos]
            rows.append([float(entry[t].logprob) for t in range(vocab)])
        logprobs.append(rows)
    layers = llm.apply_model(describe_moe_layers)
    result = {"nonce": spec["nonce"], "logprobs": logprobs, "moe_layers": layers}
    tmp = sys.argv[2] + ".tmp"
    with open(tmp, "w") as stream:
        json.dump(result, stream)
    os.replace(tmp, sys.argv[2])
    sys.stdout.flush()
    # Skip interpreter teardown: engine and worker shutdown can hang after a failure elsewhere.
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
