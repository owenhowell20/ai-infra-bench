"""One vLLM engine run for the verifier; executed unprivileged on the GPU.

Reports raw observations only (logprobs or admission waves). All judging happens
in the root-side grader.
"""
import json
import random
import sys
import traceback


def main() -> None:
    spec = json.loads(sys.argv[1])
    out = sys.argv[2]
    res = {"ok": False, "nonce": spec["nonce"]}
    try:
        from vllm import EngineArgs, LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        kw = dict(
            model=spec["model"], skip_tokenizer_init=True, enforce_eager=True,
            max_model_len=1024, gpu_memory_utilization=0.5,
            kv_cache_memory_bytes=spec["kv_bytes"], kv_cache_dtype=spec["dtype"],
            seed=0, attention_config={"backend": "TRITON_ATTN"},
        )
        if spec.get("skip"):
            kw["kv_cache_dtype_skip_layers"] = spec["skip"]
        if spec["mode"] == "logprobs":
            llm = LLM(enable_prefix_caching=True, max_num_seqs=16, **kw)
            sp = SamplingParams(max_tokens=16, temperature=0, prompt_logprobs=0, logprobs=0,
                                detokenize=False, ignore_eos=True)
            res["requests"] = []
            # Warm prompts first, then follow-ups that reuse cached prefixes.
            for phase in (spec["prompts"][:3], spec["prompts"][3:]):
                outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in phase], sp,
                                    use_tqdm=False)
                for p, o in zip(phase, outs):
                    c = o.outputs[0]
                    res["requests"].append({
                        "prompt": p,
                        "prompt_lp": [d[t].logprob for d, t in zip(o.prompt_logprobs[1:], p[1:])],
                        "gen": list(c.token_ids),
                        "gen_lp": [d[t].logprob for d, t in zip(c.logprobs, c.token_ids)],
                    })
        else:
            from vllm.v1.engine.llm_engine import LLMEngine

            n, length = spec["n_requests"], spec["prompt_len"]
            rng = random.Random(spec["seed"])
            engine = LLMEngine.from_engine_args(EngineArgs(
                enable_prefix_caching=False, max_num_seqs=n, max_num_batched_tokens=n * length,
                async_scheduling=False, **kw))
            sp = SamplingParams(max_tokens=1, detokenize=False, ignore_eos=True)
            for i in range(n):
                prompt = [rng.randrange(3, 1000) for _ in range(length)]
                engine.add_request(f"r{i}", TokensPrompt(prompt_token_ids=prompt), sp)
            waves = []
            steps = 0
            while engine.has_unfinished_requests() and steps < 8 * n:
                steps += 1
                done = sum(1 for o in engine.step() if o.finished)
                if done:
                    waves.append(done)
            res["waves"] = waves
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {str(exc)[:800]}"
        traceback.print_exc()
    with open(out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
