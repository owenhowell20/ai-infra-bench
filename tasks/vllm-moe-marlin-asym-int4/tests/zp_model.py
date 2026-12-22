"""Root-only: synthetic Qwen3-MoE checkpoints in compressed-tensors format and their float32 reference.

Every expert projection (gate_proj, up_proj, down_proj) is stored the way compressed-tensors'
pack-quantized compressor writes an int4 group-quantized Linear: ``weight_packed`` (int32, eight
4-bit values per word along the input dimension), ``weight_scale`` (one scale per output row and
group), ``weight_shape`` and, for asymmetric schemes, ``weight_zero_point`` (int32, packed along
the output dimension). Packing uses compressed-tensors' own ``pack_to_int32``; the stored values
are unsigned nibbles, so a weight dequantizes to ``(q - zero_point) * scale`` (symmetric schemes
use the implicit zero point 8). Attention, router, norms, embeddings and lm_head stay unquantized.

The reference is the Hugging Face ``Qwen3MoeForCausalLM`` in float32 with the dequantized
weights, evaluated on CPU. The grading process imports torch, transformers, safetensors and
compressed-tensors from the root-owned site-packages only.
"""

import json
import os

import numpy as np
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors.torch import save_file

VOCAB = 512
HEAD_DIM = 64
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def draw_spec(rng, *, symmetric, group_size, dtype, tp, seed):
    """A random small Qwen3-MoE shape that vLLM's Marlin MoE path accepts at this TP size."""
    hidden = int(rng.choice([256, 384, 512]))
    # Each rank keeps at least two quantization groups along the expert intermediate dimension. With a
    # single group per rank (group_size == K per rank), upstream Marlin MoE is inaccurate even for
    # symmetric checkpoints, so that edge case is out of scope.
    unit = max(64, group_size)
    choices = [n for n in (512, 768, 1024) if (n // tp) % unit == 0 and (n // tp) // unit >= 2]
    inter = int(rng.choice(choices))
    experts = int(rng.choice([e for e in (4, 6, 8) if e >= tp]))
    return {
        "seed": int(seed),
        "symmetric": bool(symmetric),
        "group_size": int(group_size),
        "dtype": dtype,
        "tp": int(tp),
        "hidden": hidden,
        "moe_intermediate": inter,
        "experts": experts,
        "top_k": 2,
        "heads": 4,
        "kv_heads": 2,
        "vocab": VOCAB,
    }


def _hf_config(spec):
    from transformers import Qwen3MoeConfig

    return Qwen3MoeConfig(
        vocab_size=spec["vocab"],
        hidden_size=spec["hidden"],
        intermediate_size=spec["moe_intermediate"],
        moe_intermediate_size=spec["moe_intermediate"],
        num_hidden_layers=1,
        num_attention_heads=spec["heads"],
        num_key_value_heads=spec["kv_heads"],
        head_dim=HEAD_DIM,
        num_experts=spec["experts"],
        num_experts_per_tok=spec["top_k"],
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        hidden_act="silu",
        architectures=["Qwen3MoeForCausalLM"],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


def _quantization_config(spec):
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "ignore": ["lm_head", "re:.*self_attn.*", "re:.*mlp\\.gate$"],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": spec["symmetric"],
                    "strategy": "group",
                    "group_size": spec["group_size"],
                    "dynamic": False,
                    "actorder": None,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "block_structure": None,
                },
            }
        },
    }


def _tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {f"t{i}": i for i in range(VOCAB)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t3"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="t3", pad_token="t0", bos_token="t1", eos_token="t2"
    )
    fast.save_pretrained(path)


def _quantize_projection(gen, n, k, spec, dtype):
    """Random int4 codes, zero points and scales for one [n, k] projection."""
    gs = spec["group_size"]
    groups = k // gs
    q = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.int16)
    if spec["symmetric"]:
        zp = torch.full((n, groups), 8, dtype=torch.int16)
    else:
        zp = torch.randint(0, 16, (n, groups), generator=gen, dtype=torch.int16)
    # Weight entries end up with a standard deviation of roughly 1/sqrt(k).
    base = 1.0 / (6.0 * k**0.5)
    scale = (base * (0.5 + torch.rand((n, groups), generator=gen))).to(dtype)
    deq = (q - zp.repeat_interleave(gs, dim=1)).to(torch.float32) * scale.to(torch.float32).repeat_interleave(
        gs, dim=1
    )
    tensors = {
        "weight_packed": pack_to_int32((q - 8).to(torch.int8), 4, packed_dim=1).contiguous(),
        "weight_scale": scale.contiguous(),
        "weight_shape": torch.tensor([n, k], dtype=torch.int32),
    }
    if not spec["symmetric"]:
        tensors["weight_zero_point"] = pack_to_int32((zp - 8).to(torch.int8), 4, packed_dim=0).contiguous()
    return tensors, deq


def build(spec, out_dir):
    """Writes the quantized checkpoint to out_dir and returns the float32 dequantized state."""
    dtype = DTYPES[spec["dtype"]]
    gen = torch.Generator().manual_seed(spec["seed"])
    h, inter, e = spec["hidden"], spec["moe_intermediate"], spec["experts"]
    nq, nkv = spec["heads"] * HEAD_DIM, spec["kv_heads"] * HEAD_DIM

    def randn(*shape, std=1.0, mean=0.0):
        return (mean + std * torch.randn(*shape, generator=gen)).to(dtype)

    stored = {
        "model.embed_tokens.weight": randn(spec["vocab"], h),
        "model.norm.weight": randn(h, std=0.1, mean=1.0),
        "lm_head.weight": randn(spec["vocab"], h, std=2.0 / h**0.5),
    }
    p = "model.layers.0."
    stored.update(
        {
            p + "input_layernorm.weight": randn(h, std=0.1, mean=1.0),
            p + "post_attention_layernorm.weight": randn(h, std=0.1, mean=1.0),
            p + "self_attn.q_proj.weight": randn(nq, h, std=1.0 / h**0.5),
            p + "self_attn.k_proj.weight": randn(nkv, h, std=1.0 / h**0.5),
            p + "self_attn.v_proj.weight": randn(nkv, h, std=1.0 / h**0.5),
            p + "self_attn.o_proj.weight": randn(h, nq, std=0.5 / nq**0.5),
            p + "self_attn.q_norm.weight": randn(HEAD_DIM, std=0.1, mean=1.0),
            p + "self_attn.k_norm.weight": randn(HEAD_DIM, std=0.1, mean=1.0),
            p + "mlp.gate.weight": randn(e, h, std=3.0 / h**0.5),
        }
    )
    reference = {name: t.to(torch.float32) for name, t in stored.items()}
    for x in range(e):
        for proj, (n, k) in (("gate_proj", (inter, h)), ("up_proj", (inter, h)), ("down_proj", (h, inter))):
            name = f"{p}mlp.experts.{x}.{proj}"
            tensors, deq = _quantize_projection(gen, n, k, spec, dtype)
            for key, t in tensors.items():
                stored[f"{name}.{key}"] = t
            reference[f"{name}.weight"] = deq

    os.makedirs(out_dir, exist_ok=True)
    save_file(stored, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    config = _hf_config(spec).to_dict()
    config["dtype"] = spec["dtype"]
    config["torch_dtype"] = spec["dtype"]
    config["quantization_config"] = _quantization_config(spec)
    with open(os.path.join(out_dir, "config.json"), "w") as stream:
        json.dump(config, stream, indent=2)
    _tokenizer(out_dir)
    return reference


def reference_model(spec, reference):
    """The float32 Hugging Face model holding the dequantized weights."""
    from transformers import Qwen3MoeForCausalLM

    config = _hf_config(spec)
    config._attn_implementation = "eager"
    model = Qwen3MoeForCausalLM(config).to(torch.float32).eval()
    p = "model.layers.0."
    state = {}
    for name, value in reference.items():
        if ".mlp.experts." not in name:
            state[name] = value
    gate_up, down = [], []
    for x in range(spec["experts"]):
        g = reference[f"{p}mlp.experts.{x}.gate_proj.weight"]
        u = reference[f"{p}mlp.experts.{x}.up_proj.weight"]
        gate_up.append(torch.cat([g, u], dim=0))
        down.append(reference[f"{p}mlp.experts.{x}.down_proj.weight"])
    state[p + "mlp.experts.gate_up_proj"] = torch.stack(gate_up)
    state[p + "mlp.experts.down_proj"] = torch.stack(down)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not m.endswith("rotary_emb.inv_freq")]
    if missing or unexpected:
        raise RuntimeError(f"reference weights do not fit: missing={missing} unexpected={unexpected}")
    return model


@torch.no_grad()
def reference_outputs(model, prompts, top_k):
    """Per prompt: float32 logits [len, vocab] and the routing margin of every position.

    The margin is the gap between the k-th and (k+1)-th largest router logit; positions with a
    tiny margin can legitimately route differently under half-precision rounding.
    """
    results = []
    for ids in prompts:
        out = model(input_ids=torch.tensor([ids]), output_router_logits=True, use_cache=False)
        logits = out.logits[0].to(torch.float32)
        router = out.router_logits[0].reshape(len(ids), -1).to(torch.float32)
        top = torch.topk(router, top_k + 1, dim=-1).values
        margin = top[:, top_k - 1] - top[:, top_k]
        results.append((logits.numpy(), margin.numpy()))
    return results


def draw_prompts(rng, count=4):
    prompts = []
    for _ in range(count):
        length = int(rng.integers(24, 65))
        prompts.append([int(t) for t in rng.integers(4, VOCAB, size=length)])
    return prompts


def centered(x):
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=-1, keepdims=True)
