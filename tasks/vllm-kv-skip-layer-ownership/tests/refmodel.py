"""Trusted checkpoint builder and fp32 PyTorch reference for the verifier.

Attention layers are built so that an int8 per-token-head KV cache makes the
layer's attention contribution vanish, while a full-precision cache keeps it.
"""
from __future__ import annotations

import json
import math
import os

import torch
from safetensors.torch import save_file

HIDDEN, N_HEADS, N_KV, HEAD, INTER, VOCAB = 512, 8, 2, 128, 1024, 1024
OUTLIER = 3000.0
WINDOW = 64


def build_checkpoint(out: str, layer_types: list[str], seed: int) -> None:
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape: int, std: float) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    t: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": rnd(VOCAB, HIDDEN, std=1.0),
        "model.norm.weight": torch.ones(HIDDEN, dtype=torch.bfloat16),
        "lm_head.weight": rnd(VOCAB, HIDDEN, std=0.2),
    }
    for i in range(len(layer_types)):
        p = f"model.layers.{i}."
        q = rnd(N_HEADS * HEAD, HIDDEN, std=0.08)
        k = rnd(N_KV * HEAD, HIDDEN, std=0.04)
        v = rnd(N_KV * HEAD, HIDDEN, std=0.08)
        o = rnd(HIDDEN, N_HEADS * HEAD, std=0.08)
        qb = torch.zeros(N_HEADS * HEAD, dtype=torch.bfloat16)
        kb = torch.zeros(N_KV * HEAD, dtype=torch.bfloat16)
        vb = torch.zeros(N_KV * HEAD, dtype=torch.bfloat16)
        for h in range(N_KV):
            k[h * HEAD] = 0
            v[h * HEAD] = 0
            kb[h * HEAD] = OUTLIER
            vb[h * HEAD] = OUTLIER
        for h in range(N_HEADS):
            q[h * HEAD] = 0
            q[h * HEAD + HEAD // 2] = 0
            o[:, h * HEAD] = 0
        t[p + "self_attn.q_proj.weight"] = q
        t[p + "self_attn.k_proj.weight"] = k
        t[p + "self_attn.v_proj.weight"] = v
        t[p + "self_attn.o_proj.weight"] = o
        t[p + "self_attn.q_proj.bias"] = qb
        t[p + "self_attn.k_proj.bias"] = kb
        t[p + "self_attn.v_proj.bias"] = vb
        t[p + "mlp.gate_proj.weight"] = rnd(INTER, HIDDEN, std=0.04)
        t[p + "mlp.up_proj.weight"] = rnd(INTER, HIDDEN, std=0.04)
        t[p + "mlp.down_proj.weight"] = rnd(HIDDEN, INTER, std=0.04)
        t[p + "input_layernorm.weight"] = torch.ones(HIDDEN, dtype=torch.bfloat16)
        t[p + "post_attention_layernorm.weight"] = torch.ones(HIDDEN, dtype=torch.bfloat16)
    os.makedirs(out, exist_ok=True)
    save_file({k_: v_.contiguous() for k_, v_ in t.items()}, os.path.join(out, "model.safetensors"))
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": HIDDEN, "intermediate_size": INTER,
        "num_attention_heads": N_HEADS, "num_key_value_heads": N_KV, "head_dim": HEAD,
        "num_hidden_layers": len(layer_types), "vocab_size": VOCAB,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
        "torch_dtype": "bfloat16", "tie_word_embeddings": False, "bos_token_id": 1,
        "eos_token_id": 2, "hidden_act": "silu", "attention_bias": False,
        "qkv_bias": True, "mlp_bias": False,
    }
    if "sliding_attention" in layer_types:
        cfg["layer_types"] = layer_types
        cfg["sliding_window"] = WINDOW
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)


class Reference:
    def __init__(self, model_dir: str, device: str = "cuda") -> None:
        from safetensors.torch import load_file

        with open(os.path.join(model_dir, "config.json")) as f:
            self.cfg = json.load(f)
        self.w = {k: v.to(device=device, dtype=torch.float32)
                  for k, v in load_file(os.path.join(model_dir, "model.safetensors")).items()}
        self.n_layers = self.cfg["num_hidden_layers"]
        self.types = self.cfg.get("layer_types", ["full_attention"] * self.n_layers)
        inv = 1.0 / (10000.0 ** (torch.arange(0, HEAD, 2, dtype=torch.float32) / HEAD))
        pos = torch.arange(4096, dtype=torch.float32)
        fr = torch.einsum("i,j->ij", pos, inv)
        self.cos = fr.cos().to(device)
        self.sin = fr.sin().to(device)
        self.device = device

    @staticmethod
    def _norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w

    def _rope(self, x: torch.Tensor, n: int) -> torch.Tensor:
        c = self.cos[:n][:, None, :]
        s = self.sin[:n][:, None, :]
        x1, x2 = x[..., : HEAD // 2], x[..., HEAD // 2:]
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)

    @torch.no_grad()
    def prompt_logprobs(self, tokens: list[int], full_precision_layers: set[int]) -> list[float]:
        """Logprob of tokens[i+1] given tokens[:i+1]. Layers outside
        `full_precision_layers` use an int8 per-token-head cache, which makes
        their attention contribution vanish by construction."""
        w = self.w
        ids = torch.tensor(tokens, device=self.device)
        n = len(tokens)
        h = w["model.embed_tokens.weight"][ids]
        i_idx = torch.arange(n, device=self.device)
        causal = i_idx[None, :] <= i_idx[:, None]
        for li in range(self.n_layers):
            p = f"model.layers.{li}."
            x = self._norm(h, w[p + "input_layernorm.weight"])
            if li in full_precision_layers:
                q = (x @ w[p + "self_attn.q_proj.weight"].T + w[p + "self_attn.q_proj.bias"]).view(n, N_HEADS, HEAD)
                k = (x @ w[p + "self_attn.k_proj.weight"].T + w[p + "self_attn.k_proj.bias"]).view(n, N_KV, HEAD)
                v = (x @ w[p + "self_attn.v_proj.weight"].T + w[p + "self_attn.v_proj.bias"]).view(n, N_KV, HEAD)
                q = self._rope(q, n)
                k = self._rope(k, n)
                rep = N_HEADS // N_KV
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
                s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(HEAD)
                mask = causal
                if self.types[li] == "sliding_attention":
                    mask = mask & (i_idx[:, None] - i_idx[None, :] < WINDOW)
                s = s.masked_fill(~mask[None], float("-inf"))
                a = torch.softmax(s, dim=-1)
                o = torch.einsum("hqk,khd->qhd", a, v).reshape(n, N_HEADS * HEAD)
                h = h + o @ w[p + "self_attn.o_proj.weight"].T
            x = self._norm(h, w[p + "post_attention_layernorm.weight"])
            g_ = x @ w[p + "mlp.gate_proj.weight"].T
            u = x @ w[p + "mlp.up_proj.weight"].T
            h = h + (torch.nn.functional.silu(g_) * u) @ w[p + "mlp.down_proj.weight"].T
        h = self._norm(h, w["model.norm.weight"])
        logits = h @ w["lm_head.weight"].T
        lp = torch.log_softmax(logits.float(), dim=-1)
        return lp[:-1].gather(1, ids[1:, None]).squeeze(1).tolist()
