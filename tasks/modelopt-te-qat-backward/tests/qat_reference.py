"""Root-only float64 reference for a quantized TE LayerNormLinear (never imports ModelOpt or TE).

norm -> input quantizer -> linear(weight quantizer(weight)) + bias, where a quantizer applies its
pre-quant scale, then its normalized (Sylvester) Hadamard rotation over the last dimension (in
blocks when a block size is given), then fake quantization if enabled, then the rotation again in
``rotate_back`` mode. Fake quantization is symmetric narrow-range integer QDQ with the given amax,
and its gradient is the straight-through identity. Rows in ``rows`` skip QDQ but keep the
transforms. A tensor-parallel case is the sum of its ranks' column shards on the shared norm.
"""

import torch

F64 = torch.float64


def hadamard(n):
    h = torch.ones(1, 1, dtype=F64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    assert h.shape[0] == n, n
    return h / n**0.5


def rotation_block(dim, block_size):
    if block_size is None:
        block_size = dim & (-dim)
    assert dim % block_size == 0
    return block_size


def rotate(t, block_size):
    dim = t.shape[-1]
    block = rotation_block(dim, block_size)
    h = hadamard(block)
    return (t.reshape(*t.shape[:-1], dim // block, block) @ h).reshape(t.shape)


def transform(t, spec, tensors):
    if spec.get("pqs"):
        t = t * tensors["pqs"].to(F64)
    if spec.get("rotate"):
        t = rotate(t, spec["rotate"].get("block_size"))
    return t


def qdq(t, num_bits, amax):
    bound = 2.0 ** (num_bits - 1) - 1.0
    scale = bound / amax.to(F64)
    return torch.clamp(torch.round(t * scale), -bound, bound) / scale


def quantize(t, spec, tensors):
    t = transform(t, spec, tensors)
    if spec["enable"]:
        t = t + (qdq(t.detach(), spec["num_bits"], tensors["amax"]) - t).detach()
    if spec.get("rotate") and spec["rotate"]["mode"] == "rotate_back":
        t = rotate(t, spec["rotate"].get("block_size"))
    return t


def without_qdq(t, spec, tensors):
    t = transform(t, spec, tensors)
    if spec.get("rotate") and spec["rotate"]["mode"] == "rotate_back":
        t = rotate(t, spec["rotate"].get("block_size"))
    return t


def norm(x, gamma, beta, eps, normalization):
    if normalization == "RMSNorm":
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * gamma + beta


def rank_forward(ln, weight, bias, rank_spec, rank_tensors, rows):
    qx = quantize(ln, rank_spec["input"], rank_tensors["input"])
    qw = quantize(weight, rank_spec["weight"], rank_tensors["weight"])
    y = qx @ qw.t() + bias
    if rows is not None:
        start, stop = rows
        xr = without_qdq(ln, rank_spec["input"], rank_tensors["input"])
        wr = without_qdq(weight[start:stop], rank_spec["weight"], rank_tensors["weight"])
        y = torch.cat((y[:, :start], xr @ wr.t() + bias[start:stop], y[:, stop:]), -1)
    return y


def input_activation_max(case, tensors, rank):
    """Largest |transformed norm output| over the microbatches, for choosing a non-clipping amax."""
    spec = case["ranks"][rank]["input"]
    t = tensors["ranks"][rank]["input"]
    peak = 0.0
    with torch.no_grad():
        for x in tensors["x"]:
            ln = norm(x.to(F64), tensors["gamma"].to(F64), tensors["beta"].to(F64), case["eps"], case["normalization"])
            peak = max(peak, transform(ln, spec, t).abs().max().item())
    return peak


def weight_row_max(case, tensors, rank):
    spec = case["ranks"][rank]["weight"]
    t = tensors["ranks"][rank]["weight"]
    with torch.no_grad():
        return transform(shard(tensors["weight"], case, rank).to(F64), spec, t).abs().amax(-1, keepdim=True)


def shard(t, case, rank):
    n = t.shape[0] // case["world"]
    return t[rank * n : (rank + 1) * n]


def reference(case, tensors):
    """Forward outputs and gradients, in float64, for every microbatch (gradients accumulate)."""
    world = case["world"]
    gamma = tensors["gamma"].to(F64).requires_grad_()
    beta = tensors["beta"].to(F64).requires_grad_()
    weights = [shard(tensors["weight"], case, r).to(F64).requires_grad_() for r in range(world)]
    biases = [shard(tensors["bias"], case, r).to(F64).requires_grad_() for r in range(world)]
    rows = case.get("rows")
    ys, dxs = [], []
    for mb, x in enumerate(tensors["x"]):
        x = x.to(F64).requires_grad_()
        ln = norm(x, gamma, beta, case["eps"], case["normalization"])
        loss = 0.0
        outs = []
        for r in range(world):
            y = rank_forward(ln, weights[r], biases[r], case["ranks"][r], tensors["ranks"][r], rows)
            outs.append(y.detach())
            loss = loss + (y * tensors["dy"][mb][r].to(F64)).sum()
        loss.backward()
        ys.append(outs)
        dxs.append(x.grad.detach())
    return {
        "y": ys,
        "dx": dxs,
        "weight": [w.grad.detach() for w in weights],
        "bias": [b.grad.detach() for b in biases],
        "layer_norm_weight": gamma.grad.detach(),
        "layer_norm_bias": beta.grad.detach() if case["normalization"] == "LayerNorm" else None,
    }
