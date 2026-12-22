"""Model, data and optimizer construction shared by the rank workers and the root reference.

Nothing here imports torchao at module level: ``make_optimizer`` imports the PARQ package that is
first on ``sys.path`` (the candidate snapshot in the workers, a pristine base-commit copy in the
root reference). The dense forward/backward is plain torch and runs identically in both.
"""

import torch

WEIGHTS = ("w1", "w2", "w3")
BIASES = ("b1", "b2", "b3")


def shapes(cfg):
    """Each weight has its own row count (``rows``) and column count (``cols``)."""
    out = {}
    for i, (rows, cols) in enumerate(zip(cfg["rows"], cfg["cols"]), start=1):
        out[f"w{i}"] = (rows, cols)
        out[f"b{i}"] = (rows,)
    return out


def _generator(cfg, salt):
    return torch.Generator().manual_seed(cfg["seed"] * 7919 + salt)


def initial_params(cfg, dtype):
    gen = _generator(cfg, 1)
    params = {}
    for name, shape in shapes(cfg).items():
        fan_in = shape[-1] if len(shape) == 2 else shape[0]
        params[name] = (torch.randn(shape, generator=gen, dtype=torch.float64) / fan_in**0.5).to(dtype)
    return params


def _adapters(cfg, dtype, device):
    """Frozen projections that connect each layer's rows to the next layer's columns."""
    gen = _generator(cfg, 2)
    (r1, r2, _), (_, c2, c3) = cfg["rows"], cfg["cols"]
    p1 = torch.randn(r1, c2, generator=gen, dtype=torch.float64) / r1**0.5
    p2 = torch.randn(r2, c3, generator=gen, dtype=torch.float64) / r2**0.5
    return p1.to(dtype).to(device), p2.to(dtype).to(device)


def batch(cfg, step, dtype, device):
    gen = _generator(cfg, 104729 * (step + 1))
    x = torch.randn(cfg["batch"], cfg["cols"][0], generator=gen, dtype=torch.float64).to(dtype)
    y = torch.randn(cfg["batch"], cfg["rows"][2], generator=gen, dtype=torch.float64).to(dtype)
    return x.to(device), y.to(device)


def dense_grads(full, cfg, step):
    """Gradients of the training loss at full (unsharded) parameter values."""
    leaves = {name: t.detach().clone().requires_grad_(True) for name, t in full.items()}
    any_param = next(iter(leaves.values()))
    x, y = batch(cfg, step, any_param.dtype, any_param.device)
    p1, p2 = _adapters(cfg, any_param.dtype, any_param.device)
    h = torch.tanh(x @ leaves["w1"].T + leaves["b1"])
    h = torch.tanh((h @ p1) @ leaves["w2"].T + leaves["b2"])
    pred = (h @ p2) @ leaves["w3"].T + leaves["b3"]
    loss = ((pred - y) ** 2).mean()
    names = list(leaves)
    grads = torch.autograd.grad(loss, [leaves[n] for n in names])
    return {name: g.detach() for name, g in zip(names, grads)}


def make_optimizer(params, cfg):
    """QuantOptimizer over the weights in two quantized groups plus an unquantized bias group."""
    from torchao.prototype.parq.optim import ProxPARQ, QuantOptimizer
    from torchao.prototype.parq.quant import MaxUnifQuantizer, UnifQuantizer, UnifTorchaoQuantizer

    groups = [
        {"params": [params["w1"], params["w3"]], "quant_bits": cfg["bits"][0]},
        {"params": [params["w2"]], "quant_bits": cfg["bits"][1]},
        {"params": [params[n] for n in BIASES]},
    ]
    for group, block in zip(groups[:2], cfg["blocks"]):
        if block is not None:
            group["quant_block_size"] = block
    if cfg["base"] == "adamw":
        base = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=0.01, foreach=cfg["foreach"])
    else:
        base = torch.optim.SGD(groups, lr=cfg["lr"], momentum=0.9, foreach=cfg["foreach"])
    quantizer = {
        "unif": UnifQuantizer,
        "maxunif": MaxUnifQuantizer,
        "torchao": UnifTorchaoQuantizer,
    }[cfg["quantizer"]]()
    return QuantOptimizer(
        base,
        quantizer,
        ProxPARQ(anneal_start=cfg["warmup"], anneal_end=cfg["anneal_end"], steepness=cfg["steepness"]),
        warmup_steps=cfg["warmup"],
        quant_period=cfg["period"],
        quant_per_channel=True,
    )
