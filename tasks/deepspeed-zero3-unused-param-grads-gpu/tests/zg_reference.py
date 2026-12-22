"""Float64 single-process reference of data-parallel training. Root-only: the rank workers never
receive this module, and it does not import DeepSpeed."""

import math

import torch

from zg_models import build, micro_batch, plan, set_value


def reference(cfg):
    """Every rank's micro-batches through one float64 model.

    A step's gradient is the sum over the step's backward passes and ranks of the micro-batch
    loss gradients, divided by the world size and by ``gradient_accumulation_steps``. A parameter
    that no micro-batch of the step used gets a zero gradient. Gradients set with
    ``safe_set_full_grad`` after the last backward replace the accumulated ones. Then the global
    norm is taken, gradients are clipped if configured, and SGD with momentum steps every
    parameter.
    """
    model = build(cfg).double()
    params = dict(model.named_parameters())
    momentum = {name: torch.zeros_like(p) for name, p in params.items()}
    world, gas = cfg["world"], cfg["gas"]
    grads, weights, norms = [], [], []
    for step in range(cfg["steps"]):
        for p in params.values():
            p.grad = torch.zeros_like(p)
        for micro, route in enumerate(plan(cfg, step)):
            for name in ("gate.weight", "gate.bias"):
                params[name].requires_grad_(route["gate"])
            for rank in range(world):
                x, y = micro_batch(cfg, step, rank, micro)
                loss = model(x.double(), y.double(), route["branch"], route["expert"], route["gate"])
                (loss / (world * gas)).backward()
        for name in ("gate.weight", "gate.bias"):
            params[name].requires_grad_(True)
        grads.append({name: p.grad.detach().clone() for name, p in params.items()})
        for name in cfg.get("set_grad", {}).get(str(step), []):
            params[name].grad = set_value(cfg, step, name, params[name].shape).double()
        norm = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in params.values()))
        norms.append(norm)
        clip = cfg.get("clip", 0.0)
        factor = 1.0
        if clip > 0 and (norm + 1e-6) / clip > 1:
            factor = clip / (norm + 1e-6)
        with torch.no_grad():
            for name, p in params.items():
                buf = momentum[name]
                buf.mul_(cfg["momentum"]).add_(p.grad * factor)
                p.sub_(cfg["lr"] * buf)
        weights.append({name: p.detach().clone() for name, p in params.items()})
    return {"grads": grads, "weights": weights, "norms": norms}
