"""Uninterrupted single-process reference run. Root-only: the rank workers never receive it.

It trains the same model with plain (non-distributed) tensors for all steps in one process, using
the PARQ optimizer from a pristine, root-owned copy of torchao at the task's base commit, whose
single-process path is the behaviour every sharded and resumed run must reproduce.
"""

import torch

from parq_models import dense_grads, initial_params, make_optimizer


def reference(cfg, dtype, device):
    params = {
        name: torch.nn.Parameter(t.to(device)) for name, t in initial_params(cfg, dtype).items()
    }
    optimizer = make_optimizer(params, cfg)
    history = []
    for step in range(cfg["steps"]):
        grads = dense_grads({name: p.detach() for name, p in params.items()}, cfg, step)
        for name, p in params.items():
            p.grad = grads[name]
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        history.append({name: p.detach().cpu().clone() for name, p in params.items()})
    return history
