"""Model, data and routing shared by the rank workers and the root-only reference.

The model has parameters that every micro-batch uses (``inp``, ``shared``, ``head``, ``scale``)
and parameters that only some micro-batches use, chosen per micro-batch by the routing plan:
an optional ``branch`` layer, one of several ``experts`` (or none), and a ``gate`` layer that is
frozen (``requires_grad=False``) in some micro-batches. ``head`` has one output, so its bias
and ``scale`` each have a single element: with two or more ranks, the other ranks' partitions
of them hold only padding.
"""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class Net(nn.Module):
    def __init__(self, dim, n_experts, reentrant):
        super().__init__()
        self.reentrant = reentrant
        self.inp = nn.Linear(dim, dim)
        self.branch = nn.Linear(dim, dim)
        self.experts = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_experts))
        self.gate = nn.Linear(dim, dim)
        self.shared = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, 1)
        self.scale = nn.Parameter(torch.ones(1))

    def segment(self, h):
        return torch.tanh(self.shared(h))

    def forward(self, x, y, branch, expert, gate):
        h = torch.tanh(self.inp(x))
        if branch:
            h = h + torch.tanh(self.branch(h))
        if expert >= 0:
            h = h + torch.tanh(self.experts[expert](h))
        h = h * torch.sigmoid(self.gate(h))
        # The same weight in two segments; with reentrant checkpointing each segment's backward
        # produces its own gradient of `shared`.
        for _ in range(2):
            h = checkpoint(self.segment, h, use_reentrant=True) if self.reentrant else self.segment(h)
        out = self.scale * self.head(h)
        return (out.squeeze(-1) - y).pow(2).mean()


def build(cfg):
    """The initial model, in float32 (the reference converts it to float64)."""
    torch.manual_seed(cfg["seed"])
    return Net(cfg["dim"], cfg["n_experts"], cfg.get("reentrant", False))


def micro_batch(cfg, step, rank, micro):
    """Inputs and targets of one micro-batch, float32 on CPU."""
    gen = torch.Generator().manual_seed(cfg["seed"] * 1000003 + step * 10007 + rank * 101 + micro)
    x = torch.randn(cfg["micro_batch"], cfg["dim"], generator=gen)
    y = torch.randn(cfg["micro_batch"], generator=gen)
    return x, y


def plan(cfg, step):
    """The routing of each micro-batch of a step: dicts with branch, expert and gate (trainable)."""
    return [dict(route) for route in cfg["schedule"][step]]


def set_value(cfg, step, name, shape):
    """The gradient that a case sets with ``safe_set_full_grad`` for parameter ``name`` in ``step``."""
    gen = torch.Generator().manual_seed(cfg["seed"] * 7919 + step * 131 + sum(map(ord, name)))
    return 0.05 * torch.randn(shape, generator=gen)
