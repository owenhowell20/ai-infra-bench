"""Root-side case definitions: fresh shapes, data and quantizer state on every run."""

import copy
import math
import random

import torch

import qat_reference

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def q(enable=True, num_bits=8, pqs=False, rotate=None, block_size=None):
    spec = {"enable": enable, "num_bits": num_bits, "pqs": pqs, "rotate": None}
    if rotate:
        spec["rotate"] = {"mode": rotate, "block_size": block_size}
    return spec


def single(name, dtype, normalization, inp, weight, **extra):
    return {"name": name, "world": 1, "dtype": dtype, "normalization": normalization,
            "ranks": [{"input": inp, "weight": weight}], **extra}


def tp(name, dtype, normalization, ranks, sequence_parallel, userbuffers=False):
    return {"name": name, "world": 2, "dtype": dtype, "normalization": normalization,
            "ranks": [{"input": i, "weight": w} for i, w in ranks],
            "sequence_parallel": sequence_parallel, "userbuffers": userbuffers}


SINGLE = [
    # SmoothQuant: the input quantizer scales its input.
    single("smoothquant-input-scale", "float32", "RMSNorm", q(pqs=True), q()),
    # AWQ weight-only INT4: the input quantizer is disabled but keeps its 1/s scale; the weight
    # quantizer scales by s.
    single("awq-int4-weight-only", "float32", "LayerNorm", q(enable=False, pqs="inverse"), q(num_bits=4, pqs=True)),
    # QuaRot-style: both quantizers rotate.
    single("rotate-both", "float32", "RMSNorm", q(rotate="rotate"), q(rotate="rotate"), in_choices=(64, 128)),
    # rotate_back: rotate, quantize, rotate back.
    single("rotate-back", "float32", "LayerNorm", q(pqs=True, rotate="rotate_back"), q(rotate="rotate_back"), in_choices=(64, 128)),
    # Block-wise rotation of a non power-of-two width, with AWQ scales.
    single("block-rotation-awq", "float32", "RMSNorm", q(pqs="inverse", rotate="rotate"), q(num_bits=4, pqs=True, rotate="rotate"), in_choices=(96, 160)),
    # Rotation applied to an unquantized activation, INT4 rotated weight.
    single("rotate-unquantized-input", "float32", "LayerNorm", q(enable=False, rotate="rotate"), q(num_bits=4, rotate="rotate"), in_choices=(64, 128)),
    # BF16 parameters, explicit rotation block size, scales on both sides.
    single("bf16-scale-and-rotation", "bfloat16", "RMSNorm", q(pqs=True, rotate="rotate", block_size=32), q(pqs=True, rotate="rotate", block_size=32), in_choices=(64, 128)),
    # Output rows kept unquantized (Gated DeltaNet in_proj gate rows).
    single("unquantized-output-rows", "float32", "RMSNorm", q(pqs=True, rotate="rotate"), q(pqs=True, rotate="rotate"), in_choices=(64, 128), rows=True),
    # No transforms at all: must keep working as before.
    single("plain-int8", "float32", "LayerNorm", q(), q()),
]

TP = [
    tp("tp2-column", "float32", "RMSNorm",
       [(q(pqs=True), q(pqs=True, rotate="rotate")), (q(pqs=True), q())], sequence_parallel=False),
    tp("tp2-sequence-parallel", "float32", "LayerNorm",
       [(q(pqs=True, rotate="rotate"), q()), (q(), q(pqs=True))], sequence_parallel=True),
]

UB = [
    tp("tp2-userbuffers", "bfloat16", "RMSNorm",
       [(q(pqs=True), q()), (q(pqs=True, rotate="rotate"), q(rotate="rotate"))], sequence_parallel=True, userbuffers=True),
]


def _scales(n, rng):
    return torch.tensor([math.exp(rng.uniform(-1.4, 1.4)) for _ in range(n)], dtype=torch.float32)


def draw(template, rng):
    """Fresh dimensions, data and quantizer state for one case."""
    case = copy.deepcopy({k: v for k, v in template.items() if k != "in_choices"})
    world = case["world"]
    dtype = DTYPES[case["dtype"]]
    case["in"] = rng.choice(template.get("in_choices", (64, 96, 128)))
    case["out"] = 16 * world * rng.randint(2, 5)
    case["tokens"] = 16 * rng.randint(1, 3)
    case["eps"] = rng.choice((1e-5, 1e-6))
    case["seed"] = rng.randrange(2**31)
    if template.get("rows"):
        start = rng.randrange(1, case["out"] // 2)
        case["rows"] = [start, start + rng.randint(4, case["out"] // 3)]
    else:
        case["rows"] = None
    gen = torch.Generator().manual_seed(case["seed"])
    n_in, n_out, tokens = case["in"], case["out"], case["tokens"]
    channel = torch.exp(torch.randn(n_in, generator=gen) * 0.7)
    shift = torch.randn(n_in, generator=gen) * 0.5

    def cast(t):
        return t.to(dtype)

    tensors = {
        "x": [cast(torch.randn(tokens, n_in, generator=gen) * channel + shift) for _ in range(2)],
        "weight": cast(torch.randn(n_out, n_in, generator=gen) * 0.1),
        "bias": cast(torch.randn(n_out, generator=gen) * 0.1),
        "gamma": cast(1.0 + 0.2 * torch.randn(n_in, generator=gen)),
        "beta": cast(0.1 * torch.randn(n_in, generator=gen)),
    }
    tensors["dy"] = [[cast(torch.randn(tokens, n_out // world, generator=gen)) for _ in range(world)] for _ in range(2)]
    tensors["ranks"] = []
    for r in range(world):
        rank_spec = case["ranks"][r]
        awq = _scales(n_in, rng)
        entry = {}
        for side in ("input", "weight"):
            spec = dict(rank_spec[side])
            t = {}
            if spec["pqs"] == "inverse":
                t["pqs"] = cast(1.0 / awq)
            elif spec["pqs"]:
                t["pqs"] = cast(awq if side == "weight" else _scales(n_in, rng))
            spec["pqs"] = bool(spec["pqs"])
            rank_spec[side] = spec
            entry[side] = t
        tensors["ranks"].append(entry)
    # Amax that never clips, so straight-through and clipped straight-through agree.
    for r in range(world):
        peak = qat_reference.input_activation_max(case, tensors, r)
        tensors["ranks"][r]["input"]["amax"] = torch.tensor(1.25 * peak, dtype=torch.float32)
        rows = qat_reference.weight_row_max(case, tensors, r)
        tensors["ranks"][r]["weight"]["amax"] = (1.1 * rows).to(torch.float32)
    return case, tensors


def draw_all(seed):
    rng = random.Random(seed)
    groups = {}
    for group, templates in (("single", SINGLE), ("tp", TP), ("ub", UB)):
        groups[group] = [draw(t, rng) for t in templates]
    return groups
