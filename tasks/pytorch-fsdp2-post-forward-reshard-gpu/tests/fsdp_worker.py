"""FSDP2 worker for the post-forward reshard grader (runs under torchrun as nobody).

Usage: fsdp_worker.py INPUT_DIR OUT_DIR GROUP

Each rank runs the scenarios of one group, with model weights and batches taken
from the trusted inputs, and saves raw observations (losses, gathered parameters,
memory deltas, collective metadata, errors) to OUT_DIR/rank<r>.pt after every
scenario. The trusted grader compares them with float64 references.
"""

import copy
import json
import os
import sys
import threading
import time
import traceback

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

INPUT_DIR, OUT_DIR, GROUP = sys.argv[1], sys.argv[2], sys.argv[3]
RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
DEV = torch.device("cuda", torch.cuda.current_device())
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard  # noqa: E402
from torch.distributed.tensor import DTensor, Shard  # noqa: E402

PLAN = json.load(open(os.path.join(INPUT_DIR, "plan.json")))
INPUTS = torch.load(os.path.join(INPUT_DIR, "inputs.pt"), weights_only=True)
OBS = {"rank": RANK, "world": WORLD, "group": GROUP, "scenarios": {}}
MIB = float(2**20)


def save():
    path = os.path.join(OUT_DIR, f"rank{RANK}.pt")
    tmp = path + ".tmp"
    torch.save(OBS, tmp)
    os.replace(tmp, path)


def watchdog(seconds):
    def run():
        time.sleep(seconds)
        OBS["watchdog"] = f"rank {RANK} timed out after {seconds}s"
        save()
        os._exit(7)

    threading.Thread(target=run, daemon=True).start()


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(x)))


class Net(nn.Module):
    def __init__(self, d, h, n, out):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(n)])
        self.head = nn.Linear(d, out, bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class Branchy(nn.Module):
    """lin1 runs in forward but its output never reaches the loss."""

    def __init__(self, d):
        super().__init__()
        self.lin0, self.lin1, self.lin2 = (nn.Linear(d, d) for _ in range(3))
        self.side = None

    def forward(self, x):
        y = self.lin0(x)
        self.side = self.lin1(y).detach()
        return self.lin2(F.gelu(y))


def build(spec):
    kind = spec["kind"]
    if kind == "net":
        model = Net(spec["d"], spec["h"], spec["n"], spec["out"])
    elif kind == "branchy":
        model = Branchy(spec["d"])
    elif kind == "seq":
        model = nn.Sequential(*[nn.Linear(a, b, bias=False) for a, b in spec["dims"]])
    else:
        raise ValueError(kind)
    weights = INPUTS[spec["weights"]]
    with torch.no_grad():
        model.load_state_dict({k: v.to(torch.float32) for k, v in weights.items()})
    return model.to(DEV)


def mp_policy(name):
    if name == "bf16":
        return MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    return MixedPrecisionPolicy()


def placement_fn(name):
    if name == "shard1":
        return lambda p: Shard(1) if p.ndim == 2 else None
    return None


def shard(model, spec, reshard):
    """Apply fully_shard per the spec's layout, with ``reshard`` for non-root groups."""
    mp = mp_policy(spec.get("mp", "fp32"))
    fn = placement_fn(spec.get("placement", "default"))
    kw = dict(reshard_after_forward=reshard, mp_policy=mp)
    if fn is not None:
        kw["shard_placement_fn"] = fn
    if spec["kind"] == "net":
        for block in model.blocks:
            fully_shard(block, **kw)
        fully_shard(model.head, **kw)
        fully_shard(model, mp_policy=mp)
    elif spec["kind"] == "branchy":
        for lin in (model.lin0, model.lin1, model.lin2):
            fully_shard(lin, **kw)
        fully_shard(model, mp_policy=mp)
    elif spec["kind"] == "seq":
        for layer in model:
            fully_shard(layer, **kw)
        fully_shard(model, reshard_after_forward=True, mp_policy=mp)
    return model


def fsdp_modules(model):
    from torch.distributed.fsdp import FSDPModule

    return [m for m in model.modules() if isinstance(m, FSDPModule)]


def full_params(model):
    out = {}
    for name, p in model.named_parameters():
        t = p.full_tensor() if isinstance(p, DTensor) else p
        out[name] = t.detach().to(torch.float32).cpu()
    return out


def batch(key, step, micro=0):
    x = INPUTS[f"{key}.x"][step, micro, RANK].to(DEV)
    y = INPUTS[f"{key}.y"][step, micro, RANK].to(DEV)
    return x, y


def loss_fn(out, y):
    return ((out.float() - y) ** 2).mean()


def record(name, fn):
    entry = {"ok": False}
    OBS["scenarios"][name] = entry
    try:
        fn(entry)
        torch.cuda.synchronize()
        entry["ok"] = True
    except Exception as exc:
        entry["error_type"] = type(exc).__name__
        entry["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        entry["traceback"] = traceback.format_exc()[-4000:]
    save()
    # Every rank finishes the scenario before the next one starts.
    dist.barrier()
    torch.cuda.synchronize()


def collectives(prof):
    """(name, group size, in nelems, out nelems, ts) of every traced collective call."""
    found = []
    path = os.path.join(OUT_DIR, f".trace{RANK}.json")
    prof.export_chrome_trace(path)
    with open(path) as fh:
        events = json.load(fh).get("traceEvents", [])
    os.unlink(path)
    for e in events:
        a = e.get("args") or {}
        if e.get("cat") != "cpu_op" or "Collective name" not in a:
            continue
        found.append((str(a.get("Collective name")), int(a.get("Group size", -1)),
                      int(a.get("In msg nelems", -1)), int(a.get("Out msg nelems", -1)),
                      float(e.get("ts", 0.0))))
    found.sort(key=lambda t: t[4])
    return [list(t[:4]) for t in found]


def profiled(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        result = fn()
        torch.cuda.synchronize()
    return result, collectives(prof)


def make(spec_name, reshard):
    """The sharded model and its optimizer, created before any forward: after a
    forward the module may expose post-forward or unsharded parameters instead."""
    spec = PLAN["models"][spec_name]
    model = shard(build(spec), spec, reshard)
    return model, torch.optim.SGD(model.parameters(), lr=PLAN["lr"])


def train(model, opt, key, steps, micro=1, losses=None, accumulate_flags=False):
    for step in range(steps):
        for mb in range(micro):
            if accumulate_flags:
                last = mb == micro - 1
                model.set_is_last_backward(last)
                model.set_requires_gradient_sync(last)
            x, y = batch(key, step, mb)
            loss = loss_fn(model(x), y)
            loss.backward()
            if losses is not None:
                losses.append(loss.item())
        opt.step()
        opt.zero_grad(set_to_none=True)


# --------------------------------------------------------------------------- gate


def gate_int_train(entry):
    model, opt = make("gate_net", 2)
    losses = []
    train(model, opt, "gate_net", PLAN["steps"], losses=losses)
    entry["losses"] = losses
    entry["params"] = full_params(model)


def gate_bool_train(entry):
    model, opt = make("gate_net", True)
    losses = []
    train(model, opt, "gate_net", PLAN["steps"], losses=losses)
    entry["losses"] = losses
    entry["params"] = full_params(model)


def footprint(entry, spec_name):
    spec = PLAN["models"][spec_name]
    model = shard(build(spec), spec, 2)
    x = INPUTS[f"{spec_name}.x"][RANK].to(DEV)
    # One full iteration settles lazy initialization; afterwards every group is sharded.
    model(x).float().square().mean().backward()
    for p in model.parameters():
        p.grad = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    with torch.no_grad():
        out = model(x)
    torch.cuda.synchronize()
    entry["nograd_delta_mib"] = (torch.cuda.memory_allocated() - base) / MIB
    entry["nograd_out"] = out.float().cpu()
    del out
    # From the post-forward state: an explicit unshard gathers the post-forward shards.
    first = model[0]
    first.unshard()
    entry["unsharded_first_weight"] = first.weight.detach().float().cpu()
    for m in fsdp_modules(model):
        m.reshard()
    # A fresh training forward from the sharded state, then the backward.
    out, fwd = profiled(lambda: model(x))
    torch.cuda.synchronize()
    loss = out.float().square().mean()
    _, bwd = profiled(lambda: loss.backward())
    entry["forward_collectives"] = fwd
    entry["backward_collectives"] = bwd
    entry["grads"] = {n: p.grad.full_tensor().float().cpu() for n, p in model.named_parameters()}


# ------------------------------------------------------------------ milestone 1


def shard_dim_train(entry):
    model, opt = make("shard_dim_net", 2)
    losses = []
    train(model, opt, "shard_dim_net", PLAN["steps"], losses=losses)
    entry["losses"] = losses
    entry["params"] = full_params(model)


def shard_dim_bf16_twin(entry):
    results = {}
    for label, reshard in (("int", 2), ("bool", True)):
        model, opt = make("shard_dim_bf16", reshard)
        losses = []
        train(model, opt, "shard_dim_bf16", PLAN["steps"], losses=losses)
        results[label] = {"losses": losses, "params": full_params(model)}
    entry["twin"] = results


# ------------------------------------------------------------------ milestone 2


def switch_eval(entry, flag):
    model, opt = make("switch_net", 2)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    x_eval = INPUTS["switch_net.eval"][RANK].to(DEV)
    with torch.no_grad():
        entry["eval_out"] = model(x_eval).float().cpu()
    model.set_reshard_after_forward(flag)
    losses = []
    _, entry["train_collectives"] = profiled(
        lambda: train(model, opt, "switch_net", PLAN["steps"], losses=losses))
    entry["losses"] = losses
    entry["params"] = full_params(model)
    for m in fsdp_modules(model):
        m.reshard()
    torch.cuda.synchronize()
    entry["retained_mib"] = (torch.cuda.memory_allocated() - base) / MIB


# ------------------------------------------------------------------ milestone 3


def accumulate(entry, spec_name):
    model, opt = make(spec_name, 2)
    losses = []
    train(model, opt, spec_name, PLAN["steps"], micro=PLAN["micro"], losses=losses,
          accumulate_flags=True)
    entry["losses"] = losses
    entry["params"] = full_params(model)


# ------------------------------------------------------------------ milestone 4


def unsupported_dim0(entry):
    model, opt = make("odd_net", 2)
    x, y = batch("odd_net", 0)
    try:
        model(x)
        entry["raised"] = None
    except Exception as exc:
        entry["raised"] = type(exc).__name__
        entry["message"] = str(exc)[:2000]
    # Every rank reaches this point; afterwards the model falls back to full resharding
    # and every module returns to its sharded parameters.
    dist.barrier()
    model.set_reshard_after_forward(True)
    for m in fsdp_modules(model):
        m.reshard()
    losses = []
    train(model, opt, "odd_net", PLAN["steps"], losses=losses)
    entry["losses"] = losses
    entry["params"] = full_params(model)


def unsupported_dtensor(entry):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module

    mesh = init_device_mesh("cuda", (WORLD, 1), mesh_dim_names=("dp", "tp"))
    spec = PLAN["models"]["tp_seq"]
    model = build(spec)
    parallelize_module(model[0], mesh["tp"], ColwiseParallel())
    fully_shard(model, mesh=mesh["dp"], reshard_after_forward=2)
    x = INPUTS["tp_seq.x"][RANK].to(DEV)
    try:
        model(x)
        entry["raised"] = None
    except Exception as exc:
        entry["raised"] = type(exc).__name__
        entry["message"] = str(exc)[:2000]


GROUPS = {
    "gate": [
        ("int_train", gate_int_train),
        ("bool_train", gate_bool_train),
        ("footprint_shard0", lambda e: footprint(e, "big_shard0")),
    ],
    "shard_dim": [
        ("train", shard_dim_train),
        ("bf16_twin", shard_dim_bf16_twin),
        ("footprint_shard1", lambda e: footprint(e, "big_shard1")),
    ],
    "switch": [
        ("to_false", lambda e: switch_eval(e, False)),
        ("to_true", lambda e: switch_eval(e, True)),
    ],
    "accumulate": [
        ("branchy", lambda e: accumulate(e, "branchy")),
        ("branchy_bf16", lambda e: accumulate(e, "branchy_bf16")),
    ],
    "unsupported": [
        ("dim0", unsupported_dim0),
        ("dtensor", unsupported_dtensor),
    ],
}


def main():
    watchdog(PLAN["worker_timeout"])
    dist.init_process_group("nccl", device_id=DEV)
    OBS["started"] = True
    save()
    for name, fn in GROUPS[GROUP]:
        record(name, fn)
    OBS["finished"] = True
    OBS["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / MIB
    OBS["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / MIB
    save()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
