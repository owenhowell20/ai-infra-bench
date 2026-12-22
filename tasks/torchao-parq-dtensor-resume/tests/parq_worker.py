"""One rank of one training phase. Runs unprivileged against the candidate torchao snapshot.

Usage: python -I parq_worker.py <input.json> <rank> <output.pt>

The phase builds the model parameters as DTensors with the case's placements (or as plain tensors
for the dense case), either from the case seed or from the checkpoint of the previous phase, runs
QuantOptimizer for its steps and records the full parameters after every step. Gradients are the
exact full-batch gradients of the training loss, computed from the gathered parameters and sharded
with the parameters' placements. A phase that ends before the last step writes a checkpoint the
way a full-state-dict checkpointer does: every DTensor in the model and optimizer state dicts is
gathered to its global value and saved with its placements; plain tensors are treated as
replicated and saved from rank 0. The next phase reshards each saved DTensor onto its own mesh
with the same placements and calls ``load_state_dict``. The worker does no grading.
"""

import datetime
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with open(sys.argv[1]) as _stream:
    SPEC = json.load(_stream)
# The candidate torchao snapshot comes first; nothing else on the path provides torchao.
sys.path.insert(0, SPEC["candidate"])

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

import parq_models  # noqa: E402


def placement_objects(names):
    from torch.distributed.tensor import Replicate, Shard

    return [Replicate() if n == "R" else Shard(int(n[1:])) for n in names]


def placement_names(placements):
    from torch.distributed.tensor import Replicate, Shard

    names = []
    for p in placements:
        if isinstance(p, Shard):
            names.append(f"S{p.dim}")
        elif isinstance(p, Replicate):
            names.append("R")
        else:
            raise RuntimeError(f"unsupported placement in optimizer state: {p}")
    return names


def is_dtensor(x):
    from torch.distributed.tensor import DTensor

    return isinstance(x, DTensor)


def walk(obj, path=()):
    """Yield (path, value) for every tensor in a nested state, in a deterministic order."""
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for key in sorted(obj, key=repr):
            yield from walk(obj[key], path + (key,))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            yield from walk(item, path + (i,))


def replace(obj, fn, path=()):
    if isinstance(obj, torch.Tensor):
        return fn(path, obj)
    if isinstance(obj, dict):
        return {key: replace(value, fn, path + (key,)) for key, value in obj.items()}
    if isinstance(obj, list):
        return [replace(v, fn, path + (i,)) for i, v in enumerate(obj)]
    if isinstance(obj, tuple):
        return tuple(replace(v, fn, path + (i,)) for i, v in enumerate(obj))
    return obj


def collective_count(groups):
    return sum(g._get_sequence_number_for_group() for g in groups)


def to_checkpoint(state, rank):
    """Full-state-dict form: DTensors gathered with their placements, plain tensors from rank 0."""
    entries = [(path, is_dtensor(value)) for path, value in walk(state)]
    layouts = [None] * dist.get_world_size()
    dist.all_gather_object(layouts, [(repr(path), flag) for path, flag in entries])
    if any(layout != layouts[0] for layout in layouts):
        raise RuntimeError("ranks disagree on the structure of the state dict being checkpointed")

    def convert(path, value):
        if is_dtensor(value):
            return {"__dtensor__": value.full_tensor().cpu(), "placements": placement_names(value.placements)}
        return value.detach().cpu().clone()

    return replace(state, convert)


def from_checkpoint(saved, mesh, device):
    from torch.distributed.tensor import distribute_tensor

    def restore(obj):
        if isinstance(obj, dict) and "__dtensor__" in obj:
            return distribute_tensor(
                obj["__dtensor__"].to(device), mesh, placement_objects(obj["placements"]), src_data_rank=None
            )
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        if isinstance(obj, dict):
            return {key: restore(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [restore(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(restore(v) for v in obj)
        return obj

    return restore(saved)


def conversion_check(device):
    """QAT with UnifTorchaoQuantizer, then torchao_convert: converted weights equal trained ones."""
    from torchao.prototype.parq.optim import ProxPARQ, QuantOptimizer
    from torchao.prototype.parq.quant import UnifTorchaoQuantizer
    from torchao.quantization.quantize_.workflows import IntxUnpackedToInt8Tensor

    gen = torch.Generator().manual_seed(SPEC["case"]["seed"] + 1)
    model = torch.nn.Sequential(torch.nn.Linear(32, 16, bias=False)).to(device)
    with torch.no_grad():
        model[0].weight.copy_(torch.randn(16, 32, generator=gen) / 6)
    base = torch.optim.AdamW([{"params": [model[0].weight], "quant_bits": 8}], lr=1e-3)
    opt = QuantOptimizer(base, UnifTorchaoQuantizer(), ProxPARQ(0, 2), quant_period=1, quant_per_channel=True)
    x = torch.randn(4, 32, generator=gen).to(device)
    y = torch.randn(4, 16, generator=gen).to(device)
    for _ in range(3):
        opt.zero_grad()
        torch.nn.functional.mse_loss(model(x), y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        expected = model[0].weight.detach().clone()
        opt.torchao_convert(model, weight_only=True)
        weight = model[0].weight
        if not isinstance(weight, IntxUnpackedToInt8Tensor):
            raise RuntimeError(f"torchao_convert produced {type(weight).__name__}")
        return torch.equal(weight.dequantize(), expected)


def main():
    rank = int(sys.argv[2])
    out_path = sys.argv[3]
    cfg = SPEC["case"]
    phase = SPEC["phase"]
    dtype = getattr(torch, cfg["dtype"])
    torch.set_num_threads(1)
    if SPEC["device"] == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    distributed = phase["mesh"] is not None
    if distributed:
        dist.init_process_group(
            backend,
            init_method="file://" + SPEC["store"],
            rank=rank,
            world_size=phase["world"],
            timeout=datetime.timedelta(seconds=SPEC["timeout"]),
            **({"device_id": device} if backend == "nccl" else {}),
        )
    try:
        record = {"rank": rank, "nonce": SPEC["nonce"], "params": {}, "collectives": {}}
        if distributed:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.tensor import distribute_tensor

            mesh = init_device_mesh(device.type, tuple(phase["mesh"]))
            groups = [dist.group.WORLD] + [mesh.get_group(i) for i in range(mesh.ndim)]
        if phase["load"]:
            saved = torch.load(phase["load"], weights_only=True)
            full = {name: t.detach().to(device) for name, t in saved["model"].items()}
        else:
            saved = None
            full = {name: t.to(device) for name, t in parq_models.initial_params(cfg, dtype).items()}

        params = {}
        for name, value in full.items():
            if distributed:
                value = distribute_tensor(value, mesh, placement_objects(cfg["placements"][name]), src_data_rank=None)
            params[name] = torch.nn.Parameter(value)
        optimizer = parq_models.make_optimizer(params, cfg)
        if saved is not None:
            state = from_checkpoint(saved["optim"], mesh, device) if distributed else saved["optim"]
            optimizer.load_state_dict(state)

        for step in range(phase["start"], phase["stop"]):
            if distributed:
                full = {name: p.full_tensor() for name, p in params.items()}
            else:
                full = {name: p.detach() for name, p in params.items()}
            grads = parq_models.dense_grads(full, cfg, step)
            for name, p in params.items():
                g = grads[name]
                if distributed:
                    g = distribute_tensor(g, mesh, p.placements, src_data_rank=None)
                p.grad = g
            before = collective_count(groups) if distributed else 0
            optimizer.step()
            after = collective_count(groups) if distributed else 0
            record["collectives"][step] = after - before
            optimizer.zero_grad(set_to_none=True)
            snapshot = {
                name: (p.full_tensor() if distributed else p.detach()).cpu().clone() for name, p in params.items()
            }
            if rank == 0:
                record["params"][step] = snapshot

        if phase["save"]:
            model_state = {name: (p.full_tensor() if distributed else p.detach()).cpu().clone() for name, p in params.items()}
            optim_state = optimizer.state_dict()
            optim_state = to_checkpoint(optim_state, rank) if distributed else replace(optim_state, lambda _p, v: v.detach().cpu().clone())
            if rank == 0:
                tmp = phase["save"] + ".tmp"
                torch.save({"model": model_state, "optim": optim_state}, tmp)
                os.replace(tmp, phase["save"])
        if phase.get("convert") and rank == 0:
            record["conversion_exact"] = conversion_check(device)
        torch.save(record, out_path)
        if distributed:
            dist.barrier()
    except BaseException:
        # Exit at once: tearing down a process group with peers still blocked in a collective can
        # hang (NCCL), which would keep this rank, and so the whole case, from failing.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
