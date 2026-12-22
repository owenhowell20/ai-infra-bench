"""Data-parallel training segment fed by a streaming `datasets` pipeline, for resume checks.

Launched by the verifier with ``python -m torch.distributed.run`` as the unprivileged agent user.
Every rank reads its own split of the pipeline (``split_dataset_by_node``) through a
StatefulDataLoader with worker processes and trains a small model wrapped in
DistributedDataParallel: gloo on CPU, NCCL on GPUs. A segment either starts fresh or restores the
checkpoint of the previous segment (model, optimizer and data loader state of every rank), trains
up to a global step, and optionally writes a checkpoint there. Rank 0 records the global loss of
every step and the example ids every rank consumed, and a digest of the final parameters.

Usage: python -m torch.distributed.run --nproc-per-node N train_resume.py <spec.json> <result.json>
"""

import json
import os
import sys
import traceback

# Deterministic cuBLAS for torch.use_deterministic_algorithms on GPUs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_harness  # noqa: E402

SEQ_LEN = 16
VOCAB = 512


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(VOCAB, 32)
        self.mix = torch.nn.Linear(32, 32)
        self.head = torch.nn.Linear(32, 1)

    def forward(self, tokens, mask):
        hidden = torch.tanh(self.mix(self.embed(tokens)))
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def collate_train(rows):
    ids = [stream_harness.example_id(row) for row in rows]
    tokens = torch.zeros(len(rows), SEQ_LEN, dtype=torch.long)
    mask = torch.zeros(len(rows), SEQ_LEN)
    targets = torch.zeros(len(rows))
    for i, row in enumerate(rows):
        if hasattr(row, "to_pylist"):
            (row,) = row.to_pylist()
        seq = [int(t) for t in row["tokens"]][:SEQ_LEN]
        tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, : len(seq)] = 1.0
        targets[i] = (int(row["idx"]) % 7) / 7.0
    return {"ids": ids, "tokens": tokens, "mask": mask, "targets": targets}


def flat_params(model):
    return torch.cat([param.detach().to("cpu", torch.float32).flatten()
                      for _, param in sorted(model.state_dict().items())])


def train(spec):
    backend = spec["backend"]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1234)

    pipeline = spec["pipeline"]
    ds = stream_harness.build_dataset(pipeline, spec["data_dir"], rank, world)
    extra = {}
    if spec.get("pin_memory"):
        extra["pin_memory"] = True
    loader = stream_harness.make_loader(ds, pipeline, collate_fn=collate_train, **extra)

    model = TinyLM().to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if backend == "nccl" else None)
    optim = torch.optim.AdamW(ddp.parameters(), lr=3e-3, weight_decay=0.01)

    step = 0
    ckpt_dir = spec["checkpoint_dir"]
    if spec.get("resume"):
        state = torch.load(os.path.join(ckpt_dir, f"rank{rank}.pt"), map_location="cpu")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        step = state["step"]
        ds.set_epoch(state["epoch"])
        loader.load_state_dict(state["loader"])
    else:
        ds.set_epoch(0)

    losses, consumed = [], []
    iterator = iter(loader)
    while step < spec["stop_at"]:
        batch = next(iterator)
        tokens = batch["tokens"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        loss = torch.nn.functional.mse_loss(ddp(tokens, mask), targets)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        step += 1
        global_loss = loss.detach().clone()
        dist.all_reduce(global_loss)
        ids = [None] * world
        dist.all_gather_object(ids, batch["ids"])
        losses.append((global_loss / world).item())
        consumed.append(ids)

    if spec.get("save"):
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "optim": optim.state_dict(), "step": step, "epoch": 0,
             "loader": loader.state_dict()},
            os.path.join(ckpt_dir, f"rank{rank}.pt"),
        )
    dist.barrier()
    result = {"losses": [float(x).hex() for x in losses], "consumed": consumed, "params": [float(x).hex() for x in flat_params(model).tolist()]}
    del iterator, loader
    dist.destroy_process_group()
    return rank, result


def main():
    spec_path, result_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as stream:
        spec = json.load(stream)
    rank = int(os.environ.get("RANK", "0"))
    try:
        rank, result = train(spec)
    except BaseException as exc:
        result = {"error": f"rank {rank}: {type(exc).__name__}: {exc}"[:4000], "traceback": traceback.format_exc()[-6000:]}
        with open(f"{result_path}.rank{rank}.err", "w") as stream:
            json.dump(result, stream)
        sys.stdout.flush()
        os._exit(1)
    if rank == 0:
        with open(result_path, "w") as stream:
            json.dump(result, stream)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
