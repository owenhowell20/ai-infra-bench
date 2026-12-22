"""Runs one segment of a streaming `datasets` pipeline through torchdata's StatefulDataLoader.

The verifier runs this file as the unprivileged agent user, with the candidate's `datasets`. A
segment optionally restores a checkpoint written by the previous segment (a separate process, as
after a restart), iterates, and either stops at a global step and writes a new checkpoint or runs
to the end. It records every batch as the list of example ids it contains. Checkpoints are written
with ``torch.save`` and read back with ``torch.load`` and its default arguments.

Usage: python stream_harness.py <spec.json> <result.json>
"""

import glob
import json
import os
import sys
import traceback


def read_jsonl_shard(paths):
    """Generator source: one shard per file. Every row read is appended to $HARNESS_READ_LOG."""
    log = os.environ.get("HARNESS_READ_LOG")
    for path in paths:
        with open(path) as stream:
            for line_no, line in enumerate(stream):
                if log:
                    fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                    try:
                        os.write(fd, f"{os.path.basename(path)}:{line_no}\n".encode())
                    finally:
                        os.close(fd)
                yield json.loads(line)


def build_source(source, data_dir):
    from datasets import IterableDataset, load_dataset

    files = sorted(glob.glob(os.path.join(data_dir, source["name"], "*")))
    if source.get("kind", "parquet") == "parquet":
        ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
    else:
        ds = IterableDataset.from_generator(read_jsonl_shard, gen_kwargs={"paths": files})
    if source.get("shuffle"):
        ds = ds.shuffle(**source["shuffle"])
    return ds


def build_dataset(spec, data_dir, rank=0, world_size=1):
    import datasets.config
    from datasets import interleave_datasets
    from datasets.distributed import split_dataset_by_node

    # Readers of finished shards are not waited for (the default waits 5s at the end of every pass).
    datasets.config.SLEEP_TIME_ON_THREADS_SHUTDOWN = 0

    parts = [build_source(source, data_dir) for source in spec["sources"]]
    if len(parts) == 1:
        ds = parts[0]
    else:
        ds = interleave_datasets(
            parts,
            probabilities=spec.get("probabilities"),
            seed=spec.get("mix_seed"),
            stopping_strategy=spec.get("stopping_strategy", "first_exhausted"),
        )
    if spec.get("shuffle"):
        ds = ds.shuffle(**spec["shuffle"])
    if world_size > 1:
        ds = split_dataset_by_node(ds, rank=rank, world_size=world_size)
    if spec.get("format"):
        ds = ds.with_format(spec["format"])
    return ds


def example_id(row):
    if hasattr(row, "to_pylist"):  # arrow format: a one-row table
        (row,) = row.to_pylist()
    idx = row["idx"]
    if hasattr(idx, "item"):
        idx = idx.item()
    return f"{str(row['src'])}:{int(idx)}"


def collate_ids(rows):
    return [example_id(row) for row in rows]


def make_loader(ds, spec, collate_fn=collate_ids, **extra):
    from torchdata.stateful_dataloader import StatefulDataLoader

    kwargs = dict(batch_size=spec.get("batch_size", 8), num_workers=spec.get("num_workers", 0), collate_fn=collate_fn)
    if kwargs["num_workers"] > 0:
        kwargs["prefetch_factor"] = spec.get("prefetch_factor", 2)
        kwargs["persistent_workers"] = spec.get("persistent_workers", False)
        if os.environ.get("HARNESS_MP_CONTEXT"):  # local development on hosts that default to spawn
            kwargs["multiprocessing_context"] = os.environ["HARNESS_MP_CONTEXT"]
    kwargs.update(extra)
    return StatefulDataLoader(ds, **kwargs)


def run_segment(spec, result_path):
    import torch

    data_dir = spec["data_dir"]
    ds = build_dataset(spec["pipeline"], data_dir, spec.get("rank", 0), spec.get("world_size", 1))
    loader = make_loader(ds, spec["pipeline"])
    step, start_epoch, checkpoint = 0, 0, None
    if spec.get("resume_from"):
        checkpoint = torch.load(spec["resume_from"])
        step, start_epoch = checkpoint["step"], checkpoint["epoch"]
    stop_at = spec.get("stop_at")
    batches = []
    for epoch in range(start_epoch, spec["epochs"]):
        ds.set_epoch(epoch)
        if checkpoint is not None and epoch == start_epoch:
            loader.load_state_dict(checkpoint["loader"])
        for batch in loader:
            step += 1
            batches.append([epoch, batch])
            if step == stop_at:
                torch.save({"loader": loader.state_dict(), "epoch": epoch, "step": step}, spec["save_to"])
                del loader
                return {"batches": batches, "stopped": True}
    return {"batches": batches, "stopped": False}


def main():
    spec_path, result_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as stream:
        spec = json.load(stream)
    try:
        result = run_segment(spec, result_path)
    except BaseException as exc:  # reported to the verifier, which fails the case
        result = {"error": f"{type(exc).__name__}: {exc}"[:4000], "traceback": traceback.format_exc()[-6000:]}
    with open(result_path, "w") as stream:
        json.dump(result, stream)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
