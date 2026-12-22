We pretrain from a streaming Hugging Face `datasets` pipeline (the repository is at `/workspace/datasets`) and checkpoint the data position with torchdata's `StatefulDataLoader`. The job runs with `torchrun` on 4 GPUs (DistributedDataParallel over NCCL), and each rank does roughly this:

```python
web = load_dataset("parquet", data_files=web_files, split="train", streaming=True).shuffle(seed=11, buffer_size=10_000)
code = load_dataset("parquet", data_files=code_files, split="train", streaming=True).shuffle(seed=5, buffer_size=5_000)
ds = interleave_datasets([web, code], probabilities=[0.7, 0.3], seed=42)
ds = split_dataset_by_node(ds, rank=rank, world_size=world_size)
loader = StatefulDataLoader(ds, batch_size=32, num_workers=4, pin_memory=True)

for epoch in range(start_epoch, num_epochs):
    ds.set_epoch(epoch)
    if resuming and epoch == start_epoch:
        loader.load_state_dict(checkpoint["loader"])
    for batch in loader:
        ...  # batch.to(device, non_blocking=True), DistributedDataParallel training step
        if step % save_every == 0:
            torch.save({"loader": loader.state_dict(), "epoch": epoch, "step": step, ...}, path)
```

and on restart it reads the checkpoint back with `torch.load(path)` and continues the loop from the saved epoch.

Since we turned shuffling on, restarts are broken:

- With dataloader workers, resuming from a checkpoint crashes in every worker with `IndexError: list index out of range`.
- With `num_workers=0` the run continues, but our data audit shows examples from before the checkpoint being trained on again while others are never seen in that epoch. The loss curve has a visible dip after every restart, and our eval-contamination check fires.

We need restarts to be invisible. After a run is checkpointed and restarted in a new process, it must produce exactly the batches that the uninterrupted run produces from that point on: the same examples, in the same order and in the same batches, in the current epoch and in the later ones, on every rank. This must hold:

- with any number of dataloader workers, including none, with prefetching and with persistent workers;
- for shuffled sources (any `buffer_size` and `max_buffer_input_shards`), weighted mixtures (`interleave_datasets` with `probabilities`, with either stopping strategy), shuffling applied after mixing, `split_dataset_by_node` (whether the ranks get whole shards or every n-th example), and with the output formatted as Python objects or with `with_format("torch")`, `"numpy"` or `"arrow"`;
- for Parquet files and for datasets built with `IterableDataset.from_generator`;
- for a checkpoint taken at any step, including right after an epoch starts, close to the end of an epoch and in later epochs, and when a restarted run is checkpointed and restarted again.

A multi-GPU job (DistributedDataParallel over NCCL, one loader per rank) that is restarted from such checkpoints must therefore consume exactly the examples of the uninterrupted job and reproduce its losses and final parameters, up to the reduction order of the collectives. The same holds for jobs on CPUs with gloo.

Constraints:

- Runs that are never interrupted must keep producing exactly the stream they produce today for the same seeds and files; we compare new runs with existing ones.
- Checkpoints are written with `torch.save` and read with `torch.load` using its default arguments.
- A restart must not replay the stream: after it, the data read from the source files may only cover what is still to be yielded plus the files that were being read when the checkpoint was taken.
- Keep the public API as it is (`state_dict()`/`load_state_dict()` of datasets and loaders, `shuffle()`, `interleave_datasets()`, `split_dataset_by_node()`, `set_epoch()`). Pipelines without shuffling must resume exactly as well.

The machine has 4 NVIDIA A100 GPUs. PyTorch with CUDA, torchdata and the library's dependencies are installed, and the package is installed in editable mode from `/workspace/datasets/src`. There is no network access.
