Our JAX pre-training jobs run data-parallel on multi-GPU A100 hosts (this machine has 4 GPUs) and read their data through Grain (the checkout in `/workspace/grain`), and every resumed run trains on a different data stream from the run it replaces. We save the input iterator with the model checkpoint every few hundred steps and restore it on restart, and the losses after a restart do not match an uninterrupted run with the same seed. We see three separate problems:

1. **Packed pipelines.** The pipeline mixes several shuffled, repeated sources with `IterDataset.mix`, packs them with `grain.experimental.ConcatThenSplitIterDataset`, batches, and often runs under `mp_prefetch`. We checkpoint the iterator with `grain.checkpoint.CheckpointHandler` (through Orbax). Some tools instead write `iterator.get_state()` with `json.dump` and pass it back to `set_state`. After many restores the next batch is not the one the uninterrupted run produced. A packed sequence goes missing, or the restore raises `ValueError: Got unexpected StopIteration from parent when restoring checkpoint ...`. If we keep the state object in memory and never write it to disk, the same restore works.

2. **Unbuffered prefetch.** Some jobs turn the prefetch buffers off to save host memory, with `grain.experimental.device_put(ds, sharding, cpu_buffer_size=0, device_buffer_size=0)` or `ThreadPrefetchIterDataset(ds, prefetch_buffer_size=0)`. After a restore through `CheckpointHandler`, batches come back out of order, repeated or missing. The same happens without any checkpoint if the training loop calls `iterator.start_prefetch()` before the first step, as the Grain docs suggest for overlapping input setup with model setup.

3. **Elastic restarts.** For jobs that change the number of hosts between restarts, we use `grain.experimental.ElasticIterator` over a named mixture (a dict of `InterleaveIterDataset`s) and checkpoint it with `CheckpointHandler`. If a restart also adds a named dataset to the mixture or removes one, the restore with a different number of hosts fails with a pytree structure error in the mixture's state. With the same number of hosts, the same mixture change restores fine.

Please fix Grain so that checkpointed pipelines resume exactly. Concretely:

- A pipeline built from the transformations above restores from a JSON-serialized state. This covers `CheckpointHandler.save`/`restore`, `json.dump`/`json.load` of `get_state()`, a freshly built identical pipeline, and `set_state` on the live iterator. After the restore it produces exactly the elements that the uninterrupted pipeline would have produced from that point on, with nothing repeated, skipped or reordered, and it ends where the uninterrupted pipeline ends. A state saved after the stream was exhausted restores to an exhausted iterator. This must hold for:
  - named and unnamed mixtures;
  - shuffling with one or more epochs;
  - packing of one or several features, with either setting of `split_full_length_features`;
  - batching;
  - `mp_prefetch` workers;
  - thread prefetch and `device_put` with any buffer sizes, including 0;
  - single- and multi-process JAX jobs, where each process restores its own state;
  - any checkpoint step, including step 0 and steps where no packed sequence is partially consumed.
- Calling `start_prefetch()` on an iterator, at any time, never changes the elements it produces.
- For an `ElasticIterator` over a named mixture restored with a different number of hosts, the restore succeeds even if named datasets were added or removed:
  - every dataset that stays in the mixture continues each of its shards exactly where it stopped;
  - a newly added dataset starts from its beginning;
  - a removed dataset is no longer read;
  - nothing is read twice;
  - as with any Grain mixture, a host's stream ends when one of its datasets is exhausted.
- Do not change what an uninterrupted pipeline produces.
