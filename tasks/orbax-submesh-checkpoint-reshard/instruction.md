We run a small disaggregated JAX job: one `jax.distributed` job with several host processes, where the trainer's state lives on a mesh built from the devices of only some of the processes and a bfloat16 copy of the weights for sampling lives on a mesh built from other processes' devices. We checkpoint with Orbax (`CheckpointManager` with `StandardSave` / `StandardRestore`, called collectively by every process), and we want to be able to resume on a different placement, for example when the trainer moves to other hosts or to a mesh of a different shape.

Neither direction works:

- Saving crashes with `IndexError: list index out of range` on every process that holds none of the shards of some array in the checkpoint. The primary host (process 0) is often one of them.
- Restoring onto a mesh that does not include every process crashes on the processes left out of it with `ValueError: If the Array has no addressable shards, dtype must be provided ...`.

Please fix Orbax, at `/workspace/orbax/checkpoint` (it is on `PYTHONPATH`), so that this works:

- Every process can take part in saving and restoring a checkpoint that contains arrays sharded over sub-meshes of the job, whether or not it holds any of their shards. This must work with the default `CheckpointManager` / `StandardCheckpointHandler` settings, with OCDBT disabled (`use_ocdbt=False`), and with the `jax.Array` type handler registered with `use_replica_parallel` set to either `True` or `False`, including arrays that are replicated within their sub-mesh.
- A checkpoint saved this way is an ordinary Orbax checkpoint: unmodified Orbax on a single host restores it with exactly the saved values, shapes and dtypes.
- After a restore, every process has the same view of each restored array (global shape, dtype and sharding), whether or not it holds shards of it, so the result can be used directly in further collective computation and checkpointing. This includes restoring with a target dtype that differs from the stored one (for example float32 stored, bfloat16 requested), and restoring 64-bit values saved by a job with `jax_enable_x64` into a job that runs in JAX's default 32-bit mode, where processes holding shards get 32-bit arrays. Restoring must not emit JAX's dtype warnings in that case.
- Training resumed from a checkpoint on a new placement must continue exactly as it would if the same in-memory train state (parameters, optax optimizer state, step counter and a typed `jax.random.key`) had been handed to that placement directly: identical losses and identical final state, bit for bit. This includes arrays whose sizes do not divide evenly by the number of devices, which are replicated along that dimension, and arrays with float32, bfloat16 and int32 dtypes.
- Saving and restoring when every process holds shards must keep working as it does today.

Keep the public Orbax APIs unchanged. A CPU-only machine is enough to reproduce this: start several local processes with `jax.distributed.initialize` on `127.0.0.1`, give each several devices with `XLA_FLAGS=--xla_force_host_platform_device_count=2`, and build meshes from subsets of `jax.devices()`. There is no network access.
