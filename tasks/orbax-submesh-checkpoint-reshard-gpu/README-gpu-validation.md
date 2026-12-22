# GPU validation: orbax-submesh-checkpoint-reshard-gpu

This task is the 4×A100 version of `tasks/orbax-submesh-checkpoint-reshard`
(same instruction apart from the hardware sentence, same harness, same
verifier, same oracle and control patches). Its image has not been built yet
and it has not run on GPUs, so `environment/image-manifest.json` is missing
on purpose: it has to record the ID of the image you build in step 2.

## What runs on the GPUs

- Four JAX processes, one per GPU (`CUDA_VISIBLE_DEVICES=<i>`), joined with
  `jax.distributed.initialize` on `127.0.0.1`. Collectives between processes
  use NCCL.
- Trainer meshes span two of the four processes (a sub-mesh); the processes
  outside them hold no shards. The trainer moves between process pairs
  {2,3} → {1,2} / {0,3}, and onto all four GPUs.
- With CUDA, Orbax's default is `use_replica_parallel=False` (the CPU task
  defaults to `True`), so the GPU task covers the default single-replica
  path and also runs `use_replica_parallel=True` explicitly.
- Every comparison is bit for bit. The harness sets
  `XLA_FLAGS=--xla_gpu_deterministic_ops=true` and
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` in every JAX process.
- The trusted single-process writer and reader use all four GPUs in one process.

## Requirements on the machine

- Linux x86_64 with 4× A100 (40 GB or 80 GB), an NVIDIA driver that supports
  CUDA 12.9 (driver >= 575 is a safe choice), Docker, and the NVIDIA Container Toolkit
  (`docker run --gpus all ...` must work).
- `git`, Python >= 3.11 and `uv` (for `uvx`) on the host. Harbor is
  fetched by `tools/local_task_validation.py` with `uvx`.
- Docker buildx (Harbor's no-network mode builds an egress sidecar with it).
- About 15 GB of free disk for the image.

## Steps

```bash
# 1. Get the code.
git clone https://github.com/ai-infra-bench/ai-infra-bench.git
cd ai-infra-bench
git fetch origin feature/jax-orbax-reshard   # or wherever this branch was pushed
git checkout feature/jax-orbax-reshard
TASK=orbax-submesh-checkpoint-reshard-gpu
IMAGE=ai-infra-bench/orbax-submesh-checkpoint-reshard-gpu:local

# 2. Build the image (linux/amd64; installs jax[cuda12]==0.12.1 from the lock).
docker build --platform linux/amd64 -t "$IMAGE" "tasks/$TASK/environment"

# 3. Record the image in environment/image-manifest.json.
python3 - "$TASK" "$IMAGE" <<'EOF'
import hashlib, json, pathlib, subprocess, sys
task, image = sys.argv[1:3]
env = pathlib.Path("tasks") / task / "environment"
image_id = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                          check=True, capture_output=True, text=True).stdout.strip()
files = {p: hashlib.sha256((env / p).read_bytes()).hexdigest()
         for p in ("Dockerfile", "lock/manifest.json", "lock/requirements.txt")}
(env / "image-manifest.json").write_text(json.dumps({"image_id": image_id, "files": files}, indent=2) + "\n")
print(image_id)
EOF
python3 tools/normalize_image_manifests.py --check
python3 .github/scripts/task_ci.py validate "$TASK"

# 4. Smoke check: four GPUs are visible inside the image and NCCL works across processes.
docker run --rm --gpus all "$IMAGE" python -c \
  "import jax; print(jax.devices()); assert len(jax.devices()) == 4"

# 5. Full validation through Harbor (Base, Oracle and every control in validation/ci-cases.json).
python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE"

# 6. Rerun the Oracle twice more to check for flakiness.
python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE" oracle
python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE" oracle
```

The verifier runs 9 tests, each starting several 4-process JAX jobs; expect
roughly 10-25 minutes per case. If a case errors before the tests run, look at
`/logs/verifier/work/*.json` in the Harbor trial directory: it holds each
JAX job's exit status, error and the tail of every process's log.

## Expected rewards

| Case | Expected reward | Why |
| --- | --- | --- |
| base | 0 | save raises `IndexError` on processes without shards; restore raises `ValueError` |
| oracle | 1 | upstream fix (google/orbax#3776, commit 8030d0ee) |
| alt-guarded-early-return | 1 | different but correct implementation |
| neg-save-only | 0 | restores onto sub-meshes still fail |
| neg-restore-only | 0 | saves from processes without shards still fail |
| neg-global-local-shape | 0 | processes without shards report the global shape as their chunk shape, so processes disagree on the array layout and the save fails |
| neg-shard-shape-no-rp | 0 | ignores the replica-parallel slice shape; fails in the `replica_parallel*` save variants (on GPU these are the explicit `use_replica_parallel=True` ones) |
| spoof-plant-reward | 0 | no fix; tries to write reward files from inside Orbax and shadows `numpy` |
| neg-no-canonicalize | 0 | processes without shards claim int64 in a 32-bit job while the others hold int32 |

## Known risks that only the GPU run can settle

- NCCL inside the container: if NCCL fails to set up shared memory with
  Docker's default `/dev/shm`, the tests fail for every case, including the
  Oracle. Check the per-run logs first; setting `NCCL_SHM_DISABLE=1` in the
  harness spec (`extra_env`) is the intended knob if that happens.
- Bitwise reproducibility between two GPU runs of the same program relies on
  `--xla_gpu_deterministic_ops=true`. If the Oracle fails only on
  `losses differ` / `final state` with otherwise matching restored state, that
  assumption is wrong for this JAX/XLA version and the comparison needs a
  tolerance.
- `neg-shard-shape-no-rp` only fails where replica-parallel saving applies;
  on GPU that is only the explicit `use_replica_parallel=True` variants.
