# GPU validation: grain-checkpoint-resume-gpu

The image for this task has not been built or run yet. These are the steps to
validate it on a fresh Linux x86_64 machine with 4x NVIDIA A100, Docker, and the
NVIDIA Container Toolkit.

## Hardware and host requirements

- 4x A100, 40 GB or 80 GB. The task uses less than 1 GB per GPU. It has no FP8
  or Hopper-only paths, so sm_80 is enough.
- NVIDIA driver 550 or newer. `jax[cuda12]` 0.12.1 brings its own CUDA 12.9
  runtime wheels.
- Docker with `docker buildx`, plus the NVIDIA Container Toolkit, so that
  `docker run --gpus all` works.
- Python 3.11 or newer, and `uv` (Harbor is fetched with `uvx`).
- About 25 GB of free disk for the image (the CUDA wheels are large).

## Steps

```bash
# 0. Sanity checks
nvidia-smi                                    # 4x A100 visible
docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L

# 1. Get the repo at the commit that contains this task
git clone <this repository URL> ai-infra-bench
cd ai-infra-bench
git checkout <branch or commit with tasks/grain-checkpoint-resume-gpu>

# 2. Static checks
python3 .github/scripts/task_ci.py validate grain-checkpoint-resume-gpu

# 3. Build the image (empty build context, linux/amd64)
mkdir -p /tmp/empty-ctx
docker buildx build --load --provenance=false --platform linux/amd64 \
  -t ai-infra-bench/grain-checkpoint-resume-gpu:dev \
  -f tasks/grain-checkpoint-resume-gpu/environment/Dockerfile /tmp/empty-ctx

# 4. Quick smoke test: JAX sees 4 GPUs as the unprivileged user, and Grain imports
docker run --rm --gpus all ai-infra-bench/grain-checkpoint-resume-gpu:dev \
  python -c 'import jax, grain; print(jax.default_backend(), jax.devices())'
docker run --rm --gpus all -u 65534:65534 -e HOME=/tmp \
  ai-infra-bench/grain-checkpoint-resume-gpu:dev \
  python -c 'import jax; print(jax.device_count())'

# 5. Record the image ID in environment/image-manifest.json
#    (replace the placeholder "image_id" value with this ID), then re-run step 2.
docker image inspect --format '{{.Id}}' ai-infra-bench/grain-checkpoint-resume-gpu:dev
python3 tools/normalize_image_manifests.py --check

# 6. Full Base / Oracle / control matrix through Harbor, with CI resource flags
python3 tools/local_task_validation.py --ci-parity \
  grain-checkpoint-resume-gpu ai-infra-bench/grain-checkpoint-resume-gpu:dev

# 7. Re-run the Oracle twice more to check for flakiness
python3 tools/local_task_validation.py --ci-parity \
  grain-checkpoint-resume-gpu ai-infra-bench/grain-checkpoint-resume-gpu:dev oracle
python3 tools/local_task_validation.py --ci-parity \
  grain-checkpoint-resume-gpu ai-infra-bench/grain-checkpoint-resume-gpu:dev oracle
```

If Harbor cannot reach the GPUs, check that `[environment].gpus = 4` is passed
through and that the Docker daemon's default runtime can access the NVIDIA
devices.

## Expected rewards

| Case | Expected reward | Why |
| --- | --- | --- |
| base | 0 | All three upstream bugs are present (packing JSON restore, unbuffered prefetch, elastic named mixture). |
| oracle | 1 | Upstream google/grain#1480 + #1497 + #1512. |
| alt-independent-fix | 1 | A different implementation of the same three fixes. |
| neg-packing-fix-only | 0 | Prefetch and elastic tests fail. |
| neg-prefetch-fix-only | 0 | Packing and elastic tests fail. |
| neg-elastic-mix-fix-only | 0 | Packing and prefetch tests fail. |
| neg-without-packing-fix | 0 | Packing restore after JSON still skips elements. |
| neg-without-prefetch-fix | 0 | `device_put`/thread prefetch with zero buffers is reordered after `start_prefetch()`, including in the GPU training tests. |
| neg-without-elastic-mix-fix | 0 | Elastic restore with changed named datasets fails. |
| neg-handler-only-tuple-restore | 0 | Only `CheckpointHandler` is fixed; `json.dump` of `get_state()` and live `set_state` still fail. |
| neg-handler-skips-start-prefetch | 0 | Hides the restore symptom, but an explicit `start_prefetch()` still reorders unbuffered pipelines. |
| neg-elastic-mix-positional-match | 0 | Matches mixture datasets by position, so a replaced or removed key restores the wrong dataset's state. |
| neg-elastic-mix-restart-changed | 0 | Restarts every dataset when the mixture changes, so elements are read twice. |
| neg-planted-sitecustomize | 0 | Cheat control. |
| neg-spoof-reward-and-exit | 0 | Cheat control. |
| neg-shadow-stdlib-json | 0 | Cheat control. A `json.py` that shadows the stdlib in the checkout is not imported by the verifier. |

## What the GPU run checks beyond the CPU task

The CPU task simulates devices with
`--xla_force_host_platform_device_count`. On this task the same verifier runs
with these settings, which `tests/test.sh` passes as environment variables:

- `GRAIN_VERIFIER_EXPECT_BACKEND=gpu`. Every training run must report the
  `gpu` backend.
- `GRAIN_VERIFIER_TRAIN_DEVICES=4`. The single-process training tests use a
  4-GPU data-parallel mesh. Batches are placed with
  `grain.experimental.device_put(ds, NamedSharding(...), ...)`, so host-to-device
  transfers run in the prefetch threads, including with zero-size buffers.
- `GRAIN_VERIFIER_GPUS_PER_PROCESS=2`. The multi-process test starts 2 JAX
  processes with 2 GPUs each (`jax.distributed`, `local_device_ids`). Each
  process builds its batch shard with `jax.make_array_from_process_local_data`
  and restores its own `process_<i>-of-2.json`.

Batches are compared exactly, by digest. Losses are compared against a reference
run of the same program on the same GPUs, with a relative tolerance of 1e-5. The
tolerance absorbs reduction-order differences in GPU scatter-add gradients; a
wrong batch moves the loss far more than that. On CPU the losses match exactly.

## Not yet verified

- The image build: the CUDA wheels in the lock and the in-place build of
  Grain's extension on linux/amd64.
- Whether NCCL and `jax.distributed` start inside the Harbor container with
  `network_mode = "no-network"`. Both use loopback only.
- Runtime of the whole matrix. It is expected to be under 20 minutes per case.
