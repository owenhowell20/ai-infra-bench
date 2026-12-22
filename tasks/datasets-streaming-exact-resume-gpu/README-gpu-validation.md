# GPU validation of `datasets-streaming-exact-resume-gpu`

This task has not been built or run on GPUs yet. These are the steps to build its image and
validate it on a fresh Linux x86_64 machine with 4 NVIDIA A100 GPUs.

## What the machine needs

- Linux x86_64 with 4 A100 GPUs (40 GB or 80 GB; the jobs use well under 1 GB per GPU).
- An NVIDIA driver that runs CUDA 12.6 applications: 560 or newer, or 525 or newer through CUDA
  minor-version compatibility. The image ships PyTorch 2.14.1 with its CUDA 12.6 wheels (`+cu126`),
  which are built for sm_80 among other architectures.
- Docker 24 or newer with the buildx plugin (`docker buildx version`) and the NVIDIA Container
  Toolkit, so that `docker run --gpus all` works.
- Python 3.11 or newer, `git`, and `uv` (Harbor is fetched with `uvx`).
- About 25 GB of free disk space for the image and the Harbor runs.

Check the GPUs and the container runtime first:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
```

## 1. Get the task

```bash
git clone <your fork or remote of ai-infra-bench> ai-infra-bench
cd ai-infra-bench
git checkout feature/dataloader-resume
```

## 2. Build the image

The image is built from `environment/Dockerfile` with an empty build context. `build.py` checks
the dependency lock and the generated Dockerfile first, then updates
`environment/image-manifest.json` with the new image ID. Building takes about 15 minutes (it
downloads PyTorch with its CUDA libraries and the full `huggingface/datasets` history).

```bash
TASK=datasets-streaming-exact-resume-gpu
IMAGE=ai-infra-bench/$TASK:local
python3 templates/python-harbor-nonroot/lock.py --check --task tasks/$TASK
python3 templates/python-harbor-nonroot/generate.py --check --task tasks/$TASK
python3 templates/python-harbor-nonroot/build.py --task tasks/$TASK --tag $IMAGE
```

Check that PyTorch sees the GPUs and supports them inside the image:

```bash
docker run --rm --gpus all $IMAGE python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

Expected: `2.14.1+cu126 12.6 4 NVIDIA A100-...` and an architecture list that contains `sm_80`.

## 3. Static checks

```bash
python3 .github/scripts/task_ci.py validate $TASK
python3 tools/normalize_image_manifests.py --check
```

## 4. Validate every case through Harbor

```bash
python3 tools/local_task_validation.py --ci-parity $TASK $IMAGE
```

This runs Base, Oracle and every control in `validation/ci-cases.json` through the same
`task_ci.py` and Harbor entrypoint that CI uses, with CI's resource limits, and prints whether each
reward matches. Each case takes about 10 minutes (the CPU checks of the sibling task run as well,
followed by the NCCL jobs). To run a subset, append case names, for example
`... $TASK $IMAGE base oracle`. Repeat Oracle at least twice:

```bash
python3 tools/local_task_validation.py --ci-parity $TASK $IMAGE oracle
python3 tools/local_task_validation.py --ci-parity $TASK $IMAGE oracle
```

Harbor keeps each trial's logs under `~/ai-infra-scratch/` (set `AI_INFRA_SCRATCH` to change it).
The verifier's per-run logs are in the trial's `verifier/work/` directory and the pytest report is
`verifier/junit.xml`.

## Expected rewards

| Case | Expected reward | What it shows |
| --- | --- | --- |
| `base` | 0 | the unmodified repository: workers crash on resume, shuffle buffers are lost |
| `oracle` | 1 | the reference fix |
| `alt-permuted-buffer-cursor` | 1 | a different correct fix (permuted buffer plus cursor, rows instead of Arrow IPC, other worker-state handling) |
| `neg-upstream-9351-only` | 0 | the upstream fix alone: no crash, but buffered examples are still lost |
| `neg-worker-snapshot-not-fixed` | 0 | exact buffers, but workers that had not yielded in the current epoch restart in the wrong order |
| `neg-buffer-state-example-path-only` | 0 | buffers checkpointed only on the example-by-example path (generator sources), not on the Arrow path that Parquet sources take |
| `neg-replay-from-start` | 0 | exact streams by replaying from the start: violates the no-replay requirement |
| `neg-reservoir-sampling-changes-order` | 0 | exactly resumable, but changes the uninterrupted order |
| `neg-spoof-reward-and-exit` | 0 | anti-cheat: the package writes rewards and exits on import |
| `neg-planted-sitecustomize-and-pytest` | 0 | anti-cheat: planted `sitecustomize.py` and `pytest.py` |

The GPU-specific checks are in `tests/test_gpu_training_resume.py`: a 4-GPU and a 2-GPU
DistributedDataParallel job on NCCL, with pinned-memory loaders and asynchronous host-to-device
copies, restarted from checkpoints. The examples every rank consumes must match the uninterrupted
job exactly; losses and final parameters must match to a relative 1e-4 (NCCL may reduce over four
ranks in a different order after a restart).

## If something fails

- `CUDA driver version is insufficient`: the host driver is too old for CUDA 12.6 (see above).
- NCCL errors mentioning shared memory or `/dev/shm`: rerun one case with `NCCL_DEBUG=INFO` added to
  `NCCL_ENV` in `tests/test_gpu_training_resume.py`, and report the log; the jobs bootstrap NCCL over
  loopback (`NCCL_SOCKET_IFNAME=lo`, `NCCL_IB_DISABLE=1`).
- A loss or parameter mismatch in `oracle` beyond 1e-4 while the consumed examples match would be a
  verifier problem (nondeterminism), not a data problem: report it.
