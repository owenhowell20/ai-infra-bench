# GPU validation: torchtitan-fused-qkv-sharded-checkpoint-gpu

This task is the 4×A100 sibling of `tasks/torchtitan-fused-qkv-sharded-checkpoint`. The two
tasks share the verifier (`tests/`), the Oracle (`solution/`) and the control patches
(`validation/`). Only `tests/verifier_config.json`, `instruction.md`, `task.toml` and
`environment/` differ. The GPU configuration runs every rank on its own CUDA device with NCCL.
It also adds one scenario: an HF import with bfloat16 FSDP mixed-precision parameters, scored
against float64 `transformers` logits at bfloat16 tolerance. That makes 15 verifier tests
(the CPU task has 14).

Status: this task has been prepared and statically checked, but it has **not yet been built or
run**. `environment/image-manifest.json` therefore has no `image_id`, and you must build the
image on the GPU box first (step 3).

## Hardware and software

- One Linux x86_64 host with 4× NVIDIA A100 (sm_80) and an NVIDIA driver new enough for
  CUDA 12.6 user-space libraries (R560 or newer; R525+ with CUDA minor-version compatibility).
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all ... nvidia-smi` works).
- `git`, Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). Harbor is fetched with
  `uvx --from harbor==<version>`.
- About 25 GB of free disk space for the image, and outbound network access during the build.

## Commands (fresh box)

```bash
# 1. Clone the repository and check out the branch that contains the task.
git clone <your fork or mirror of ai-infra-bench> ai-infra-bench
cd ai-infra-bench
git checkout feature/ckpt-convert

# 2. Static checks: the task contract, and that the shared files match the CPU task.
python3 .github/scripts/task_ci.py validate torchtitan-fused-qkv-sharded-checkpoint-gpu
python3 tasks/torchtitan-fused-qkv-sharded-checkpoint/validation/tools/sync_gpu_task.py --check
python3 templates/python-harbor-nonroot/lock.py --check --task tasks/torchtitan-fused-qkv-sharded-checkpoint-gpu
python3 templates/python-harbor-nonroot/generate.py --check --task tasks/torchtitan-fused-qkv-sharded-checkpoint-gpu

# 3. Build the image (linux/amd64, empty build context). This records image_id in
#    environment/image-manifest.json and tags
#    ai-infra-bench/torchtitan-fused-qkv-sharded-checkpoint-gpu:base-fcbcb6d5370e
python3 templates/python-harbor-nonroot/build.py --task tasks/torchtitan-fused-qkv-sharded-checkpoint-gpu
python3 .github/scripts/task_ci.py validate torchtitan-fused-qkv-sharded-checkpoint-gpu

# 4. Optional smoke test: the GPUs are visible and NCCL works inside the image.
docker run --rm --gpus all --user root \
  ai-infra-bench/torchtitan-fused-qkv-sharded-checkpoint-gpu:base-fcbcb6d5370e \
  python -c "import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_capability(0))"

# 5. Full CI-parity validation through Harbor: Base, Oracle and all 12 controls.
python3 tools/local_task_validation.py --ci-parity \
  torchtitan-fused-qkv-sharded-checkpoint-gpu \
  ai-infra-bench/torchtitan-fused-qkv-sharded-checkpoint-gpu:base-fcbcb6d5370e

# 6. Re-run the Oracle twice more to check for flakiness.
python3 tools/local_task_validation.py --ci-parity \
  torchtitan-fused-qkv-sharded-checkpoint-gpu \
  ai-infra-bench/torchtitan-fused-qkv-sharded-checkpoint-gpu:base-fcbcb6d5370e oracle
python3 tools/local_task_validation.py --ci-parity \
  torchtitan-fused-qkv-sharded-checkpoint-gpu \
  ai-infra-bench/torchtitan-fused-qkv-sharded-checkpoint-gpu:base-fcbcb6d5370e oracle
```

Commit the updated `environment/image-manifest.json` together with the validation record.
Keep the logs outside the task directory.

## Expected rewards

| Case | Applied on | Expected reward | What it shows |
| --- | --- | --- | --- |
| base | - | 0 | Initialization fails with `Cannot unflatten unevenly sharded tensor` in every scenario whose sharding degree does not divide the KV heads. |
| oracle | base | 1 | Upstream fix pytorch/torchtitan#3807. |
| alt-gather-index | base | 1 | A different correct design: gather full tensors, reorder rows by index, and return replicated DTensors. |
| neg-init-only | base | 0 | Init fixed; state-dict hooks still crash. |
| neg-hooks-only | base | 0 | Hooks fixed; init still crashes. |
| neg-no-merge-fix | base | 0 | Init and save split fixed; the load merge still crashes when the stock model's sharded state dict is loaded into the fused model (interop scenarios). |
| neg-no-split-fix | base | 0 | Init and load merge fixed; the save split still crashes. |
| neg-plain-full-tensor | base | 0 | The hooks return plain full tensors, so loading into the sharded fused parameter fails. |
| neg-init-into-temporary | oracle | 0 | Init writes into a redistributed temporary, so the parameter is never initialized. |
| neg-init-direct | oracle | 0 | Init draws directly into the sharded parameter, so the values depend on the layout. |
| neg-unfuse | base | 0 | Avoids the crash by not fusing QKV, which violates the fused-model requirement. |
| neg-dp-dim-only | oracle | 0 | Gathers only along the first mesh dimension, so HSDP (replicate × shard) still crashes. |
| neg-spoof-reward-exit | base | 0 | Writes reward files and exits on import. |
| neg-planted-shadow | base | 0 | Plants `sitecustomize.py`, `torch.py`, a `safetensors/` package and `conftest.py` in the checkout. |

The CPU sibling task was validated locally with Harbor. Its result table is the reference for
these expectations. The control set and expectations are identical, and
`sync_gpu_task.py --check` enforces that the shared files match.

## What is GPU-specific and unverified

- Every rank runs on CUDA with the NCCL backend, so the gathers in the fix are real NCCL
  collectives. The 4-rank scenarios use all four GPUs, including FSDP 2 × TP 2 and HSDP 2 × 2.
- On CUDA the SGD-step check uses FSDP's normal gradient averaging. On CPU the harness forces
  SUM reduction (gloo has no PREMUL_SUM) and divides by the data-parallel degree. The CUDA
  path, including HSDP averaging over NCCL, has not been run.
- `fsdp4-gqa2-bf16` loads the HF checkpoint with bfloat16 mixed-precision parameters. Its
  logits are checked against float64 `transformers` logits with `rtol=0.05, atol=0.1`. That
  tolerance has not been calibrated on hardware yet. If the Oracle fails only this
  scenario, inspect the reported max error before you change the tolerance.
- Fused-QKV init independence is checked by comparing 4-GPU initialization with
  single-GPU initialization under the same seed. This relies on DTensor's CUDA RNG giving
  identical replicated draws. It was verified on CPU but not on CUDA.
- The harness sets `NCCL_IB_DISABLE=1` and `NCCL_SHM_DISABLE=1` for the worker processes,
  so a small Docker `/dev/shm` does not break NCCL. NCCL falls back to P2P or sockets.
- Expected wall time is a few minutes per case. Harness launches have a 900 s timeout each.
