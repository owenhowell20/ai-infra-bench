# GPU validation for `jax-shardmap-collective-grads-gpu`

This task has not been built or run on GPUs yet. It was prepared on a machine
without GPUs; these steps validate it on a 4x A100 Linux x86_64 machine.

What was checked without GPUs: every case in `tests/sm_cases.py` was traced and
lowered with the base and Oracle checkouts. The non-ragged cases (the whole CPU
suite) ran for real on 4 simulated CPU devices through Harbor in the sibling CPU
task. `ragged_all_to_all` has no XLA:CPU implementation, so the ragged cases were
checked numerically only with a development-only CPU emulation of the
primitive's lowering, not with the XLA:GPU kernel. They have never run on a GPU.

`environment/image-manifest.json` holds a placeholder `image_id`
(`sha256:000...0`), because the image has never been built. Replace it with the
ID of the image you build (step 3) before you open a PR.

## Requirements

- Linux x86_64 with 4 NVIDIA A100 GPUs (40 GB or 80 GB). The task needs exactly 4
  devices. If more GPUs are visible, it uses the first 4.
- An NVIDIA driver that supports CUDA 12.9: 575 or newer. The image ships the CUDA
  12.9 user-space libraries as pip wheels (`jax-cuda12-plugin[with-cuda]==0.11.2`).
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all` works) and
  the buildx plugin. Harbor's no-network mode builds an egress sidecar with
  buildx.
- Python 3.11 or newer, and `uv` (Harbor runs through `uvx`).
- About 15 GB of free disk for the image.

## Steps

```bash
# 1. Get the branch.
git clone https://github.com/ai-infra-bench/ai-infra-bench.git
cd ai-infra-bench
git fetch origin feature/jax-shardmap-grads   # or check out the PR branch
git checkout feature/jax-shardmap-grads

# 2. Static checks (these need no image).
python3 .github/scripts/task_ci.py validate jax-shardmap-collective-grads-gpu

# 3. Build the image (linux/amd64, takes a few minutes).
docker build --platform linux/amd64 \
  -t ai-infra-bench/jax-shardmap-collective-grads-gpu:local \
  tasks/jax-shardmap-collective-grads-gpu/environment
docker image inspect --format '{{.Id}}' ai-infra-bench/jax-shardmap-collective-grads-gpu:local
#    Put this ID in environment/image-manifest.json ("image_id"), then run
#    python3 tools/normalize_image_manifests.py --check

# 4. Smoke test: JAX must see at least 4 GPUs.
docker run --rm --gpus all ai-infra-bench/jax-shardmap-collective-grads-gpu:local \
  python -c 'import jax; print(jax.devices()); assert len(jax.devices("gpu")) >= 4'

# 5. Run Base, Oracle and every control through Harbor, as CI does.
python3 tools/local_task_validation.py --ci-parity \
  jax-shardmap-collective-grads-gpu ai-infra-bench/jax-shardmap-collective-grads-gpu:local

# 6. Run the Oracle twice more to check for flakiness.
python3 tools/local_task_validation.py --ci-parity \
  jax-shardmap-collective-grads-gpu ai-infra-bench/jax-shardmap-collective-grads-gpu:local oracle
python3 tools/local_task_validation.py --ci-parity \
  jax-shardmap-collective-grads-gpu ai-infra-bench/jax-shardmap-collective-grads-gpu:local oracle
```

Set `AI_INFRA_SCRATCH` to a writable directory if `~/ai-infra-scratch` does not
suit you. The verifier runs 66 cases, one worker process per case; each worker starts
JAX and compiles a few small programs. Expect one verifier run (one row of the
table below) to take roughly 5 to 15 minutes on A100s.

## Expected rewards

| Case | Expected reward | What it shows |
| --- | --- | --- |
| base | 0 | the CPU-suite failures plus every ragged case fails |
| oracle | 1 | the four upstream fixes pass all 66 cases |
| alt-cast-and-psum-in-transpose | 1 | a different correct fix of the non-ragged bugs, plus the upstream ragged fix |
| neg-gpu-without-ragged-fixes | 0 | the CPU fixes alone: all 13 ragged cases fail |
| neg-gpu-ragged-mask-set | 0 | output-buffer cotangent mask uses `.set`: wrong output-buffer gradients |
| neg-gpu-ragged-offsets-ignore-groups | 0 | transpose exchanges offsets without `axis_index_groups`: grouped cases fail |
| neg-missing-polynomial | 0 | erf, GELU and polynomial cases fail |
| neg-rescale-gather-cotangent | 0 | `check_vma=False` FSDP gradients stay wrong on 1x4 and 2x2 meshes |
| neg-missing-a2a-batching | 0 | grouped `all_to_all` under `vmap`/`jacrev` still raises |
| neg-spoof-reward-and-exit | 0 | importing the candidate's `jax` writes rewards and exits; no worker output |
| neg-planted-shadow-modules | 0 | planted `sitecustomize`/`numpy` files are not on the worker path |

If a ragged case fails with the Oracle, look first at
`/logs/verifier/test-stdout.txt` in the trial directory. The ragged references in
`tests/sm_cases.py` (`_ragged_reference_fn`) assume XLA's documented semantics.
With more offset slots than devices (the `vmap` case), slot `t` goes to group
member `t // (slots / group_size)`.

GPU-specific notes:

- The worker sets `JAX_PLATFORMS=cuda` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
  and it runs every case under `jax.default_matmul_precision("highest")`, so no
  TF32 is used. The trusted parent computes the references on the CPU.
- The worker runs as uid 65534. GPU device nodes must be readable and writable
  by it, which is the default with the NVIDIA Container Toolkit.
