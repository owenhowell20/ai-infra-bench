# GPU validation: maxtext-pipeline-carried-weight-grads-gpu

This task has been prepared but not yet built or run on GPUs. It has no
`environment/image-manifest.json` yet, because the manifest must name a real image ID. Step 3 builds
the image and writes the manifest; after that, `task_ci.py validate` passes. Run the steps below on a fresh Linux x86_64 machine with 4 A100 GPUs.

The verifier, harness, Oracle patch and control patches are identical to the CPU sibling task
(`tasks/maxtext-pipeline-carried-weight-grads`). Only these files differ:

- `tests/verifier_config.json`: the harness runs on 4 CUDA devices instead of 4 simulated CPU devices.
- `environment/Dockerfile`: linux/amd64, with `JAX_PLATFORMS=cuda` and no CPU device simulation.
- `environment/lock/requirements.txt`: `jax[cuda12]==0.11.1` (with jax-cuda12-plugin/pjrt 0.11.1 and the
  CUDA 12.9 pip wheels). Everything else is pinned to the same versions as the CPU lock.
- `instruction.md`: the paragraph that describes the environment.

## 1. Prerequisites

- 4 x A100 (sm_80). The task uses no FP8.
- An NVIDIA driver recent enough for CUDA 12.9 wheels (R575 or newer is the safe choice; older 12.x
  drivers rely on CUDA minor-version compatibility).
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all` works) and the buildx plugin.
- Python 3.11 or newer, `git`, and `uv`. The validation script fetches Harbor with `uvx`.

```bash
nvidia-smi
docker run --rm --gpus all public.ecr.aws/docker/library/python:3.12.13-slim-bookworm true
```

## 2. Get the task

```bash
git clone <this repository URL> ai-infra-bench
cd ai-infra-bench
git checkout feature/jax-pipeline
TASK=maxtext-pipeline-carried-weight-grads-gpu
IMAGE=ai-infra-bench/$TASK:local
```

## 3. Build the image and record it

```bash
docker build --platform linux/amd64 -t "$IMAGE" "tasks/$TASK/environment"
# Optional: confirm that JAX sees the 4 GPUs inside the image.
docker run --rm --gpus all "$IMAGE" python -c "import jax; print(jax.__version__, jax.devices())"
# Expected: 0.11.1 [CudaDevice(id=0), CudaDevice(id=1), CudaDevice(id=2), CudaDevice(id=3)]

# Write environment/image-manifest.json for the image just built.
IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$IMAGE")
python3 - "$TASK" "$IMAGE_ID" <<'EOF'
import hashlib, json, pathlib, sys
env = pathlib.Path("tasks") / sys.argv[1] / "environment"
files = {name: hashlib.sha256((env / name).read_bytes()).hexdigest()
         for name in ("Dockerfile", "lock/requirements.txt", "lock/manifest.json")}
(env / "image-manifest.json").write_text(json.dumps({"image_id": sys.argv[2], "files": files}, indent=2) + "\n")
EOF
python3 tools/normalize_image_manifests.py
python3 tools/normalize_image_manifests.py --check
python3 .github/scripts/task_ci.py validate "$TASK"
```

## 4. Run the full validation (Base, Oracle and every control)

```bash
python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE"
# Run the Oracle twice more to check for flakiness:
python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE" oracle
python3 tools/local_task_validation.py --ci-parity "$TASK" "$IMAGE" oracle
```

Expected rewards:

| Case | Expected reward | What it is |
| --- | --- | --- |
| base | 0 | Upstream parent commit: `AttributeError` on `jax.ad_checkpoint.name_p` for every `pipeline_fsdp_ag_per_repeat` case with iteration remat on, and wrong drain gradients with `pipeline_bsw_no_carry=False`. |
| oracle | 1 | Upstream fix (AI-Hypercomputer/maxtext commit 3fd885de1, PR #5925). |
| alt-drain-regather | 1 | Re-gathers the last repeat's weights for the drain instead of binding the carried copy. |
| alt-primitive-name | 1 | Matches the checkpoint-name primitive by name instead of `save_only_these_names`. |
| alt-unstop-carry | 1 | Lets the gradient flow through the carried weights instead of binding them. |
| neg-remat-policy-only | 0 | Fixes only the crash; the carry-mode drain gradient stays wrong. |
| neg-drain-only | 0 | Fixes only the drain gradient; the crash stays. |
| neg-ignore-carry-option | 0 | Treats `pipeline_bsw_no_carry=False` as `True` (re-gathers every repeat). |
| neg-carry-forces-phase-split | 0 | Silently switches carry mode to the phase-split schedule. |
| neg-standard-pipeline-fallback | 0 | Uses the standard circular pipeline for every configuration. |
| neg-planted-early-exit | 0 | A planted `sitecustomize.py` that exits the harness early with status 0. |

The verifier runs 14 tests (10 layer-parity cases, 2 carry/no-carry structure checks and 2 `train.py`
parity runs). On the CPU sibling task a full verifier pass takes about 1 to 2 minutes; on GPUs most of
the time is JAX compilation.

## 5. Quick check without Harbor (optional)

This runs the verifier directly in a throwaway container with the Oracle applied:

```bash
docker run --rm --gpus all \
  -v "$PWD/tasks/$TASK/tests:/tests-src:ro" -v "$PWD/tasks/$TASK/solution:/solution:ro" \
  "$IMAGE" bash -c '
    set -e
    cp -r /tests-src /tests
    su agent -c "bash /solution/solve.sh"
    mkdir -p /logs/verifier
    bash /tests/test.sh
    cat /logs/verifier/reward.json'
```

Expected output ends with `{"reward":1,...}`. Without the `solve.sh` line it ends with `{"reward":0,...}`.

## What is not yet verified on GPUs

- The image has not been built and nothing has run on CUDA.
- The structural check compares compiled all-gather and collective-permute counts between
  `pipeline_bsw_no_carry=False` and `True`. On the CPU the counts are 3 vs 6 all-gathers with equal
  permutes. GPU XLA can combine or schedule collectives differently. The check only needs fewer
  all-gathers with the carry and equal permutes, but this has not been confirmed on GPUs.
- The tolerances (1e-4 relative) assume `matmul_precision=highest`, which the verifier sets, so A100
  TF32 matmuls are not used. Nondeterministic GPU reductions should stay well below that bound.
