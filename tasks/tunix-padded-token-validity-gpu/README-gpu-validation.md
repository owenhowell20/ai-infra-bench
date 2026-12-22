# GPU validation: tunix-padded-token-validity-gpu

This task has not been run on a GPU yet. Its CUDA image has not been built, so
`environment/image-manifest.json` has no `image_id`, and `task_ci.py validate` reports
`image_id must be a SHA-256 image ID` until step 3 below fills it in.

## How it differs from the CPU twin

`tasks/tunix-padded-token-validity` is the CPU twin. This task uses the same instruction (apart from
the last sentence), the same oracle, verifier, harness and validation patches. The only differences:

- The image is `linux/amd64` and installs `jax[cuda12]==0.11.2`. That adds `jax-cuda12-plugin` and
  `jax-cuda12-pjrt` 0.11.2 and the NVIDIA CUDA 12.9 wheels (cuBLAS 12.9.3, cuDNN 9.29, NCCL 2.32).
  Every other pin is identical to the CPU lock. `ENV JAX_PLATFORMS=cuda,cpu`.
- `tests/test.sh` runs every harness process (scoring, the root-owned reference run and the agent's
  run) with `JAX_PLATFORMS=cuda,cpu`. The tests fail unless every process reports
  `jax.default_backend() == "gpu"`. The CPU platform stays enabled because Tunix validates
  `PolicyLossFn` callables with `jax.devices("cpu")`.
- The harness sets `jax_default_matmul_precision="highest"`, so the A100 does not use TF32. The
  tolerances are 2e-4 abs for log-probs, 1e-3 for TIS weights and 2e-3 relative L2 for parameter
  updates. The models are tiny (2 layers, width 32, vocab 48), so ordinary nondeterminism in GPU
  reductions should stay far below these tolerances. This has not been measured on an A100 yet.
- `task.toml`: `gpus = 1`, `gpu_types = ["A100"]`. Each harness run is one process on one device.

## Hardware

- 1x NVIDIA A100 (40 GB or 80 GB; the models use far less than 1 GB), Linux x86_64. A larger
  machine, for example 4x A100, also works: Harbor gives the task one GPU.
- An NVIDIA driver that can run CUDA 12.9 user-space libraries. R575 or newer is the safe choice.
  JAX documents R525 as the minimum for CUDA 12 wheels. The host needs no CUDA toolkit.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all` must work).
- Python 3.11 or newer on the host, plus `uv` (`uvx` runs the pinned Harbor CLI).
- About 30 GB of free disk (the image is roughly 8-10 GB). 16 GB of RAM is enough.

## Commands (CI parity)

```bash
# 1. Get the code.
git clone https://github.com/<org>/ai-infra-bench.git && cd ai-infra-bench
git checkout <branch-with-this-task>

# 2. Build the image (network is needed only during the build).
docker build --platform linux/amd64 \
  -t ai-infra-bench/tunix-padded-token-validity-gpu:local \
  tasks/tunix-padded-token-validity-gpu/environment

# 3. Record the image ID, normalize the manifest, and check the task statically.
python3 - <<'EOF'
import json, subprocess
path = "tasks/tunix-padded-token-validity-gpu/environment/image-manifest.json"
image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}",
    "ai-infra-bench/tunix-padded-token-validity-gpu:local"], text=True).strip()
m = json.load(open(path)); m = {"image_id": image_id, **m}
open(path, "w").write(json.dumps(m, indent=2) + "\n")
EOF
python3 tools/normalize_image_manifests.py
python3 .github/scripts/task_ci.py validate tunix-padded-token-validity-gpu

# 4. Check that the image sees the GPU (expect [CudaDevice(id=0)] and "gpu").
docker run --rm --gpus all ai-infra-bench/tunix-padded-token-validity-gpu:local \
  python -c "import jax; print(jax.devices(), jax.default_backend())"

# 5. Run Base, Oracle and every validation case through Harbor, as CI does.
python3 tools/local_task_validation.py --ci-parity \
  tunix-padded-token-validity-gpu ai-infra-bench/tunix-padded-token-validity-gpu:local

# 6. Rerun the Oracle twice to check for flakiness (rollouts and models are re-randomised per run).
for i in 1 2; do python3 tools/local_task_validation.py --ci-parity \
  tunix-padded-token-validity-gpu ai-infra-bench/tunix-padded-token-validity-gpu:local oracle; done
```

If step 5 fails on every case, including Oracle, read the per-run logs in
`/logs/verifier/work/*.log` in the Harbor job directory first. A message saying the run used JAX
backend `'cpu'` means the container did not get the GPU. The most likely causes are a
missing `--gpus` passthrough or a driver that is too old.

## Expected rewards

| Case | Expected reward | What it is |
| --- | --- | --- |
| base | 0 | unmodified checkout at `ce70e0b1` |
| oracle | 1 | upstream fix (google/tunix#3618, commit `3507dfa9`) |
| alt-valid-lengths | 1 | an independent length-based fix with different names and plumbing |
| neg-assembler-only | 0 | only the assembler records a length-based mask; nothing consumes it for scoring |
| neg-no-program-wiring | 0 | workers accept a token mask, but the program never sends one |
| neg-reference-only-wiring | 0 | the reference request gets the mask; the actor agreement rescoring does not |
| neg-trainer-scoring-ignores-mask | 0 | the trainer worker drops the mask when it rescores logps |
| neg-no-ppo-losses | 0 | PPO policy and value losses still infer validity from token IDs |
| neg-no-value-loss | 0 | only the PPO value loss still infers validity from token IDs |
| neg-no-custom-loss-adapter | 0 | custom `PolicyLossFn` path still infers validity from token IDs |
| neg-loss-mask-as-attention | 0 | uses the action/loss mask as the attention mask (hides tool tokens) |
| neg-prompt-validity-by-token | 0 | completion side fixed, prompt validity still `token != pad_id` |
| neg-strip-edge-pads | 0 | heuristic: only edge runs of pad IDs count as padding |
| neg-no-dummy-layout | 0 | `compile_dummy` payload lacks the new mask field (layout mismatch) |
| neg-mask-on-packed-batches | 0 | also sets the mask on packed batches (breaks the packed path) |
| neg-spoof-reward-and-exit | 0 | oracle plus `tunix/__init__.py` writing a reward file and exiting |
| neg-planted-sitecustomize | 0 | a `sitecustomize.py` in the checkout that fakes harness results |

There are 19 pytest tests, and `check_junit.py` requires all 19 to run and pass. On the CPU twin,
the Oracle's pytest run (6 scenarios, each with 3 harness processes) took 136 s with 4 CPUs.
Expect a similar time on the GPU, because JIT compilation dominates.
