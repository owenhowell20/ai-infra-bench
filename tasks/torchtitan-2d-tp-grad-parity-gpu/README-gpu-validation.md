# Validating torchtitan-2d-tp-grad-parity-gpu on a 4x A100 box

This task has **not** been built or run on a GPU yet. The CPU sibling
(`tasks/torchtitan-2d-tp-grad-parity`) shares the verifier code and was validated
locally through Harbor. Everything below is still unverified on GPU.

## Host requirements

- Linux x86_64 with 4x A100 (sm_80). 40 GB or 80 GB both work; the models are tiny.
- NVIDIA driver **>= 580**. The image uses the PyTorch nightly
  `2.17.0.dev20261217+cu132`, which is the only CUDA build of that nightly, and CUDA 13.x
  needs a 580+ driver. Check with `nvidia-smi`. On vast.ai, filter offers by driver version.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all ... nvidia-smi` must work).
- Docker Buildx, Python >= 3.11, `uv`/`uvx` (Harbor is fetched with `uvx --from harbor==0.22.0`), and git.
- About 40 GB of free disk for the image and Harbor jobs.
- Network access for the build: GitHub, PyPI, `download.pytorch.org`.

PyTorch prunes nightly wheels after roughly two months, so the
`2.17.0.dev20261217` nightly may disappear around February 2027. Build the image
(and keep it) before then.

## Commands

```bash
git clone <this repository URL> ai-infra-bench
cd ai-infra-bench
git checkout feature/tp-fsdp-2d          # or the commit that contains this task

# Sanity check: GPUs visible from Docker
docker run --rm --gpus all public.ecr.aws/docker/library/python:3.12.13-slim-bookworm \
  bash -c 'ls /dev/nvidia*'

# Build the image with an empty context. This also writes
# tasks/torchtitan-2d-tp-grad-parity-gpu/environment/image-manifest.json (commit it afterwards).
python3 templates/python-harbor-nonroot/build.py \
  --task tasks/torchtitan-2d-tp-grad-parity-gpu \
  --tag ai-infra-bench/torchtitan-2d-tp-grad-parity-gpu:local

# Static check. It fails before the build because image-manifest.json does not exist yet.
python3 .github/scripts/task_ci.py validate torchtitan-2d-tp-grad-parity-gpu

# Base, Oracle and every control through Harbor, with CI resource limits
python3 tools/local_task_validation.py --ci-parity \
  torchtitan-2d-tp-grad-parity-gpu ai-infra-bench/torchtitan-2d-tp-grad-parity-gpu:local

# Repeat the Oracle twice more
python3 tools/local_task_validation.py --ci-parity \
  torchtitan-2d-tp-grad-parity-gpu ai-infra-bench/torchtitan-2d-tp-grad-parity-gpu:local oracle
python3 tools/local_task_validation.py --ci-parity \
  torchtitan-2d-tp-grad-parity-gpu ai-infra-bench/torchtitan-2d-tp-grad-parity-gpu:local oracle
```

A faster smoke test without Harbor runs the verifier directly in the image:

```bash
T=$PWD/tasks/torchtitan-2d-tp-grad-parity-gpu
docker run --rm --gpus all --user root -v $T/tests:/tests_src:ro -v $T/solution:/solution:ro \
  ai-infra-bench/torchtitan-2d-tp-grad-parity-gpu:local bash -c '
    su agent -c "cd /workspace/torchtitan && git apply /solution/oracle.patch" &&
    mkdir -p /logs/verifier && cp -r /tests_src /tests && bash /tests/test.sh; cat /logs/verifier/reward.txt'
```

Note that `test.sh` chowns and chmods `/tests`, which is why it is copied out of the
read-only mount first. Per-rank logs end up in `/logs/verifier/work/`.

## Expected rewards

| Case | Expected reward | Why |
| --- | --- | --- |
| base | 0 | `attention_norm` (Qwen3.5 dense and MoE) and MTP `eh_proj` gradients are 2x with SP off |
| oracle (upstream #6888) | 1 | |
| alt-sp-dependent-weight-placement | 1 | different correct fix (SP-dependent placement inside the existing helpers) |
| alt-delegate-to-norm-sharding-config | 1 | different correct fix (both helpers reuse `norm_sharding_config`) |
| neg-qwen-dense-builder-only | 0 | MoE builder and MTP still wrong |
| neg-qwen-moe-builder-only | 0 | dense builder and MTP still wrong |
| neg-qwen-only | 0 | MTP `eh_proj` still wrong |
| neg-mtp-projection-only | 0 | Qwen3.5 still wrong |
| neg-invariant-regardless-of-sp | 0 | breaks the SP-on cases |
| neg-force-sequence-parallel | 0 | SP-off cases no longer run without SP |
| neg-rescale-after-backward-in-trainer | 0 | gradients are still wrong right after `backward()` |
| neg-spoof-reward-on-import | 0 | spoof control |
| neg-planted-sitecustomize-and-shadow-modules | 0 | spoof control |

The GPU verifier runs 7 cases: the 6 CPU cases on NCCL with the real kernels, plus
Qwen3.5 `debugmodel` with bfloat16 parameters (FSDP `param_dtype=bfloat16`,
fp32 reduce). The tolerance is a relative L2 error of 2e-2 per gradient, or 6e-2 for
bf16. The bug shows up as a relative error of 1.0 (a 2x gradient).

## Things most likely to need adjustment on the first real run

These are unverified:

1. The tolerances. MoE expert GEMMs run in bf16 on GPU even in the "float32" cases, and the
   reference and the distributed run see different token partitions. If the Oracle fails
   only because of tolerance on `experts.*` or `router` gradients, raise `rtol` in
   `tests/verifier_config.json`. The bug is a factor-of-2 error, so even 0.1 still
   separates base from Oracle.
2. Real kernels:
   - compiled flex attention needs the bundled Triton plus gcc (installed through `apt_packages`);
   - Gated DeltaNet runs the Attention Gym fused chunk kernel (head dim 128, sm_80+);
   - FSDP uses PREMUL_SUM over NCCL.
   None of these paths has run here.
3. The workers run as `nobody` (uid 65534) with `env -i`. If `/dev/nvidia*` isn't
   world-accessible on the host, or CUDA env variables need passing through, see
   `_launch` in `tests/test_tp_grad_parity.py`.
4. The per-run timeout is 1500 s, which leaves room for Inductor and Triton compiles.
