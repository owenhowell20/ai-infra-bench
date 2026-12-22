# Progress: training / distributed / JAX task work (WIP)

Snapshot taken 2026-12-21, while the task-builder agents were **still running**. This branch
(`wip/training-distributed-tasks`) collects everything that existed on disk at that moment. It is a
work-in-progress checkpoint, **not** a submission. **No task on this branch has passed a Harbor validation
run yet.**

## 1. What was attempted

16 agents each built a task pair: a CPU task, to be validated on a Mac, and a GPU twin for 4× A100, the only
GPU class CI has (`.github/runner-classes.json`). Each task must be anchored to a real, merged upstream fix.
One JAX idea (persistent compilation cache) was dropped on purpose: every real upstream fix is a small
single-file patch, the same profile as PR #156, which was closed as "too easy".

## 2. Tasks on this branch (5 pairs + 1 JAX CPU task)

| Task | Upstream | Base commit | Cases | `validate` (CPU / GPU) | GPU README | Harbor |
|---|---|---|---|---|---|---|
| `transformers-fsdp-train-parity` (+`-gpu`) | huggingface/transformers | `3117d533fd` | 12 | OK / missing image-manifest | yes | first attempt **errored** (Base: no reward file; Oracle: cancelled) |
| `accelerate-fsdp-reshard-resume` (+`-gpu`) | huggingface/accelerate (PR #3904 referenced) | `a89f2018e9` | 10 | OK / missing `validation/ci-cases.json` | yes | not run |
| `verl-fsdp-merged-lora-sync` (+`-gpu`) | verl-project/verl | `d45a68d588` | 11 | OK / OK (placeholder image_id) | yes | not run* |
| `pytorch-pipeline-zero-bubble-grads` (+`-gpu`) | pytorch/pytorch PR #181365 (fix `691662d340`) | `58a8f5918a` | 11 | OK / needs built image | yes | **CPU: all 11 cases pass real Harbor** (oracle 3×); GPU not yet run. Final branch: `feature/pipeline-schedule` (9647d3f) |
| `pytorch-cp-ring-attention-lengths` (+`-gpu`) | pytorch/pytorch (context parallel) | `46d55d7916` | 10 | missing image-manifest / stale image hash | yes | not run |
| `tokamax-masked-attention-rows` (CPU only; GPU twin not written yet) | openxla/tokamax commit `11de8718b1` (no PR number; copybara) | `b248938b64` | 11 | OK / — | — | not run; direct local run of the verifier: base 20/24 fail, oracle + alternative 0 fail, each negative fails 10–22 |

\* `tasks/verl-fsdp-merged-lora-sync-gpu/README-gpu-validation.md` says the CPU sibling is "fully validated".
That was written ahead of time and is **not true yet**: no Harbor results exist for it.

**Upstream anchors** have not been independently verified yet. Only the accelerate task records a PR number
(#3904). For the others, check the base commit and the fix PR before submitting.

Shared files changed: `.github/projects.json` and `NOTICE` gain `transformers`, `accelerate`, `verl` and
`pytorch`, merged from all five branches.

## 3. Not on this branch yet (still in progress when snapshotted)

These had no task files on disk yet; they were still researching upstream fixes or reproducing bugs:

- **PyTorch:** checkpoint conversion (`feature/ckpt-convert`), TP+FSDP 2-D (`feature/tp-fsdp-2d`), dataloader exact resume (`feature/dataloader-resume`).
- **JAX:** Orbax reshard, MaxText/Flax sharding rules, `shard_map` collective gradients, Grain resume, JAX pipeline parallelism, Tunix/MaxText GRPO (`feature/jax-*`).

Each lives in a local worktree (`/tmp/aib-<id>`) on the Mac and will be pushed when finished.

**JAX attention note:** the Pallas idea became `tokamax-masked-attention-rows`. The real fix is in tokamax's plain-JAX attention (softmax and chunked online softmax with fully masked rows), not in a Pallas kernel. No Pallas kernel runs on CPU: tokamax's A100 kernel uses `cp.async`, which interpret mode can't run, and the Pallas-Triton backend has been removed from JAX. The planned GPU twin (1× A100) adds tokamax's sm80 Pallas kernel with `split_k=2`, where base should give NaN. That's inferred from the code, not observed yet. Risk: the fix is about 40 lines across 2 files, so it may still be judged too easy.

## 4. Other branches already on the fork (`owenhowell20/ai-infra-bench`)

Issue fixes:

| Branch | Fixes |
|---|---|
| `feature/quick-wins` | quick wins |
| `feature/128_fix` | #128 |
| `feature/134_fix` | #134 |
| `feature/144_fix` | #144 |
| `feature/141_fix` | #141 |
| `feature/146_fix` | #146 |
| `feature/142_fix` | #142 |

The first five are stacked in that order.

Bug fixes: `feature/runner-v2-path_fix` and `feature/local-validate-replay_fix`. Both are independent and verified.

## 5. Running on a vast.ai machine

**Instance**
- Rent a **VM** offer, not the default container instance. Harbor starts its own Docker containers with GPUs, which doesn't work from inside a container.
- 4× A100 (80 GB preferred).
- NVIDIA driver **>= 580**: the verl GPU image uses CUDA 13.0 wheels.
- 250+ GB disk, 64+ GB RAM, 16+ vCPUs.

**Host check**
```bash
nvidia-smi                                                     # 4x A100, driver >= 580
docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L          # GPUs visible to containers
docker buildx version && python3.12 --version && uv --version
```

**Get the code**
```bash
git clone https://github.com/owenhowell20/ai-infra-bench.git && cd ai-infra-bench
git checkout wip/training-distributed-tasks
```

**Per task:** follow `tasks/<task>-gpu/README-gpu-validation.md`. It covers the build command, recording the
`image_id` in `image-manifest.json`, `validate`, `image-check`, and the Harbor matrix via
`tools/local_task_validation.py --ci-parity`, with the expected reward per case.

**Recommended order**
1. Run the **CPU** task first on the same box, using a `linux/amd64` build of `tasks/<task>/environment`. Nothing has passed Harbor yet, so this checks the verifier logic before you spend GPU time.
2. Then run the `-gpu` twin.

**Expect fixes to be needed.** The GPU twins have never been built. The pipeline, context-parallel and
transformers GPU dirs are missing `image-manifest.json`, and the accelerate GPU dir is missing its
`validation/ci-cases.json`.

## 6. Housekeeping on the Mac

- **Worktrees:** `/tmp/aib-*` hold the builders' live state.
- **Scratch:** `~/ai-infra-scratch-*` hold Harbor job outputs.
- **Docker queue:** `/tmp/aib-bin/dslot` is the fair lock the builders share.
- **Can delete:** `/tmp/jaxsrc-cc` (JAX source clone from the dropped cache task) and the untouched worktree `/tmp/aib-jax-compile-cache`.
