# Float rewards and non-NVIDIA accelerators (design note, #142)

Status: **open, needs a maintainer decision.** Nothing in this note is implemented
beyond the guard rails listed under "Current behaviour".

Some proposed tasks (for example the Ascend-based task in PR #120) produce a
fractional verifier reward such as a parity score or a speedup ratio, rather than
pass/fail. The benchmark is currently built around binary rewards end to end.

## Current behaviour

- `validation/ci-cases.json`: `expected_reward` must be the integer `0` or `1`
  (`task_ci.py validate`), and `check-result` compares the Harbor reward exactly.
- `tools/eval_receipt.py emit` records whatever numeric reward Harbor reports.
- `tools/eval_receipt.py summarize` and `repetition_statistics` require binary
  rewards. A non-excluded receipt whose reward is anything other than `0`/`1`
  (or `0.0`/`1.0`) now makes `summarize` fail with an error that names the
  offending trials (CLI exit code 2). Before this change such receipts were
  silently dropped from pass statistics, which biased `pass_rate`. Missing
  rewards (`null`, already excluded as `missing_reward`) are still skipped.
- The website leaderboard (`website/scripts/leaderboard-statistics.mjs`)
  computes pass rates and Wilson intervals and assumes binary rewards.

## Options

1. **Tolerance or range in `ci-cases.json`.** Allow `expected_reward` to be a
   number or a `{"min": x, "max": y}` range (or `{"value": x, "abs_tol": t}`) and
   teach `check-result` to compare within it. This only covers CI validation of
   Base/Oracle/control cases; it says nothing about how agent scores are ranked.
   A schema bump (`ai_infra_bench_validation_cases.v3`) keeps v2 manifests exact.
2. **Mean reward with bootstrap confidence intervals.** For float-reward tasks,
   report mean reward per group with a percentile bootstrap CI instead of pass
   rate plus Wilson CI. `eval_receipt.py` already has a paired bootstrap; paired
   comparison would use a paired bootstrap or Wilcoxon signed-rank instead of
   McNemar. Pass rate and mean reward must not be averaged together.
3. **Separate leaderboard track.** Keep the main leaderboard binary and publish
   float-reward tasks in a separate, explicitly labelled track (or require each
   such task to declare a threshold that maps its score to pass/fail, so it can
   join the binary track with a documented cut-off). This keeps existing
   numbers comparable across releases.

These can be combined: option 1 is needed for any float task to pass CI at all,
and options 2 or 3 decide how its results are reported.

## Accelerators beyond NVIDIA

A `B200` runner class is declared in `.github/runner-classes.json` (see
`.github/GPU-RUNNERS.md`), but its self-hosted runner still has to be provisioned.
Ascend NPU tasks need more than a runner class:

- real Ascend hardware registered as a self-hosted runner (likely arm64, which
  `hardware-check` currently rejects);
- non-NVIDIA device detection in `task_ci.py hardware-check` (for example
  `npu-smi info` instead of `nvidia-smi`) and in `gpu_pool.py` /
  `ci_gpu_docker.py`, which lease devices by NVIDIA UUID and request the
  Docker `gpu` capability;
- a task schema convention for declaring NPUs (Harbor's `gpus`/`gpu_types`
  fields are NVIDIA-oriented).

Until that exists, Ascend tasks can only be validated locally with an overlay
runner class (see `examples/runner-classes.h20-3e.json` for the format).
