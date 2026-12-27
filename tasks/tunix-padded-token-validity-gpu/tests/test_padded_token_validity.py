"""Padded dist_rl batches whose real tokens share the pad ID (pad_id == eos_id).

This trusted process never imports candidate code. Each scenario is one RL
step of `StandardRLProgram` with a real `DistributedRLEngine`, an actor
`TrainerWorker` around `PeftTrainer`, and a reference `InferenceWorker` around
the RL reference core, all on tiny randomly initialised Qwen3 models
(`tunix_harness.py`). Rollouts are random per verifier run and contain an EOS
(= pad ID) in the middle of every completion, pad-valued tokens inside
tool-observation spans (action mask 0), and, for some prompts, a BOS equal to
the pad ID.

Per scenario:
1. `score`: the pristine base tree scores every trajectory unpadded with an
   explicit causal mask (independent of tunix's batching helpers); the
   sampler log-probs given to the program are these actor log-probs plus noise.
2. `truth`: the pristine base tree (root-owned /opt/tunix-reference) runs the
   scenario with a pad ID that no real token uses, where token-ID validity is
   correct by construction.
3. `candidate`: the agent's checkout runs the same scenario, as the agent user,
   with pad_id == eos_id == 0.

All comparisons happen here.
"""

import functools
import json
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys

import numpy as np
import pytest
import verifier_lib

CANDIDATE_USER = "agent"
CANDIDATE_SRC = "/workspace/tunix"
REFERENCE_SRC = "/opt/tunix-reference"
# test.sh installs the harness here, readable by the candidate user; /tests
# itself stays root-only.
RUN_DIR = "/opt/tunix-verifier"
HARNESS = os.path.join(RUN_DIR, "tunix_harness.py")
LOG_DIR = "/logs/verifier/work"
RUN_TIMEOUT_SEC = 1200
MAX_RESULT_BYTES = 64 << 20
JAX_PLATFORMS = os.environ.get("TUNIX_VERIFIER_JAX_PLATFORMS", "cpu")
# Every harness run must report this JAX default backend ("cpu" or "gpu").
EXPECTED_BACKEND = os.environ.get("TUNIX_VERIFIER_EXPECT_BACKEND", "cpu")

VOCAB = 48
EOS = 0
TRUTH_PAD = VOCAB - 1  # never used by a real token
DISTINCT_PAD = VOCAB - 2  # never used by a real token either
G = 4
P_MAX = 10
C_MAX = 14

# The tolerances the instruction states.
LOGP_ATOL = 2e-4
UPDATE_RTOL = 2e-3

SCENARIOS = {
    # One GRPO step; reference KL (low-variance estimator); in-loss sampler
    # agreement; three microbatches, the last with a filler row.
    "grpo": dict(algo=dict(kind="grpo", beta=0.04), mini_batch_size=2, micro=3),
    # Two optimizer steps (mini-batch < batch), so the program re-scores the
    # batch under the actor for sampler-trainer agreement and token-level TIS.
    "grpo_tis": dict(algo=dict(kind="grpo", beta=0.04, sampler_is="token"),
                     mini_batch_size=1, batch_size=2, micro=4,
                     logps_micro_batch_size=3),
    # A custom PolicyLossFn callable as the program's loss_fn.
    "custom_loss": dict(algo=dict(kind="grpo", beta=0.04), mini_batch_size=2,
                        micro=8, custom_loss=True, ref_chunk_size=5),
    # PPO policy loss, then a critic TrainerWorker on the same microbatches.
    "ppo": dict(algo=dict(kind="ppo", beta=0.04), mini_batch_size=2, micro=8,
                critic=True),
    # Sequence-packed microbatches (segment metadata) must be unaffected.
    "packed": dict(algo=dict(kind="grpo", beta=0.04), mini_batch_size=2,
                   micro=2, packed=True, packed_len=48),
    # A pad ID that no real token uses must be unaffected.
    "distinct_pad": dict(algo=dict(kind="grpo", beta=0.04), mini_batch_size=2,
                         micro=8),
}

_RUN_SEED = int.from_bytes(os.urandom(4), "little")
_counter = iter(range(10**6))


def _rollouts(rng):
  groups = {}
  for p in range(2):
    plen = int(rng.integers(3, 9))
    prompt = rng.integers(1, VOCAB - 2, size=plen).tolist()
    if p == 0:
      prompt[0] = EOS  # a BOS that shares the pad ID
    grp = []
    for _ in range(G):
      turn1 = rng.integers(1, VOCAB - 2, size=int(rng.integers(1, 5))).tolist()
      tool = rng.integers(1, VOCAB - 2, size=int(rng.integers(1, 4))).tolist()
      tool[int(rng.integers(0, len(tool)))] = EOS
      turn2 = rng.integers(1, VOCAB - 2, size=int(rng.integers(1, 8))).tolist()
      completion = turn1 + [EOS] + tool + turn2 + [EOS]
      mask = [1] * (len(turn1) + 1) + [0] * len(tool) + [1] * (len(turn2) + 1)
      grp.append(dict(prompt=prompt, completion=completion, action_mask=mask,
                      reward=float(rng.normal())))
    groups[f"prompt{int(rng.integers(10**6))}_{p}"] = grp
  return groups


def _spec(groups, rng, **over):
  spec = dict(vocab=VOCAB, G=G, P=P_MAX, C=C_MAX, groups=groups,
              actor_seed=int(rng.integers(1, 10**6)),
              ref_seed=int(rng.integers(1, 10**6)),
              critic_seed=int(rng.integers(1, 10**6)),
              lr=0.5, temperature=float(rng.choice([0.8, 1.0, 1.25])),
              max_steps=1, eos_id=EOS)
  spec.update(over)
  return spec


def _kill_candidate_processes():
  verifier_lib.terminate_agent_processes(
      pwd.getpwnam(CANDIDATE_USER).pw_uid, max_rounds=100)


def _read_result(path):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
  with os.fdopen(fd, "rb") as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
      raise AssertionError("harness result is not a bounded regular file")
    return json.loads(stream.read())


def _run(spec, candidate):
  """Runs the harness; candidate runs as the agent user on its checkout."""
  run_id = f"{next(_counter):03d}-{'cand' if candidate else 'ref'}"
  case_dir = os.path.join(RUN_DIR, "cases", run_id)
  shutil.rmtree(case_dir, ignore_errors=True)
  os.makedirs(case_dir, mode=0o755)
  if not candidate:
    os.chmod(case_dir, 0o700)
  spec_path = os.path.join(case_dir, "spec.json")
  with open(spec_path, "w") as stream:
    json.dump(spec, stream)
  os.chmod(spec_path, 0o644)
  out_dir = os.path.join(case_dir, "out")
  os.makedirs(out_dir)
  env = {
      "PATH": "/usr/local/bin:/usr/bin:/bin",
      "JAX_PLATFORMS": JAX_PLATFORMS,
      "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
      "TF_CPP_MIN_LOG_LEVEL": "2",
  }
  # The harness env is built from scratch; keep the GPU assignment the runner gave this container.
  if EXPECTED_BACKEND == "gpu" and "CUDA_VISIBLE_DEVICES" in os.environ:
    env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
  if candidate:
    pw = pwd.getpwnam(CANDIDATE_USER)
    os.chown(out_dir, pw.pw_uid, pw.pw_gid)
    os.chmod(out_dir, 0o700)
    env.update({"HOME": pw.pw_dir, "USER": CANDIDATE_USER,
                "PYTHONPATH": CANDIDATE_SRC, "PYTHONDONTWRITEBYTECODE": "1"})
    argv = ["/usr/bin/setpriv", f"--reuid={pw.pw_uid}", f"--regid={pw.pw_gid}",
            "--clear-groups", "--no-new-privs", sys.executable, HARNESS]
    cwd = CANDIDATE_SRC
  else:
    os.chmod(out_dir, 0o700)
    # -I: the trusted reference run ignores PYTHONPATH and the working
    # directory; the harness adds /opt/tunix-reference from the spec.
    argv = [sys.executable, "-I", HARNESS]
    cwd = RUN_DIR
  result_path = os.path.join(out_dir, "result.json")
  os.makedirs(LOG_DIR, exist_ok=True)
  log_path = os.path.join(LOG_DIR, f"{run_id}.log")
  try:
    with open(log_path, "w") as log:
      proc = subprocess.Popen(argv + [spec_path, result_path], stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True,
                              cwd=cwd, env=env)
      try:
        rc = proc.wait(timeout=RUN_TIMEOUT_SEC)
      except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        rc = None
  finally:
    if candidate:
      _kill_candidate_processes()
  tail = open(log_path, errors="replace").read()[-3000:]
  if rc is None:
    raise AssertionError(f"{run_id} did not finish in {RUN_TIMEOUT_SEC}s\n{tail}")
  if rc != 0 or not os.path.exists(result_path):
    raise AssertionError(f"{run_id} failed (exit code {rc})\n{tail}")
  return _read_result(result_path)


@functools.lru_cache(maxsize=None)
def scenario(name):
  """Runs one scenario (score, truth, candidate) and returns all observations."""
  rng = np.random.default_rng([_RUN_SEED, list(SCENARIOS).index(name)])
  groups = _rollouts(rng)
  base = _spec(groups, rng, **SCENARIOS[name])
  scored = _run(dict(base, mode="score", src=REFERENCE_SRC, pad_id=TRUTH_PAD),
                candidate=False)
  score = scored.get("scores")
  if not isinstance(score, dict) or len(score) != 2 * G:
    raise AssertionError("reference scoring returned an unexpected result")
  for pid, grp in groups.items():
    for gi, traj in enumerate(grp):
      actor = np.asarray(score[f"{pid}/{gi}"]["actor"], np.float64)
      traj["old_logprobs"] = (
          actor + rng.normal(0.0, 0.15, size=actor.shape)).tolist()
  truth = _run(dict(base, src=REFERENCE_SRC, pad_id=TRUTH_PAD),
               candidate=False)
  cand_pad = DISTINCT_PAD if name == "distinct_pad" else EOS
  candidate = _run(dict(base, pad_id=cand_pad), candidate=True)
  for label, obs in (("score", scored), ("reference", truth),
                     ("candidate", candidate)):
    if obs.get("backend") != EXPECTED_BACKEND:
      raise AssertionError(
          f"{name}: {label} run used JAX backend {obs.get('backend')!r},"
          f" expected {EXPECTED_BACKEND!r}")
  return dict(groups=groups, score=score, truth=truth, candidate=candidate,
              cand_pad=cand_pad, packed=bool(base.get("packed")))


def _rows(obs, groups, pad):
  """Maps (prompt_id, group_index) to the padded row holding that trajectory."""
  found = {}
  for row in obs["rows"]:
    prompt_row, comp_row = row["prompt_ids"], row["completion_ids"]
    for pid, grp in groups.items():
      for gi, traj in enumerate(grp):
        n = min(len(traj["completion"]), len(comp_row))
        k = len(traj["prompt"])
        if (comp_row[:n] == traj["completion"][:n]
            and all(t == pad for t in comp_row[n:])
            and k <= len(prompt_row)
            and prompt_row[len(prompt_row) - k:] == traj["prompt"]
            and all(t == pad for t in prompt_row[:len(prompt_row) - k])):
          if (pid, gi) in found:
            raise AssertionError(f"trajectory {(pid, gi)} trained twice")
          found[(pid, gi)] = (row, n)
  expected = {(pid, gi) for pid, grp in groups.items() for gi in range(len(grp))}
  if set(found) != expected:
    raise AssertionError(
        f"microbatches did not carry every trajectory exactly once: missing"
        f" {sorted(expected - set(found))}")
  return found


def _loss_positions(groups, key, n):
  mask = np.asarray(groups[key[0]][key[1]]["action_mask"][:n]) > 0
  return mask


def _compare_rows(name, field, against="truth"):
  s = scenario(name)
  groups = s["groups"]
  cand = _rows(s["candidate"], groups, s["cand_pad"])
  ref = _rows(s["truth"], groups, TRUTH_PAD)
  worst = 0.0
  for key, (row, n) in ref.items():
    pos = _loss_positions(groups, key, n)
    expected = row[field]
    if against == "score":
      expected = s["score"][f"{key[0]}/{key[1]}"]["ref"]
    got = cand[key][0][field]
    if expected is None:
      assert got is None, f"{name}: {field} unexpectedly present"
      continue
    assert got is not None, f"{name}: {field} missing from the trainer batch"
    diff = np.abs(np.asarray(got[:n], np.float64)[pos]
                  - np.asarray(expected[:n], np.float64)[pos])
    assert np.all(np.isfinite(diff)), f"{name}: non-finite {field} for {key}"
    worst = max(worst, float(diff.max(initial=0.0)))
  return worst


def _update_error(name, which="actor_delta"):
  s = scenario(name)
  truth, cand = s["truth"][which], s["candidate"][which]
  assert set(truth) == set(cand), f"{name}: parameter sets differ"
  num = den = 0.0
  for k, t in truth.items():
    t = np.asarray(t, np.float64)
    c = np.asarray(cand[k], np.float64)
    assert c.shape == t.shape, f"{name}: parameter {k} has a different shape"
    assert np.all(np.isfinite(c)), f"{name}: non-finite update for {k}"
    num += float(np.sum((c - t) ** 2))
    den += float(np.sum(t ** 2))
  assert den > 1e-8, f"{name}: the reference step did not move the parameters"
  return (num / den) ** 0.5


# ------------------------------------------------------------------- tests


@pytest.mark.parametrize("name", ["grpo", "custom_loss", "ppo"])
def test_reference_logps_for_kl(name):
  s = scenario(name)
  # Sanity of the reference itself against unpadded scoring.
  sanity = 0.0
  for key, (row, n) in _rows(s["truth"], s["groups"], TRUTH_PAD).items():
    pos = _loss_positions(s["groups"], key, n)
    ind = np.asarray(s["score"][f"{key[0]}/{key[1]}"]["ref"][:n])[pos]
    sanity = max(sanity, float(np.abs(
        np.asarray(row["ref_per_token_logps"][:n])[pos] - ind).max()))
  assert sanity <= LOGP_ATOL, f"verifier reference disagrees ({sanity})"
  err = _compare_rows(name, "ref_per_token_logps", against="score")
  assert err <= LOGP_ATOL, (
      f"{name}: reference log-probs differ from unpadded scoring by {err:.3g}")


def test_grpo_update():
  err = _update_error("grpo")
  assert err <= UPDATE_RTOL, f"GRPO parameter update relative error {err:.3g}"


def test_sampler_agreement_rescoring():
  err = _compare_rows("grpo_tis", "old_per_token_logps")
  assert err <= LOGP_ATOL, (
      f"actor re-scoring for sampler agreement differs by {err:.3g}")
  err = _compare_rows("grpo_tis", "sampler_is_weights")
  assert err <= 1e-3, f"token TIS weights differ by {err:.3g}"


def test_grpo_tis_update():
  err = _update_error("grpo_tis")
  assert err <= UPDATE_RTOL, f"GRPO+TIS parameter update relative error {err:.3g}"


def test_custom_policy_loss_update():
  err = _update_error("custom_loss")
  assert err <= UPDATE_RTOL, (
      f"custom PolicyLossFn parameter update relative error {err:.3g}")


def test_ppo_policy_update():
  err = _update_error("ppo")
  assert err <= UPDATE_RTOL, f"PPO policy update relative error {err:.3g}"


def test_ppo_value_update():
  err = _update_error("ppo", "critic_delta")
  assert err <= UPDATE_RTOL, f"PPO critic update relative error {err:.3g}"


@pytest.mark.parametrize("name", ["grpo", "grpo_tis", "custom_loss", "packed"])
def test_precompile_layout_matches_microbatches(name):
  layout = scenario(name)["candidate"].get("layout")
  assert layout is not None, f"{name}: no precompile layout reported"
  assert layout["dummy"] == layout["real"], (
      f"{name}: trainer precompile dummy {layout['dummy']} differs from the"
      f" real microbatch {layout['real']}")


def test_sequence_packed_unchanged():
  err = _update_error("packed")
  assert err <= UPDATE_RTOL, f"packed update relative error {err:.3g}"


def test_distinct_pad_unchanged():
  err = _compare_rows("distinct_pad", "ref_per_token_logps", against="score")
  assert err <= LOGP_ATOL, f"reference log-probs differ by {err:.3g}"
  err = _update_error("distinct_pad")
  assert err <= UPDATE_RTOL, f"update relative error {err:.3g}"


@pytest.mark.parametrize("name", ["grpo", "grpo_tis", "custom_loss", "ppo"])
def test_microbatch_contents(name):
  s = scenario(name)
  groups = s["groups"]
  cand = _rows(s["candidate"], groups, s["cand_pad"])
  ref = _rows(s["truth"], groups, TRUTH_PAD)
  for key, (row, n) in ref.items():
    crow = cand[key][0]
    assert crow["completion_mask"][:n] == row["completion_mask"][:n], key
    assert not any(crow["completion_mask"][n:]), key
    adv_t = np.asarray(row["advantages"], np.float64)
    adv_c = np.asarray(crow["advantages"], np.float64)
    if adv_t.size > 1:
      adv_t, adv_c = adv_t[:n], adv_c[:n]
    np.testing.assert_allclose(adv_c, adv_t, rtol=0, atol=1e-5)
