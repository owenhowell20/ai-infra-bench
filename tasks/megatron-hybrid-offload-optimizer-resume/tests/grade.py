"""Trusted grader for megatron-hybrid-offload-optimizer-resume (runs as root).

It draws fresh random inputs, launches the untrusted Megatron driver as the agent
user with torchrun on real GPUs, reads back raw tensors, and decides every check
itself: reference AdamW math in float64 for training trajectories, and exact
byte equality between uninterrupted and resumed runs.
"""

import io
import json
import math
import os
import random
import secrets
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from float_reward import write_float_reward_atomic  # noqa: E402

LOG_DIR = Path("/logs/verifier")
REWARD_TXT = LOG_DIR / "reward.txt"
REPO = "/workspace/Megatron-LM"
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
AGENT = "agent"

MILESTONES = {
    "gradient_routing": 0.25,
    "hybrid_optimizer_state": 0.25,
    "distributed_checkpoint_resume": 0.25,
    "legacy_checkpoint_resume": 0.25,
}
SUITE_TIMEOUT = {"regress": 900, "train": 900, "hdo": 900, "ckpt_dist": 1800, "ckpt_legacy": 1800}
SUITE_NPROC = {"regress": 2, "train": 2, "hdo": 1, "ckpt_dist": 2, "ckpt_legacy": 2}

DETAILS = {"cases": {}, "suites": {}}


# --------------------------------------------------------------------------- inputs
def _bf16_exact(t):
    return t.to(torch.bfloat16).to(torch.float32)


def _signed(gen, shape, low, high):
    mag = torch.empty(shape).uniform_(low, high, generator=gen)
    sign = torch.randint(0, 2, shape, generator=gen).to(torch.float32) * 2 - 1
    return _bf16_exact(mag * sign)


def make_spec():
    seed = secrets.randbits(31)
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    n_weights = 8
    fp32_indices = sorted(rng.sample(range(n_weights), 4))
    train_steps = 4
    save_step = rng.choice([2, 3])
    resume_steps = 3
    max_step = max(train_steps, save_step + resume_steps)
    fraction = round(rng.uniform(0.15, 0.35), 3)
    fractions = [("f0", 0.0), (f"f{int(fraction * 1000)}", fraction), ("f500", 0.5), ("f1000", 1.0)]
    # Half offload moves exactly the first two HybridDeviceOptimizer parameters to the CPU:
    # n0 < total / 2 <= n0 + n1.
    n2, n3 = rng.randint(33, 70), rng.randint(33, 70)
    n0 = rng.randint(33, 60)
    rt_sizes = [n0, rng.randint(max(33, n2 + n3 - n0), 120), n2, n3]
    # Both data-parallel ranks push each element the same way, so the averaged
    # gradient stays well away from zero (Adam's first steps are sign-like).
    coef0 = [_signed(gen, (16, 16), 0.5, 1.5) for _ in range(n_weights)]
    coef = [coef0, [_bf16_exact(c * torch.empty(16, 16).uniform_(0.5, 1.5, generator=gen)) for c in coef0]]
    bias0 = _signed(gen, (16,), 0.5, 1.5)
    bias_coef = [bias0, _bf16_exact(bias0 * torch.empty(16).uniform_(0.5, 1.5, generator=gen))]
    spec = {
        "seed": seed,
        "nonce": secrets.randbits(62),
        "init": [_bf16_exact(torch.empty(16, 16).uniform_(-0.5, 0.5, generator=gen)) for _ in range(n_weights)],
        "bias_init": _bf16_exact(torch.empty(16).uniform_(-0.3, 0.3, generator=gen)),
        "fp32_indices": fp32_indices,
        "coef": coef,
        "bias_coef": bias_coef,
        "step_scale": [0.0] + [rng.randint(32, 96) / 64.0 for _ in range(max_step)],
        "lam": 0.125,
        "lr": rng.choice([0.008, 0.01, 0.0125]),
        "wd": rng.choice([0.01, 0.02, 0.05]),
        "beta1": 0.9,
        "beta2": rng.choice([0.95, 0.99, 0.999]),
        "eps": 1e-8,
        "train_steps": train_steps,
        "save_step": save_step,
        "resume_steps": resume_steps,
        "train_fractions": fractions,
        "ckpt_fractions": fractions,
        "hdo_grad_init": _bf16_exact(torch.empty(64).uniform_(-0.5, 0.5, generator=gen)),
        "hdo_grad_values": [
            _signed(gen, (64,), 0.25, 1.5),
            _signed(gen, (64,), 0.25, 1.5),
            None,
            _signed(gen, (64,), 0.25, 1.5),
        ],
        "hdo_rt_init": [_bf16_exact(torch.linspace(-0.5, 0.5, n) * rng.uniform(0.5, 1.5)) for n in rt_sizes],
        "hdo_rt_grads": [[_signed(gen, (n,), 0.1, 1.0) for n in rt_sizes] for _ in range(5)],
        "hdo_rt_first": 3,
        "hdo_dummy_loaded": [_bf16_exact(torch.empty(n).uniform_(-1.0, 1.0, generator=gen)) for n in rt_sizes],
    }
    return spec


# --------------------------------------------------------------------------- reference math
class Adam64:
    """AdamW (decoupled weight decay, bias correction) in float64."""

    def __init__(self, init, lr, wd, beta1, beta2, eps):
        self.master = init.to(torch.float64).clone()
        self.m = torch.zeros_like(self.master)
        self.v = torch.zeros_like(self.master)
        self.t = 0
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, wd, beta1, beta2, eps

    def step(self, grad):
        grad = grad.to(torch.float64)
        self.t += 1
        self.master = self.master * (1.0 - self.lr * self.wd)
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad
        self.v = self.b2 * self.v + (1.0 - self.b2) * grad * grad
        bc1 = 1.0 - self.b1**self.t
        bc2 = 1.0 - self.b2**self.t
        denom = (self.v / bc2).sqrt() + self.eps
        self.master = self.master - self.lr * (self.m / bc1) / denom
        return self.master


def close(actual, reference, dtype):
    """Distance check against float64 math: one BF16 ulp for BF16 tensors, tight for FP32."""
    actual = actual.to(torch.float64)
    reference = reference.to(torch.float64)
    if actual.shape != reference.shape or not torch.isfinite(actual).all():
        return False
    diff = (actual - reference).abs()
    if dtype == torch.bfloat16:
        mag = torch.maximum(actual.abs(), reference.abs()).clamp_min(2.0**-40)
        ulp = torch.pow(2.0, torch.floor(torch.log2(mag)) - 7)
        return bool((diff <= ulp * 1.01 + 2e-6).all())
    return bool((diff <= 2e-6 + 2e-6 * reference.abs()).all())


def same_bytes(a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def same_snapshot(a, b):
    return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(
        same_bytes(a[k], b[k]) for k in a
    )


def _param_layout(spec, layout):
    """name -> (init, model dtype, weight decay)."""
    out = {}
    for index, init in enumerate(spec["init"]):
        fp32 = layout == "fp32" or (layout == "mixed" and index in spec["fp32_indices"])
        out[f"weights.{index}"] = (init, torch.float32 if fp32 else torch.bfloat16, spec["wd"], index)
    # Without an LR/WD scheduler every group keeps the configured weight decay (wd_mult is a
    # scheduler input), so the 1-D bias decays like the matrices; it still sits in its own group.
    out["bias"] = (spec["bias_init"], torch.float32 if layout == "fp32" else torch.bfloat16, spec["wd"], None)
    return out


def check_ddp_trajectory(spec, layout, trajectory):
    """Teacher-forced check of a DDP run: each update is recomputed from the reported weights."""
    layout_map = _param_layout(spec, layout)
    if not isinstance(trajectory, list) or len(trajectory) < 2:
        return "trajectory missing"
    if set(trajectory[0].keys()) != set(layout_map):
        return f"unexpected parameter names {sorted(trajectory[0].keys())}"
    for name, (init, dtype, wd, index) in layout_map.items():
        if trajectory[0][name].dtype != dtype:
            return f"{name}: dtype {trajectory[0][name].dtype} != {dtype}"
        if not same_bytes(trajectory[0][name], init.to(dtype)):
            return f"{name}: initial weights differ"
        adam = Adam64(init, spec["lr"], wd, spec["beta1"], spec["beta2"], spec["eps"])
        for step in range(1, len(trajectory)):
            current = trajectory[step - 1][name].to(torch.float32)
            scale = spec["step_scale"][step]
            grads = []
            for rank in range(2):
                coef = spec["coef"][rank][index] if index is not None else spec["bias_coef"][rank]
                g = coef * scale + spec["lam"] * current
                if dtype == torch.bfloat16:
                    g = g.to(torch.bfloat16).to(torch.float32)
                grads.append(g)
            grad = grads[0] * 0.5 + grads[1] * 0.5
            master = adam.step(grad)
            if not close(trajectory[step][name], master, dtype):
                delta = (trajectory[step][name].to(torch.float64) - master).abs().flatten()
                worst = int(delta.argmax())
                return (
                    f"{name}: step {step} differs from AdamW reference (max err {delta[worst].item():.3e} at "
                    f"element {worst}: got {trajectory[step][name].flatten()[worst].item():.6g}, "
                    f"expected {master.flatten()[worst].item():.6g}, "
                    f"previous {trajectory[step - 1][name].flatten()[worst].item():.6g})"
                )
    return None


# --------------------------------------------------------------------------- running the driver
def _agent_ids():
    import pwd

    entry = pwd.getpwnam(AGENT)
    return entry.pw_uid, entry.pw_gid


def _mkdir_agent(path, mode=0o700):
    uid, gid = _agent_ids()
    os.mkdir(path, mode)
    os.chown(path, uid, gid)
    os.chmod(path, mode)


def run_suite(suite, spec_path, work):
    out = work / f"out-{suite}"
    tmp = work / f"tmp-{suite}"
    _mkdir_agent(out)
    _mkdir_agent(tmp)
    nproc = SUITE_NPROC[suite]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "LD_PRELOAD", "TORCH_", "NCCL_", "MASTER_", "RANK", "WORLD_"))
    }
    env.update(
        HOME=str(tmp),
        TMPDIR=str(tmp),
        PYTHONPATH=REPO,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        CUDA_DEVICE_MAX_CONNECTIONS="1",
        NCCL_SOCKET_IFNAME="lo",
        NCCL_IB_DISABLE="1",
        OMP_NUM_THREADS="1",
        TRITON_CACHE_DIR=str(tmp / "triton"),
    )
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    worker = str(work / "hybrid_worker.py")
    if nproc == 1:
        cmd = [sys.executable, "-s", worker]
        env.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1")
    else:
        cmd = [
            sys.executable, "-s", "-m", "torch.distributed.run",
            "--nnodes=1", f"--nproc-per-node={nproc}",
            "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1",
            worker,
        ]
    cmd += ["--suite", suite, "--spec", str(spec_path), "--out", str(out)]
    full = ["timeout", "--kill-after=30s", f"{SUITE_TIMEOUT[suite]}s", "runuser", "-u", AGENT, "--"] + cmd
    with open(LOG_DIR / f"{suite}.log", "wb") as log:
        proc = subprocess.run(full, cwd=str(tmp), env=env, stdout=log, stderr=subprocess.STDOUT)
    DETAILS["suites"][suite] = {"exit": proc.returncode}
    return out


def _read_report(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 256 * 1024 * 1024:
            return None
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(fd)
    try:
        return torch.load(io.BytesIO(b"".join(chunks)), weights_only=True)
    except Exception:
        return None


class Reports:
    def __init__(self, out, spec, nproc):
        self.out, self.spec, self.nproc = out, spec, nproc

    def get(self, case):
        """Per-rank payloads, or an error string."""
        payloads = []
        for rank in range(self.nproc):
            payload = _read_report(self.out / f"{case}.rank{rank}.pt")
            if not isinstance(payload, dict):
                return f"report missing for rank {rank}"
            if payload.get("nonce") != self.spec["nonce"] or payload.get("rank") != rank:
                return f"report for rank {rank} is not from this run"
            if payload.get("status") != "ok":
                err = str(payload.get("error", ""))[-300:]
                return f"rank {rank} raised: {err}"
            payloads.append(payload)
        return payloads

    def complete(self, suite):
        done = self.get(f"done-{suite}")
        if isinstance(done, str):
            return False
        # Informational only: peak CUDA memory the suite's ranks reserved.
        DETAILS["suites"].setdefault(suite, {})["peak_reserved_mib"] = [
            round(int(p.get("peak_reserved_bytes", 0)) / 2**20, 1) for p in done
        ]
        return True


def record(milestone, case, problem):
    DETAILS["cases"][case] = {"milestone": milestone, "ok": problem is None, "problem": problem}
    return problem is None


# --------------------------------------------------------------------------- checks
def check_train(reports, spec):
    ok = True
    for fraction_name, _ in spec["train_fractions"]:
        for overlap in (1, 0):
            case = f"train-{fraction_name}-ov{overlap}"
            got = reports.get(case)
            problem = got if isinstance(got, str) else None
            if problem is None:
                t0, t1 = got[0]["trajectory"], got[1]["trajectory"]
                if len(t0) != spec["train_steps"] + 1 or len(t1) != len(t0):
                    problem = "wrong number of steps"
                elif not all(same_snapshot(a, b) for a, b in zip(t0, t1)):
                    problem = "data-parallel ranks hold different weights"
                else:
                    problem = check_ddp_trajectory(spec, "mixed", t0)
            ok &= record("gradient_routing", case, problem)
    return ok


def _hdo_grad_reference(spec, kind, dtype):
    """Reference for the two HDO parameters over the first two (gradient-bearing) steps."""
    results = []
    for owner_dtype in (torch.bfloat16, dtype):
        adam = Adam64(
            spec["hdo_grad_init"].to(owner_dtype), spec["lr"], spec["wd"], spec["beta1"], spec["beta2"], spec["eps"]
        )
        steps = []
        for value in spec["hdo_grad_values"][:2]:
            if kind == "decoupled_fp32":
                grad = value
            elif kind == "decoupled_bf16":
                grad = value.to(torch.bfloat16).to(torch.float32)
            else:
                grad = value.to(owner_dtype).to(torch.float32)
            steps.append(adam.step(grad).clone())
        results.append((owner_dtype, steps))
    return results


def check_hdo_grad(reports, spec):
    ok = True
    for overlap in (0, 1):
        for gpu_dtype in ("bf16", "fp32"):
            dtype = torch.bfloat16 if gpu_dtype == "bf16" else torch.float32
            for kind in ("decoupled_fp32", "decoupled_bf16", "grad"):
                case = f"hdo-grad-ov{overlap}-{gpu_dtype}-{kind}"
                got = reports.get(case)
                problem = got if isinstance(got, str) else None
                if problem is None:
                    traj, trainable = got[0]["trajectory"], got[0]["trainable"]
                    if len(traj) != 5 or len(trainable) != 4:
                        problem = "wrong number of steps"
                    else:
                        for owner, (owner_dtype, ref_steps) in enumerate(_hdo_grad_reference(spec, kind, dtype)):
                            label = "CPU-owned" if owner == 0 else "GPU-owned"
                            if traj[0][owner].dtype != owner_dtype:
                                problem = f"{label}: dtype changed"
                                break
                            for index, ref in enumerate(ref_steps):
                                if not close(traj[index + 1][owner], ref, owner_dtype):
                                    problem = f"{label} parameter: step {index + 1} differs from AdamW reference"
                                    break
                            if problem:
                                break
                            if not same_bytes(traj[3][owner], traj[2][owner]):
                                problem = f"{label} parameter changed on a step without a gradient"
                                break
                            if same_bytes(traj[4][owner], traj[3][owner]):
                                problem = f"{label} parameter did not train after a step without a gradient"
                                break
                        if problem is None and not all(all(row) for row in trainable):
                            problem = "a model parameter stopped requiring gradients"
                ok &= record("gradient_routing", case, problem)
    return ok


def check_hdo_state(reports, spec):
    ok = True
    cases = []
    for dtype_name in ("bf16", "fp32"):
        for overlap in (0, 1):
            for model_first in (1, 0):
                cases.append((f"hdo-rt-fused-{dtype_name}-ov{overlap}-mf{model_first}", dtype_name, "fused"))
    for gpu_name in ("adam", "adamw"):
        for model_first in (1, 0):
            cases.append((f"hdo-rt-{gpu_name}-bf16-ov0-mf{model_first}", "bf16", gpu_name))
    first = spec["hdo_rt_first"]
    total = len(spec["hdo_rt_grads"])
    for case, dtype_name, gpu_name in cases:
        dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
        got = reports.get(case)
        problem = got if isinstance(got, str) else None
        if problem is None:
            p = got[0]
            groups = 2 if gpu_name == "fused" else 3
            if len(p["original"]) != total - first or len(p["resumed"]) != total - first:
                problem = "wrong number of steps"
            else:
                # The uninterrupted run itself must be correct AdamW.
                # Torch Adam applies L2 decay, so the Torch-optimizer cases run without weight decay.
                wd = spec["wd"] if gpu_name == "fused" else 0.0
                refs = [
                    Adam64(init.to(dtype), spec["lr"], wd, spec["beta1"], spec["beta2"], spec["eps"])
                    for init in spec["hdo_rt_init"]
                ]
                for index in range(total):
                    masters = [adam.step(g) for adam, g in zip(refs, spec["hdo_rt_grads"][index])]
                    if index >= first:
                        row = p["original"][index - first]
                        if not all(close(a, m, dtype) for a, m in zip(row, masters)):
                            problem = f"uninterrupted run differs from AdamW reference at step {index + 1}"
                            break
                if problem is None and p["model_first"] and not all(
                    same_bytes(a, b) for a, b in zip(p["saved_weights"], p["loaded_weights"])
                ):
                    problem = "load_state_dict changed the already restored weights"
                if problem is None:
                    for offset, (a_row, b_row) in enumerate(zip(p["original"], p["resumed"])):
                        if not all(same_bytes(a, b) for a, b in zip(a_row, b_row)):
                            problem = f"restored optimizer diverges at step {first + offset + 1}"
                            break
                if problem is None:
                    for offset in range(total - first):
                        want = [first + offset + 1] * groups
                        if p["original_steps"][offset] != want or p["resumed_steps"][offset] != want:
                            problem = (
                                f"param_groups step after step {first + offset + 1}: "
                                f"{p['original_steps'][offset]} / {p['resumed_steps'][offset]}"
                            )
                            break
        ok &= record("hybrid_optimizer_state", case, problem)
    for dtype_name in ("bf16", "fp32"):
        case = f"hdo-dummy-{dtype_name}"
        got = reports.get(case)
        problem = got if isinstance(got, str) else None
        if problem is None:
            p = got[0]
            if not all(same_bytes(a, b) for a, b in zip(p["before"], p["after"])) or len(p["after"]) != 4:
                problem = "dummy_step changed parameters"
            elif p["lrs"] != [spec["lr"]] * 2 or p["wds"] != [spec["wd"]] * 2:
                problem = f"dummy_step changed hyperparameters: lr {p['lrs']} wd {p['wds']}"
            elif p["state_count"] != p["param_count"]:
                problem = "dummy_step did not create optimizer state for every parameter"
        ok &= record("hybrid_optimizer_state", case, problem)
    return ok


def check_resume(reports, spec, formats, milestone, offload=True, fractions=None, layouts=("bf16", "mixed")):
    ok = True
    fractions = fractions if fractions is not None else spec["ckpt_fractions"]
    for fmt in formats:
        for layout in layouts:
            for fraction_name, _ in fractions:
                case = f"ckpt-{fmt}-{layout}-{fraction_name}" if offload else f"regress-resume-{fmt}"
                got = reports.get(case)
                problem = got if isinstance(got, str) else None
                if problem is None:
                    p0, p1 = got
                    n = spec["resume_steps"]
                    if len(p0["expected"]) != n or len(p0["resumed"]) != n:
                        problem = "wrong number of steps"
                    elif not (
                        same_snapshot(p0["saved"], p1["saved"])
                        and all(same_snapshot(a, b) for a, b in zip(p0["resumed"], p1["resumed"]))
                    ):
                        problem = "data-parallel ranks hold different weights"
                    elif not same_snapshot(p0["saved"], p0["after_load"]):
                        problem = "restored weights differ from the saved weights before the first resumed step"
                    else:
                        for index, (a, b) in enumerate(zip(p0["expected"], p0["resumed"])):
                            if not same_snapshot(a, b):
                                problem = (
                                    f"resumed step {spec['save_step'] + index + 1} differs from the uninterrupted run"
                                )
                                break
                    if problem is None and (layout == "bf16" or not offload):
                        # The uninterrupted run must itself train correctly (rules out a no-op optimizer).
                        if len(p0["prefix"]) != spec["save_step"] + 1 or not same_snapshot(p0["prefix"][-1], p0["saved"]):
                            problem = "uninterrupted run: prefix trajectory missing"
                        else:
                            problem = check_ddp_trajectory(spec, layout, p0["prefix"] + p0["expected"])
                            problem = None if problem is None else "uninterrupted run: " + problem
                ok &= record(milestone, case, problem)
    return ok


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    import tempfile

    work = Path(tempfile.mkdtemp(prefix="hybrid-offload-verifier-"))
    os.chmod(work, 0o711)
    shutil.copyfile(HERE / "hybrid_worker.py", work / "hybrid_worker.py")
    os.chmod(work / "hybrid_worker.py", 0o444)
    spec = make_spec()
    spec_path = work / "spec.pt"
    torch.save(spec, spec_path)
    os.chmod(spec_path, 0o444)
    DETAILS["seed"] = spec["seed"]

    gate_problems = []
    reports = {}
    for suite in ("regress", "train", "hdo", "ckpt_dist", "ckpt_legacy"):
        out = run_suite(suite, spec_path, work)
        reports[suite] = Reports(out, spec, SUITE_NPROC[suite])
        if suite == "regress":
            got = reports[suite].get("regress-train")
            problem = got if isinstance(got, str) else None
            if problem is None:
                problem = check_ddp_trajectory(spec, "mixed", got[0]["trajectory"])
                if problem is None and not all(
                    same_snapshot(a, b) for a, b in zip(got[0]["trajectory"], got[1]["trajectory"])
                ):
                    problem = "data-parallel ranks hold different weights"
            if problem:
                gate_problems.append(f"regress-train: {problem}")
            if not check_resume(reports[suite], spec, ["dp_reshardable", "torch"], "hard_gate", offload=False,
                                fractions=[("f0", 0.0)], layouts=("mixed",)):
                for fmt in ("dp_reshardable", "torch"):
                    info = DETAILS["cases"][f"regress-resume-{fmt}"]
                    if not info["ok"]:
                        gate_problems.append(f"regress-resume-{fmt}: {info['problem']}")
            if not reports[suite].complete("regress"):
                gate_problems.append("regression suite did not complete")
            if gate_problems:
                break

    rubric = {name: 0.0 for name in MILESTONES}
    for suite in ("train", "hdo", "ckpt_dist", "ckpt_legacy"):
        if suite in reports:
            reports[suite].complete(suite)
    if not gate_problems:
        passed = {
            "gradient_routing": check_train(reports["train"], spec) & check_hdo_grad(reports["hdo"], spec),
            "hybrid_optimizer_state": check_hdo_state(reports["hdo"], spec),
            "distributed_checkpoint_resume": check_resume(
                reports["ckpt_dist"], spec, ["dp_reshardable", "fully_reshardable"], "distributed_checkpoint_resume"
            ),
            "legacy_checkpoint_resume": check_resume(
                reports["ckpt_legacy"], spec, ["dp_zero_gather_scatter", "torch"], "legacy_checkpoint_resume"
            ),
        }
        rubric = {name: (MILESTONES[name] if passed[name] else 0.0) for name in MILESTONES}
    DETAILS["hard_gate"] = {"ok": not gate_problems, "problems": gate_problems}
    DETAILS["rubric"] = rubric
    total = round(math.fsum(rubric.values()), 6)
    DETAILS["reward"] = total
    (LOG_DIR / "details.json").write_text(json.dumps(DETAILS, indent=2, sort_keys=True) + "\n")
    for case, info in sorted(DETAILS["cases"].items()):
        print(f"{'PASS' if info['ok'] else 'FAIL'} [{info['milestone']}] {case}: {info['problem'] or ''}")
    print("hard gate:", "ok" if not gate_problems else gate_problems)
    print("rubric:", json.dumps(rubric, sort_keys=True), "reward:", total)
    if gate_problems:
        write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    else:
        write_float_reward_atomic(REWARD_TXT, total, rubric=rubric)


if __name__ == "__main__":
    main()
