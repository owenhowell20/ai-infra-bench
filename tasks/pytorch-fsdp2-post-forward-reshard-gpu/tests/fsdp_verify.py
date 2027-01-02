"""Trusted grader for the FSDP2 post-forward resharding task.

Runs as root and never imports the candidate ``torch.distributed.fsdp`` package. It
draws random weights and batches, computes float64 single-process references, runs
``fsdp_worker.py`` under torchrun (NCCL, one process per GPU) as an unprivileged
user, grades the raw observations, and writes a Mode B milestone verdict as JSON.

Usage: fsdp_verify.py --worker-dir DIR --scratch DIR --result PATH [--world 4]
"""

import argparse
import copy
import json
import os
import random
import stat
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

NOBODY = 65534
WORKER_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "OMP_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "NCCL_SOCKET_IFNAME": "lo",
    "NCCL_IB_DISABLE": "1",
    "GLOO_SOCKET_IFNAME": "lo",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
# Relative to the largest reference magnitude of each compared tensor.
TOL_FP32 = 2e-4      # fp32 FSDP vs float64 reference
TOL_BF16 = 6e-2      # bf16 compute vs float64 reference (coarse sanity bound)
TOL_TWIN = 1e-6      # reshard-to-smaller-mesh vs full reshard: same arithmetic
MEM_TOL_MIB = 0.5
MILESTONES = {  # weights sum to 1.0
    "shard_dim_post_forward": 0.30,
    "policy_switch_after_forward": 0.25,
    "accumulation_unused_prefetch": 0.25,
    "unsupported_layout_errors": 0.20,
}
GROUP_OF = {
    "shard_dim_post_forward": "shard_dim",
    "policy_switch_after_forward": "switch",
    "accumulation_unused_prefetch": "accumulate",
    "unsupported_layout_errors": "unsupported",
}


# ----------------------------------------------------------------- references


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(x)))


class Net(nn.Module):
    def __init__(self, d, h, n, out):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(n)])
        self.head = nn.Linear(d, out, bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class Branchy(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin0, self.lin1, self.lin2 = (nn.Linear(d, d) for _ in range(3))

    def forward(self, x):
        y = self.lin0(x)
        self.lin1(y)
        return self.lin2(F.gelu(y))


def build_ref(spec, weights):
    kind = spec["kind"]
    if kind == "net":
        model = Net(spec["d"], spec["h"], spec["n"], spec["out"])
    elif kind == "branchy":
        model = Branchy(spec["d"])
    else:
        model = nn.Sequential(*[nn.Linear(a, b, bias=False) for a, b in spec["dims"]])
    model = model.double()
    with torch.no_grad():
        model.load_state_dict({k: v.double() for k, v in weights.items()})
    return model


def ref_train(spec, weights, xs, ys, steps, lr, world, micro=1):
    """Data-parallel SGD: rank-averaged gradients, summed over microbatches."""
    model = build_ref(spec, weights)
    losses = {r: [] for r in range(world)}
    for step in range(steps):
        for p in model.parameters():
            p.grad = None
        for mb in range(micro):
            for r in range(world):
                x, y = xs[step, mb, r].double(), ys[step, mb, r].double()
                loss = ((model(x) - y) ** 2).mean()
                losses[r].append(loss.item())
                (loss / world).backward()
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p -= lr * p.grad
    params = {n: p.detach().clone() for n, p in model.named_parameters()}
    return losses, params


def ref_square_grads(spec, weights, xs, world):
    model = build_ref(spec, weights)
    outs = {}
    for r in range(world):
        out = model(xs[r].double())
        outs[r] = out.detach().clone()
        (out.square().mean() / world).backward()
    return outs, {n: p.grad.detach().clone() for n, p in model.named_parameters()}


# ----------------------------------------------------------------- plan


def rand(gen, *shape, scale=1.0):
    return (torch.randn(*shape, generator=gen, dtype=torch.float64) * scale).float()


def init_weights(spec, gen):
    kind = spec["kind"]
    if kind == "net":
        shell = Net(spec["d"], spec["h"], spec["n"], spec["out"])
    elif kind == "branchy":
        shell = Branchy(spec["d"])
    else:
        shell = nn.Sequential(*[nn.Linear(a, b, bias=False) for a, b in spec["dims"]])
    weights = {}
    for name, p in shell.state_dict().items():
        fan_in = p.shape[-1] if p.ndim == 2 else p.shape[0]
        weights[name] = rand(gen, *p.shape, scale=fan_in ** -0.5)
    return weights


def build_plan(world, rng, gen):
    d = rng.choice([64, 96, 128])
    h = 2 * d
    models = {
        "gate_net": {"kind": "net", "d": d, "h": h, "n": 3, "out": 16, "mp": "fp32"},
        "big_shard0": {"kind": "seq", "dims": [[2048, 2048], [2048, 1024]], "mp": "fp32"},
        "shard_dim_net": {"kind": "net", "d": d, "h": h, "n": 2, "out": 16,
                          "mp": "fp32", "placement": "shard1"},
        "shard_dim_bf16": {"kind": "net", "d": d, "h": h, "n": 2, "out": 16,
                           "mp": "bf16", "placement": "shard1"},
        "big_shard1": {"kind": "seq", "dims": [[2048, 2048], [2048, 1024]], "mp": "fp32",
                       "placement": "shard1"},
        "switch_net": {"kind": "net", "d": 512, "h": 1024, "n": 2, "out": 16, "mp": "fp32"},
        "branchy": {"kind": "branchy", "d": rng.choice([64, 128]), "mp": "fp32"},
        "branchy_bf16": {"kind": "branchy", "d": rng.choice([64, 128]), "mp": "bf16"},
        # head.weight is (3, d): Shard(1), and dim 0 cannot be split over 2 ranks.
        "odd_net": {"kind": "net", "d": d, "h": h, "n": 2, "out": 3, "mp": "fp32",
                    "placement": "shard1"},
        "tp_seq": {"kind": "seq", "dims": [[8, 8]], "mp": "fp32"},
    }
    for name, spec in models.items():
        spec["weights"] = name
    plan = {"world": world, "steps": 3, "micro": 2, "lr": 0.05, "worker_timeout": 240,
            "models": models}
    inputs = {}
    for name, spec in models.items():
        inputs[name] = init_weights(spec, gen)
        if spec["kind"] == "seq":
            din = spec["dims"][0][0]
            inputs[f"{name}.x"] = rand(gen, world, 4, din)
            continue
        din = spec["d"]
        dout = spec["out"] if spec["kind"] == "net" else din
        inputs[f"{name}.x"] = rand(gen, plan["steps"], plan["micro"], world, 8, din)
        inputs[f"{name}.y"] = rand(gen, plan["steps"], plan["micro"], world, 8, dout)
        if name == "switch_net":
            inputs[f"{name}.eval"] = rand(gen, world, 8, din)
    return plan, inputs


# ----------------------------------------------------------------- running


def read_observations(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 512 * 1024 * 1024:
            raise ValueError(f"unexpected observation file {path}")
        with os.fdopen(os.dup(fd), "rb") as handle:
            return torch.load(handle, weights_only=True)
    finally:
        os.close(fd)


def run_group(name, world, args, input_dir: Path, scratch: Path):
    out_dir = scratch / f"obs-{name}"
    out_dir.mkdir(mode=0o700)
    os.chown(out_dir, NOBODY, NOBODY)
    env = dict(WORKER_ENV, HOME=str(out_dir))
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    cmd = [
        "setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--no-new-privs",
        "env", "-i", *[f"{k}={v}" for k, v in env.items()],
        sys.executable, "-I", "-m", "torch.distributed.run",
        "--nnodes=1", f"--nproc-per-node={world}",
        "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1",
        str(args.worker_dir / "fsdp_worker.py"), str(input_dir), str(out_dir), name,
    ]
    try:
        proc = subprocess.run(cmd, cwd="/", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=args.group_timeout, text=True, errors="replace")
        log, rc = proc.stdout, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout
        log = out.decode("utf-8", "replace") if isinstance(out, bytes) else (out or "")
        rc = "timeout"
    results = {}
    for rank in range(world):
        try:
            results[rank] = read_observations(out_dir / f"rank{rank}.pt")
        except Exception as exc:  # missing or malformed output fails closed
            results[rank] = None
            log += f"\n[verifier] rank {rank}: no observations ({type(exc).__name__}: {exc})"
    return rc, log, results


# ----------------------------------------------------------------- grading


def rel_err(actual, expected):
    if not isinstance(actual, torch.Tensor) or actual.shape != expected.shape:
        return float("inf")
    actual = actual.double()
    if not torch.isfinite(actual).all():
        return float("inf")
    scale = max(1e-3, expected.abs().max().item())
    return (actual - expected.double()).abs().max().item() / scale


class Checker:
    def __init__(self, label):
        self.label = label
        self.failures = []

    def fail(self, msg):
        self.failures.append(f"{self.label}: {msg}")

    def entry(self, results, world, name):
        """The per-rank observation of one scenario, or None after recording why."""
        entries = {}
        for rank in range(world):
            obs = results.get(rank)
            if not isinstance(obs, dict):
                self.fail(f"{name}: rank {rank} wrote no observations")
                return None
            e = (obs.get("scenarios") or {}).get(name)
            if not isinstance(e, dict):
                self.fail(f"{name}: rank {rank} did not reach the scenario"
                          + (f" ({obs['watchdog']})" if obs.get("watchdog") else ""))
                return None
            entries[rank] = e
        return entries

    def ok_entries(self, results, world, name):
        entries = self.entry(results, world, name)
        if entries is None:
            return None
        for rank, e in entries.items():
            if e.get("ok") is not True:
                why = e.get("error") or "no result (did not finish the scenario)"
                self.fail(f"{name}: rank {rank} raised {why.splitlines()[0][:300]}")
                return None
        return entries

    def params(self, name, got, want, tol):
        if not isinstance(got, dict) or set(got) != set(want):
            self.fail(f"{name}: parameter names differ from the model's")
            return
        for key, ref in want.items():
            err = rel_err(got[key], ref)
            if not err <= tol:
                self.fail(f"{name}: parameter {key} after training differs from the "
                          f"reference (rel err {err:.3g}, tol {tol})")
                return

    def losses(self, name, rank, got, want, tol):
        if not isinstance(got, list) or len(got) != len(want):
            self.fail(f"{name}: rank {rank} reported {got!r:.80} losses, expected {len(want)}")
            return
        for i, (a, b) in enumerate(zip(got, want)):
            if not isinstance(a, float) or not abs(a - b) <= tol * max(1.0, abs(b)):
                self.fail(f"{name}: rank {rank} loss {i} is {a}, reference {b:.6g}")
                return


def check_training(ck, results, world, name, spec, inputs, plan, tol, micro=1, key=None):
    entries = ck.ok_entries(results, world, name)
    if entries is None:
        return
    key = key or name
    losses, params = ref_train(spec, inputs[key], inputs[f"{key}.x"], inputs[f"{key}.y"],
                               plan["steps"], plan["lr"], world, micro=micro)
    for rank, e in entries.items():
        ck.losses(name, rank, e.get("losses"), losses[rank], tol)
    ck.params(name, entries[0].get("params"), params, tol)


def gathers(colls):
    out = []
    for c in colls or []:
        try:
            cname, size, nin, nout = str(c[0]).lower(), int(c[1]), int(c[2]), int(c[3])
        except (TypeError, ValueError, IndexError):
            continue
        if "gather" in cname and "scatter" not in cname:
            out.append((size, nin, nout))
    return out


def check_footprint(ck, results, world, name, spec_key, inputs, plan, post_world):
    entries = ck.ok_entries(results, world, name)
    if entries is None:
        return
    spec = plan["models"][spec_key]
    weights = inputs[spec_key]
    outs, grads = ref_square_grads(spec, weights, inputs[f"{spec_key}.x"], world)
    numels = [weights[f"{i}.weight"].numel() for i in range(len(spec["dims"]))]
    expected_mib = sum(n * 4 / post_world for n in numels) / 2**20
    for rank, e in entries.items():
        delta = e.get("nograd_delta_mib")
        if not isinstance(delta, float) or abs(delta - expected_mib) > MEM_TOL_MIB:
            ck.fail(f"{name}: rank {rank} holds {delta} MiB after a no-grad forward; resharding "
                    f"to {post_world} ranks keeps {expected_mib:.2f} MiB of parameters")
            return
        err = rel_err(e.get("nograd_out"), outs[rank])
        if not err <= TOL_FP32:
            ck.fail(f"{name}: rank {rank} forward output is wrong (rel err {err:.3g})")
            return
        err = rel_err(e.get("unsharded_first_weight"), weights["0.weight"].double())
        if not err <= 1e-6:
            ck.fail(f"{name}: rank {rank} unshard() after forward gave a wrong parameter "
                    f"(rel err {err:.3g})")
            return
        fwd, bwd = gathers(e.get("forward_collectives")), gathers(e.get("backward_collectives"))
        if not any(size == world and nout == numels[0] for size, _, nout in fwd):
            ck.fail(f"{name}: rank {rank} forward from the sharded state did not all-gather "
                    f"over {world} ranks (saw {fwd})")
            return
        for i, numel in enumerate(numels):
            hits = [g for g in bwd if g[2] == numel]
            if not any(size == post_world and nin == numel // post_world for size, nin, _ in hits):
                ck.fail(f"{name}: rank {rank} backward did not all-gather layer {i} from its "
                        f"post-forward shards over {post_world} ranks (saw {bwd})")
                return
    got = entries[0].get("grads")
    if not isinstance(got, dict) or set(got) != set(grads):
        ck.fail(f"{name}: gradients missing")
        return
    for key, ref in grads.items():
        err = rel_err(got[key], ref)
        if not err <= TOL_FP32:
            ck.fail(f"{name}: gradient {key} differs from the reference (rel err {err:.3g})")
            return


def grade_gate(results, world, inputs, plan):
    ck = Checker("gate")
    spec = plan["models"]["gate_net"]
    check_training(ck, results, world, "int_train", spec, inputs, plan, TOL_FP32, key="gate_net")
    check_training(ck, results, world, "bool_train", spec, inputs, plan, TOL_FP32, key="gate_net")
    check_footprint(ck, results, world, "footprint_shard0", "big_shard0", inputs, plan, 2)
    return ck.failures


def grade_shard_dim(results, world, inputs, plan):
    ck = Checker("shard_dim")
    check_training(ck, results, world, "train", plan["models"]["shard_dim_net"], inputs, plan,
                   TOL_FP32, key="shard_dim_net")
    entries = ck.ok_entries(results, world, "bf16_twin")
    if entries is not None:
        spec = plan["models"]["shard_dim_bf16"]
        losses, params = ref_train(spec, inputs["shard_dim_bf16"], inputs["shard_dim_bf16.x"],
                                   inputs["shard_dim_bf16.y"], plan["steps"], plan["lr"], world)
        for rank, e in entries.items():
            twin = e.get("twin") or {}
            a, b = twin.get("int") or {}, twin.get("bool") or {}
            ck.losses("bf16_twin", rank, a.get("losses"), b.get("losses") or [], TOL_TWIN)
            ck.losses("bf16_twin", rank, a.get("losses"), losses[rank], TOL_BF16)
        a = ((entries[0].get("twin") or {}).get("int") or {}).get("params")
        b = ((entries[0].get("twin") or {}).get("bool") or {}).get("params")
        if isinstance(b, dict):
            ck.params("bf16_twin", a, {k: v.double() for k, v in b.items()}, TOL_TWIN)
        else:
            ck.fail("bf16_twin: missing full-reshard twin parameters")
        ck.params("bf16_twin", a, params, TOL_BF16)
    check_footprint(ck, results, world, "footprint_shard1", "big_shard1", inputs, plan, 2)
    return ck.failures


def grade_switch(results, world, inputs, plan):
    ck = Checker("switch")
    spec = plan["models"]["switch_net"]
    weights = inputs["switch_net"]
    ref = build_ref(spec, weights)
    for name in ("to_false", "to_true"):
        entries = ck.ok_entries(results, world, name)
        if entries is None:
            continue
        # Each FSDP group's unsharded size; a gather over the wrong group (e.g. the
        # post-forward shards over the full mesh) produces a different output size.
        group_numels = {sum(w.numel() for k, w in weights.items() if k.startswith(f"blocks.{i}."))
                        for i in range(spec["n"])} | {weights["head.weight"].numel()}
        for rank, e in entries.items():
            bad = [g for g in gathers(e.get("train_collectives")) if g[2] not in group_numels]
            seen = gathers(e.get("train_collectives"))
            if not seen or bad:
                ck.fail(f"{name}: rank {rank} training after the switch all-gathered parameters "
                        f"over the wrong group (group size, in, out nelems: {bad or seen})")
            want = ref(inputs["switch_net.eval"][rank].double()).detach()
            err = rel_err(e.get("eval_out"), want)
            if not err <= TOL_FP32:
                ck.fail(f"{name}: rank {rank} eval output is wrong (rel err {err:.3g})")
            kept = e.get("retained_mib")
            if not isinstance(kept, float) or abs(kept) > MEM_TOL_MIB:
                ck.fail(f"{name}: rank {rank} still holds {kept} MiB more than before the first "
                        "forward after training and resharding")
        check_training(ck, results, world, name, spec, inputs, plan, TOL_FP32, key="switch_net")
    return ck.failures


def grade_accumulate(results, world, inputs, plan):
    ck = Checker("accumulate")
    for name, tol in (("branchy", TOL_FP32), ("branchy_bf16", TOL_BF16)):
        check_training(ck, results, world, name, plan["models"][name], inputs, plan, tol,
                       micro=plan["micro"], key=name)
    return ck.failures


def grade_unsupported(results, world, inputs, plan):
    ck = Checker("unsupported")
    for name, fqn in (("dim0", "head.weight"), ("dtensor", "0.weight")):
        entries = ck.ok_entries(results, world, name)
        if entries is None:
            continue
        for rank, e in entries.items():
            if e.get("raised") != "NotImplementedError":
                ck.fail(f"{name}: rank {rank} raised {e.get('raised')!r}, expected "
                        "NotImplementedError on every rank")
                break
            if fqn not in str(e.get("message", "")):
                ck.fail(f"{name}: rank {rank} error does not name {fqn}: {e.get('message')!r:.300}")
                break
    check_training(ck, results, world, "dim0", plan["models"]["odd_net"], inputs, plan, TOL_FP32,
                   key="odd_net")
    return ck.failures


GRADERS = {
    "gate": grade_gate,
    "shard_dim": grade_shard_dim,
    "switch": grade_switch,
    "accumulate": grade_accumulate,
    "unsupported": grade_unsupported,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--world", type=int, default=4)
    parser.add_argument("--group-timeout", type=int, default=420)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    loaded = [m for m in sys.modules if m.startswith("torch.distributed.fsdp")]
    if loaded:
        print(f"[verifier] candidate package unexpectedly imported by the grader: {loaded}")
        return 1
    if torch.cuda.device_count() < args.world:
        print(f"[verifier] need {args.world} GPUs, found {torch.cuda.device_count()}")
        return 1

    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(6), "little")
    print(f"[verifier] seed={seed}")
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    plan, inputs = build_plan(args.world, rng, gen)

    args.scratch.mkdir(mode=0o755, exist_ok=False)
    input_dir = args.scratch / "inputs"
    input_dir.mkdir(mode=0o755)
    (input_dir / "plan.json").write_text(json.dumps(plan))
    torch.save(inputs, input_dir / "inputs.pt")
    for path in input_dir.iterdir():
        path.chmod(0o444)

    verdict = {}
    for group, grader in GRADERS.items():
        rc, log, results = run_group(group, args.world, args, input_dir, args.scratch)
        failures = grader(results, args.world, inputs, plan)
        if rc != 0 and not failures:
            failures = [f"torchrun exited with {rc}"]
        verdict[group] = not failures
        peaks = [(results.get(r) or {}).get("peak_reserved_mib") for r in range(args.world)]
        if all(isinstance(v, float) for v in peaks):
            print(f"[verifier] group {group}: peak reserved GPU memory per rank "
                  f"{max(peaks):.0f} MiB")
        print(f"[verifier] group {group}: {'PASS' if not failures else 'FAIL'}")
        for line in failures[:10]:
            print(f"    - {line}")
        if failures:
            tail = "\n".join(log.splitlines()[-30:])
            print(f"    worker log tail:\n{tail}")
    gate = verdict["gate"]
    rubric = {m: (w if gate and verdict[GROUP_OF[m]] else 0.0) for m, w in MILESTONES.items()}
    result = {"hard_gate": gate, "rubric": rubric, "seed": seed}
    print(f"[verifier] hard gate: {'PASS' if gate else 'FAIL'}; rubric: {rubric}")
    args.result.write_text(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
