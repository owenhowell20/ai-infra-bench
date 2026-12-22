"""Trusted verifier: fused-QKV GQA models under sharding degrees larger than the KV head count.

Runs as root and never imports the candidate's TorchTitan. Each scenario launches
``tt_harness.py`` with ``torch.distributed.run`` as an unprivileged user against a read-only
snapshot of the candidate checkout, then compares its raw observations with references computed
here: Hugging Face ``transformers`` Qwen3 models in float64 for logits and an SGD step, the
original safetensors for exports, and a single-process model for initialization, and the stock (unfused)
model for in-memory state-dict exchange.

Model sizes, weights, tokens and labels are drawn fresh on every run.
"""

import io
import json
import os
import secrets
import shutil
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load as load_safetensors_bytes

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib  # noqa: E402

CONFIG = json.loads((Path(__file__).resolve().parent / "verifier_config.json").read_text())
DEVICE = CONFIG["device"]
WORKSPACE = Path("/workspace/torchtitan")
ROOT = Path("/opt/ttv")
UNPRIV = 65534
RNG = secrets.SystemRandom()
HARNESS_TIMEOUT = CONFIG.get("harness_timeout_sec", 900)


def _set_mode(path, mode, uid=0):
    os.chown(path, uid, uid)
    os.chmod(path, mode)


@pytest.fixture(scope="session")
def env():
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(mode=0o711)
    _set_mode(ROOT, 0o711)
    # A root-owned, read-only copy of the candidate checkout; symlinks and special files are
    # rejected rather than followed.
    snapshot = ROOT / "snapshot"
    verifier_lib.copy_tree_nofollow(WORKSPACE, snapshot)
    shutil.rmtree(snapshot / ".git", ignore_errors=True)
    harness_dir = ROOT / "harness"
    harness_dir.mkdir()
    shutil.copyfile(Path(__file__).resolve().parent / "tt_harness.py", harness_dir / "tt_harness.py")
    _set_mode(harness_dir / "tt_harness.py", 0o444)
    _set_mode(harness_dir, 0o555)
    data = ROOT / "data"
    data.mkdir()
    _set_mode(data, 0o711)
    return {"snapshot": snapshot, "harness": harness_dir / "tt_harness.py", "data": data, "dcp": {}}


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def random_model(n_heads, n_kv_heads):
    head_dim = RNG.choice([8, 16])
    return {
        "vocab": RNG.randint(96, 160),
        "dim": RNG.choice([32, 48, 64]),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "hidden": RNG.choice([40, 72, 96]),
        "layers": 2,
        "eps": 1e-6,
        "theta": float(RNG.choice([10000.0, 1000000.0])),
        "max_seq_len": 64,
    }


def hf_config(model):
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=model["vocab"],
        hidden_size=model["dim"],
        intermediate_size=model["hidden"],
        num_hidden_layers=model["layers"],
        num_attention_heads=model["n_heads"],
        num_key_value_heads=model["n_kv_heads"],
        head_dim=model["head_dim"],
        max_position_embeddings=model["max_seq_len"],
        rope_theta=model["theta"],
        rms_norm_eps=model["eps"],
        tie_word_embeddings=True,
        attention_bias=False,
        use_sliding_window=False,
    )


def make_hf_checkpoint(env, name, model):
    """Random float32 Qwen3 weights saved with transformers; returns (dir, float32 state dict)."""
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(RNG.randrange(2**31))
    hf = Qwen3ForCausalLM(hf_config(model)).eval()
    with torch.no_grad():
        for pname, param in hf.named_parameters():
            if "norm" in pname:
                param.copy_(1.0 + 0.3 * torch.randn_like(param))
            else:
                param.copy_(0.25 * torch.randn_like(param))
    path = env["data"] / f"hf-{name}"
    hf.save_pretrained(path, safe_serialization=True)
    for entry in [path, *path.iterdir()]:
        _set_mode(entry, 0o555 if entry.is_dir() else 0o444)
    return path, {k: v.detach().clone() for k, v in hf.state_dict().items()}


def hf_reference(model, weights, tokens, labels=None, lr=None):
    """float64 logits, and optionally the weights after one SGD step on cross-entropy."""
    from transformers import Qwen3ForCausalLM

    hf = Qwen3ForCausalLM(hf_config(model)).double()
    hf.config._attn_implementation = "eager"
    hf.load_state_dict({k: v.double() for k, v in weights.items()}, strict=False)
    hf.tie_weights()
    tokens = torch.tensor(tokens)
    if labels is None:
        hf.eval()
        with torch.no_grad():
            return hf(tokens).logits
    hf.train()
    logits = hf(tokens).logits
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), torch.tensor(labels).flatten())
    loss.backward()
    with torch.no_grad():
        updated = {}
        for name, param in hf.named_parameters():
            updated[name] = param - lr * param.grad
    updated.setdefault("lm_head.weight", updated["model.embed_tokens.weight"])
    return float(loss), updated


def _read_bytes(path, limit=256 << 20):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise AssertionError(f"{path} is not a bounded regular file")
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_safetensors_dir(path):
    path = Path(path)
    info = os.lstat(path)
    assert stat.S_ISDIR(info.st_mode), f"{path} is not a directory"
    tensors = {}
    for entry in sorted(os.listdir(path)):
        if entry.endswith(".safetensors"):
            for key, value in load_safetensors_bytes(_read_bytes(path / entry)).items():
                assert key not in tensors, f"duplicate key {key} in export"
                tensors[key] = value
    assert tensors, f"no safetensors written to {path}"
    return tensors


def world_size(layout):
    return layout.get("dp_replicate", 1) * layout["dp_shard"] * layout["tp"]


def run_harness(env, name, model, layout, steps, *, fuse_qkv=True, tokens=None, labels=None, extra=None):
    world = world_size(layout)
    work = env["data"] / name
    work.mkdir()
    _set_mode(work, 0o711)
    out = work / "out"
    out.mkdir()
    _set_mode(out, 0o700, UNPRIV)
    nonce = secrets.token_hex(16)
    spec = {
        "nonce": nonce,
        "device": DEVICE,
        "model": model,
        "layout": layout,
        "fuse_qkv": fuse_qkv,
        "seed": RNG.randrange(2**31),
        "tokens": tokens,
        "labels": labels,
        "steps": steps,
        "eager_attention": CONFIG.get("eager_attention", True),
        **(extra or {}),
    }
    spec_path = env["data"] / f"{name}.json"
    spec_path.write_text(json.dumps(spec))
    _set_mode(spec_path, 0o444)
    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(out),
        "TMPDIR": str(out),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "GLOO_SOCKET_IFNAME": "lo",
        "NCCL_SOCKET_IFNAME": "lo",
        **CONFIG.get("harness_env", {}),
    }
    command = [
        "setpriv", f"--reuid={UNPRIV}", f"--regid={UNPRIV}", "--clear-groups", "--no-new-privs",
        "env", "-i", *[f"{k}={v}" for k, v in sorted(clean_env.items())],
        sys.executable, "-I", "-m", "torch.distributed.run",
        "--nnodes=1", f"--nproc-per-node={world}",
        "--master-addr=127.0.0.1", f"--master-port={_free_port()}",
        str(env["harness"]), str(env["snapshot"]), str(spec_path), str(out),
    ]
    proc = subprocess.run(command, cwd=out, capture_output=True, text=True, timeout=HARNESS_TIMEOUT)
    log = proc.stdout[-3000:] + proc.stderr[-6000:]
    try:
        result = json.loads(_read_bytes(out / "result.json", limit=16 << 20))
    except (OSError, ValueError, AssertionError) as exc:
        raise AssertionError(f"{name}: no observations ({exc}); exit {proc.returncode}\n{log}") from exc
    assert result.get("nonce") == nonce, f"{name}: stale or forged observations"
    assert result.get("world") == world, f"{name}: wrong world size"
    tensors = {}
    tensor_file = out / "tensors.safetensors"
    if os.path.lexists(tensor_file):
        tensors = load_safetensors_bytes(_read_bytes(tensor_file))
    for record in result["steps"]:
        if not record.get("ok"):
            raise AssertionError(
                f"{name}: step {record.get('op')} failed: {record.get('error')}\n{record.get('traceback', '')}"
            )
    done = [record["op"] for record in result["steps"]]
    assert done == [step["op"] for step in steps], f"{name}: steps not completed: {done}\n{log}"
    assert proc.returncode == 0, f"{name}: exit {proc.returncode}\n{log}"
    return {record["op"] + (f":{record['tag']}" if record.get("tag") else ""): record.get("data") for record in
            result["steps"]}, tensors, work


def random_tokens(model, batch=2, seq=None):
    seq = seq or RNG.randint(9, 17)
    tokens = [[RNG.randrange(model["vocab"]) for _ in range(seq)] for _ in range(batch)]
    labels = [[RNG.randrange(model["vocab"]) for _ in range(seq)] for _ in range(batch)]
    return tokens, labels


def assert_close(name, actual, expected, rtol, atol):
    actual = actual.double()
    expected = expected.double()
    assert actual.shape == expected.shape, f"{name}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    assert torch.isfinite(actual).all(), f"{name}: non-finite values"
    err = (actual - expected).abs()
    bound = atol + rtol * expected.abs()
    worst = float((err - bound).max())
    assert worst <= 0, (f"{name}: max abs error {float(err.max()):.3e} exceeds tolerance (rtol={rtol}, atol={atol}; "
                       f"max |expected| {float(expected.abs().max()):.3e})")


def check_fused(name, build):
    modules = build["qkv_modules"]
    assert modules, f"{name}: no attention projections found"
    for module in modules:
        assert module["class"] == "FusedQKVLinear" and module["params"] == ["wqkv.weight"], (
            f"{name}: attention projection {module['module']} is not a single fused wqkv: {module}"
        )


def check_layout_kept(name, before, after, layout):
    assert before.keys() == after.keys(), f"{name}: parameter set changed after loading"
    world = world_size(layout)
    for key, info in after.items():
        assert info == before[key], f"{name}: {key} layout changed after loading: {before[key]} -> {info}"
        if world > 1:
            assert info["dtensor"], f"{name}: {key} is no longer a distributed tensor"
            assert len(info["mesh"]) > 1, f"{name}: {key} is no longer sharded"


def check_hf_export(name, exported, original):
    original = {k: v for k, v in original.items() if k != "lm_head.weight"}
    exported = {k: v for k, v in exported.items() if k != "lm_head.weight"}
    assert set(exported) == set(original), (
        f"{name}: exported keys differ: missing {sorted(set(original) - set(exported))[:5]}, "
        f"extra {sorted(set(exported) - set(original))[:5]}"
    )
    for key, value in original.items():
        assert exported[key].shape == value.shape, f"{name}: {key} shape {tuple(exported[key].shape)}"
        assert torch.equal(exported[key].float(), value.float()), f"{name}: exported {key} differs from the source"


def state_qkv(tensors, tag):
    prefix = f"{tag}::"
    return {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix) and ".qkv_linear." in k}


def check_init_matches_single_process(name, sharded_tensors, single_tensors):
    sharded = state_qkv(sharded_tensors, "reinit")
    single = state_qkv(single_tensors, "reinit")
    assert single and set(sharded) == set(single), f"{name}: q/k/v state keys {sorted(sharded)} != {sorted(single)}"
    for key, value in single.items():
        assert torch.isfinite(sharded[key]).all(), f"{name}: non-finite initial {key}"
        assert torch.equal(sharded[key], value), (
            f"{name}: initial {key} under this layout differs from the single-process initialization"
        )


LOGIT_TOL = CONFIG.get("logit_tolerance", {"rtol": 1e-4, "atol": 1e-4})
TRAIN_TOL = CONFIG.get("train_tolerance", {"rtol": 1e-4, "atol": 1e-5})


def full_roundtrip(env, name, model, layout, *, train=True, save_dcp=False, param_dtype="float32",
                   logit_tol=None):
    """Init, HF import, logits, HF export, optional DCP save and SGD step for one layout."""
    path, weights = make_hf_checkpoint(env, name, model)
    tokens, labels = random_tokens(model)
    export_dir = env["data"] / name / "out" / "hf-export"
    steps = [
        {"op": "build"},
        {"op": "dump_state", "tag": "init"},
        {"op": "params", "tag": "before"},
        {"op": "load_hf", "path": str(path)},
        {"op": "params", "tag": "after"},
        {"op": "logits", "tag": "loaded"},
        {"op": "save_hf", "path": str(export_dir)},
    ]
    if save_dcp:
        steps.append({"op": "save_dcp", "path": str(env["data"] / name / "out" / "dcp")})
    trained_dir = env["data"] / name / "out" / "hf-trained"
    lr = RNG.choice([0.5, 1.0])
    if train:
        steps += [{"op": "train", "lr": lr}, {"op": "save_hf", "path": str(trained_dir)}]
    data, tensors, work = run_harness(env, name, model, layout, steps, tokens=tokens, labels=labels,
                                      extra={"param_dtype": param_dtype})
    check_fused(name, data["build"])
    check_layout_kept(name, data["params:before"]["params"], data["params:after"]["params"], layout)
    assert_close(f"{name} logits", tensors["logits::loaded"], hf_reference(model, weights, tokens),
                 **(logit_tol or LOGIT_TOL))
    check_hf_export(name, read_safetensors_dir(export_dir), weights)
    if train:
        loss, updated = hf_reference(model, weights, tokens, labels, lr)
        observed = [r for r in data.items() if r[0] == "train"][0][1]["loss"]
        assert abs(observed - loss) <= 1e-4 * max(1.0, abs(loss)), f"{name}: training loss {observed} != {loss}"
        trained = read_safetensors_dir(trained_dir)
        for key, value in weights.items():
            if key == "lm_head.weight":
                continue
            assert_close(f"{name} after one SGD step: {key}", trained[key], updated[key], **TRAIN_TOL)
    if save_dcp:
        env["dcp"][name] = (env["data"] / name / "out" / "dcp", model, weights)
    return tensors


def fused_unfused_interop(env, name, model, layout):
    """In-memory state-dict exchange between the fused model and the stock (unfused) model of the
    same architecture under the same layout, in both directions."""
    path, weights = make_hf_checkpoint(env, name, model)
    tokens, _ = random_tokens(model)
    steps = [
        {"op": "build"},
        {"op": "build_peer"},
        {"op": "load_hf", "path": str(path)},
        {"op": "params", "tag": "before"},
        {"op": "peer_from_model"},
        {"op": "logits", "tag": "unfused", "peer": True},
        {"op": "reinit", "seed": RNG.randrange(2**30)},
        {"op": "model_from_peer"},
        {"op": "params", "tag": "after"},
        {"op": "logits", "tag": "fused"},
    ]
    data, tensors, _ = run_harness(env, name, model, layout, steps, tokens=tokens)
    check_fused(name, data["build"])
    check_layout_kept(name, data["params:before"]["params"], data["params:after"]["params"], layout)
    expected = hf_reference(model, weights, tokens)
    assert_close(f"{name} stock model loaded from the fused state dict", tensors["logits::unfused"], expected,
                 **LOGIT_TOL)
    assert_close(f"{name} fused model loaded from the stock state dict", tensors["logits::fused"], expected,
                 **LOGIT_TOL)


def same_seed_init(env, name, model, layout):
    seed = RNG.randrange(2**30)
    steps = [{"op": "build"}, {"op": "reinit_qkv", "seed": seed}, {"op": "dump_state", "tag": "reinit"}]
    sharded = run_harness(env, f"{name}-sharded", model, layout, steps)
    single = run_harness(env, f"{name}-single", model, {"dp_shard": 1, "tp": 1}, steps)
    check_fused(name, sharded[0]["build"])
    assert sharded[0]["reinit_qkv"]["count"] == model["layers"], f"{name}: wrong number of projections"
    check_init_matches_single_process(name, sharded[1], single[1])


SCENARIOS = CONFIG["scenarios"]


@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s["kind"] == "roundtrip"], ids=lambda s: s["name"])
def test_hf_roundtrip(env, scenario):
    model = random_model(RNG.choice(scenario["n_heads"]), scenario["n_kv_heads"])
    full_roundtrip(env, scenario["name"], model, scenario["layout"], train=scenario.get("train", True),
                   save_dcp=scenario.get("save_dcp", False), param_dtype=scenario.get("param_dtype", "float32"),
                   logit_tol=scenario.get("logit_tolerance"))


@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s["kind"] == "init"], ids=lambda s: s["name"])
def test_init_independent_of_layout(env, scenario):
    model = random_model(RNG.choice(scenario["n_heads"]), scenario["n_kv_heads"])
    same_seed_init(env, scenario["name"], model, scenario["layout"])


@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s["kind"] == "interop"], ids=lambda s: s["name"])
def test_state_dict_interop_with_unfused_model(env, scenario):
    model = random_model(RNG.choice(scenario["n_heads"]), scenario["n_kv_heads"])
    fused_unfused_interop(env, scenario["name"], model, scenario["layout"])


@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s["kind"] == "reshard"], ids=lambda s: s["name"])
def test_dcp_resume_with_other_layout(env, scenario):
    source = scenario["source"]
    if source not in env["dcp"]:
        pytest.fail(f"source checkpoint {source} was not produced")
    path, model, weights = env["dcp"][source]
    tokens, _ = random_tokens(model)
    steps = [
        {"op": "build"},
        {"op": "params", "tag": "before"},
        {"op": "load_dcp", "path": str(path)},
        {"op": "params", "tag": "after"},
        {"op": "logits", "tag": "resumed"},
        {"op": "dump_state", "tag": "resumed"},
    ]
    name = scenario["name"]
    data, tensors, _ = run_harness(env, name, model, scenario["layout"], steps, tokens=tokens)
    check_fused(name, data["build"])
    check_layout_kept(name, data["params:before"]["params"], data["params:after"]["params"], scenario["layout"])
    assert_close(f"{name} logits", tensors["logits::resumed"], hf_reference(model, weights, tokens), **LOGIT_TOL)
    names = {k.split("::", 1)[1] for k in tensors if k.startswith("resumed::")}
    for layer in range(model["layers"]):
        for proj in ("wq", "wk", "wv"):
            key = f"layers.{layer}.attention.qkv_linear.{proj}.weight"
            assert key in names, f"{name}: checkpoint state is missing {key}"
            hf_key = f"model.layers.{layer}.self_attn.{proj[1]}_proj.weight"
            assert torch.equal(tensors[f"resumed::{key}"], weights[hf_key].float()), f"{name}: resumed {key} differs"
