"""Multi-process JAX + Orbax harness for the disaggregated-checkpoint task.

Invoked by the verifier as an observation-only worker:

    python -I reshard_harness.py <orbax_dir> <input.json> <observations.json>

(through verifier_lib's bootstrap, which appends <orbax_dir> to sys.path after
site-packages). Depending on ``role`` it runs a single JAX process or launches
``num_processes`` cooperating JAX processes on this machine, each simulating
``devices_per_process`` devices (CPU) or owning a slice of the visible GPUs.

The harness only reports raw observations (array bytes, dtypes, shardings,
errors). The trusted verifier computes every verdict.
"""

import base64
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
import warnings

HERE = os.path.abspath(__file__)

# ---------------------------------------------------------------------------
# Model and training (shared by the reference and the candidate roles).
# ---------------------------------------------------------------------------

BATCH = 8
D_IN = 12
D_HID = 16
D_OUT = 5

# name -> (shape, dtype, partition spec over ("data", "model"))
PARAM_SPECS = {
    "w1": ((D_IN, D_HID), "float32", (None, "model")),
    "b1": ((D_HID,), "float32", ("model",)),
    "w2": ((D_HID, D_OUT), "float32", ("model", None)),
    "b2": ((D_OUT,), "float32", ()),
    "gain": ((D_IN,), "bfloat16", ()),
}


def _setup_jax(spec):
    platform = spec.get("platform", "cpu")
    if platform == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = (
            f"--xla_force_host_platform_device_count={spec['devices_per_process']}"
        )
    else:
        os.environ["JAX_PLATFORMS"] = "cuda"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        # Bitwise comparisons between runs need deterministic GPU reductions.
        os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"
        for key, value in spec.get("extra_env", {}).items():
            os.environ[key] = value
    import jax

    if spec.get("enable_x64"):
        jax.config.update("jax_enable_x64", True)
    if spec.get("gloo_hostname"):
        from jax._src import xla_bridge
        from jax._src.lib import _jax

        factory = _jax.make_gloo_tcp_collectives

        class _Shim:
            def __getattr__(self, name):
                if name == "make_gloo_tcp_collectives":
                    return lambda distributed_client: factory(
                        distributed_client, hostname=spec["gloo_hostname"]
                    )
                return getattr(_jax, name)

        xla_bridge._jax = _Shim()
    return jax


def _device_groups(jax):
    by_proc = {}
    for d in sorted(jax.devices(), key=lambda d: (d.process_index, d.id)):
        by_proc.setdefault(d.process_index, []).append(d)
    return by_proc


def make_mesh(jax, layout):
    """layout = {"processes": [..], "shape": [a, b], "axes": [..]}"""
    import numpy as np

    groups = _device_groups(jax)
    devs = [d for p in layout["processes"] for d in groups[p]]
    return jax.sharding.Mesh(
        np.array(devs).reshape(layout["shape"]), tuple(layout["axes"])
    )


def _P(jax, spec):
    return jax.sharding.PartitionSpec(*spec)


def optimizer():
    import optax

    return optax.adamw(3e-2, b1=0.8, b2=0.95, weight_decay=1e-3)


def param_shardings(jax, mesh):
    return {
        k: jax.sharding.NamedSharding(mesh, _P(jax, v[2]))
        for k, v in PARAM_SPECS.items()
    }


def state_shardings(jax, mesh, state_shape):
    """Shardings for the whole train state, derived from its structure."""
    ps = param_shardings(jax, mesh)
    rep = jax.sharding.NamedSharding(mesh, _P(jax, ()))

    def pick(path, leaf):
        keys = [getattr(k, "key", getattr(k, "name", None)) for k in path]
        for name in reversed(keys):
            if name in ps and tuple(leaf.shape) == PARAM_SPECS[name][0]:
                return ps[name]
        return rep

    return jax.tree_util.tree_map_with_path(pick, state_shape)


def init_state_host(seed):
    """Deterministic host-side initial parameters (numpy)."""
    import ml_dtypes
    import numpy as np

    rs = np.random.RandomState(seed)
    out = {}
    for k, (shape, dtype, _) in PARAM_SPECS.items():
        arr = rs.standard_normal(shape).astype(np.float32) * 0.3
        if dtype == "bfloat16":
            arr = (1.0 + arr).astype(ml_dtypes.bfloat16)
        out[k] = arr
    return out


def put_global(jax, host, sharding):
    import numpy as np

    host = np.asarray(host)
    return jax.make_array_from_callback(
        host.shape, sharding, lambda idx: host[idx], dtype=host.dtype
    )


def build_initial_state(jax, mesh, seed):
    import jax.numpy as jnp

    host = init_state_host(seed)
    ps = param_shardings(jax, mesh)
    params = {k: put_global(jax, v, ps[k]) for k, v in host.items()}
    rep = jax.sharding.NamedSharding(mesh, _P(jax, ()))
    tx = optimizer()
    abstract = jax.eval_shape(
        lambda p: {
            "params": p,
            "opt_state": tx.init(p),
            "step": jnp.zeros((), jnp.int32),
            "rng": jax.random.key(seed),
        },
        params,
    )
    shardings = state_shardings(jax, mesh, abstract)

    def _init(p):
        return {
            "params": p,
            "opt_state": tx.init(p),
            "step": jnp.zeros((), jnp.int32),
            "rng": jax.random.key(seed),
        }

    state = jax.jit(_init, out_shardings=shardings)(params)
    del rep
    return state, shardings


def make_train_step(jax, shardings):
    import jax.numpy as jnp
    import optax

    tx = optimizer()

    def loss_fn(params, x, y):
        h = jnp.tanh((x * params["gain"].astype(jnp.float32)) @ params["w1"] + params["b1"])
        pred = h @ params["w2"] + params["b2"]
        return jnp.mean((pred - y) ** 2)

    def step(state):
        rng, kx = jax.random.split(state["rng"])
        x = jax.random.normal(kx, (BATCH, D_IN), jnp.float32)
        # The target depends on the step counter, so a wrong step changes the data.
        phase = state["step"].astype(jnp.float32) * 0.1
        y = jnp.sin(x[:, :D_OUT] * 1.7 + phase) + 0.1 * x[:, D_OUT : 2 * D_OUT]
        loss, grads = jax.value_and_grad(loss_fn)(state["params"], x, y)
        updates, opt_state = tx.update(grads, state["opt_state"], state["params"])
        params = optax.apply_updates(state["params"], updates)
        new = {
            "params": params,
            "opt_state": opt_state,
            "step": state["step"] + 1,
            "rng": rng,
        }
        return new, loss

    rep = jax.tree.leaves(shardings)[0].mesh
    return jax.jit(
        step,
        out_shardings=(shardings, jax.sharding.NamedSharding(rep, _P(jax, ()))),
        donate_argnums=(),
    )


# ---------------------------------------------------------------------------
# Encoding helpers.
# ---------------------------------------------------------------------------


def _b64(arr):
    import numpy as np

    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _dtype_name(dtype):
    import jax

    if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
        return "key<" + str(dtype).split("<", 1)[-1].rstrip(">") + ">"
    return str(dtype)


def _index_to_json(index, shape):
    out = []
    for sl, n in zip(index, shape):
        start, stop, step = sl.indices(n)
        out.append([start, stop])
    return out


def describe_array(jax, arr):
    """Per-process description of a jax.Array: metadata plus addressable shards."""
    is_key = jax.dtypes.issubdtype(arr.dtype, jax.dtypes.prng_key)
    sharding = arr.sharding
    info = {
        "shape": list(arr.shape),
        "dtype": _dtype_name(arr.dtype),
        "device_ids": sorted(int(d.id) for d in sharding.device_set),
        "spec": [list(s) if isinstance(s, tuple) else s for s in getattr(sharding, "spec", ())],
        "mesh_shape": (
            [int(v) for v in sharding.mesh.devices.shape]
            if hasattr(sharding, "mesh")
            else None
        ),
        "shards": [],
    }
    for shard in arr.addressable_shards:
        data = shard.data
        if is_key:
            data = jax.random.key_data(data)
        host = jax.device_get(data)
        info["shards"].append(
            {
                "device": int(shard.device.id),
                "index": _index_to_json(shard.index, arr.shape),
                "replica_id": int(shard.replica_id),
                "dtype": str(host.dtype),
                "shape": list(host.shape),
                "data": _b64(host),
            }
        )
    return info


def path_name(path):
    parts = []
    for k in path:
        for attr in ("key", "name", "idx"):
            if hasattr(k, attr):
                parts.append(str(getattr(k, attr)))
                break
        else:
            parts.append(str(k))
    return "/".join(parts)


def describe_tree(jax, tree):
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    out = {}
    for path, leaf in flat:
        out[path_name(path)] = describe_array(jax, leaf)
    return out


def global_host_tree(jax, tree):
    """Single-process only: full numpy value of every leaf (keys as key data)."""
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    out = {}
    for path, leaf in flat:
        is_key = jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)
        data = jax.random.key_data(leaf) if is_key else leaf
        host = jax.device_get(data)
        out[path_name(path)] = {
            "dtype": _dtype_name(leaf.dtype),
            "data_dtype": str(host.dtype),
            "shape": list(host.shape),
            "data": _b64(host),
        }
    return out


def decode_host(entry):
    import ml_dtypes  # noqa: F401  (registers bfloat16 with numpy)
    import numpy as np

    dt = np.dtype(entry["data_dtype"])
    return np.frombuffer(base64.b64decode(entry["data"]), dtype=dt).reshape(
        entry["shape"]
    )


# ---------------------------------------------------------------------------
# Orbax helpers.
# ---------------------------------------------------------------------------


def _orbax(opts):
    import jax
    import orbax.checkpoint as ocp

    if opts.get("use_replica_parallel") is not None:
        from orbax.checkpoint._src.metadata import array_metadata_store

        ocp.type_handlers.register_type_handler(
            jax.Array,
            ocp.type_handlers.ArrayHandler(
                use_replica_parallel=opts["use_replica_parallel"],
                array_metadata_store=array_metadata_store.Store(),
            ),
            override=True,
        )
    return ocp


def _manager(ocp, directory, opts):
    handler = ocp.StandardCheckpointHandler(use_ocdbt=opts.get("use_ocdbt", True))
    return ocp.CheckpointManager(
        directory,
        options=ocp.CheckpointManagerOptions(
            create=True, enable_async_checkpointing=opts.get("async", True)
        ),
        item_handlers=handler,
    )


def _abstract(jax, tree, shardings, dtypes=None):
    dtypes = dtypes or {}

    def one(path, leaf, sh):
        key = jax.tree_util.keystr(path)
        dt = dtypes.get(key, leaf.dtype)
        return jax.ShapeDtypeStruct(leaf.shape, dt, sharding=sh)

    return jax.tree_util.tree_map_with_path(one, tree, shardings)


# ---------------------------------------------------------------------------
# Roles.
# ---------------------------------------------------------------------------


def _train(jax, state, shardings, steps):
    train_step = make_train_step(jax, shardings)
    losses = []
    for _ in range(steps):
        state, loss = train_step(state)
        losses.append(loss)
    return state, losses


def _loss_report(jax, losses):
    import numpy as np

    out = []
    for loss in losses:
        shards = loss.addressable_shards
        if shards:
            out.append(_b64(np.asarray(jax.device_get(shards[0].data), np.float32)))
        else:
            out.append(None)
    return out


def _host_state_to_arrays(jax, host_tree_entries, abstract, shardings):
    """Place a host snapshot (keystr -> encoded) onto ``shardings``."""
    flat, treedef = jax.tree_util.tree_flatten_with_path(abstract)
    sh_flat = jax.tree.leaves(shardings)
    leaves = []
    for (path, leaf), sh in zip(flat, sh_flat):
        entry = host_tree_entries[path_name(path)]
        host = decode_host(entry)
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            raw = put_global(jax, host, sh)
            leaves.append(jax.random.wrap_key_data(raw, impl=leaf.dtype._impl))
        else:
            leaves.append(put_global(jax, host, sh))
    return jax.tree_util.tree_unflatten(treedef, leaves)


def role_ref_train(jax, spec, rank):
    """Uninterrupted reference: train on layout A, report state at save_step and end."""
    mesh = make_mesh(jax, spec["layout"])
    state, shardings = build_initial_state(jax, mesh, spec["seed"])
    s1, l1 = _train(jax, state, shardings, spec["save_step"])
    snap = describe_tree(jax, s1)
    s2, l2 = _train(jax, s1, shardings, spec["total_steps"] - spec["save_step"])
    return {
        "state_at_save": snap,
        "final": describe_tree(jax, s2),
        "losses": _loss_report(jax, l1 + l2),
    }


def role_ref_resume(jax, spec, rank):
    """Reference continuation: place the in-memory snapshot on layout B and train."""
    mesh = make_mesh(jax, spec["layout"])
    abstract_state, shardings = _abstract_state_for(jax, mesh, spec["seed"])
    state = _host_state_to_arrays(jax, spec["snapshot"], abstract_state, shardings)
    s2, losses = _train(jax, state, shardings, spec["total_steps"] - spec["save_step"])
    return {"final": describe_tree(jax, s2), "losses": _loss_report(jax, losses)}


def _abstract_state_for(jax, mesh, seed):
    import jax.numpy as jnp

    tx = optimizer()
    host = init_state_host(seed)
    abstract_params = {
        k: jax.ShapeDtypeStruct(v.shape, jnp.dtype(v.dtype)) for k, v in host.items()
    }
    abstract = jax.eval_shape(
        lambda p: {
            "params": p,
            "opt_state": tx.init(p),
            "step": jnp.zeros((), jnp.int32),
            "rng": jax.random.key(seed),
        },
        abstract_params,
    )
    shardings = state_shardings(jax, mesh, abstract)
    return abstract, shardings


def role_save(jax, spec, rank):
    """Candidate: train on layout A, save trainer state + sampler weights."""
    import jax.numpy as jnp

    ocp = _orbax(spec.get("orbax", {}))
    mesh = make_mesh(jax, spec["layout"])
    state, shardings = build_initial_state(jax, mesh, spec["seed"])
    state, _ = _train(jax, state, shardings, spec["save_step"])
    items = {"trainer": state}
    extra = spec.get("extra_arrays", {})
    extra_tree = {}
    for name, e in extra.items():
        emesh = make_mesh(jax, e["layout"])
        sh = jax.sharding.NamedSharding(emesh, _P(jax, e["spec"]))
        extra_tree[name] = put_global(jax, decode_host(e["value"]), sh)
    if extra_tree:
        items["extra"] = extra_tree
    mngr = _manager(ocp, spec["ckpt_dir"], spec.get("orbax", {}))
    mngr.save(spec["save_step"], args=ocp.args.StandardSave(items))
    mngr.wait_until_finished()
    mngr.close()
    del jnp
    return {"saved": True}


def role_resume(jax, spec, rank):
    """Candidate: restore onto layout B and continue training."""
    ocp = _orbax(spec.get("orbax", {}))
    mesh = make_mesh(jax, spec["layout"])
    abstract_state, shardings = _abstract_state_for(jax, mesh, spec["seed"])
    target = {"trainer": _abstract(jax, abstract_state, shardings)}
    if spec.get("extra_targets"):
        target["extra"] = _array_targets(jax, spec["extra_targets"])
    mngr = _manager(ocp, spec["ckpt_dir"], spec.get("orbax", {}))
    restored = mngr.restore(
        spec["save_step"], args=ocp.args.StandardRestore(target)
    )
    mngr.close()
    state = restored["trainer"]
    restored_desc = describe_tree(jax, state)
    extra_desc = describe_tree(jax, restored["extra"]) if "extra" in restored else {}
    s2, losses = _train(jax, state, shardings, spec["total_steps"] - spec["save_step"])
    return {
        "restored": restored_desc,
        "restored_extra": extra_desc,
        "final": describe_tree(jax, s2),
        "losses": _loss_report(jax, losses),
    }


def _array_targets(jax, targets):
    import jax.numpy as jnp

    out = {}
    for name, t in targets.items():
        mesh = make_mesh(jax, t["layout"])
        sh = jax.sharding.NamedSharding(mesh, _P(jax, t["spec"]))
        out[name] = jax.ShapeDtypeStruct(
            tuple(t["shape"]), jnp.dtype(t["dtype"]), sharding=sh
        )
    return out


def role_restore_arrays(jax, spec, rank):
    """Candidate: restore selected arrays onto given layouts / dtypes."""
    import jax.numpy as jnp

    ocp = _orbax(spec.get("orbax", {}))
    target = _array_targets(jax, spec["targets"])
    mngr = _manager(ocp, spec["ckpt_dir"], spec.get("orbax", {}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        restored = mngr.restore(
            spec["save_step"], args=ocp.args.StandardRestore({"extra": target})
        )
    mngr.close()
    out = describe_tree(jax, restored["extra"])
    # Use every restored array in a computation over its own mesh, as a training
    # or serving step would.
    sums = {}
    for name, arr in restored["extra"].items():
        if any(d.process_index == jax.process_index() for d in arr.sharding.device_set):
            red = jax.jit(
                lambda a: jnp.sum(a.astype(jnp.float32)),
                out_shardings=jax.sharding.NamedSharding(arr.sharding.mesh, _P(jax, ())),
            )(arr)
            sums[name] = float(jax.device_get(red.addressable_shards[0].data))
    return {
        "restored": out,
        "sums": sums,
        "jax_dtype_warnings": [
            str(w.message)[:300]
            for w in caught
            if "dtype" in str(w.message).lower()
        ],
    }


def role_write_ckpt(jax, spec, rank):
    """Trusted single-process writer of a checkpoint from a host snapshot."""
    import orbax.checkpoint as ocp

    devs = jax.devices()
    import numpy as np

    mesh = jax.sharding.Mesh(np.array(devs).reshape(2, len(devs) // 2), ("data", "model"))
    items = {}
    if spec.get("snapshot"):
        abstract_state, shardings = _abstract_state_for(jax, mesh, spec["seed"])
        items["trainer"] = _host_state_to_arrays(
            jax, spec["snapshot"], abstract_state, shardings
        )
    extra_tree = {}
    for name, e in spec.get("extra_arrays", {}).items():
        sh = jax.sharding.NamedSharding(mesh, _P(jax, e["spec"]))
        extra_tree[name] = put_global(jax, decode_host(e["value"]), sh)
    if extra_tree:
        items["extra"] = extra_tree
    mngr = _manager(ocp, spec["ckpt_dir"], spec.get("orbax", {}))
    mngr.save(spec["save_step"], args=ocp.args.StandardSave(items))
    mngr.wait_until_finished()
    mngr.close()
    return {"saved": True}


def role_read_ckpt(jax, spec, rank):
    """Trusted single-process reader: restore everything fully addressable."""
    import numpy as np
    import orbax.checkpoint as ocp

    devs = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devs).reshape(2, len(devs) // 2), ("data", "model"))
    mngr = ocp.CheckpointManager(
        spec["ckpt_dir"], item_handlers=ocp.StandardCheckpointHandler()
    )
    meta = mngr.item_metadata(spec["save_step"])
    step_dirs = mngr.all_steps()
    rep = jax.sharding.NamedSharding(mesh, _P(jax, ()))

    def one(leaf):
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=rep)

    target = jax.tree.map(one, meta)
    restored = mngr.restore(spec["save_step"], args=ocp.args.StandardRestore(target))
    mngr.close()
    return {"steps": list(step_dirs), "tree": global_host_tree(jax, restored)}


ROLES = {
    "ref_train": role_ref_train,
    "ref_resume": role_ref_resume,
    "save": role_save,
    "resume": role_resume,
    "restore_arrays": role_restore_arrays,
    "write_ckpt": role_write_ckpt,
    "read_ckpt": role_read_ckpt,
}
SINGLE_PROCESS_ROLES = {"write_ckpt", "read_ckpt"}


# ---------------------------------------------------------------------------
# Process management.
# ---------------------------------------------------------------------------


def child_main(spec_path, rank, port, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    if spec.get("platform", "cpu") != "cpu":
        per = spec["devices_per_process"]
        visible = spec["visible_gpus"][rank * per : (rank + 1) * per]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(v) for v in visible)
    jax = _setup_jax(spec)
    jax.distributed.initialize(
        f"127.0.0.1:{port}",
        spec["num_processes"],
        rank,
        initialization_timeout=120,
    )
    from jax._src import distributed

    # Marks that this rank joined the job; a relaunch is only allowed when no
    # rank got this far, so no role work (training, saving) has happened yet.
    with open(out_path + ".joined", "w") as f:
        f.write("1")
    result = {"rank": rank}
    code = 0
    try:
        result["result"] = ROLES[spec["role"]](jax, spec, rank)
        result["result"]["devices"] = _device_list(jax)
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"[:3000]
        result["traceback"] = traceback.format_exc()[-6000:]
        code = 1
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, out_path)
    if code == 0:
        try:
            distributed.global_state.client.wait_at_barrier("harness_done", 120000)
        except Exception:  # noqa: BLE001
            pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _device_list(jax):
    return [[int(d.id), int(d.process_index)] for d in jax.devices()]


def single_main(spec):
    if spec.get("platform", "cpu") != "cpu":
        visible = spec["visible_gpus"][: spec["devices_per_process"]]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(v) for v in visible)
    jax = _setup_jax(spec)
    try:
        result = ROLES[spec["role"]](jax, spec, 0)
        result["devices"] = _device_list(jax)
        return {"ranks": [{"rank": 0, "result": result}]}
    except BaseException as exc:  # noqa: BLE001
        return {
            "ranks": [
                {
                    "rank": 0,
                    "error": f"{type(exc).__name__}: {exc}"[:3000],
                    "traceback": traceback.format_exc()[-6000:],
                }
            ]
        }


# Coordinator ports come from below Linux's default ephemeral range
# (32768-60999), so an outgoing connection cannot take the port between the
# probe here and the coordinator's bind in rank 0.
PORT_RANGE = (20000, 32000)
MAX_LAUNCH_ATTEMPTS = 3
BIND_ERROR_RE = re.compile(
    r"Address already in use|EADDRINUSE|Failed to (?:bind|add port|start)"
    r"|Could not start (?:the )?(?:gRPC )?server",
    re.IGNORECASE,
)


def _pick_port(rng):
    for _ in range(200):
        port = rng.randrange(*PORT_RANGE)
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            continue
        finally:
            s.close()
        return port
    raise RuntimeError("no free coordinator port")


def launch(spec, work_dir, orbax_dir):
    """Runs the process group, relaunching only after a coordinator bind failure.

    A relaunch happens only when a rank's log shows a bind error and no rank
    joined the distributed job, i.e. before any role work. Every attempt runs
    in its own directory, and the result is always that of the last attempt,
    so a retry can never hide a real failure.
    """
    rng = random.Random()
    spec_path = os.path.join(work_dir, "spec.json")
    with open(spec_path, "w") as f:
        json.dump(spec, f)
    attempts = []
    for attempt in range(MAX_LAUNCH_ATTEMPTS):
        attempt_dir = os.path.join(work_dir, f"attempt{attempt}")
        os.makedirs(attempt_dir)
        port = _pick_port(rng)
        obs = _launch_once(spec, spec_path, attempt_dir, orbax_dir, port)
        joined = any(
            os.path.exists(os.path.join(attempt_dir, f"rank{r}.json.joined"))
            for r in range(spec["num_processes"])
        )
        bind_error = any(r.get("bind_error") for r in obs["ranks"])
        attempts.append({"port": port, "joined": joined, "bind_error": bind_error})
        if not (bind_error and not joined):
            break
    obs["launch_attempts"] = attempts
    return obs


def _launch_once(spec, spec_path, work_dir, orbax_dir, port):
    n = spec["num_processes"]
    outs = [os.path.join(work_dir, f"rank{r}.json") for r in range(n)]
    logs = [open(os.path.join(work_dir, f"rank{r}.log"), "w") for r in range(n)]
    procs = []
    for r in range(n):
        procs.append(
            subprocess.Popen(
                [sys.executable, "-I", HERE, "--child", orbax_dir, spec_path, str(r), str(port), outs[r]],
                stdout=logs[r],
                stderr=subprocess.STDOUT,
                env=dict(os.environ),
                start_new_session=True,
            )
        )
    deadline = time.time() + spec.get("timeout_sec", 300)
    first_failure = None
    while time.time() < deadline:
        codes = [p.poll() for p in procs]
        if all(c is not None for c in codes):
            break
        if first_failure is None and any(c not in (None, 0) for c in codes):
            first_failure = time.time()
        if first_failure is not None and time.time() - first_failure > 20:
            break
        time.sleep(0.2)
    timed_out = False
    for p in procs:
        if p.poll() is None:
            timed_out = True
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    for log in logs:
        log.close()
    ranks = []
    for r in range(n):
        entry = {"rank": r, "exit_code": procs[r].returncode}
        if os.path.exists(outs[r]):
            with open(outs[r]) as f:
                entry.update(json.load(f))
        else:
            entry.setdefault("error", "no result (process crashed, hung or was killed)")
        with open(os.path.join(work_dir, f"rank{r}.log"), errors="replace") as f:
            full_log = f.read()
        entry["log_tail"] = full_log[-3000:]
        entry["bind_error"] = bool(BIND_ERROR_RE.search(full_log))
        ranks.append(entry)
    return {"ranks": ranks, "timed_out": timed_out}


def main():
    if sys.argv[1] == "--child":
        orbax_dir = sys.argv[2]
        if orbax_dir not in sys.path:
            sys.path.append(orbax_dir)
        child_main(sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
        return
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    with open(args["--input"]) as f:
        payload = json.load(f)
    spec = payload["spec"]
    orbax_dir = spec["orbax_dir"]
    if orbax_dir not in sys.path:
        sys.path.append(orbax_dir)
    work_dir = spec["work_dir"]
    os.makedirs(work_dir, exist_ok=True)
    if spec["role"] in SINGLE_PROCESS_ROLES:
        obs = single_main(spec)
    else:
        obs = launch(spec, work_dir, orbax_dir)
    obs["run_nonce"] = payload.get("run_nonce")
    with open(args["--output"], "w") as f:
        json.dump(obs, f)


if __name__ == "__main__":
    main()
