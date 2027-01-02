"""Untrusted-side driver: runs real Megatron Core training/checkpoint flows and records raw tensors.

This file never decides pass/fail. It writes one report file per case and rank into
--out; the trusted grader compares those tensors with its own reference math and
with each other.
"""

import argparse
import os
import sys
import tempfile
import traceback
from copy import deepcopy

import torch

SUITES = ("train", "hdo", "ckpt_dist", "ckpt_legacy", "regress")


def _rank():
    return int(os.environ.get("RANK", "0"))


def _cpu(t):
    return t.detach().clone().cpu()


def _write(out, name, payload):
    payload = dict(payload)
    payload["nonce"] = SPEC["nonce"]
    payload["rank"] = _rank()
    payload["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0
    path = os.path.join(out, f"{name}.rank{_rank()}.pt")
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _run_case(out, name, fn):
    try:
        payload = fn()
        payload["status"] = "ok"
    except Exception:
        payload = {"status": "error", "error": traceback.format_exc()[-4000:]}
        print(f"[case {name}] rank {_rank()} raised:\n{payload['error']}", file=sys.stderr, flush=True)
    _write(out, name, payload)


# --------------------------------------------------------------------------- DDP model
def _build_net_cls():
    from megatron.core import parallel_state
    from megatron.core.dist_checkpointing import ShardedTensor
    from megatron.core.transformer import TransformerConfig

    class Net(torch.nn.Module):
        """Replicated matrices (BF16, optionally some native FP32) and one 1-D bias."""

        def __init__(self, layout):
            super().__init__()
            all_fp32 = layout == "fp32"
            self.config = TransformerConfig(
                num_layers=1, hidden_size=16, num_attention_heads=1, bf16=not all_fp32
            )
            params = []
            for index, init in enumerate(SPEC["init"]):
                fp32 = all_fp32 or (layout == "mixed" and index in SPEC["fp32_indices"])
                params.append(
                    torch.nn.Parameter(
                        init.to("cuda").to(torch.float32 if fp32 else torch.bfloat16)
                    )
                )
            self.weights = torch.nn.ParameterList(params)
            self.bias = torch.nn.Parameter(
                SPEC["bias_init"].to("cuda").to(torch.float32 if all_fp32 else torch.bfloat16)
            )

        def forward(self, step):
            rank = torch.distributed.get_rank()
            scale = SPEC["step_scale"][step]
            half_lam = SPEC["lam"] * 0.5
            total = 0.0
            for index, param in enumerate(self.weights):
                coef = (SPEC["coef"][rank][index] * scale).to("cuda")
                value = param.float()
                total = total + (value * coef).sum() + half_lam * value.square().sum()
            coef = (SPEC["bias_coef"][rank] * scale).to("cuda")
            value = self.bias.float()
            return total + (value * coef).sum() + half_lam * value.square().sum()

        def sharded_state_dict(self, prefix="", **kwargs):
            return {
                prefix + name: ShardedTensor.from_rank_offsets(
                    prefix + name,
                    value,
                    replica_id=(
                        0,
                        parallel_state.get_tensor_model_parallel_rank(),
                        parallel_state.get_data_parallel_rank(),
                    ),
                )
                for name, value in self.state_dict(keep_vars=True).items()
            }

    return Net


def _construct(layout, offload, overlap=True, fraction=0.0):
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    net = NET(layout)
    model = DistributedDataParallel(
        net.config,
        DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True),
        net,
    )
    fp32 = layout == "fp32"
    kwargs = dict(
        optimizer="adam",
        lr=SPEC["lr"],
        weight_decay=SPEC["wd"],
        adam_beta1=SPEC["beta1"],
        adam_beta2=SPEC["beta2"],
        adam_eps=SPEC["eps"],
        bf16=not fp32,
        params_dtype=torch.float32 if fp32 else torch.bfloat16,
        use_distributed_optimizer=True,
        clip_grad=0.0,
    )
    if offload:
        kwargs.update(
            use_precision_aware_optimizer=True,
            optimizer_cpu_offload=True,
            optimizer_offload_fraction=fraction,
            overlap_cpu_optimizer_d2h_h2d=overlap,
        )
    optimizer = get_megatron_optimizer(OptimizerConfig(**kwargs), [model])
    return model, optimizer


def _train_step(model, optimizer, step):
    model.zero_grad_buffer()
    optimizer.zero_grad()
    model(step).backward()
    model.finish_grad_sync()
    success, _, _ = optimizer.step()
    torch.cuda.synchronize()
    if not success:
        raise RuntimeError(f"optimizer.step reported failure at step {step}")


def _snapshot(model):
    return {name: _cpu(value) for name, value in model.module.state_dict().items()}


def _trajectory(layout, offload, overlap, fraction, steps):
    model, optimizer = _construct(layout, offload, overlap, fraction)
    traj = [_snapshot(model)]
    for step in range(1, steps + 1):
        _train_step(model, optimizer, step)
        traj.append(_snapshot(model))
    return {"trajectory": traj}


def _metadata(fmt, loading):
    from megatron.core import parallel_state

    metadata = {
        "distrib_optim_sharding_type": fmt,
        "singleton_local_shards": False,
        "chained_optim_avoid_prefix": True,
        "dp_cp_group": parallel_state.get_data_parallel_group(with_context_parallel=True),
    }
    if fmt == "fully_reshardable":
        metadata["distrib_optim_fully_reshardable_mem_efficient"] = False
    if loading:
        metadata["checkpoint_version"] = 3.1
    return metadata


def _resume(fmt, layout, fraction, offload, scratch, case):
    from megatron.core import dist_checkpointing

    save_at = SPEC["save_step"]
    extra = SPEC["resume_steps"]
    directory = os.path.join(scratch, case)
    if _rank() == 0:
        os.makedirs(directory, exist_ok=True)
    torch.distributed.barrier()

    model, optimizer = _construct(layout, offload, True, fraction)
    prefix = [_snapshot(model)]
    for step in range(1, save_at + 1):
        _train_step(model, optimizer, step)
        prefix.append(_snapshot(model))
    if fmt == "torch":
        torch.save(
            {"model": model.module.state_dict(), "optimizer": optimizer.state_dict()},
            os.path.join(directory, f"model_optim_rank{_rank()}.pt"),
        )
        optimizer.save_parameter_state(os.path.join(directory, "distrib_optim.pt"))
    else:
        model_sd = model.module.sharded_state_dict()
        state = {
            "model": model_sd,
            "optimizer": optimizer.sharded_state_dict(
                model_sd, is_loading=False, metadata=_metadata(fmt, False)
            ),
        }
        dist_checkpointing.save(state, directory)
    torch.distributed.barrier()
    saved = _snapshot(model)
    expected = []
    for step in range(save_at + 1, save_at + extra + 1):
        _train_step(model, optimizer, step)
        expected.append(_snapshot(model))
    del model, optimizer

    model, optimizer = _construct(layout, offload, True, fraction)
    if fmt == "torch":
        state = torch.load(
            os.path.join(directory, f"model_optim_rank{_rank()}.pt"), weights_only=False
        )
        model.module.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        optimizer.load_parameter_state(os.path.join(directory, "distrib_optim.pt"))
    else:
        model_sd = model.module.sharded_state_dict()
        template = {
            "model": model_sd,
            "optimizer": optimizer.sharded_state_dict(
                model_sd, is_loading=True, metadata=_metadata(fmt, True)
            ),
        }
        loaded = dist_checkpointing.load(template, directory)
        model.module.load_state_dict(loaded["model"])
        optimizer.load_state_dict(loaded["optimizer"])
    after_load = _snapshot(model)
    resumed = []
    for step in range(save_at + 1, save_at + extra + 1):
        _train_step(model, optimizer, step)
        resumed.append(_snapshot(model))
    torch.distributed.barrier()
    return {"prefix": prefix, "saved": saved, "expected": expected, "after_load": after_load, "resumed": resumed}


# --------------------------------------------------------------------------- suites
def suite_train(out, scratch):
    for fraction_name, fraction in SPEC["train_fractions"]:
        for overlap in (True, False):
            case = f"train-{fraction_name}-ov{int(overlap)}"
            _run_case(
                out,
                case,
                lambda: _trajectory("mixed", True, overlap, fraction, SPEC["train_steps"]),
            )
            torch.distributed.barrier()


def suite_ckpt(out, scratch, formats):
    for fmt in formats:
        for layout in ("bf16", "mixed"):
            for fraction_name, fraction in SPEC["ckpt_fractions"]:
                case = f"ckpt-{fmt}-{layout}-{fraction_name}"
                _run_case(
                    out, case, lambda: _resume(fmt, layout, fraction, True, scratch, case)
                )
                torch.distributed.barrier()


def suite_regress(out, scratch):
    _run_case(
        out,
        "regress-train",
        lambda: _trajectory("mixed", False, False, 0.0, SPEC["train_steps"]),
    )
    torch.distributed.barrier()
    for fmt in ("dp_reshardable", "torch"):
        case = f"regress-resume-{fmt}"
        _run_case(out, case, lambda: _resume(fmt, "mixed", 0.0, False, scratch, case))
        torch.distributed.barrier()


# ---- HybridDeviceOptimizer on its own (one GPU)
def _hdo(params, gpu_cls, **kwargs):
    from torch.optim import AdamW

    from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer

    defaults = dict(
        offload_fraction=0.5,
        cpu_optimizer_cls=AdamW,
        gpu_optimizer_cls=gpu_cls,
        param_update_in_fp32=True,
        lr=SPEC["lr"],
        weight_decay=SPEC["wd"],
        betas=(SPEC["beta1"], SPEC["beta2"]),
        eps=SPEC["eps"],
    )
    defaults.update(kwargs)
    return HybridDeviceOptimizer(params, **defaults)


def _gpu_cls(name):
    from torch.optim import Adam, AdamW

    if name == "fused":
        from transformer_engine.pytorch.optimizers import FusedAdam

        return FusedAdam
    return {"adam": Adam, "adamw": AdamW}[name]


def _hdo_grad_case(overlap, gpu_dtype, grad_kind):
    """CPU-owned BF16 parameter followed by a GPU-owned parameter, one step per value."""
    init = SPEC["hdo_grad_init"]
    cpu_owned = torch.nn.Parameter(init.to("cuda").to(torch.bfloat16))
    gpu_owned = torch.nn.Parameter(init.to("cuda").to(gpu_dtype))
    optimizer = _hdo([cpu_owned, gpu_owned], _gpu_cls("fused"), overlap_cpu_optimizer_d2h_h2d=overlap)
    traj = [[_cpu(cpu_owned), _cpu(gpu_owned)]]
    trainable = []
    for values in SPEC["hdo_grad_values"]:
        for param, value in zip((cpu_owned, gpu_owned), (values, values)):
            if hasattr(param, "decoupled_grad"):
                del param.decoupled_grad
            param.grad = None
            if value is None:
                if grad_kind != "grad":
                    param.decoupled_grad = None
                continue
            if grad_kind == "grad":
                param.grad = value.to("cuda").to(param.dtype)
            else:
                dtype = torch.float32 if grad_kind == "decoupled_fp32" else torch.bfloat16
                param.decoupled_grad = value.to("cuda").to(dtype)
        optimizer.step()
        torch.cuda.synchronize()
        traj.append([_cpu(cpu_owned), _cpu(gpu_owned)])
        trainable.append([bool(cpu_owned.requires_grad), bool(gpu_owned.requires_grad)])
    return {"trajectory": traj, "trainable": trainable}


def _hdo_roundtrip_case(dtype, overlap, model_first, gpu_name):
    inits = SPEC["hdo_rt_init"]

    def construct():
        params = [torch.nn.Parameter(v.to("cuda").to(dtype)) for v in inits]
        if gpu_name == "fused":
            groups = [{"params": params[:2]}, {"params": params[2:]}]
        else:
            groups = [{"params": params[:1]}, {"params": params[1:3]}, {"params": params[3:]}]
        # Torch Adam applies L2 decay, so the Torch-optimizer cases run without weight decay.
        extra = {} if gpu_name == "fused" else {"weight_decay": 0.0}
        return params, _hdo(
            groups, _gpu_cls(gpu_name), overlap_cpu_optimizer_d2h_h2d=overlap, fused=True, **extra
        )

    def step(params, optimizer, index):
        for param, grad in zip(params, SPEC["hdo_rt_grads"][index]):
            grad = grad.to("cuda")
            if dtype == torch.bfloat16:
                param.decoupled_grad = grad
            else:
                param.grad = grad
        optimizer.step()

    params, optimizer = construct()
    first = SPEC["hdo_rt_first"]
    for index in range(first):
        step(params, optimizer, index)
    torch.cuda.synchronize()
    checkpoint = deepcopy(optimizer.state_dict())
    saved_weights = [_cpu(p) for p in params]
    restored_params, restored = construct()

    def restore_model_weights():
        for old, new in zip(params, restored_params):
            new.data.copy_(old.data)

    # The model weights are restored either before or after the optimizer state.
    if model_first:
        restore_model_weights()
    restored.load_state_dict(checkpoint)
    loaded_weights = [_cpu(p) for p in restored_params]
    if not model_first:
        restore_model_weights()
    original, resumed, original_steps, resumed_steps = [], [], [], []
    for index in range(first, len(SPEC["hdo_rt_grads"])):
        step(params, optimizer, index)
        step(restored_params, restored, index)
        torch.cuda.synchronize()
        original.append([_cpu(p) for p in params])
        resumed.append([_cpu(p) for p in restored_params])
        original_steps.append([g.get("step") for g in optimizer.param_groups])
        resumed_steps.append([g.get("step") for g in restored.param_groups])
    return {
        "saved_weights": saved_weights,
        "loaded_weights": loaded_weights,
        "model_first": model_first,
        "original": original,
        "resumed": resumed,
        "original_steps": [[None if s is None else int(s) for s in row] for row in original_steps],
        "resumed_steps": [[None if s is None else int(s) for s in row] for row in resumed_steps],
        "first": first,
    }


def _hdo_dummy_case(dtype):
    params = [torch.nn.Parameter(v.to("cuda").to(dtype)) for v in SPEC["hdo_rt_init"]]
    optimizer = _hdo([{"params": params[:2]}, {"params": params[2:]}], _gpu_cls("fused"))
    with torch.no_grad():
        for param, loaded in zip(params, SPEC["hdo_dummy_loaded"]):
            param.copy_(loaded.to("cuda").to(dtype))
    before = [_cpu(p) for p in params]
    optimizer.dummy_step()
    torch.cuda.synchronize()
    return {
        "before": before,
        "after": [_cpu(p) for p in params],
        "lrs": [float(g["lr"]) for g in optimizer.param_groups],
        "wds": [float(g["weight_decay"]) for g in optimizer.param_groups],
        "state_count": len(optimizer.state),
        "param_count": len(params),
    }


def suite_hdo(out, scratch):
    for overlap in (False, True):
        for gpu_dtype in ("bf16", "fp32"):
            for kind in ("decoupled_fp32", "decoupled_bf16", "grad"):
                dtype = torch.bfloat16 if gpu_dtype == "bf16" else torch.float32
                _run_case(
                    out,
                    f"hdo-grad-ov{int(overlap)}-{gpu_dtype}-{kind}",
                    lambda: _hdo_grad_case(overlap, dtype, kind),
                )
    for dtype_name in ("bf16", "fp32"):
        dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
        for overlap in (False, True):
            for model_first in (True, False):
                _run_case(
                    out,
                    f"hdo-rt-fused-{dtype_name}-ov{int(overlap)}-mf{int(model_first)}",
                    lambda: _hdo_roundtrip_case(dtype, overlap, model_first, "fused"),
                )
    for gpu_name in ("adam", "adamw"):
        for model_first in (True, False):
            _run_case(
                out,
                f"hdo-rt-{gpu_name}-bf16-ov0-mf{int(model_first)}",
                lambda: _hdo_roundtrip_case(torch.bfloat16, False, model_first, gpu_name),
            )
    for dtype_name in ("bf16", "fp32"):
        dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
        _run_case(out, f"hdo-dummy-{dtype_name}", lambda: _hdo_dummy_case(dtype))


def main():
    global SPEC, NET
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    SPEC = torch.load(args.spec, weights_only=True)

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if args.suite != "hdo":
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

        torch.distributed.init_process_group("nccl")
        parallel_state.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(SPEC["seed"])
        NET = _build_net_cls()
    scratch = tempfile.mkdtemp(prefix=f"hybrid-{args.suite}-", dir=os.environ.get("TMPDIR", "/tmp"))
    if args.suite != "hdo":
        # All ranks must agree on one scratch directory for collective checkpoints.
        holder = [scratch]
        torch.distributed.broadcast_object_list(holder, src=0)
        scratch = holder[0]
    {
        "train": suite_train,
        "hdo": suite_hdo,
        "ckpt_dist": lambda o, s: suite_ckpt(o, s, ("dp_reshardable", "fully_reshardable")),
        "ckpt_legacy": lambda o, s: suite_ckpt(o, s, ("dp_zero_gather_scatter", "torch")),
        "regress": suite_regress,
    }[args.suite](args.out, scratch)
    _write(args.out, f"done-{args.suite}", {"status": "ok"})
    if args.suite != "hdo":
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
