"""One data-parallel rank. Runs unprivileged with the candidate deepspeed.runtime package.

Usage: python -I zg_worker.py <input.json> <rank> <output.pt>

It trains the shared model with DeepSpeed ZeRO stage 3 for the configured steps and records,
per step, the full gradients that ``safe_get_full_grad`` returns after the step's last backward
(managed accumulation only), the full fp32 parameters after ``step()`` and the gradient norm
``step()`` used. It does no grading: the root verifier compares the records with a float64
reference computed without DeepSpeed.
"""

import datetime
import json
import os
import sys
import traceback

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zg_models  # noqa: E402


def ds_config(cfg):
    zero = {
        "stage": 3,
        "reduce_bucket_size": cfg.get("bucket", 500_000_000),
        "stage3_param_persistence_threshold": cfg.get("persist", 0),
        "overlap_comm": cfg.get("overlap", True),
    }
    if cfg["offload"] in ("cpu", "cpu+param"):
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": False}
    if cfg["offload"] == "cpu+param":
        zero["offload_param"] = {"device": "cpu", "pin_memory": False}
    if cfg["offload"] == "nvme":
        zero["offload_optimizer"] = {"device": "nvme", "nvme_path": cfg["nvme_path"], "pin_memory": False}
    config = {
        "train_micro_batch_size_per_gpu": cfg["micro_batch"],
        "gradient_accumulation_steps": cfg["gas"],
        "gradient_clipping": cfg.get("clip", 0.0),
        "steps_per_print": 1_000_000,
        "wall_clock_breakdown": False,
        "zero_optimization": zero,
        "zero_allow_untested_optimizer": True,
        "zero_force_ds_cpu_optimizer": False,
    }
    if not cfg["managed"]:
        config["managed_gradient_accumulation"] = False
    return config


def main():
    with open(sys.argv[1]) as stream:
        spec = json.load(stream)
    rank = int(sys.argv[2])
    out_path = sys.argv[3]
    cfg = spec["case"]
    world = cfg["world"]
    if spec["device"] == "cuda":
        torch.cuda.set_device(rank)
        backend = "nccl"
    else:
        backend = "gloo"
    os.environ.update(
        {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(world),
            "LOCAL_WORLD_SIZE": str(world),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(spec["port"]),
        }
    )
    dist.init_process_group(
        backend,
        init_method="file://" + spec["store"],
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=spec["timeout"]),
    )
    try:
        import deepspeed
        from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_grad, safe_set_full_grad

        deepspeed.init_distributed(dist_backend=backend, verbose=False)
        model = zg_models.build(cfg)
        names = [name for name, _ in model.named_parameters()]
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"])
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config(cfg))
        device = engine.device
        params = dict(engine.module.named_parameters())
        assert sorted(params) == sorted(names), sorted(params)
        gate = [params["gate.weight"], params["gate.bias"]]

        grads, weights, norms = [], [], []
        for step in range(cfg["steps"]):
            routes = zg_models.plan(cfg, step)
            for micro, route in enumerate(routes):
                for p in gate:
                    p.requires_grad_(route["gate"])
                x, y = zg_models.micro_batch(cfg, step, rank, micro)
                loss = engine(x.to(device), y.to(device), route["branch"], route["expert"], route["gate"])
                engine.backward(loss)
                if cfg["managed"] and micro < len(routes) - 1:
                    engine.step()
            for p in gate:
                p.requires_grad_(True)
            if cfg["managed"]:
                grads.append({name: safe_get_full_grad(params[name]).detach().float().cpu().clone() for name in names})
            for name in cfg.get("set_grad", {}).get(str(step), []):
                safe_set_full_grad(params[name], zg_models.set_value(cfg, step, name, params[name].ds_shape).to(device))
            engine.step()
            weights.append({name: safe_get_full_fp32_param(params[name]).detach().float().cpu().clone() for name in names})
            norm = engine.get_global_grad_norm()
            norms.append(float(norm) if norm is not None else float("nan"))

        record = {"rank": rank, "grads": grads, "weights": weights, "norms": norms, "nonce": spec["nonce"]}
        torch.save(record, out_path)
        dist.barrier()
    except BaseException:
        # Exit at once: tearing down a process group with peers still blocked in a collective
        # can hang (NCCL), which would keep this rank, and so the whole case, from failing.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
