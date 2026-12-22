"""Candidate side: quantize TE LayerNormLinear layers with ModelOpt and record outputs and gradients.

Runs unprivileged, with the snapshot of the candidate ModelOpt tree first on sys.path. Usage:
    qat_worker.py SPEC RANK OUTPUT
A single-process launch (world 1) runs every case it is given and records a failure per case; a
tensor-parallel launch exits at once on any error, so that no rank waits on a dead peer.
"""

import json
import os
import sys
import traceback

spec_path, rank, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with open(spec_path) as stream:
    SPEC = json.load(stream)
sys.path.insert(0, SPEC["candidate"])
sys.path.insert(1, SPEC["recipes"])

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402

WORLD = SPEC["world"]
DEVICE = torch.device(SPEC["device"], rank) if SPEC["device"] == "cuda" else torch.device("cpu")
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def fail(message):
    sys.stderr.write(message + "\n")
    sys.stderr.flush()
    os._exit(1)


def shard(t, world, r):
    n = t.shape[0] // world
    return t[r * n : (r + 1) * n]


def configure(quantizer, spec, tensors, dtype):
    from modelopt.torch.quantization.nn import TensorQuantizer

    assert type(quantizer) is TensorQuantizer, type(quantizer)
    if spec["num_bits"] != 8:
        quantizer.set_from_attribute_config({"num_bits": spec["num_bits"]})
    if spec.get("rotate"):
        quantizer.set_from_attribute_config({"rotate": {"enable": True, **spec["rotate"]}})
    if spec.get("pqs"):
        quantizer.pre_quant_scale = tensors["pqs"].to(DEVICE, dtype)
    amax = tensors["amax"].to(DEVICE, torch.float32)
    quantizer.amax = amax.reshape(quantizer.amax.shape)
    if not spec["enable"]:
        quantizer.disable()


def run_case(case, tensors):
    import transformer_engine as te

    import modelopt.torch.quantization as mtq

    dtype = DTYPES[case["dtype"]]
    world = case["world"]
    kwargs = dict(eps=case["eps"], bias=True, normalization=case["normalization"], params_dtype=dtype, device=DEVICE)
    if world > 1:
        kwargs.update(parallel_mode="column", tp_group=dist.group.WORLD, tp_size=world, sequence_parallel=case["sequence_parallel"])
        if case.get("userbuffers"):
            kwargs.update(ub_overlap_rs_dgrad=True, ub_name="qkv")
    layer = te.pytorch.LayerNormLinear(case["in"], case["out"], **kwargs)
    with torch.no_grad():
        layer.weight.copy_(shard(tensors["weight"], world, rank))
        layer.bias.copy_(shard(tensors["bias"], world, rank))
        layer.layer_norm_weight.copy_(tensors["gamma"])
        if case["normalization"] == "LayerNorm":
            layer.layer_norm_bias.copy_(tensors["beta"])

    def local_input(x):
        x = x.to(DEVICE, dtype)
        return shard(x, world, rank) if case.get("sequence_parallel") else x

    model = nn.Sequential(layer)
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: m(local_input(tensors["x"][0])))
    mine = tensors["ranks"][rank]
    configure(layer.input_quantizer, case["ranks"][rank]["input"], mine["input"], dtype)
    configure(layer.weight_quantizer, case["ranks"][rank]["weight"], mine["weight"], dtype)
    if case.get("rows") is not None:
        layer._modelopt_unquantized_output_rows = slice(*case["rows"])
    layer.zero_grad(set_to_none=True)

    ys, dxs = [], []
    for mb, x in enumerate(tensors["x"]):
        inp = local_input(x).detach().requires_grad_()
        y = layer(inp)
        y.backward(tensors["dy"][mb][rank].to(DEVICE, dtype))
        ys.append(y.detach().to("cpu", torch.float64))
        dxs.append(inp.grad.detach().to("cpu", torch.float64))

    def grad(p):
        return None if p is None or p.grad is None else p.grad.detach().to("cpu", torch.float64)

    return {
        "ok": True,
        "y": ys,
        "dx": dxs,
        "weight": grad(layer.weight),
        "bias": grad(layer.bias),
        "layer_norm_weight": grad(layer.layer_norm_weight),
        "layer_norm_bias": grad(getattr(layer, "layer_norm_bias", None)),
    }


def main():
    tensors_all = torch.load(SPEC["tensors"], weights_only=True)
    records = {}
    if WORLD > 1:
        torch.cuda.set_device(DEVICE)
        store = dist.FileStore(SPEC["store"], WORLD)
        dist.init_process_group("nccl", store=store, rank=rank, world_size=WORLD, device_id=DEVICE)
        if any(c.get("userbuffers") for c in SPEC["cases"]):
            from transformer_engine.pytorch.module.base import initialize_ub

            # CUDA IPC rather than multicast, which not every GPU / driver supports.
            os.environ["UB_SKIPMC"] = "1"
            first = SPEC["cases"][0]
            initialize_ub(
                [first["tokens"], first["in"]],
                WORLD,
                dtype=DTYPES[first["dtype"]],
                ub_cfgs={"qkv_dgrad": {"method": "ring_exchange"}},
                bootstrap_backend="nccl",
            )
    elif SPEC["device"] == "cuda":
        torch.cuda.set_device(DEVICE)
    for case in SPEC["cases"]:
        try:
            records[case["name"]] = run_case(case, tensors_all[case["name"]])
        except BaseException:
            text = traceback.format_exc()
            if WORLD > 1:
                fail(f"rank {rank} case {case['name']} failed:\n{text}")
            sys.stderr.write(f"case {case['name']} failed:\n{text}\n")
            records[case["name"]] = {"ok": False, "error": text[-4000:]}
        if SPEC["device"] == "cuda":
            torch.cuda.synchronize()
    tmp = out_path + ".tmp"
    torch.save({"nonce": SPEC["nonce"], "rank": rank, "records": records}, tmp)
    os.replace(tmp, out_path)
    sys.stdout.flush()
    sys.stderr.flush()
    # No process-group teardown: a peer that already left would make it hang.
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        fail(f"rank {rank} failed:\n{traceback.format_exc()}")
