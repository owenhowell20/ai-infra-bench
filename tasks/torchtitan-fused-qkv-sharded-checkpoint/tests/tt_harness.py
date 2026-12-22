"""Runs one sharded TorchTitan scenario with the candidate checkout, as an unprivileged user.

Launched by the trusted verifier with ``torch.distributed.run`` (one process per rank). The
candidate's TorchTitan is imported from a root-owned, read-only snapshot that is appended to
``sys.path`` after the standard library and ``site-packages``. The harness only records raw
observations (tensors gathered to full size, logits, error messages); all expected values and
pass/fail decisions are computed by the trusted parent.

Usage: tt_harness.py <candidate-snapshot> <spec.json> <output-dir>
"""

import json
import os
import sys
import traceback
from types import SimpleNamespace

SNAPSHOT, SPEC_PATH, OUT_DIR = sys.argv[1:4]
sys.path.append(SNAPSHOT)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

with open(SPEC_PATH) as stream:
    SPEC = json.load(stream)
DEVICE = SPEC["device"]
RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])
LOCAL_RANK = int(os.environ["LOCAL_RANK"])
RESULT = {"nonce": SPEC["nonce"], "world": WORLD, "steps": []}
TENSORS = {}


def full(value):
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        value = value.full_tensor()
    return value.detach().to("cpu", torch.float32).contiguous().clone()


def placement_info(value):
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        return {
            "dtensor": True,
            "placements": [str(p) for p in value.placements],
            "mesh": list(value.device_mesh.mesh.flatten().tolist()),
            "shape": list(value.shape),
        }
    return {"dtensor": False, "shape": list(value.shape)}


def use_eager_causal_attention():
    """Run attention without torch.compile (no C++ toolchain on CPU, and eager flex attention has no
    CPU backward). Every sequence here is a single causal document, so causal SDPA computes exactly
    what the flex block mask describes."""
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import create_block_mask

    import torchtitan.models.common.attention as attention

    def causal_attention(q, k, v, score_mod=None, block_mask=None, scale=None, enable_gqa=False,
                         return_aux=None, kernel_options=None):
        if score_mod is not None or (return_aux is not None and getattr(return_aux, "lse", False)):
            raise NotImplementedError("the verification harness only supports plain causal attention")
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
        return out, None

    attention.FlexAttention._compiled_flex_attn = staticmethod(causal_attention)
    attention._compiled_create_block_mask = create_block_mask


def build_model(fuse_qkv=None):
    import torchtitan.distributed.parallel_dims as parallel_dims_module
    import torchtitan.models.qwen3 as qwen3
    from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
    from torchtitan.distributed.parallel_dims import ParallelDims
    from torchtitan.models.qwen3.parallelize import parallelize_qwen3

    parallel_dims_module.device_type = DEVICE
    if SPEC.get("eager_attention", True):
        use_eager_causal_attention()
    m = SPEC["model"]
    eps = m["eps"]
    head_dim = m["head_dim"]
    config = qwen3.Qwen3Model.Config(
        vocab_size=m["vocab"],
        dim=m["dim"],
        norm=qwen3._qwen3_norm(m["dim"]),
        enable_weight_tying=True,
        tok_embeddings=qwen3.Embedding.Config(
            num_embeddings=m["vocab"], embedding_dim=m["dim"], param_init=qwen3._EMBEDDING_SKIP_INIT
        ),
        lm_head=qwen3.Linear.Config(
            in_features=m["dim"], out_features=m["vocab"], param_init=qwen3._output_linear_init(m["dim"])
        ),
        layers=qwen3._build_qwen3_layers(
            fuse_qkv=SPEC["fuse_qkv"] if fuse_qkv is None else fuse_qkv,
            n_layers=m["layers"],
            dim=m["dim"],
            n_heads=m["n_heads"],
            n_kv_heads=m["n_kv_heads"],
            head_dim=head_dim,
            hidden_dim=m["hidden"],
            attn_backend="flex",
            rope=qwen3.CosSinRoPE.Config(dim=head_dim, max_seq_len=m["max_seq_len"], theta=m["theta"]),
        ),
    )
    config.norm.eps = eps
    for layer in config.layers:
        layer.attention_norm.eps = eps
        layer.ffn_norm.eps = eps
        layer.attention.qk_norm.eps = eps

    layout = SPEC["layout"]
    parallel_dims = ParallelDims(
        dp_replicate=layout.get("dp_replicate", 1),
        dp_shard=layout["dp_shard"],
        cp=1,
        tp=layout["tp"],
        pp=1,
        ep=1,
        world_size=WORLD,
    )
    with torch.device("meta"):
        model = config.build()
    precision = SPEC.get("param_dtype", "float32")
    parallelize_qwen3(
        model,
        parallel_dims=parallel_dims,
        training=TrainingConfig(mixed_precision_param=precision, mixed_precision_reduce="float32"),
        parallelism=ParallelismConfig(
            data_parallel_replicate_degree=layout.get("dp_replicate", 1),
            data_parallel_shard_degree=layout["dp_shard"],
            tensor_parallel_degree=layout["tp"],
        ),
        compile_config=CompileConfig(),
        ac_config=None,
        dump_folder=OUT_DIR,
    )
    if DEVICE == "cpu":
        # gloo has no PREMUL_SUM; reduce with a plain SUM (TorchTitan already sets the divide
        # factor to 1.0, so this does not change the result).
        from torch.distributed.fsdp import FSDPModule

        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(True)
    device = torch.device(DEVICE, LOCAL_RANK) if DEVICE == "cuda" else torch.device("cpu")
    model.to_empty(device=device)
    return config, model, device


def tokens_tensor(device):
    tokens = torch.tensor(SPEC["tokens"], dtype=torch.long, device=device)
    positions = torch.arange(tokens.shape[1], device=device).unsqueeze(0).expand_as(tokens).contiguous()
    return tokens, positions


def forward(model, device):
    tokens, positions = tokens_tensor(device)
    masks = model.get_attention_masks(positions=positions)
    return model(tokens, positions=positions, attention_masks=masks)


def main():
    if DEVICE == "cuda":
        torch.cuda.set_device(LOCAL_RANK)
        dist.init_process_group("nccl", device_id=torch.device("cuda", LOCAL_RANK))
    else:
        dist.init_process_group("gloo")

    from torchtitan.components.checkpoint import AsyncMode, CheckpointManager, ModelWrapper
    from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

    state = {}

    def run_step(step):
        op = step["op"]
        if op == "build":
            config, model, device = build_model()
            torch.manual_seed(SPEC["seed"])
            if DEVICE == "cuda":
                torch.cuda.manual_seed_all(SPEC["seed"])
            model.init_weights(buffer_device=None)
            state.update(config=config, model=model, device=device)
            fused = []
            for name, module in model.named_modules():
                if type(module).__name__ in ("FusedQKVLinear", "QKVLinear"):
                    params = sorted(n for n, _ in module.named_parameters())
                    fused.append({"module": name, "class": type(module).__name__, "params": params})
            return {"qkv_modules": fused}
        model = state["model"]
        if op == "build_peer":
            # The same architecture with the opposite fuse_qkv setting, under the same layout.
            _, peer, _ = build_model(fuse_qkv=not SPEC["fuse_qkv"])
            torch.manual_seed(SPEC["seed"] + 1)
            peer.init_weights(buffer_device=None)
            state["peer"] = peer
            return {}
        if op == "peer_from_model":
            state["peer"].load_state_dict(model.state_dict(), strict=True)
            return {}
        if op == "model_from_peer":
            model.load_state_dict(state["peer"].state_dict(), strict=True)
            return {}
        if op == "reinit":
            torch.manual_seed(step["seed"])
            if DEVICE == "cuda":
                torch.cuda.manual_seed_all(step["seed"])
            model.init_weights(buffer_device=None)
            return {}
        if "wrapper" not in state:
            state["wrapper"] = ModelWrapper(model)
            state["manager"] = SimpleNamespace(
                sd_adapter=Qwen3StateDictAdapter(state["config"], hf_assets_path=None),
                states={"model": state["wrapper"]},
                pg=None,
                stager=None,
            )
        wrapper, manager = state["wrapper"], state["manager"]
        if op == "reinit_qkv":
            # Re-initialize each attention projection on its own, with a fixed seed per layer.
            count = 0
            for name, module in model.named_modules():
                if type(module).__name__ in ("FusedQKVLinear", "QKVLinear"):
                    torch.manual_seed(step["seed"] + count)
                    if DEVICE == "cuda":
                        torch.cuda.manual_seed_all(step["seed"] + count)
                    module.init_states(buffer_device=None)
                    count += 1
            return {"count": count}
        if op == "dump_state":
            state_dict = wrapper.state_dict()
            info = {}
            for key, value in state_dict.items():
                TENSORS[f"{step['tag']}::{key}"] = full(value)
                info[key] = placement_info(value)
            return {"entries": info}
        if op == "params":
            return {"params": {name: placement_info(p) for name, p in model.named_parameters()}}
        if op == "load_hf":
            CheckpointManager.dcp_load(
                manager, wrapper.state_dict(), checkpoint_id=step["path"], from_hf=True, from_quantized=False
            )
            return {}
        if op == "save_hf":
            CheckpointManager.dcp_save(
                manager, wrapper.state_dict(), checkpoint_id=step["path"], async_mode=AsyncMode.DISABLED, to_hf=True
            )
            return {}
        if op == "load_dcp":
            CheckpointManager.dcp_load(
                manager, dict(wrapper.state_dict()), checkpoint_id=step["path"], from_hf=False, from_quantized=False
            )
            return {}
        if op == "save_dcp":
            CheckpointManager.dcp_save(
                manager, wrapper.state_dict(), checkpoint_id=step["path"], async_mode=AsyncMode.DISABLED, to_hf=False
            )
            return {}
        if op == "logits":
            target = state["peer"] if step.get("peer") else model
            target.eval()
            with torch.no_grad():
                logits = forward(target, state["device"])
            TENSORS[f"logits::{step['tag']}"] = full(logits)
            return {}
        if op == "train":
            model.train()
            optimizer = torch.optim.SGD(model.parameters(), lr=step["lr"])
            optimizer.zero_grad(set_to_none=True)
            logits = forward(model, state["device"])
            from torch.distributed.tensor import DTensor

            if isinstance(logits, DTensor):
                logits = logits.full_tensor()
            labels = torch.tensor(SPEC["labels"], dtype=torch.long, device=logits.device)
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten())
            # TorchTitan turns off FSDP's gradient division (gradient_divide_factor=1.0), so the
            # data-parallel ranks' gradients are summed; its trainer divides each rank's loss by the
            # global token count instead. Every rank here sees the same full batch, so the
            # equivalent scaling is 1 / (data-parallel degree), on every device.
            dp_degree = SPEC["layout"].get("dp_replicate", 1) * SPEC["layout"]["dp_shard"]
            (loss / dp_degree).backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return {"loss": float(loss.detach().cpu())}
        raise ValueError(f"unknown op {op}")

    for step in SPEC["steps"]:
        record = {"op": step["op"], "tag": step.get("tag")}
        try:
            record["data"] = run_step(step)
            record["ok"] = True
        except Exception as exc:  # noqa: BLE001 - raw observation for the trusted parent
            record["ok"] = False
            record["error"] = f"{type(exc).__name__}: {exc}"[:2000]
            record["traceback"] = traceback.format_exc()[-4000:]
        RESULT["steps"].append(record)
        failed = torch.tensor([0 if record["ok"] else 1])
        if DEVICE == "cuda":
            failed = failed.cuda()
        dist.all_reduce(failed)
        if int(failed.item()) != 0:
            RESULT["aborted_after"] = step["op"]
            break
        dist.barrier()

    if RANK == 0:
        if TENSORS:
            save_file(TENSORS, os.path.join(OUT_DIR, "tensors.safetensors"))
        with open(os.path.join(OUT_DIR, "result.json"), "w") as stream:
            json.dump(RESULT, stream)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
