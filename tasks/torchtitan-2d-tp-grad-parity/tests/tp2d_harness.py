"""One rank of the gradient-parity probe for TorchTitan on a (dp_shard x tp) mesh.

The verifier starts this file once per rank (``RANK``/``WORLD_SIZE``/``MASTER_ADDR``/
``MASTER_PORT`` in the environment), never through the candidate's own launchers:

* world size 1: the single-process reference (dp_shard = tp = 1). The global batch is
  run as one microbatch per data-parallel shard with gradient accumulation.
* world size 4: dp_shard = 2, tp = 2. Each data-parallel rank runs its own shard.

Both start from identical weights: the reference run writes its initial weights and the
distributed run loads them (each rank copies its own slice). After one forward/backward
the harness gathers every parameter gradient to a full tensor and rank 0 writes them,
plus the loss and observations about the layout, to ``--out``.

On CPU, GPU-only kernels get dense PyTorch stand-ins: compiled flex attention becomes
eager masked attention, the Gated DeltaNet chunk kernel becomes a per-token recurrence,
and FSDP reduce-scatters use SUM because gloo has no PREMUL_SUM. They compute the same
function on both sides of the comparison.
"""

import argparse
import json
import os
import sys
from unittest import mock
from unittest.mock import MagicMock

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--flavor", required=True)
ap.add_argument("--sp", type=int, default=0)
ap.add_argument("--mtp", type=int, default=0)
ap.add_argument("--ep", type=int, default=1)
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--vocab", type=int, default=512)
ap.add_argument("--seq", type=int, default=64)
ap.add_argument("--init", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, args.src)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from torch.distributed.tensor import DTensor  # noqa: E402
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset  # noqa: E402

CPU = args.device == "cpu"

import torchtitan.models.common  # noqa: E402,F401

if CPU:
    # attn_gym imports triton lazily; there is no triton on CPU (TorchTitan's CPU tests stub it too).
    for name in ("triton", "triton.language", "triton.runtime"):
        sys.modules.setdefault(name, MagicMock())
    torch._dynamo.config.disable = True
    from torch.nn.attention.flex_attention import AuxOutput, create_mask

    def dense_flex_attention(q, k, v, *, score_mod=None, block_mask=None, scale=None,
                             enable_gqa=False, return_aux=None, kernel_options=None):
        assert score_mod is None
        if k.shape[1] != q.shape[1]:
            k, v = (t.repeat_interleave(q.shape[1] // t.shape[1], dim=1) for t in (k, v))
        s = q @ k.transpose(-1, -2) * (q.shape[-1] ** -0.5 if scale is None else scale)
        if block_mask is not None:
            b, h = block_mask.kv_num_blocks.shape[:2]
            mask = create_mask(block_mask.mask_mod, b, h, q.shape[2], k.shape[2])
            s = s.masked_fill(~mask, float("-inf"))
        lse = torch.logsumexp(s, -1)
        p = torch.exp(s - lse.unsqueeze(-1))
        want_lse = return_aux is not None and return_aux.lse
        return p @ v, AuxOutput(lse=lse if want_lse else None, max_scores=None)

    from torchtitan.models.common.attention.attention import FlexInnerAttention

    FlexInnerAttention._compiled_flex_attn = staticmethod(dense_flex_attention)

    import torchtitan.models.common.attention.gdn as gdn_module

    gdn_module.require_attn_gym = lambda *a, **k: None

    def _gdn_kernel_init(self, config):
        gdn_module.Module.__init__(self)

    def _gdn_kernel_forward(self, q, k, v, g, beta, *, cu_seqlens=None):
        # Gated delta rule, one token at a time, on rank-local heads.
        assert cu_seqlens is None
        q = torch.nn.functional.normalize(q.float(), dim=-1)
        k = torch.nn.functional.normalize(k.float(), dim=-1)
        v, g, beta = v.float(), g.float(), beta.float()
        # Key heads are shared by groups of consecutive value heads.
        group = v.shape[1] // q.shape[1]
        q, k = q.repeat_interleave(group, dim=1), k.repeat_interleave(group, dim=1)
        steps, heads, kdim = q.shape
        state = q.new_zeros(heads, v.shape[-1], kdim)
        out = []
        for t in range(steps):
            state = state * torch.exp(g[t])[:, None, None]
            delta = v[t] - torch.einsum("hvk,hk->hv", state, k[t])
            state = state + beta[t][:, None, None] * delta[:, :, None] * k[t][:, None, :]
            out.append(torch.einsum("hvk,hk->hv", state, q[t]) * kdim**-0.5)
        return torch.stack(out).to(v.dtype)

    gdn_module.GDNKernel.__init__ = _gdn_kernel_init
    gdn_module.GDNKernel.forward = _gdn_kernel_forward
    # gloo's list all_to_all needs equal chunk sizes; MoE token dispatch sends uneven
    # chunks, so route it through all_to_all_single with explicit split sizes.
    _list_all_to_all = dist.all_to_all

    def _all_to_all_via_single(output_tensor_list, input_tensor_list, group=None, async_op=False):
        if dist.get_backend(group) != "gloo":
            return _list_all_to_all(output_tensor_list, input_tensor_list, group=group, async_op=async_op)
        send = torch.cat([t.contiguous().reshape(-1) for t in input_tensor_list])
        recv = send.new_empty(sum(t.numel() for t in output_tensor_list))
        dist.all_to_all_single(
            recv, send,
            output_split_sizes=[t.numel() for t in output_tensor_list],
            input_split_sizes=[t.numel() for t in input_tensor_list],
            group=group,
        )
        offset = 0
        for t in output_tensor_list:
            t.copy_(recv[offset:offset + t.numel()].view_as(t))
            offset += t.numel()
        return None

    dist.all_to_all = _all_to_all_via_single
    # MoE grouped GEMMs cast to bf16; keep the CPU run in float32.
    torch.Tensor.bfloat16 = lambda self, *a, **k: self

if not CPU:
    # Autotuning picks flex-attention kernels by timing, so two runs (the reference and the
    # candidate) can compile different kernels with different rounding. Use the fixed defaults.
    import torchtitan.distributed.local_compile as local_compile_module
    from torch.nn.attention.flex_attention import flex_attention
    from torchtitan.models.common.attention.attention import FlexInnerAttention

    FlexInnerAttention.inductor_configs.update(max_autotune=False, coordinate_descent_tuning=False)
    FlexInnerAttention._compiled_flex_attn = local_compile_module.compile(
        flex_attention,
        fullgraph=True,
        options=dict(FlexInnerAttention.inductor_configs),
        recompile_limit=16,
    )

import importlib  # noqa: E402

from torch.distributed.fsdp import FSDPModule  # noqa: E402
from torchtitan.components.loss import CrossEntropyLoss  # noqa: E402
from torchtitan.config import PrecisionConfig  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.distributed.parallelism_context import ParallelismContext  # noqa: E402

DP_DEGREE, TP_DEGREE = 2, 2


def _full(t):
    return t.full_tensor() if isinstance(t, DTensor) else t


def _disable_router_aux_loss(cfg):
    import dataclasses

    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, (list, tuple)):
            for item in node:
                visit(item)
            return
        if isinstance(node, dict):
            for item in node.values():
                visit(item)
            return
        if not dataclasses.is_dataclass(node) or isinstance(node, type):
            return
        names = {f.name for f in dataclasses.fields(node)}
        if "aux_loss" in names and getattr(node, "aux_loss", None) is not None:
            node.aux_loss = None
        for name in names:
            visit(getattr(node, name, None))

    visit(cfg)


def main():
    if CPU:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
        torch.cuda.set_device(local_rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        device = torch.device("cuda", local_rank)
    world = dist.get_world_size()
    rank = dist.get_rank()
    multi = world > 1
    if multi:
        assert world == DP_DEGREE * TP_DEGREE, world

    sp = bool(args.sp)
    par = ParallelismConfig(
        tensor_parallel_degree=TP_DEGREE if multi else 1,
        expert_parallel_degree=args.ep if multi else 1,
        enable_sequence_parallel=sp,
    )
    model_module = importlib.import_module(f"torchtitan.models.{args.model}")
    extra = {"num_mtp_layers": args.mtp} if args.mtp else {}
    cfg = model_module.build_model_config(
        args.flavor, parallelism=par, seq_len=args.seq, attn_backend="flex", **extra
    )
    cfg.local_compile.regions = []
    # A small vocabulary keeps the CPU run cheap; nothing else about the model changes.
    cfg.vocab_size = args.vocab
    cfg.tok_embeddings.num_embeddings = args.vocab
    cfg.lm_head.out_features = args.vocab

    # The batch-wise MoE load-balancing loss pools router statistics over the data-parallel
    # batch, while the reference sees the sequences as separate microbatches. It is turned
    # off in both runs so that the comparison isolates the model's own gradients.
    _disable_router_aux_loss(cfg)

    pc = ParallelismContext(
        dp_replicate=1,
        dp_shard=DP_DEGREE if multi else 1,
        cp=1,
        tp=par.tensor_parallel_degree,
        pp=1,
        ep=par.expert_parallel_degree,
        world_size=world,
        enable_sequence_parallel=sp and multi,
    )
    with mock.patch("torchtitan.distributed.parallelism_context.device_type", device.type):
        pc.build_mesh()
    with pc.activate_spmd(), torch.device("meta"):
        model = cfg.build()
    model = model.parallelize(
        parallelism_context=pc,
        parallelism=par,
        activation_remat=None,
        dump_folder="/tmp/tp2d-unused",
        local_compile=cfg.local_compile,
        precision=PrecisionConfig(dtype="float32", param_dtype=args.dtype, reduce_dtype="float32"),
    )
    if CPU:
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(True)

    with pc.activate_spmd(), torch.no_grad():
        model.to_empty(device=device)
        torch.manual_seed(0)
        model.init_weights(buffer_device=None)
        if not multi:
            init = {f"p.{n}": _full(p).detach().cpu().contiguous() for n, p in model.named_parameters()}
            init.update({f"b.{n}": _full(b).detach().cpu().contiguous() for n, b in model.named_buffers()})
            save_file(init, args.init)
        else:
            init = load_file(args.init)
            for n, p in model.named_parameters():
                full = init[f"p.{n}"].to(device)
                if isinstance(p, DTensor):
                    shape, off = compute_local_shape_and_global_offset(full.shape, p.device_mesh, p.placements)
                    p.to_local().copy_(full[tuple(slice(o, o + s) for o, s in zip(off, shape))])
                else:
                    p.copy_(full)
            for n, b in model.named_buffers():
                full = init.get(f"b.{n}")
                if full is not None and not isinstance(b, DTensor) and full.shape == b.shape:
                    b.copy_(full.to(device))

    # The global batch: one sequence per data-parallel shard.
    gen = torch.Generator().manual_seed(1234)
    batches = []
    for _ in range(DP_DEGREE):
        tokens = torch.randint(0, args.vocab, (args.seq + 1,), generator=gen)
        batches.append({
            "input": tokens[:-1],
            "labels": tokens[1:],
            "positions": torch.arange(args.seq),
            "padding_mask": torch.zeros(args.seq, dtype=torch.bool),
        })
    mine = [batches[pc.get_mesh("dp").get_local_rank()]] if multi else batches

    observed = {}
    first_layer = next(iter(model.layers.values()))

    def record_layer_input(module, inputs, kwargs):
        h = inputs[0] if inputs else next(iter(kwargs.values()))
        local = h.to_local() if isinstance(h, DTensor) else h
        observed.setdefault("layer_input_local_shape", list(local.shape))

    hook = first_layer.register_forward_pre_hook(record_layer_input, with_kwargs=True)

    if args.mtp:
        from torchtitan.models.common.mtp import get_mtp_token_counts, MTPLossWrapper

        loss_fn = MTPLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=args.vocab)
        ).build()
    else:
        loss_fn = CrossEntropyLoss.Config(global_vocab_size=args.vocab).build()

    total_loss = 0.0
    for batch in mine:
        if args.mtp:
            n_tok, n_route = get_mtp_token_counts(
                target_mask=batch["labels"] != -100,
                positions=batch["positions"],
                padding_mask=batch["padding_mask"],
                num_mtp_layers=args.mtp,
            )
            n_tok, n_route = n_tok * DP_DEGREE, n_route * DP_DEGREE
        else:
            n_tok = torch.tensor(DP_DEGREE * args.seq)
            n_route = torch.tensor([DP_DEGREE * args.seq])
        batch = {k: v.to(device) for k, v in batch.items()}
        with pc.activate_spmd():
            inputs, labels, model_kwargs, loss_kwargs = model.preprocess_inputs(
                dict(batch),
                parallelism_context=pc,
                parallelism=par,
                global_routing_token_counts=n_route.to(device),
            )
            loss, _ = loss_fn(
                model(inputs, **model_kwargs),
                labels,
                global_loss_token_counts=n_tok.to(device),
                **loss_kwargs,
            )
            loss.backward()
        total_loss += float(_full(loss.detach()))
    hook.remove()
    if multi:
        loss_t = torch.tensor([total_loss], dtype=torch.float64, device=device)
        dist.all_reduce(loss_t)
        total_loss = float(loss_t.item()) / TP_DEGREE  # each TP rank holds the same loss

    grads = {}
    layout = {}
    for n, p in model.named_parameters():
        if isinstance(p, DTensor):
            layout[n] = {
                "mesh_dims": list(p.device_mesh.mesh_dim_names or ()),
                "placements": [str(x) for x in p.placements],
                "local_shape": list(p.to_local().shape),
                "global_shape": list(p.shape),
            }
        else:
            layout[n] = {"mesh_dims": [], "placements": [], "local_shape": list(p.shape),
                         "global_shape": list(p.shape)}
        if p.grad is not None:
            grads[n] = _full(p.grad).detach().float().cpu().contiguous()
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        save_file(grads, os.path.join(args.out, "grads.safetensors"))
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump({"loss": total_loss, "world": world, "layout": layout, **observed}, f)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
