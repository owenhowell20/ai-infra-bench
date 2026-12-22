We train with DeepSpeed ZeRO stage 3, and some of our models have parameters that do not take part in every micro-batch: an optional branch that only some batches go through, mixture-of-experts layers where an expert can get no tokens in a step, and layers we freeze with `requires_grad_(False)` for some micro-batches and unfreeze again later. On these models ZeRO-3 does not train like plain data parallelism or ZeRO-1/2. A parameter that got no gradient in a step still moves as if it had one. With gradient accumulation, the gradient of a parameter that is first used in a later micro-batch of the step comes out wrong. With optimizer offload, some gradients never reach the optimizer at all. `safe_get_full_grad` reports the same wrong gradients. Gradients written with `safe_set_full_grad` are sometimes dropped, and with optimizer offload they are missing from the norm used for clipping. Models that use every parameter in every micro-batch train correctly.

The checkout at `/workspace/DeepSpeed` is DeepSpeed at the commit we run. The installed `deepspeed` imports its `deepspeed.runtime` package from `/workspace/DeepSpeed/deepspeed/runtime`, so changes there take effect directly. That package is the only part of the checkout the installed `deepspeed` uses, and only its regular `.py` files count (a package containing symlinks is rejected). Run Python from outside the checkout root. The image runs DeepSpeed's CUDA accelerator (`DS_ACCELERATOR=cuda`) on 4 A100 GPUs with the NCCL backend.

Fix ZeRO-3 so that training matches data-parallel training. We check this by training small fp32 models with 2 or 3 NCCL ranks, one GPU each, for several steps, using `torch.optim.SGD` with momentum as the client optimizer (`zero_allow_untested_optimizer: true`, `zero_force_ds_cpu_optimizer: false`). The results are compared, to float32 rounding, with a float64 single-process reference. Every rank routes a given micro-batch the same way (same branch, expert and frozen layers), but each rank gets different data. The reference defines a step as follows:

- A parameter's gradient for a step is the sum of its micro-batch loss gradients over all of the step's backward passes on all ranks, divided by the world size and by `gradient_accumulation_steps`, which is how `engine.backward` scales the loss. A micro-batch in which the parameter is skipped or frozen contributes nothing. A parameter that gets nothing in the whole step has a zero gradient, and the optimizer still steps it with that zero gradient, as ZeRO-1/2 do, so momentum carries on.
- After the step's last backward and before `step()`, all parameters are trainable again. If a layer is frozen in a step's last micro-batch, it is frozen for that whole step.
- A gradient set with `safe_set_full_grad` after the step's last backward and before `step()` replaces that parameter's gradient for the step, whether or not the parameter got a gradient in the step.
- The global L2 norm is taken over these final gradients, set ones included. `engine.get_global_grad_norm()` after `step()` must equal it. With `gradient_clipping`, the gradients are clipped by that norm the way DeepSpeed clips today.

The checks run after every step:

- with the default managed accumulation, `safe_get_full_grad(p)` called after the step's last backward and before `step()` must return the step's gradient for every parameter, which is zero for an unused one;
- the gradient norm `step()` used must match the reference norm;
- `safe_get_full_fp32_param(p)` after `step()` must match the reference parameters.

This must hold in all of these settings:

- `gradient_accumulation_steps` of 1 and greater than 1;
- with and without `offload_optimizer` to `cpu`, including together with `offload_param` to `cpu`;
- with `managed_gradient_accumulation: false`, where we call `step()` ourselves after any number of `engine.backward` calls;
- any `reduce_bucket_size`, including buckets that hold a single weight matrix;
- any `stage3_param_persistence_threshold`, with `overlap_comm` on or off;
- parameters with fewer elements than there are ranks;
- reentrant activation checkpointing (`torch.utils.checkpoint.checkpoint(..., use_reentrant=True)`) where one layer is applied in two checkpointed segments of the same forward.

Models that use every parameter in every micro-batch must keep training as they do now, and the public engine and `deepspeed.utils` APIs must keep working as they do.
