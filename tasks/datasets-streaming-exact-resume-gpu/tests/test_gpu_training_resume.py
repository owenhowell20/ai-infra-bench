"""Restarts of multi-GPU DistributedDataParallel jobs (NCCL) fed by shuffled streaming pipelines.

Every rank reads its own split of the pipeline through a StatefulDataLoader with worker processes and
pinned memory, and copies batches to its GPU asynchronously. A job restarted from checkpoints (each
segment a new ``torch.distributed.run`` launch restoring model, optimizer and loader state on every
rank) must consume exactly the examples of the uninterrupted job, step by step and rank by rank, and
reproduce its losses and final parameters. The examples are compared exactly; losses and parameters
to a relative 1e-4, since NCCL may sum over four ranks in another order after a restart.

The helpers, the synthetic data and the agent-user launcher are shared with test_stream_resume.py.
"""

from test_stream_resume import (  # noqa: F401  (the autouse fixture must be in this module's namespace)
    TRAIN_SOURCES,
    _cleanup_after_test,
    check_training_resume,
)


# NCCL bootstraps over loopback; the task container has no other network.
NCCL_ENV = {"NCCL_SOCKET_IFNAME": "lo", "NCCL_IB_DISABLE": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1"}


def test_ddp_nccl_four_gpus_resume():
    pipeline = {"sources": [TRAIN_SOURCES[0], TRAIN_SOURCES[2]], "probabilities": [0.6, 0.4], "mix_seed": 21,
                "stopping_strategy": "all_exhausted", "batch_size": 2, "num_workers": 2}
    check_training_resume("nccl", 4, pipeline, total_steps=36, stops=[14, 25], pin_memory=True, exact=False,
                          extra_env=NCCL_ENV)


def test_ddp_nccl_two_gpus_torch_format_resume():
    pipeline = {"sources": TRAIN_SOURCES[:2], "probabilities": [0.65, 0.35], "mix_seed": 4,
                "stopping_strategy": "all_exhausted", "batch_size": 2, "num_workers": 3, "format": "torch",
                "persistent_workers": True}
    check_training_resume("nccl", 2, pipeline, total_steps=36, stops=[20], pin_memory=True, exact=False,
                          extra_env=NCCL_ENV)
