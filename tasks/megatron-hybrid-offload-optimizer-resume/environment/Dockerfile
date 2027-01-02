FROM nvcr.io/nvidia/pytorch:26.09-py3@sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6

ARG MEGATRON_BASE=231fbbf46c6a9e53b0d27d69814ee9c7c0b4d7cb
ARG MEGATRON_TREE=d641b48cda62bf530b13c82beb3e7608790e31ce
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/Megatron-LM
USER root
WORKDIR /workspace/Megatron-LM

COPY lock/requirements.txt /opt/megatron-dependencies.txt
RUN python -c 'from importlib.metadata import version; from pathlib import Path; from importlib.util import find_spec; assert find_spec("megatron") is None; pins = [line.split("==", 1) for line in Path("/opt/megatron-dependencies.txt").read_text().splitlines() if line and not line.startswith("#")]; assert all(version(name) == pin for name, pin in pins), pins' \
    && command -v torchrun \
    && command -v runuser \
    && command -v timeout \
    && useradd --create-home --shell /bin/bash agent

RUN set -eux; \
    git init -q .; \
    git config core.logAllRefUpdates false; \
    git config user.name "AI Infra Bench"; \
    git config user.email "noreply@ai-infra-bench.local"; \
    git remote add origin https://github.com/NVIDIA/Megatron-LM.git; \
    git fetch --no-tags origin "$MEGATRON_BASE"; \
    git checkout -q -b benchmark-base "$MEGATRON_BASE"; \
    test "$(git rev-parse HEAD)" = "$MEGATRON_BASE"; \
    test "$(git rev-parse 'HEAD^{tree}')" = "$MEGATRON_TREE"; \
    git remote remove origin; \
    rm -rf .git/logs; \
    rm -f .git/FETCH_HEAD .git/ORIG_HEAD; \
    test ! -e .git/shallow; \
    test -z "$(git remote)"; \
    test -z "$(git rev-list --all --not "$MEGATRON_BASE")"; \
    test -z "$(git fsck --full --no-reflogs --unreachable --no-progress)"; \
    test -z "$(git status --porcelain)"; \
    chown -R agent:agent /workspace/Megatron-LM

USER agent
WORKDIR /workspace/Megatron-LM
CMD ["/bin/bash"]
