ARG BASE_IMAGE=vllm/vllm-openai:v0.25.0@sha256:fc56161ee42a011aeee78b65d0a81b6683c7d04402fd40503d14d4d6c98f07cb
ARG VLLM_BASE_SHA=ab3b6d97aa02af45b96607042d75eedefd1e122e
ARG VLLM_BASE_TREE=f8641820e72c1d603bbfce0f12f67de8a2b36e02
ARG VLLM_ORACLE_SHA=67ff0ae30fe6b1ab1a912e10977d99ddb169c4b2
ARG VLLM_REPOSITORY=https://github.com/vllm-project/vllm.git

FROM alpine/git:2.49.1@sha256:c0280cf9572316299b08544065d3bf35db65043d5e3963982ec50647d2746e26 AS git-history
ARG VLLM_BASE_SHA
ARG VLLM_BASE_TREE
ARG VLLM_ORACLE_SHA
ARG VLLM_REPOSITORY
RUN set -eux; \
    git init -q /vllm-history; \
    git -C /vllm-history config core.logAllRefUpdates false; \
    git -C /vllm-history config user.name "AI Infra Bench"; \
    git -C /vllm-history config user.email "noreply@ai-infra-bench.local"; \
    git -C /vllm-history remote add origin "${VLLM_REPOSITORY}"; \
    git -C /vllm-history fetch --no-tags origin "${VLLM_BASE_SHA}"; \
    git -C /vllm-history checkout -q -b benchmark-base "${VLLM_BASE_SHA}"; \
    test "$(git -C /vllm-history rev-parse HEAD)" = "${VLLM_BASE_SHA}"; \
    test "$(git -C /vllm-history rev-parse 'HEAD^{tree}')" = "${VLLM_BASE_TREE}"; \
    git -C /vllm-history remote remove origin; \
    rm -rf /vllm-history/.git/logs; \
    rm -f /vllm-history/.git/FETCH_HEAD /vllm-history/.git/ORIG_HEAD; \
    test ! -e /vllm-history/.git/shallow; \
    test -z "$(git -C /vllm-history remote)"; \
    test -z "$(git -C /vllm-history for-each-ref --format='%(refname)' refs/remotes refs/tags)"; \
    test "$(git -C /vllm-history rev-list --count HEAD)" -gt 1; \
    test -z "$(git -C /vllm-history rev-list --all --not "${VLLM_BASE_SHA}")"; \
    test -z "$(git -C /vllm-history fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"; \
    ! git -C /vllm-history cat-file -e "${VLLM_ORACLE_SHA}^{commit}" 2>/dev/null

FROM ${BASE_IMAGE}

ARG VLLM_BASE_SHA
ARG VLLM_BASE_TREE
ARG VLLM_ORACLE_SHA
ARG VLLM_SOURCE_SHA256=51356d9ac1d0971d42b8aad7602af37e1420ee1fefd0bd9452dbdc5adeedc263

USER root

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace

# Exact upstream Base source as a digest-checked archive; history comes from the
# isolated Git stage above and contains no descendant of Base.
RUN set -eux; \
    apt-get \
        -o Acquire::http::Proxy=false \
        -o Acquire::https::Proxy=false \
        update; \
    DEBIAN_FRONTEND=noninteractive apt-get \
        -o Acquire::http::Proxy=false \
        -o Acquire::https::Proxy=false \
        install -y --no-install-recommends \
        ca-certificates \
        git; \
    rm -rf /var/lib/apt/lists/*; \
    curl -fL \
        --retry 8 \
        --retry-all-errors \
        --retry-delay 3 \
        --connect-timeout 30 \
        --max-time 600 \
        "https://codeload.github.com/vllm-project/vllm/tar.gz/${VLLM_BASE_SHA}" \
        -o /tmp/vllm-source.tar.gz; \
    echo "${VLLM_SOURCE_SHA256}  /tmp/vllm-source.tar.gz" | sha256sum -c -; \
    mkdir -p /workspace/vllm; \
    tar -xzf /tmp/vllm-source.tar.gz --strip-components=1 -C /workspace/vllm; \
    rm -f /tmp/vllm-source.tar.gz

COPY --from=git-history /vllm-history/.git /workspace/vllm/.git
COPY lock/native-v0.25.0.sha256 /tmp/native-manifest.sha256

# Native extensions and generated Python files come from the same digest-pinned
# v0.25.0 image. Base differs from v0.25.0 only in CPU-only native sources, so the
# CUDA extension ABI matches the checkout's _custom_ops registrations.
RUN set -eux; \
    test "$(git -C /workspace/vllm rev-parse HEAD)" = "${VLLM_BASE_SHA}"; \
    test "$(git -C /workspace/vllm rev-parse 'HEAD^{tree}')" = "${VLLM_BASE_TREE}"; \
    test -z "$(git -C /workspace/vllm remote)"; \
    test -z "$(git -C /workspace/vllm for-each-ref --format='%(refname)' refs/remotes refs/tags)"; \
    test ! -e /workspace/vllm/.git/logs; \
    test ! -e /workspace/vllm/.git/shallow; \
    test -z "$(git -C /workspace/vllm rev-list --all --not "${VLLM_BASE_SHA}")"; \
    ! git -C /workspace/vllm cat-file -e "${VLLM_ORACLE_SHA}^{commit}" 2>/dev/null; \
    test -z "$(git -C /workspace/vllm status --porcelain=v1 --untracked-files=all)"; \
    VLLM_SITE="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent)')"; \
    cd "${VLLM_SITE}"; \
    sha256sum -c /tmp/native-manifest.sha256; \
    while read -r expected rel; do \
        case "${rel}" in /*|../*|*/../*) exit 1 ;; esac; \
        test -f "${rel}"; \
        test ! -L "${rel}"; \
        install -D -m 0755 "${rel}" "/workspace/vllm/vllm/${rel}"; \
    done < /tmp/native-manifest.sha256; \
    cp -a "${VLLM_SITE}/_version.py" /workspace/vllm/vllm/_version.py; \
    cd "${VLLM_SITE}/vllm_flash_attn"; \
    find . -name '*.py' -type f | while read -r rel; do \
        dst="/workspace/vllm/vllm/vllm_flash_attn/${rel#./}"; \
        if [ ! -e "${dst}" ]; then install -D -m 0644 "${rel}" "${dst}"; fi; \
    done; \
    test -z "$(git -C /workspace/vllm status --porcelain=v1 --untracked-files=all)"; \
    rm -f /tmp/native-manifest.sha256 /root/.bash_history

RUN set -eux; \
    if ! id -u agent >/dev/null 2>&1; then \
        useradd --create-home --shell /bin/bash agent; \
    fi; \
    chown -R agent:agent /workspace; \
    rm -f /home/agent/.bash_history

ENV PYTHONPATH=/workspace/vllm \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    TRITON_CACHE_DIR=/home/agent/.cache/triton

USER agent
WORKDIR /workspace/vllm
ENTRYPOINT []
CMD ["/bin/bash"]
