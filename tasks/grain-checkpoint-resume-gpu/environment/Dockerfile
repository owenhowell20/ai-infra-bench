# syntax=docker/dockerfile:1
# Based on templates/python-harbor-nonroot/generate.py output, extended to build Grain's native
# extension in place and to keep a read-only reference copy of the base package for the verifier.

ARG TARGET_BASE_SHA=7aec200414c8cfdb56162a2a9996d123a66c0946
ARG TARGET_DEPENDENCY_CUTOFF=2026-11-18T22:50:01Z
ARG TARGET_GIT_URL=https://github.com/google/grain.git

######################### PINNED NON-SHALLOW SOURCE #########################
FROM alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc AS source
ARG TARGET_BASE_SHA
ARG TARGET_GIT_URL
RUN test -n "$TARGET_BASE_SHA" \
 && apk add --no-cache ca-certificates git \
 && mkdir -p /src/repo \
 && git -C /src/repo init -q \
 && git -C /src/repo config core.logAllRefUpdates false \
 && git -C /src/repo remote add origin "$TARGET_GIT_URL" \
 && git -C /src/repo fetch --no-tags origin "$TARGET_BASE_SHA" \
 && git -C /src/repo checkout -q -b main "$TARGET_BASE_SHA" \
 && test "$(git -C /src/repo rev-parse HEAD)" = "$TARGET_BASE_SHA" \
 && git -C /src/repo remote remove origin \
 && rm -rf /src/repo/.git/logs \
 && rm -f /src/repo/.git/FETCH_HEAD /src/repo/.git/ORIG_HEAD \
 && test "$(git -C /src/repo branch --show-current)" = main \
 && test "$(git -C /src/repo rev-list --all --count)" -gt 1 \
 && test ! -e /src/repo/.git/shallow \
 && test -z "$(git -C /src/repo remote)" \
 && test -z "$(git -C /src/repo for-each-ref --format='%(refname)' refs/remotes refs/tags)" \
 && test ! -e /src/repo/.git/logs \
 && test ! -e /src/repo/.git/FETCH_HEAD \
 && test ! -e /src/repo/.git/ORIG_HEAD \
 && fsck_out="$(git -C /src/repo fsck --full --no-reflogs --unreachable --no-progress 2>&1)" \
 && test -z "$fsck_out" \
 && test -z "$(git -C /src/repo status --porcelain)"

######################### NON-ROOT PYTHON ENVIRONMENT #########################
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl g++ git procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock (sha256:7665acb3b9d9f967e94006c3c501ab072fb66c01e9b64bd46ffd7be67d6310e6) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for google/grain (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-11-18T22:50:01Z were excluded during resolution.
absl-py==2.5.1
    # via
    #   -r environment/lock/extras.in
    #   array-record
array-record==0.8.6
    # via -r environment/lock/extras.in
cloudpickle==3.1.3
    # via -r environment/lock/extras.in
etils==1.15.0
    # via
    #   -r environment/lock/extras.in
    #   array-record
fsspec==2026.9.0
    # via etils
grpcio==1.85.3
    # via grpcio-tools
grpcio-tools==1.85.3
    # via -r environment/lock/extras.in
iniconfig==2.3.1
    # via pytest
jax==0.12.1
    # via -r environment/lock/extras.in
jax-cuda12-pjrt==0.12.1
    # via jax-cuda12-plugin
jax-cuda12-plugin==0.12.1
    # via jax
jaxlib==0.12.1
    # via
    #   -r environment/lock/extras.in
    #   jax
ml-dtypes==0.7.0
    # via
    #   jax
    #   jaxlib
numpy==2.5.5
    # via
    #   -r environment/lock/extras.in
    #   jax
    #   jaxlib
    #   ml-dtypes
    #   scipy
nvidia-cublas-cu12==12.9.3.13
    # via
    #   jax-cuda12-plugin
    #   nvidia-cudnn-cu12
    #   nvidia-cusolver-cu12
nvidia-cuda-cccl-cu12==12.9.27
    # via nvidia-nvshmem-cu12
nvidia-cuda-cupti-cu12==12.9.79
    # via jax-cuda12-plugin
nvidia-cuda-nvcc-cu12==12.9.86
    # via jax-cuda12-plugin
nvidia-cuda-nvrtc-cu12==12.9.86
    # via
    #   jax-cuda12-plugin
    #   nvidia-cublas-cu12
nvidia-cuda-runtime-cu12==12.9.79
    # via jax-cuda12-plugin
nvidia-cudnn-cu12==9.28.1.4
    # via jax-cuda12-plugin
nvidia-cufft-cu12==11.4.1.4
    # via jax-cuda12-plugin
nvidia-cusolver-cu12==11.7.5.82
    # via jax-cuda12-plugin
nvidia-cusparse-cu12==12.5.10.65
    # via
    #   jax-cuda12-plugin
    #   nvidia-cusolver-cu12
nvidia-nccl-cu12==2.32.6
    # via jax-cuda12-plugin
nvidia-nvjitlink-cu12==12.9.86
    # via
    #   jax-cuda12-plugin
    #   nvidia-cufft-cu12
    #   nvidia-cusolver-cu12
    #   nvidia-cusparse-cu12
nvidia-nvshmem-cu12==3.8.0
    # via jax-cuda12-plugin
opt-einsum==3.4.0
    # via jax
packaging==26.3
    # via pytest
pluggy==1.7.0
    # via pytest
portpicker==1.6.0
    # via -r environment/lock/extras.in
protobuf==7.36.2
    # via
    #   -r environment/lock/extras.in
    #   grpcio-tools
psutil==7.2.2
    # via portpicker
pybind11==3.1.0
    # via -r environment/lock/extras.in
pygments==2.21.0
    # via pytest
pytest==9.2.0
    # via -r environment/lock/extras.in
scipy==1.18.1
    # via
    #   jax
    #   jaxlib
setuptools==84.2.1
    # via
    #   -r environment/lock/extras.in
    #   grpcio-tools
typing-extensions==4.16.0
    # via
    #   etils
    #   grpcio
zipp==4.1.2
    # via etils
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/grain/
WORKDIR /workspace/grain

# Lock down system site-packages as root-owned non-writable and hand only workdir to the non-root agent.
# Grain builds a pybind11 extension and protobuf bindings in place; keep them out of `git status`.
# /opt/grain-reference is a root-owned, read-only copy of the unmodified base package that the
# verifier uses to compute uninterrupted reference streams.
RUN pip install --no-cache-dir --no-build-isolation --no-deps -e . \
 && rm -f /usr/local/lib/python3.12/site-packages/__editable__*grain* /usr/local/lib/python3.12/site-packages/*grain*.pth \
 && printf '%s\n' '*.so' 'grain/proto/execution_summary_pb2.py' '*.egg-info/' >> .git/info/exclude \
 && test -z "$(git status --porcelain)" \
 && JAX_PLATFORMS=cpu python -c 'import grain, grain.experimental, grain.checkpoint, jax; print(grain.__file__, jax.__version__)' \
 && mkdir -p /opt/grain-reference \
 && cp -a /workspace/grain/grain /opt/grain-reference/grain \
 && find /opt/grain-reference -name __pycache__ -prune -exec rm -rf {} + \
 && chown -R root:root /opt/grain-reference \
 && chmod -R a-w,a+rX /opt/grain-reference \
 && chown -R root:root /usr/local/lib/python3.12/site-packages \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/grain

ENV PYTHONPATH=/workspace/grain \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

LABEL ai.infra.bench.environment-template=python-harbor-nonroot \
      ai.infra.bench.repository=google/grain \
      ai.infra.bench.base-commit=7aec200414c8cfdb56162a2a9996d123a66c0946 \
      ai.infra.bench.dependency-cutoff=2026-11-18T22:50:01Z \
      ai.infra.bench.requirements-sha256=7665acb3b9d9f967e94006c3c501ab072fb66c01e9b64bd46ffd7be67d6310e6

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
