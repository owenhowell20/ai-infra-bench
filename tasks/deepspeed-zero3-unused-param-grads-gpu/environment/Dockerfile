FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
ARG DEEPSPEED_BASE=4a9efc1109fccfc544e0c24bec2a1b7a274f6397
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261117T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git ripgrep procps util-linux g++ libaio-dev \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/deepspeed-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cu126 \
      -r /opt/deepspeed-requirements.txt
WORKDIR /workspace/DeepSpeed
# DeepSpeed at the base commit (one commit, no remote), installed without prebuilt ops
# (they are JIT-built on first use). The installed package then imports its
# deepspeed.runtime subpackage from the checkout.
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/deepspeedai/DeepSpeed.git "$DEEPSPEED_BASE" \
 && git checkout -q -b master "$DEEPSPEED_BASE" \
 && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && rm -rf .git/logs \
 && test "$(git rev-parse HEAD)" = "$DEEPSPEED_BASE" \
 && test -z "$(git remote)" \
 && test "$(git rev-list --all --count)" = 1 \
 && DS_BUILD_OPS=0 DS_ACCELERATOR=cuda pip install --no-cache-dir --no-deps --no-build-isolation . \
 && git clean -fdxq \
 && test -z "$(git status --porcelain --ignored)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"
RUN set -eux; \
    sp="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    rm -rf "$sp/deepspeed/runtime"; \
    ln -s /workspace/DeepSpeed/deepspeed/runtime "$sp/deepspeed/runtime"; \
    cd / && DS_ACCELERATOR=cuda python -I -B -c 'import os, torch, deepspeed, deepspeed.runtime.zero.stage3 as s; assert os.path.realpath(s.__file__) == "/workspace/DeepSpeed/deepspeed/runtime/zero/stage3.py", s.__file__; assert os.path.realpath(deepspeed.__file__) != "/workspace/DeepSpeed/deepspeed/__init__.py"; assert torch.version.cuda and "sm_80" in torch._C._cuda_getArchFlags().split(), (torch.version.cuda, torch._C._cuda_getArchFlags()); assert torch.distributed.is_nccl_available()'; \
    cd /workspace/DeepSpeed; \
    test -z "$(git status --porcelain --ignored)"; \
    (cd "$sp" && ls -1 -- *.pth 2>/dev/null || true) > /opt/zg-image-pth.txt; \
    chmod 644 /opt/zg-image-pth.txt; \
    chown -R root:root "$sp"; \
    chmod -R go-w "$sp"; \
    useradd --create-home --shell /bin/bash agent; \
    chown -R agent:agent /workspace/DeepSpeed
ENV PYTHONDONTWRITEBYTECODE=1 DS_ACCELERATOR=cuda
CMD ["/bin/bash"]
