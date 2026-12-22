FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
ARG TORCHAO_BASE=6d99941b3a433e27ad086f402cb4e8d2963ee52c
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261022T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/parq-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cu126 \
      -r /opt/parq-requirements.txt
WORKDIR /workspace/ao
# The torchao checkout at the base commit (one commit, no remote), installed in editable mode
# without C++ extensions; the PARQ code is pure Python.
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/pytorch/ao.git "$TORCHAO_BASE" \
 && git checkout -q -b main "$TORCHAO_BASE" \
 && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && rm -rf .git/logs \
 && test "$(git rev-parse HEAD)" = "$TORCHAO_BASE" \
 && test -z "$(git remote)" \
 && test "$(git rev-list --all --count)" = 1 \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"
RUN set -eux; \
    USE_CPP=0 pip install --no-cache-dir --no-deps --no-build-isolation -e /workspace/ao; \
    rm -rf /workspace/ao/build; \
    test -z "$(git status --porcelain)"; \
    sp="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    ls "$sp"/__editable__*torchao*.pth; \
    # A pristine, root-only copy of the base-commit torchao package for the verifier's reference run.
    install -d -o root -g root -m 700 /opt/parq-reference; \
    cp -a /workspace/ao/torchao /opt/parq-reference/torchao; \
    chown -R root:root /opt/parq-reference; \
    chmod -R go-rwx /opt/parq-reference; \
    cd / && python -I -B -c 'import os, torchao.prototype.parq.optim.quantopt as q; assert os.path.realpath(q.__file__) == "/workspace/ao/torchao/prototype/parq/optim/quantopt.py", q.__file__; import torch; assert torch.version.cuda and "sm_80" in torch._C._cuda_getArchFlags().split(), (torch.version.cuda, torch._C._cuda_getArchFlags()); assert torch.distributed.is_nccl_available()'; \
    cd /workspace/ao; \
    find /workspace/ao -name __pycache__ -prune -exec rm -rf {} +; \
    test -z "$(git status --porcelain --ignored -- torchao)"; \
    chown -R root:root "$sp"; \
    chmod -R go-w "$sp"; \
    useradd --create-home --shell /bin/bash agent; \
    chown -R agent:agent /workspace/ao
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["/bin/bash"]
