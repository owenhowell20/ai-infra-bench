FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/fsdp-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /opt/fsdp-requirements.txt
# v2.15.0, the commit the installed torch 2.15.0 wheel was built from.
ARG PYTORCH_BASE=31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457
WORKDIR /workspace/pytorch
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && for attempt in 1 2 3 4 5; do \
      git fetch --depth=1 --no-tags https://github.com/pytorch/pytorch.git "$PYTORCH_BASE" && break; \
      test "$attempt" -lt 5 && sleep 20; \
    done \
 && git checkout -q -b main "$PYTORCH_BASE" \
 && rm -f .git/FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$PYTORCH_BASE" \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/pytorch
# The installed torch 2.15.0 binary loads torch.distributed.fsdp._fully_shard from the
# checkout. The wheel and the checkout must be identical there.
RUN python - <<'CHECK'
import filecmp, os, sysconfig
a = os.path.join(sysconfig.get_paths()["purelib"], "torch/distributed/fsdp/_fully_shard")
b = "/workspace/pytorch/torch/distributed/fsdp/_fully_shard"
def files(root):
    return {os.path.relpath(os.path.join(d, f), root) for d, dirs, names in os.walk(root)
            for f in names if "__pycache__" not in d}
assert files(a) == files(b), files(a) ^ files(b)
diff = [rel for rel in sorted(files(a)) if not filecmp.cmp(os.path.join(a, rel), os.path.join(b, rel), shallow=False)]
assert not diff, diff
print(sorted(files(a)))
CHECK
RUN set -eux; \
    site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'); \
    rm -rf "$site/torch/distributed/fsdp/_fully_shard"; \
    ln -s /workspace/pytorch/torch/distributed/fsdp/_fully_shard "$site/torch/distributed/fsdp/_fully_shard"; \
    cd / && python -c 'import torch.distributed.fsdp._fully_shard._fsdp_param_group as m; print(m.__file__)'
ENV PYTHONDONTWRITEBYTECODE=1
# The agent edits only the checkout; keep the installed packages read-only for it.
RUN chmod -R go-w "$(python -c 'import site; print(site.getsitepackages()[0])')"
USER agent
CMD ["/bin/bash"]
