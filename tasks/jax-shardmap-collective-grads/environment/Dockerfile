# Multi-arch index digest (linux/amd64 for CI, linux/arm64 for local builds).
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261014T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/jax-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /opt/jax-requirements.txt \
 && python -c 'import importlib.util as u; assert u.find_spec("jax") is None' \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/jax
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch -q --depth=1 --no-tags https://github.com/jax-ml/jax.git b081a053d5b4aba61d7274838381ce655d69988a \
 && git checkout -q -b main b081a053d5b4aba61d7274838381ce655d69988a \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/jax \
 && install -d -o root -g root -m 755 /opt/jax-reference /opt/jax-path \
 && cp -a /workspace/jax/jax /opt/jax-reference/jax \
 && chown -R root:root /opt/jax-reference \
 && chmod -R go-w /opt/jax-reference \
 && ln -s /workspace/jax/jax /opt/jax-path/jax
# The checkout's `jax` package is importable through /opt/jax-path; jaxlib is the
# pinned release wheel in site-packages.
ENV PYTHONPATH=/opt/jax-path
ENV PYTHONDONTWRITEBYTECODE=1
ENV XLA_FLAGS=--xla_force_host_platform_device_count=4
ENV JAX_PLATFORMS=cpu
CMD ["/bin/bash"]
