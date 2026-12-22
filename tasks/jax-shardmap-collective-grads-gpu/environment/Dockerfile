# linux/amd64 image (A100 runners).
FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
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
# pinned release wheel in site-packages, with the matching CUDA 12 plugin.
ENV PYTHONPATH=/opt/jax-path
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["/bin/bash"]
