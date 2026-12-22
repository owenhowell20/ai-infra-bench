FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261208T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends g++ git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/tunix-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /opt/tunix-requirements.txt
WORKDIR /workspace/tunix
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/google/tunix.git ce70e0b1f9b576d7d0ff183bcc03fd3c2e58fb0d \
 && git checkout -q -b main ce70e0b1f9b576d7d0ff183bcc03fd3c2e58fb0d \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1
# Build the nanobind extensions out of tree and place only the shared objects
# (ignored by the repository's .gitignore), then generate the dist_rl gRPC
# modules the same way upstream CPU CI does. Generated modules are listed in
# .git/info/exclude so the checkout stays clean.
RUN pip wheel --no-cache-dir --no-build-isolation --no-deps -w /tmp/tunix-wheel . \
 && python -c 'import glob, zipfile; z = zipfile.ZipFile(glob.glob("/tmp/tunix-wheel/*.whl")[0]); names = [n for n in z.namelist() if n.endswith(".so")]; assert len(names) == 4, names; [z.extract(n, ".") for n in names]' \
 && rm -rf /tmp/tunix-wheel build \
 && find tunix/dist_rl/distributed -name '*.proto' -exec python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. {} + \
 && printf '*_pb2.py\n*_pb2_grpc.py\n' >> .git/info/exclude \
 && test -z "$(git status --porcelain)" \
 && JAX_PLATFORMS=cpu python -c 'from tunix.dist_rl.worker import _compression_ext; from tunix.rl import _packing_ext; from tunix.dist_rl.orchestrator import distributed_rl_engine' \
 && mkdir -p /opt/tunix-reference \
 && cp -a tunix /opt/tunix-reference/tunix \
 && chown -R root:root /opt/tunix-reference \
 && chmod -R go-w,a-w /opt/tunix-reference \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/tunix
ENV PYTHONPATH=/workspace/tunix
ENV PYTHONDONTWRITEBYTECODE=1
# CUDA comes from the pinned NVIDIA wheels; the host provides only the driver.
# The CPU platform stays enabled because tunix validates PolicyLossFn callables
# with jax.devices("cpu").
ENV JAX_PLATFORMS=cuda,cpu
CMD ["/bin/bash"]
