FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261120T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/orbax-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /opt/orbax-requirements.txt
WORKDIR /workspace/orbax
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/google/orbax.git b1b7e62892ef97f8b701c1064f1c388f1b2c2389 \
 && git checkout -q -b main b1b7e62892ef97f8b701c1064f1c388f1b2c2389 \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && mkdir -p /opt/orbax-base \
 && git archive HEAD checkpoint | tar -x -C /opt/orbax-base \
 && chown -R root:root /opt/orbax-base \
 && chmod -R go-w /opt/orbax-base \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/orbax
ENV PYTHONPATH=/workspace/orbax/checkpoint
ENV PYTHONDONTWRITEBYTECODE=1
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
CMD ["/bin/bash"]
