FROM --platform=linux/amd64 public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261023T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/maxtext-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /opt/maxtext-requirements.txt \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/maxtext
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/AI-Hypercomputer/maxtext.git 2d2a37591b2b4c9d4116171112513f86c253d77d \
 && git checkout -q -b main 2d2a37591b2b4c9d4116171112513f86c253d77d \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/maxtext
ENV PYTHONPATH=/workspace/maxtext/src:/workspace/maxtext
ENV PYTHONDONTWRITEBYTECODE=1
ENV DECOUPLE_GCLOUD=TRUE
ENV JAX_PLATFORMS=cuda
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
CMD ["/bin/bash"]
