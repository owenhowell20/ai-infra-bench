FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
ARG VLLM_BASE=53fa09d0857fb07da061137ea03c932da5e05f5d
ARG VLLM_BASE_TREE=d86ebe5946b14edbc2e2061b0eba646f3141f69c
ARG VLLM_FIX=774e5523971beee46d0744f15fe141548969240f
# gcc and libc headers are for Triton's runtime launcher stubs; setpriv (util-linux) and procps are
# used by the verifier.
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20260602T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git ripgrep procps util-linux gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
# vLLM is the nightly wheel built from the base commit itself (CUDA 12.9 variant), with the
# matching torch 2.11.0+cu129; every artifact is hash-locked.
COPY lock/requirements.txt /opt/vllm-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cu129 \
      -r /opt/vllm-requirements.txt
WORKDIR /workspace/repo
# The vLLM checkout at the base commit (one commit, no remote).
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/vllm-project/vllm.git "$VLLM_BASE" \
 && git checkout -q -b main "$VLLM_BASE" \
 && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && rm -rf .git/logs \
 && test "$(git rev-parse HEAD)" = "$VLLM_BASE" \
 && test "$(git rev-parse 'HEAD^{tree}')" = "$VLLM_BASE_TREE" \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test "$(git rev-list --all --count)" = 1 \
 && ! git cat-file -e "${VLLM_FIX}^{commit}" 2>/dev/null \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"
# The wheel's tracked sources are byte-identical to the checkout. Move its build outputs
# (extension modules, _version.py, bundled flash-attention and third-party files, all git-ignored)
# into the checkout, drop the installed package, and import vllm from /workspace/repo instead.
RUN set -eux; \
    sp="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    for f in $(git ls-files vllm); do cmp -s "$f" "$sp/$f" || { echo "wheel differs from checkout: $f"; exit 1; }; done; \
    cp -a -n "$sp/vllm/." vllm/; \
    rm -rf "$sp/vllm"; \
    test -z "$(git status --porcelain)"; \
    test -f vllm/_C.abi3.so && test -f vllm/_moe_C.abi3.so && test -f vllm/_version.py; \
    printf "import sys; sys.path.insert(0, '/workspace/repo')\n" > "$sp/000_ai_infra_bench_vllm_source.pth"; \
    cd / && python -I -c 'import os, torch, vllm; assert os.path.realpath(vllm.__file__) == "/workspace/repo/vllm/__init__.py", vllm.__file__; assert torch.version.cuda.startswith("12.9") and "sm_80" in torch._C._cuda_getArchFlags().split(), (torch.version.cuda, torch._C._cuda_getArchFlags())'; \
    cd /workspace/repo; \
    find vllm -name __pycache__ -prune -exec rm -rf {} +; \
    test -z "$(git status --porcelain --ignored -- vllm | grep -v '^!! ' || true)"; \
    chown -R root:root "$sp"; \
    chmod -R go-w "$sp"; \
    useradd --create-home --shell /bin/bash agent; \
    chown -R agent:agent /workspace/repo
ENV PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1
CMD ["/bin/bash"]
