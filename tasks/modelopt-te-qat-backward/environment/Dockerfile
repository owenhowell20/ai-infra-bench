FROM nvcr.io/nvidia/pytorch:26.11-py3@sha256:0d31ce7e80cda1b1f07357004530a2f41d6754a6ddae28af508134c63c59fe0b

ARG MODELOPT_BASE=1f2e3c62257a28c694cbc71040c00fbc6c3ef51c
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
USER root

# The parent ships its own ModelOpt release; the task's ModelOpt is the base-commit checkout below.
RUN pip uninstall -y nvidia-modelopt nvidia-modelopt-core \
 && python -c 'import importlib.util as u; assert u.find_spec("modelopt") is None and u.find_spec("modelopt_recipes") is None'

# fast_hadamard_transform (Hadamard rotation in ModelOpt quantizers), built from its pinned source
# against the parent's torch: its PyPI sdists ship without the CUDA sources.
ARG FHT_COMMIT=e7706faf8d1c3b9f241e36860640ad1dac644ede
ARG FHT_TREE=0d464b6162be2f0363fb0ad0af1637c1af3ba96d
RUN set -eux; \
    git init -q /opt/fht-src; \
    cd /opt/fht-src; \
    git fetch --depth=1 --no-tags https://github.com/Dao-AILab/fast-hadamard-transform.git "$FHT_COMMIT"; \
    git checkout -q "$FHT_COMMIT"; \
    test "$(git rev-parse 'HEAD^{tree}')" = "$FHT_TREE"; \
    FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE MAX_JOBS=2 NVCC_THREADS=2 PIP_CONSTRAINT= \
      pip install --no-cache-dir --no-deps --no-build-isolation .; \
    cd /; \
    rm -rf /opt/fht-src /root/.cache

# setuptools-scm is ModelOpt's build backend (used only to register its distribution metadata);
# pytest runs the verifier (the parent's system Python has none).
COPY lock/requirements.txt /opt/modelopt-requirements.txt
RUN PIP_CONSTRAINT= pip install --no-cache-dir --no-deps --require-hashes -r /opt/modelopt-requirements.txt \
 && rm -rf /root/.cache

WORKDIR /workspace/Model-Optimizer
# The ModelOpt checkout at the base commit (one commit, no remote).
RUN set -eux; \
    git init -q .; \
    git config core.logAllRefUpdates false; \
    git fetch --depth=1 --no-tags https://github.com/NVIDIA/Model-Optimizer.git "$MODELOPT_BASE"; \
    git checkout -q -b main "$MODELOPT_BASE"; \
    rm -f .git/FETCH_HEAD .git/ORIG_HEAD; \
    rm -rf .git/logs; \
    test "$(git rev-parse HEAD)" = "$MODELOPT_BASE"; \
    test -z "$(git remote)"; \
    test -z "$(git status --porcelain)"; \
    test "$(git rev-list --all --count)" = 1; \
    test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"

# Register the nvidia-modelopt distribution (ModelOpt reads its own version from it) without making
# the checkout importable from site-packages: the editable-install path hooks are deleted, and the
# checkout is put on PYTHONPATH instead. The verifier takes modelopt_recipes from the pristine copy.
RUN set -eux; \
    PIP_CONSTRAINT= SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+g1f2e3c6 \
      pip install --no-cache-dir --no-deps --no-build-isolation -e .; \
    sp="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    rm -f "$sp"/__editable__*nvidia_modelopt*; \
    test -z "$(find "$sp" -maxdepth 1 -name '*.pth' -newer /opt/modelopt-requirements.txt)"; \
    rm -rf build *.egg-info modelopt.egg-info nvidia_modelopt.egg-info; \
    cd / && python -I -c 'import importlib.util as u, importlib.metadata as m; assert u.find_spec("modelopt") is None; print(m.version("nvidia-modelopt"))'; \
    mkdir -p /opt/modelopt-base-recipes; \
    cp -a /workspace/Model-Optimizer/modelopt_recipes /opt/modelopt-base-recipes/; \
    chown -R root:root /opt/modelopt-base-recipes; \
    chmod -R a+rX,go-w /opt/modelopt-base-recipes; \
    cd /workspace/Model-Optimizer; \
    test -z "$(git status --porcelain --ignored)"

ENV PYTHONPATH=/workspace/Model-Optimizer
RUN set -eux; \
    cd /; \
    python -c 'from importlib.metadata import version as v; assert v("transformer-engine").startswith("2.21"), v("transformer-engine"); assert v("fast-hadamard-transform") == "1.1.0"; import torch; assert torch.version.cuda and "sm_80" in torch._C._cuda_getArchFlags().split(), torch._C._cuda_getArchFlags(); assert torch.distributed.is_nccl_available()'; \
    python -c 'import modelopt, modelopt.torch.quantization as mtq, modelopt_recipes; assert modelopt.__file__ == "/workspace/Model-Optimizer/modelopt/__init__.py", modelopt.__file__; mtq.INT8_DEFAULT_CFG'; \
    command -v nvcc ninja setpriv timeout git; \
    python -I -c 'import pytest'; \
    useradd --create-home --shell /bin/bash agent; \
    chown -R agent:agent /workspace/Model-Optimizer
CMD ["/bin/bash"]
