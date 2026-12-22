"""Runs this task's verifier directly, without Docker, Harbor, root or the agent user.

For a GPU box without Docker (two A100s for the tensor-parallel and userbuffer cases). It runs the
verifier's own test module, case generator, float64 reference and worker from ../../tests, with the
same tolerances; only the paths differ. There is no privilege separation here, so this checks
behaviour only; the anti-cheat controls (neg-spoof-reward-and-exit, neg-planted-startup-files)
are only meaningful under Harbor.

The Python running this needs what the image has: torch with CUDA, transformer_engine[pytorch]
2.21, fast_hadamard_transform, pytest, ModelOpt's dependencies, and the ``nvidia-modelopt``
distribution metadata (``pip install --no-deps -e <checkout>``, then delete the ``__editable__*``
files it puts in site-packages so the checkout itself is not importable). Usage:

    python tasks/modelopt-te-qat-backward/validation/tools/run_direct.py \\
        --modelopt /path/to/Model-Optimizer-at-base [--patch PATCH] [--seed N] [-k EXPR]

``--patch`` is applied to a scratch copy of the checkout's ``modelopt/`` package (for example
solution/oracle.patch or validation/patches/<case>.patch); the checkout is not modified. Each
comparison prints its relative and worst-element error next to the limit. Exit status 0 means every
case passed (reward 1).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "tests"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelopt", required=True, help="Model-Optimizer checkout at the task's base commit")
    parser.add_argument("--patch", help="patch to apply to a scratch copy first")
    parser.add_argument("--seed", type=int, help="case seed to reproduce a run (printed by every run)")
    parser.add_argument("-k", dest="select", help="pytest -k expression, e.g. 'not tp2'")
    args = parser.parse_args()
    checkout = os.path.abspath(args.modelopt)
    work = tempfile.mkdtemp(prefix="qat-direct-")
    try:
        tests = os.path.join(work, "tests")
        shutil.copytree(TESTS, tests)
        repo = os.path.join(work, "repo")
        os.makedirs(repo)
        shutil.copytree(os.path.join(checkout, "modelopt"), os.path.join(repo, "modelopt"), symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        if args.patch:
            subprocess.run(["patch", "-s", "-p1", "-d", repo, "-i", os.path.abspath(args.patch)], check=True)
        with open(os.path.join(tests, "qat_settings.json")) as stream:
            settings = json.load(stream)
        settings.update(
            python=sys.executable,
            worker_dir=tests,
            candidate_dir=repo,
            recipes_dir=checkout,
            worker_path=os.environ.get("PATH", "/usr/bin:/bin"),
        )
        with open(os.path.join(tests, "qat_settings.json"), "w") as stream:
            json.dump(settings, stream)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        if args.seed is not None:
            env["QAT_SEED"] = str(args.seed)
        cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-s", "-v", "test_qat_grads.py"]
        if args.select:
            cmd += ["-k", args.select]
        proc = subprocess.run(cmd, cwd=tests, env=env)
        print(f"reward {1 if proc.returncode == 0 else 0}")
        return proc.returncode
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
