#!/usr/bin/env python3
"""Runs this task's verifier directly, without Docker, Harbor, root or the agent user.

For a GPU box without Docker (four A100s). It runs the verifier's own test module
(../../tests/test_parq_resume.py) with its CUDA settings: the uninterrupted single-process
reference on GPU 0 with a pristine torchao copy, and the sharded, checkpointed candidate run in
NCCL rank workers that import a scratch copy of the candidate torchao. There is no privilege
separation here, so this checks behaviour only; the anti-cheat controls
(neg-spoof-reward-and-exit, neg-planted-sitecustomize) are only meaningful under Harbor.

Usage (inside a venv with the locked packages from environment/lock/requirements.txt; torchao must
not be installed in it):

    python tasks/torchao-parq-dtensor-resume-gpu/validation/tools/run_direct.py \
        --torchao /path/to/ao-at-base [--patch PATCH] [--cpu] [-- extra pytest args]

``--torchao`` is a pytorch/ao checkout at the task's base commit; it is not modified.
``--patch`` is applied to a scratch copy first (for example solution/oracle.patch or
validation/patches/<case>.patch). ``--cpu`` uses the CPU sibling's settings (gloo) instead.
Exit status 0 means every case passed (reward 1), anything else means reward 0.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.normpath(os.path.join(HERE, "..", ".."))
CPU_TASK = os.path.join(os.path.dirname(TASK), "torchao-parq-dtensor-resume")
BASE = "6d99941b3a433e27ad086f402cb4e8d2963ee52c"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--torchao", required=True, help="pytorch/ao checkout at the task's base commit")
    parser.add_argument("--patch", help="patch to apply to a scratch copy of the checkout first")
    parser.add_argument("--cpu", action="store_true", help="use the CPU task's settings (gloo on CPU)")
    parser.add_argument("pytest_args", nargs="*")
    args = parser.parse_args()

    src = os.path.abspath(args.torchao)
    head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != BASE:
        raise SystemExit(f"{src} is at {head or 'an unknown commit'}, expected {BASE}")
    if subprocess.run(["git", "-C", src, "status", "--porcelain", "--", "torchao"], capture_output=True, text=True).stdout.strip():
        raise SystemExit(f"{src}/torchao has local changes; the reference needs the pristine base commit")

    work = tempfile.mkdtemp(prefix="parq-direct-")
    # Run as root, the harness drops the rank workers to nobody, who must be able to read these.
    os.chmod(work, 0o755)
    try:
        candidate_repo = os.path.join(work, "candidate-repo")
        subprocess.run(["git", "-C", src, "worktree", "add", "--detach", candidate_repo, BASE], check=True, capture_output=True)
        try:
            if args.patch:
                subprocess.run(["git", "-C", candidate_repo, "apply", os.path.abspath(args.patch)], check=True)
            candidate = os.path.join(work, "candidate")
            shutil.copytree(os.path.join(candidate_repo, "torchao"), os.path.join(candidate, "torchao"))
            pristine = os.path.join(work, "pristine")
            shutil.copytree(os.path.join(src, "torchao"), os.path.join(pristine, "torchao"))
            tests = os.path.join(work, "tests")
            shutil.copytree(os.path.join(TASK, "tests"), tests)
            settings_src = os.path.join(CPU_TASK if args.cpu else TASK, "tests", "parq_settings.json")
            with open(settings_src) as stream:
                settings = json.load(stream)
            settings.update(worker_dir=tests, candidate=candidate, reference_torchao=os.path.join(pristine, "torchao"))
            with open(os.path.join(tests, "parq_settings.json"), "w") as stream:
                json.dump(settings, stream)
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTEST_ADDOPTS")}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            cmd = [sys.executable, "-I", "-m", "pytest", "--noconftest", "-c", os.devnull, "--rootdir", tests,
                   "-p", "no:cacheprovider", "-v", os.path.join(tests, "test_parq_resume.py"), *args.pytest_args]
            return subprocess.run(cmd, cwd=work, env=env).returncode
        finally:
            subprocess.run(["git", "-C", src, "worktree", "remove", "--force", candidate_repo], capture_output=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
