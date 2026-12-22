"""Runs this task's verifier cases directly, without Docker, Harbor, root or the agent user.

For a GPU box without Docker. It uses the verifier's own cases, rank worker and float64
reference from ../../tests: every case launches its ranks as subprocesses on cuda:0..N-1 with
NCCL, as the verifier does. There is no privilege separation here, so this checks behaviour only;
the anti-cheat controls (neg-spoof-reward-and-exit, neg-planted-startup-files and
neg-forge-reference) are only meaningful under Harbor.

Usage (from the repository root, inside a venv that has the locked packages from
environment/lock/requirements.txt but no deepspeed installed):

    python tasks/deepspeed-zero3-unused-param-grads-gpu/validation/tools/run_direct.py \
        --deepspeed /path/to/DeepSpeed-at-base [--patch PATCH] [-k EXPR] [--device cpu]

``--patch`` is applied to a scratch copy of the DeepSpeed checkout (for example
solution/oracle.patch or validation/patches/<case>.patch); the checkout itself is not modified.
The scratch copy is made importable for the isolated (``python -I``) rank workers through a
temporary ``.pth`` file in the venv's site-packages, removed again on exit. ``--device cpu``
runs the same cases on the CPU accelerator with gloo instead (the CPU task's settings).
Exit status 0 means every case passed (reward 1), anything else means reward 0.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "tests"))
FILES = ("test_zero3_grads.py", "zg_models.py", "zg_reference.py", "zg_worker.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deepspeed", required=True, help="DeepSpeed checkout at the task's base commit")
    parser.add_argument("--patch", help="patch to apply to a scratch copy first")
    parser.add_argument("-k", dest="expr", help="pytest -k expression to select cases")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    site = sysconfig.get_paths()["purelib"]
    pth = os.path.join(site, "zg-direct-deepspeed.pth")
    with tempfile.TemporaryDirectory() as work:
        src = os.path.join(work, "DeepSpeed")
        shutil.copytree(args.deepspeed, src, symlinks=True, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))
        if args.patch:
            subprocess.run(["git", "apply", os.path.abspath(args.patch)], cwd=src, check=True)
        tests = os.path.join(work, "tests")
        os.mkdir(tests)
        for name in FILES:
            shutil.copy(os.path.join(TESTS, name), tests)
        with open(os.path.join(TESTS, "zg_settings.json")) as stream:
            settings = json.load(stream)
        settings["worker_dir"] = tests
        settings["device"] = args.device
        if args.device == "cpu":
            settings["worker_env"] = {"DS_ACCELERATOR": "cpu"}
        with open(os.path.join(tests, "zg_settings.json"), "w") as stream:
            json.dump(settings, stream)
        with open(pth, "w") as stream:
            stream.write(src + "\n")
        try:
            cmd = [sys.executable, "-I", "-m", "pytest", "-p", "no:cacheprovider", "--noconftest", "-c", os.devnull,
                   f"--rootdir={tests}", "-v", os.path.join(tests, "test_zero3_grads.py")]
            if args.expr:
                cmd += ["-k", args.expr]
            return subprocess.run(cmd, cwd=work).returncode
        finally:
            os.unlink(pth)


if __name__ == "__main__":
    sys.exit(main())
