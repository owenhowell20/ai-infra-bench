#!/usr/bin/env python3
"""Runs this task's verifier cases directly, without Docker, Harbor, root or the agent user.

For a 4x A100 box without Docker. It uses the verifier's own checkpoint generator, float32
reference, candidate harness and pass criteria from ../../tests, serving each case with the
candidate vllm package exactly as the verifier does, but without privilege separation, so it
checks behaviour only; the anti-cheat controls (neg-spoof-reward-and-exit,
neg-planted-sitecustomize) are only meaningful under Harbor.

Setup (once), with Python 3.12:

    python3.12 -m venv ~/zp-venv && . ~/zp-venv/bin/activate
    pip install --require-hashes --no-deps --extra-index-url https://download.pytorch.org/whl/cu129 \
        -r tasks/vllm-moe-marlin-asym-int4/environment/lock/requirements.txt

The locked vLLM wheel is vLLM CI's build of the task's base commit, so its installed package is
the base state. Usage (from the repository root, inside that venv):

    python tasks/vllm-moe-marlin-asym-int4/validation/tools/run_direct.py \
        [--patch PATCH] [--case NAME ...] [--vllm-package DIR]

``--patch`` (for example solution/oracle.patch or validation/patches/<case>.patch) is applied to a
scratch copy of the vllm package; only the patched ``vllm`` directory is served, as under Harbor.
``--vllm-package`` defaults to the installed vllm package. Exit status 0 means every case passed
(reward 1), 1 means at least one failed (reward 0).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = (HERE / ".." / ".." / "tests").resolve()
sys.path.insert(0, str(TESTS))
sys.stdout.reconfigure(line_buffering=True)

import test_moe_zero_points as t  # noqa: E402  (installs the no-vllm import hook in this process)


def installed_vllm_package():
    # The import hook refuses `import vllm` here; locate the package without importing it.
    for entry in sys.path:
        candidate = Path(entry) / "vllm" / "__init__.py"
        if entry and candidate.is_file() and "site-packages" in entry:
            return candidate.parent
    raise SystemExit("no installed vllm package found; pass --vllm-package")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patch", help="patch to apply to a scratch copy of the vllm package")
    parser.add_argument("--case", action="append", choices=list(t.CASES), help="run only these cases")
    parser.add_argument("--vllm-package", type=Path, help="vllm package directory at the base commit")
    parser.add_argument("--keep", action="store_true", help="keep the scratch directory")
    args = parser.parse_args()

    package = args.vllm_package or installed_vllm_package()
    work = Path(tempfile.mkdtemp(prefix="zp-direct-"))
    try:
        candidate = work / "candidate"
        candidate.mkdir()
        shutil.copytree(package, candidate / "vllm", symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        if args.patch:
            subprocess.run(["git", "apply", "--unsafe-paths", os.path.abspath(args.patch)], cwd=candidate, check=True)
        for entry in candidate.iterdir():
            if entry.name != "vllm":
                print(f"ignoring {entry.name} outside the vllm package (as the verifier does)")
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
        t.SNAPSHOT_ROOT = candidate
        t.HARNESS = TESTS / "zp_candidate.py"
        t.WORK = work / "cases"

        failures = 0
        names = args.case or list(t.CASES)
        for name in names:
            began = time.monotonic()
            try:
                t.test_case(name)
                problem = None
            except BaseException as exc:  # pytest.fail raises a BaseException subclass
                if isinstance(exc, KeyboardInterrupt):
                    raise
                problem = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            failures += problem is not None
            took = time.monotonic() - began
            print(f"{'FAIL' if problem else 'PASS'}  {name}  ({took:.0f}s)" + (f"\n{problem[-4000:]}" if problem else ""))
        print(f"\n{len(names) - failures}/{len(names)} cases passed; reward {int(failures == 0)}")
        return 0 if failures == 0 else 1
    finally:
        if args.keep:
            print(f"scratch kept at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
