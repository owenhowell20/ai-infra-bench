"""Root-side: snapshot the candidate ModelOpt packages into a root-owned, read-only directory.

The agent's checkout stays untouched. Only the ``modelopt/`` package is copied, without following
links (a package containing links or special files is rejected) and without compiled bytecode. The
workers put the snapshot first on their path; ``modelopt_recipes`` comes from the image's pristine
base-commit copy.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier_lib  # noqa: E402

SOURCE = Path(sys.argv[1]) if len(sys.argv) > 2 else Path("/workspace/Model-Optimizer")
DEST = Path(sys.argv[-1])
PACKAGES = ("modelopt",)

if DEST.exists():
    raise SystemExit(f"{DEST} already exists")
DEST.mkdir(parents=True, mode=0o755)
for package in PACKAGES:
    verifier_lib.copy_tree_nofollow(SOURCE / package, DEST / package, strict=True)
    for parent, dirs, files in os.walk(DEST / package):
        for name in files:
            if name.endswith((".pyc", ".pyo")):
                os.chmod(parent, 0o755)
                (Path(parent) / name).unlink()
    for parent, dirs, files in os.walk(DEST / package):
        os.chmod(parent, 0o555)
    if not (DEST / package / "__init__.py").is_file():
        raise SystemExit(f"candidate package {package} has no __init__.py")
os.chmod(DEST, 0o555)
print(f"candidate ModelOpt snapshot: {DEST}")
