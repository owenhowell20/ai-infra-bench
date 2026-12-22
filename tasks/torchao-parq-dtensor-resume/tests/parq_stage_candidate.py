"""Root-side: snapshot the candidate torchao package into a read-only, root-owned copy.

The agent's checkout stays untouched. Only regular ``.py`` files are kept from the snapshot
(compiled bytecode, extension modules and other planted files are dropped); a package containing
symlinks is rejected. The rank workers put the snapshot first on their ``sys.path``.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier_lib  # noqa: E402

SOURCE = Path("/workspace/ao/torchao")
DEST = Path(sys.argv[1]) / "torchao"

if DEST.parent.exists():
    raise SystemExit(f"{DEST.parent} already exists")
DEST.parent.mkdir(parents=True)
verifier_lib.copy_tree_nofollow(SOURCE, DEST, strict=True)
for parent, dirs, files in os.walk(DEST, topdown=False):
    for name in files:
        if not name.endswith(".py"):
            os.chmod(parent, 0o755)
            (Path(parent) / name).unlink()
for parent, dirs, files in os.walk(DEST.parent):
    os.chmod(parent, 0o555)
if not (DEST / "prototype" / "parq" / "optim" / "quantopt.py").is_file():
    raise SystemExit("candidate torchao has no prototype/parq/optim/quantopt.py")
print(f"candidate torchao snapshot: {DEST}")
