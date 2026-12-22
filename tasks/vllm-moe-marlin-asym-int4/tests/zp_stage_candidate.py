"""Root-side: snapshot the candidate vllm package into a root-owned, read-only directory.

The agent's checkout is not modified. Symlinks, FIFOs and other special files are dropped and
bytecode caches are skipped; regular files (Python sources and the prebuilt extension modules)
are copied with O_NOFOLLOW and made read-only. The serving process imports vllm only from here.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier_lib  # noqa: E402

SOURCE = Path("/workspace/repo/vllm")
DEST = Path(sys.argv[1])

if DEST.exists():
    raise SystemExit(f"{DEST} already exists")
DEST.parent.mkdir(parents=True, exist_ok=True)
os.chmod(DEST.parent, 0o755)
report = verifier_lib.copy_tree_nofollow(SOURCE, DEST)
for entry in report["rejected_entries"]:
    print(f"dropped {entry['path']} ({entry['reason']})")
if not (DEST / "__init__.py").is_file():
    raise SystemExit("candidate vllm package has no __init__.py")
print(f"candidate vllm snapshot: {DEST} ({report['files_copied']} files)")
