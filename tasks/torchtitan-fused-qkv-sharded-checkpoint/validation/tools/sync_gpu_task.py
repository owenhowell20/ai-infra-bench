#!/usr/bin/env python3
"""Keep the -gpu sibling task's shared files identical to this CPU task's.

The two tasks share the verifier, the harness, the Oracle and the control patches; only
tests/verifier_config.json, instruction.md, task.toml and environment/ differ.

Usage: sync_gpu_task.py [--check]
"""

import filecmp
import shutil
import sys
from pathlib import Path

CPU = Path(__file__).resolve().parents[2]
GPU = CPU.parent / (CPU.name + "-gpu")
SHARED = [
    "tests/test.sh",
    "tests/tt_harness.py",
    "tests/test_fused_qkv_sharded_checkpoint.py",
    "tests/verifier_lib.py",
    "tests/check_junit.py",
    "solution/solve.sh",
    "solution/oracle.patch",
    "validation/ci-cases.json",
]
SHARED += [str(p.relative_to(CPU)) for p in sorted((CPU / "validation/patches").glob("*.patch"))]


def main() -> int:
    check = "--check" in sys.argv[1:]
    stale = []
    for rel in SHARED:
        src, dst = CPU / rel, GPU / rel
        if dst.is_file() and filecmp.cmp(src, dst, shallow=False):
            continue
        stale.append(rel)
        if not check:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    extra = sorted(
        str(p.relative_to(GPU)) for p in (GPU / "validation/patches").glob("*.patch") if str(p.relative_to(GPU)) not in SHARED
    )
    for rel in extra:
        stale.append(rel)
        if not check:
            (GPU / rel).unlink()
    for rel in stale:
        print(("STALE " if check else "SYNCED ") + rel)
    return 1 if (check and stale) else 0


if __name__ == "__main__":
    raise SystemExit(main())
