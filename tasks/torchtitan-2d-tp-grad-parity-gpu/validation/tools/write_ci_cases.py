#!/usr/bin/env python3
"""Regenerate validation/ci-cases.json from validation/patches (alt-* expect 1, everything else 0)."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cases = []
for patch in sorted((root / "patches").glob("*.patch")):
    name = patch.stem
    cases.append({
        "name": name,
        "patch": f"patches/{patch.name}",
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
        "expected_reward": 1 if name.startswith("alt-") else 0,
    })
cases.sort(key=lambda c: (-c["expected_reward"], c["name"]))
(root / "ci-cases.json").write_text(json.dumps(
    {"schema_version": "ai_infra_bench_validation_cases.v2", "cases": cases}, indent=2) + "\n")
print(len(cases), "cases")
