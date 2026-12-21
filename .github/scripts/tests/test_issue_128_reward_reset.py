"""Regression tests for #128: agent-planted rewards under /logs/verifier.

CI and local tooling must run Harbor >= 0.25, which deletes stale reward files
before the verifier starts. That closes the test-stdout.txt redirection variant
that no task verifier can defend against itself. The in-task layer (clearing and
republishing reward files) is covered by tools/tests/test_verifier_hardening.py.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))
import task_ci

SAFE_HARBOR = (0, 25, 0)


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


class HarborPinTests(unittest.TestCase):
    """CI and local tooling must default to a Harbor that clears stale rewards."""

    def test_workflows_pin_a_safe_harbor(self) -> None:
        for name in ("task-validation.yml", "publish-task-images.yml"):
            text = (ROOT / ".github/workflows" / name).read_text()
            pins = re.findall(r"HARBOR_VERSION:\s*([0-9.]+)", text)
            self.assertTrue(pins, name)
            for pin in pins:
                self.assertGreaterEqual(_version(pin), SAFE_HARBOR, f"{name} pins Harbor {pin}")

    def test_tool_defaults_pin_a_safe_harbor(self) -> None:
        patterns = {
            "tools/local_agent_rollout.sh": r"HARBOR_VERSION=\$\{HARBOR_VERSION:-([0-9.]+)\}",
            "tools/local_task_validation.py": r'"HARBOR_VERSION", "([0-9.]+)"',
            "tools/benchctl.py": r'"HARBOR_VERSION", "([0-9.]+)"',
        }
        for relative, pattern in patterns.items():
            match = re.search(pattern, (ROOT / relative).read_text())
            self.assertIsNotNone(match, relative)
            self.assertGreaterEqual(_version(match.group(1)), SAFE_HARBOR, relative)


if __name__ == "__main__":
    unittest.main()
