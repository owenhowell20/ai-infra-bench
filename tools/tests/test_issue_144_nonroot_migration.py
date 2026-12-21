"""Regression tests for #144: legacy vLLM tasks running the agent as root.

The vllm-harbor-all-in-one template now creates an unprivileged `agent`
user that owns only the checkout. tools/migrate_root_agent_task.py applies
that to legacy tasks, and LEGACY_ROOT_AGENT_TASKS only lists the tasks that
still need it. The Docker test builds the stanza on the template's real base
image. It runs when AI_INFRA_DOCKER_TESTS=1.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / ".github/scripts"))
import migrate_root_agent_task as migrate
import harden_verifiers
import task_ci

TEMPLATE_LABEL = "ai.infra.bench.environment-template=vllm-harbor-all-in-one"


def _config(task_dir: Path) -> dict:
    return tomllib.loads((task_dir / "task.toml").read_text())


def _template_tasks() -> list[Path]:
    return [
        task_dir for task_dir in sorted((ROOT / "tasks").glob("*/"))
        if TEMPLATE_LABEL in (task_dir / "environment/Dockerfile").read_text()
    ]


class LegacyAllowlistTests(unittest.TestCase):
    def test_allowlist_matches_the_tasks_that_still_run_root(self) -> None:
        root_tasks = {
            task_dir.name for task_dir in (ROOT / "tasks").glob("*/")
            if task_ci._is_root_agent_user(_config(task_dir)["agent"]["user"])
        }
        self.assertEqual(root_tasks, set(task_ci.LEGACY_ROOT_AGENT_TASKS))

    def test_only_rust_tasks_remain_on_the_allowlist(self) -> None:
        for slug in task_ci.LEGACY_ROOT_AGENT_TASKS:
            with self.subTest(task=slug):
                self.assertIn("rust", slug)


class MigratedTaskTests(unittest.TestCase):
    def test_template_tasks_run_the_agent_unprivileged(self) -> None:
        stanza = migrate.nonroot_stanza()
        migrated = [t for t in _template_tasks() if t.name not in task_ci.LEGACY_ROOT_AGENT_TASKS]
        self.assertGreaterEqual(len(migrated), 14)
        for task_dir in migrated:
            config = _config(task_dir)
            with self.subTest(task=task_dir.name):
                self.assertEqual(config["agent"]["user"], "agent")
                self.assertEqual(config["verifier"]["user"], "root")
                self.assertEqual(config["verifier"]["collect"][0]["user"], "agent")
                self.assertIn(stanza, (task_dir / "environment/Dockerfile").read_text())
                test_sh = (task_dir / "tests/test.sh").read_text()
                self.assertEqual(test_sh, harden_verifiers.render_wrapper("agent"))

    def test_template_stanza_creates_agent_and_scopes_ownership(self) -> None:
        stanza = migrate.nonroot_stanza()
        self.assertIn("useradd --create-home --uid 1000 --shell /bin/bash agent", stanza)
        self.assertIn("chown -R agent:agent /workspace/vllm", stanza)
        self.assertNotRegex(stanza, r"chown[^\n]*(/usr|/opt|/root|/tests)")
        self.assertNotIn("USER agent", stanza)


class MigrationToolTests(unittest.TestCase):
    def _copy_legacy(self, tmp: Path) -> Path:
        slug = sorted(task_ci.LEGACY_ROOT_AGENT_TASKS)[0]
        target = tmp / slug
        shutil.copytree(ROOT / "tasks" / slug, target, ignore=shutil.ignore_patterns("__pycache__"))
        return target

    def test_migrated_copy_passes_validation_without_the_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = self._copy_legacy(Path(tmp))
            with patch.object(task_ci, "LEGACY_ROOT_AGENT_TASKS", frozenset()):
                with self.assertRaisesRegex(task_ci.ContractError, "non-root"):
                    task_ci.validate_task(task_dir)
                changed = migrate.migrate(task_dir)
                self.assertEqual(
                    {path.name for path in changed},
                    {"Dockerfile", "task.toml", "test.sh", "image-manifest.json"},
                )
                task_ci.validate_task(task_dir)
            self.assertEqual(migrate.migrate(task_dir), [])

    def test_task_toml_edits_are_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = self._copy_legacy(Path(tmp))
            before = _config(task_dir)
            migrate.migrate(task_dir)
            after = _config(task_dir)
            self.assertEqual(after["environment"], before["environment"])
            self.assertEqual(after["metadata"], before["metadata"])
            self.assertEqual(after["agent"]["timeout_sec"], before["agent"]["timeout_sec"])
            self.assertEqual(after["verifier"]["timeout_sec"], before["verifier"]["timeout_sec"])

    def test_rejects_dockerfiles_without_the_template_tail(self) -> None:
        with self.assertRaises(ValueError):
            migrate.migrate_dockerfile("FROM scratch\nCMD [\"true\"]\n", migrate.nonroot_stanza())

    def test_wrapper_targets_the_new_agent_user(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = self._copy_legacy(Path(tmp))
            self.assertIn("verifier_hardening_main 'root'", (task_dir / "tests/test.sh").read_text())
            grade_before = (task_dir / "tests/grade.sh").read_bytes()
            migrate.migrate(task_dir)
            self.assertEqual((task_dir / "tests/test.sh").read_text(), harden_verifiers.render_wrapper("agent"))
            self.assertEqual((task_dir / "tests/grade.sh").read_bytes(), grade_before)
            self.assertEqual(harden_verifiers.check_task(task_dir), [])


@unittest.skipUnless(
    os.environ.get("AI_INFRA_DOCKER_TESTS") == "1" and shutil.which("docker"),
    "set AI_INFRA_DOCKER_TESTS=1 to build the stanza on the template base image",
)
class DockerStanzaTests(unittest.TestCase):
    def test_stanza_builds_and_confines_the_agent(self) -> None:
        template = migrate.TEMPLATE.read_text()
        base = re.search(r"^FROM (python:\S+)$", template, re.MULTILINE).group(1)
        dockerfile = (
            f"FROM {base}\n"
            "RUN apt-get update -qq && apt-get install -y -qq git >/dev/null \\\n"
            " && mkdir -p /workspace/vllm && cd /workspace/vllm && git init -q \\\n"
            " && git -c user.email=a@b -c user.name=a commit -q --allow-empty -m init\n"
            "WORKDIR /workspace/vllm\n"
            + migrate.nonroot_stanza(template)
            + migrate.ANCHOR
        )
        tag = f"aib-issue-144-test:{os.getpid()}"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "Dockerfile").write_text(dockerfile)
            try:
                subprocess.run(["docker", "build", "-q", "-t", tag, tmp], check=True, capture_output=True, timeout=600)
                probe = subprocess.run(
                    ["docker", "run", "--rm", "-u", "agent", tag, "sh", "-c",
                     'id -u; echo "$HOME"; touch /workspace/vllm/ok && echo ws-ok; '
                     'touch "$(python3 -c "import site; print(site.getsitepackages()[0])")/x" 2>/dev/null || echo sp-denied'],
                    check=True, capture_output=True, text=True, timeout=120,
                )
            finally:
                subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)
        self.assertEqual(probe.stdout.split(), ["1000", "/home/agent", "ws-ok", "sp-denied"])


if __name__ == "__main__":
    unittest.main()
