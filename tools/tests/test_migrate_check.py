# SPDX-License-Identifier: Apache-2.0
"""Tests for the per-task hardening audit."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))
import migrate_check

HARDENED = "mcp-streamable-http-session-recovery"
LEGACY_ROOT = sorted(migrate_check.task_ci.LEGACY_ROOT_AGENT_TASKS)[0]  # a task CI still allows to run as root


def rules(report):
    return {item["name"]: item["ok"] for item in report["rules"]}


class MigrateCheckTests(unittest.TestCase):
    def copy_task(self, slug):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        target = root / slug
        shutil.copytree(REPO_ROOT / "tasks" / slug, target)
        return target

    def write_tests(self, task_dir, script):
        tests = task_dir / "tests"
        shutil.rmtree(tests)
        tests.mkdir()
        (tests / "test.sh").write_text(script)

    def test_fully_hardened_task_passes_every_rule(self):
        report = migrate_check.audit(REPO_ROOT / "tasks" / HARDENED)
        self.assertTrue(report["ok"], report)

    def test_legacy_root_task_is_flagged_even_though_ci_allows_it(self):
        report = migrate_check.audit(REPO_ROOT / "tasks" / LEGACY_ROOT)
        self.assertTrue(rules(report)["contract"])
        self.assertFalse(rules(report)["non_root_agent"])
        detail = next(item["detail"] for item in report["rules"] if item["name"] == "non_root_agent")
        self.assertIn("legacy allowlist", detail)

    def test_reward_rules_track_verifier_idioms(self):
        task = self.copy_task(HARDENED)
        self.write_tests(task, "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
        result = rules(migrate_check.audit(task))
        for name in ("clears_reward_files", "writes_reward_json", "atomic_reward_write", "agent_process_cleanup"):
            self.assertFalse(result[name], name)

        self.write_tests(task, "\n".join([
            "rm -f /logs/verifier/{reward.txt,reward.json}",
            "pkill -KILL -u agent || true",
            "printf '{\"reward\": 1}' > /tmp/r.json",
            "mv -f /tmp/r.json /logs/verifier/reward.json",
            'echo \'{"reward": 1}\' > /logs/verifier/reward.json',
        ]) + "\n")
        result = rules(migrate_check.audit(task))
        for name in ("clears_reward_files", "writes_reward_json", "atomic_reward_write", "agent_process_cleanup"):
            self.assertTrue(result[name], name)

    def test_false_positive_idioms_do_not_count(self):
        task = self.copy_task(HARDENED)
        self.write_tests(task, "\n".join([
            'name = model.replace("/", "_")',             # str.replace is not a rename
            'os.rename(fixture_a, fixture_b)',            # fixture rename, not the reward
            'mv -f "$report" /logs/verifier/verification.json',
            'os.kill(child.pid, signal.SIGKILL)',         # one test child, not the agent user
            'open("/logs/verifier/reward.txt", "w").write("1")',
        ]) + "\n")
        result = rules(migrate_check.audit(task))
        self.assertFalse(result["atomic_reward_write"])
        self.assertFalse(result["agent_process_cleanup"])

    def test_cli_json_and_exit_codes(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = migrate_check.main([HARDENED, "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["schema_version"], "ai_infra_bench_migrate_check.v1")
        self.assertEqual([task["task"] for task in payload["tasks"]], [HARDENED])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(migrate_check.main([LEGACY_ROOT]), 1)

    def test_accepts_task_directory_path(self):
        task = self.copy_task(HARDENED)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(migrate_check.main([str(task)]), 0)

    def test_rejects_missing_or_ambiguous_targets(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            migrate_check.main([])
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            migrate_check.main(["--all", HARDENED])
        with redirect_stdout(io.StringIO()), io.StringIO() as err, self.assertRaises(SystemExit):
            sys.stderr, saved = err, sys.stderr
            try:
                migrate_check.main(["no-such-task"])
            finally:
                sys.stderr = saved


if __name__ == "__main__":
    unittest.main()
