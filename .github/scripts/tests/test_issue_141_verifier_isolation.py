"""Regression tests for #141: new tasks must use isolated verifier grading.

`task_ci.py validate` now rejects new tasks whose verifier does not visibly
(1) publish both reward.txt and reward.json, (2) atomically, (3) with mode 0644,
and (4) run candidate code as an unprivileged user. Tasks already on main that
predate the contract are grandfathered in LEGACY_VERIFIER_ISOLATION_TASKS, which
may only shrink. Non-root agents (#140) and the shared verifier wrapper
(#128/#134, tools/harden_verifiers.py --check) are enforced by their own checks.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from normalize_task_configs import normalize_config
from sync_collect_hooks import updated_config
import task_ci

COMPLIANT_PY = """
from verifier_lib import run_unprivileged_observation_worker, write_reward_atomic
result = run_unprivileged_observation_worker(worker, snapshot, payload)
write_reward_atomic(Path("/logs/verifier/reward.txt"), int(result["passed"]))
"""
COMPLIANT_SH = """#!/bin/bash
setpriv --reuid=65534 --regid=65534 --clear-groups python3 -I /tmp/worker.py
tmp=$(mktemp /logs/verifier/.reward.XXXX); printf '1\\n' > "$tmp"; chmod 0644 "$tmp"
mv -f "$tmp" /logs/verifier/reward.txt
printf '{"reward": 1}\\n' > "$tmp.json"; chmod 0644 "$tmp.json"; mv -f "$tmp.json" /logs/verifier/reward.json
"""


def _tests_dir(root: Path, **files: str) -> Path:
    tests = root / "tests"
    tests.mkdir()
    for name, content in files.items():
        (tests / name).write_text(content)
    return tests


def _clone_as_new(source: str, dest: Path, slug: str) -> Path:
    target = dest / slug
    shutil.copytree(ROOT / "tasks" / source, target, ignore=shutil.ignore_patterns("__pycache__"))
    toml = target / "task.toml"
    text = toml.read_text().replace(f'name = "ai-infra-bench/{source}"', f'name = "ai-infra-bench/{slug}"', 1)
    toml.write_text(updated_config(normalize_config(text)))
    return target


class IsolationRuleTests(unittest.TestCase):
    def test_verifier_lib_based_verifier_is_compliant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tests = _tests_dir(Path(tmp), **{"grade.py": COMPLIANT_PY})
            self.assertEqual(task_ci.verifier_isolation_violations(tests), [])

    def test_shell_verifier_is_compliant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tests = _tests_dir(Path(tmp), **{"test.sh": COMPLIANT_SH})
            self.assertEqual(task_ci.verifier_isolation_violations(tests), [])

    def test_plain_root_reward_write_reports_every_gap(self) -> None:
        script = (
            "#!/bin/bash\n"
            "python3 /tests/run_candidate.py\n"
            "printf '%s\\n' \"$reward\" > /logs/verifier/reward.txt\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tests = _tests_dir(Path(tmp), **{"test.sh": script})
            missing = task_ci.verifier_isolation_violations(tests)
        self.assertEqual(len(missing), len(task_ci.VERIFIER_ISOLATION_RULES))

    def test_each_rule_is_checked_independently(self) -> None:
        drops = {
            "dual-reward": ("reward.json", "reward-file"),
            "atomic-reward": ("mv -f", "cp"),
            "reward-mode": ("chmod 0644", "chmod 0600"),
            "unprivileged-candidate": ("setpriv --reuid=65534 --regid=65534 --clear-groups ", ""),
        }
        messages = {key: message for key, _, message in task_ci.VERIFIER_ISOLATION_RULES}
        for key, (old, new) in drops.items():
            with self.subTest(rule=key), tempfile.TemporaryDirectory() as tmp:
                tests = _tests_dir(Path(tmp), **{"test.sh": COMPLIANT_SH.replace(old, new)})
                self.assertEqual(task_ci.verifier_isolation_violations(tests), [messages[key]])

    def test_scans_nested_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tests = _tests_dir(Path(tmp), **{"test.sh": "#!/bin/bash\npython3 /tests/lib/grade.py\n"})
            (tests / "lib").mkdir()
            (tests / "lib" / "grade.py").write_text(COMPLIANT_PY)
            self.assertEqual(task_ci.verifier_isolation_violations(tests), [])


class RepositoryPolicyTests(unittest.TestCase):
    def test_grandfathered_tasks_exist_and_still_violate(self) -> None:
        for slug in sorted(task_ci.LEGACY_VERIFIER_ISOLATION_TASKS):
            with self.subTest(task=slug):
                tests = ROOT / "tasks" / slug / "tests"
                self.assertTrue(tests.is_dir())
                self.assertTrue(task_ci.verifier_isolation_violations(tests))

    def test_every_other_task_on_main_is_compliant(self) -> None:
        compliant = [
            task_dir for task_dir in sorted((ROOT / "tasks").glob("*/"))
            if task_dir.name not in task_ci.LEGACY_VERIFIER_ISOLATION_TASKS
        ]
        self.assertTrue(compliant)
        for task_dir in compliant:
            with self.subTest(task=task_dir.name):
                self.assertEqual(task_ci.verifier_isolation_violations(task_dir / "tests"), [])

    def test_new_task_copied_from_a_grandfathered_verifier_is_rejected(self) -> None:
        legacy = "vllm-asr-chunk-spacing"
        self.assertIn(legacy, task_ci.LEGACY_VERIFIER_ISOLATION_TASKS)
        with tempfile.TemporaryDirectory() as tmp:
            task_ci.validate_task(_clone_as_new(legacy, Path(tmp) / "a", legacy))
            new_task = _clone_as_new(legacy, Path(tmp) / "b", "vllm-new-isolation-example")
            with self.assertRaisesRegex(task_ci.ContractError, "#141"):
                task_ci.validate_task(new_task)

    def test_new_task_with_an_isolated_verifier_is_accepted(self) -> None:
        source = "trl-chunked-loss-precision"
        self.assertNotIn(source, task_ci.LEGACY_VERIFIER_ISOLATION_TASKS)
        with tempfile.TemporaryDirectory() as tmp:
            task_ci.validate_task(_clone_as_new(source, Path(tmp), "trl-new-isolation-example"))

    def test_fixed_grandfathered_task_must_leave_the_list(self) -> None:
        legacy = "vllm-asr-chunk-spacing"
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _clone_as_new(legacy, Path(tmp), legacy)
            (task_dir / "tests" / "isolated_publish.sh").write_text(COMPLIANT_SH)
            with self.assertRaisesRegex(task_ci.ContractError, "remove it from LEGACY_VERIFIER_ISOLATION_TASKS"):
                task_ci.validate_task(task_dir)


if __name__ == "__main__":
    unittest.main()
