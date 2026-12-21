"""local_task_validation.py must route reviewed_replay cases the way CI does.

run_task_validation.sh sends cases marked ``"reviewed_replay": true`` to
``task_ci.py run-reviewed-case`` with the immutable image ID (and
``--override-cpus 4`` on CPU tasks) instead of a Harbor agent run. Before this
fix the local tool sent them through ``prepare-case`` + Harbor, so tasks such
as pi-plan-mode could not be validated locally.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR))
import local_task_validation as ltv  # noqa: E402

IMAGE_ID = "sha256:" + "a" * 64


class BuildReviewedReplayArgsTests(unittest.TestCase):
    def test_cpu_task_matches_ci_invocation(self) -> None:
        cmd = ltv.build_reviewed_replay_args(
            task="pi-plan-mode", image_id=IMAGE_ID, case="oracle", output=Path("/x/out"), gpu_count=0
        )
        self.assertEqual(
            cmd[1:],
            [
                str(ltv.CI),
                "run-reviewed-case",
                "--task",
                "pi-plan-mode",
                "--image",
                IMAGE_ID,
                "--case",
                "oracle",
                "--output",
                "/x/out",
                "--override-cpus",
                "4",
            ],
        )

    def test_gpu_task_has_no_cpu_override(self) -> None:
        cmd = ltv.build_reviewed_replay_args(
            task="t", image_id=IMAGE_ID, case="base", output=Path("/o"), gpu_count=1
        )
        self.assertNotIn("--override-cpus", cmd)

    def test_ci_script_still_uses_same_flags(self) -> None:
        """Guard against CI and the local tool drifting apart."""
        script = (ltv.REPO / ".github/scripts/run_task_validation.sh").read_text()
        self.assertIn(".reviewed_replay // false", script)
        self.assertIn("run-reviewed-case", script)
        self.assertIn("--override-cpus 4", script)
        self.assertIn("docker image inspect --format '{{.Id}}'", script)


class HarborShimTests(unittest.TestCase):
    def test_shim_puts_resolved_harbor_first_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = ltv.harbor_shim_env(
                [sys.executable, "-c", "import sys; print(' '.join(sys.argv[1:]))"],
                Path(tmp) / "bin",
                base_env={"PATH": "/usr/bin:/bin"},
            )
            out = subprocess.run(
                ["harbor", "run", "--path", "a b"], env=env, check=True, text=True, capture_output=True
            ).stdout
        self.assertEqual(out.strip(), "run --path a b")
        self.assertTrue(env["PATH"].endswith("/usr/bin:/bin"))


class MainRoutingTests(unittest.TestCase):
    """Run main() with every external process mocked and record what it launches."""

    def run_main(self, cases: list[dict], wanted: list[str] | None = None, replay_rc: int = 0):
        calls: list[list[str]] = []

        def fake_ci(*args: str) -> str:
            if args[0] == "cases":
                return json.dumps(cases)
            if args[0] == "prepare-case":
                return "oracle-agent"
            return ""

        def fake_run(cmd, *a, **kw):
            calls.append(list(cmd))
            if cmd[:3] == ["docker", "image", "inspect"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=IMAGE_ID + "\n", stderr="")
            if "run-reviewed-case" in cmd:
                return subprocess.CompletedProcess(cmd, replay_rc, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as scratch, patch.object(ltv, "SCRATCH", Path(scratch)), patch.object(
            ltv, "ci", side_effect=fake_ci
        ), patch.object(ltv.subprocess, "run", side_effect=fake_run), patch.object(
            ltv, "task_gpu_count", return_value=0
        ), patch(
            "sys.stdout"
        ):
            rc = ltv.main(["--harbor-bin", "ai-infra-test-harbor", "pi-plan-mode", "img:local", *(wanted or [])])
            shim = Path(scratch) / "bin" / "harbor"
            self.shim_text = shim.read_text() if shim.exists() else ""
        return rc, calls

    def test_reviewed_cases_bypass_harbor(self) -> None:
        cases = [
            {"name": "base", "expected_reward": 0, "reviewed_replay": True},
            {"name": "oracle", "expected_reward": 1, "reviewed_replay": True},
        ]
        rc, calls = self.run_main(cases)
        self.assertEqual(rc, 0)
        self.assertFalse([c for c in calls if c and c[0] == "ai-infra-test-harbor"], calls)
        replays = [c for c in calls if "run-reviewed-case" in c]
        self.assertEqual(len(replays), 2)
        self.assertIn("ai-infra-test-harbor", self.shim_text)
        for cmd in replays:
            self.assertEqual(cmd[cmd.index("--image") + 1], IMAGE_ID)
            self.assertIn("--override-cpus", cmd)

    def test_replay_failure_is_reported_as_mismatch(self) -> None:
        cases = [{"name": "oracle", "expected_reward": 1, "reviewed_replay": True}]
        rc, _ = self.run_main(cases, replay_rc=1)
        self.assertEqual(rc, 1)

    def test_normal_cases_still_use_harbor(self) -> None:
        cases = [{"name": "oracle", "expected_reward": 1}]
        rc, calls = self.run_main(cases)
        self.assertEqual(rc, 0)
        self.assertTrue([c for c in calls if c and c[0] == "ai-infra-test-harbor"], calls)
        self.assertFalse([c for c in calls if "run-reviewed-case" in c])

    def test_unknown_case_name_is_rejected(self) -> None:
        rc, calls = self.run_main([{"name": "oracle", "expected_reward": 1}], wanted=["nope"])
        self.assertEqual(rc, 2)
        self.assertFalse([c for c in calls if c and c[0] == "ai-infra-test-harbor"])


class RealManifestTests(unittest.TestCase):
    def test_pi_plan_mode_cases_are_marked_reviewed(self) -> None:
        out = subprocess.run(
            [sys.executable, str(ltv.CI), "cases", "--task", "pi-plan-mode"],
            cwd=ltv.REPO,
            check=True,
            text=True,
            capture_output=True,
        ).stdout
        cases = json.loads(out)
        self.assertTrue(cases)
        self.assertTrue(all(c.get("reviewed_replay") is True for c in cases))


if __name__ == "__main__":
    unittest.main()
