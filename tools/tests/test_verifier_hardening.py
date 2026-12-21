# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared verifier hardening (#128, #134, #141).

The process-termination tests need Linux, root and `unshare`; they run inside a
private PID namespace so they can never signal processes outside the test.
CI runs this module once unprivileged and once with sudo.
"""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))
import harden_verifiers  # noqa: E402

HELPER = harden_verifiers.CANONICAL_HELPER
HAS_PROC = Path("/proc/self/stat").is_file()
BASH = shutil.which("bash")


def _can_unshare() -> bool:
    if not HAS_PROC or os.geteuid() != 0 or not shutil.which("unshare") or not shutil.which("setpriv"):
        return False
    probe = subprocess.run(["unshare", "--pid", "--fork", "--mount-proc", "true"], capture_output=True)
    return probe.returncode == 0


CAN_UNSHARE = _can_unshare()


def run_helper(script: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [BASH, "-c", f'set -uo pipefail\nsource "{HELPER}"\n{script}'],
        capture_output=True, text=True, timeout=60, **kwargs,
    )


class GeneratorTests(unittest.TestCase):
    def test_repository_verifiers_are_in_sync(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(harden_verifiers.main(["--all", "--check"]), 0)

    def test_wrapper_rejects_unsafe_agent_users(self):
        for user in ("", "a b", "x'y", "$(id)", "a\\b"):
            with self.assertRaises(ValueError):
                harden_verifiers.render_wrapper(user)
        self.assertIn("verifier_hardening_main 'agent' /logs/verifier", harden_verifiers.render_wrapper("agent"))

    def test_apply_wraps_then_refreshes_and_check_detects_drift(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        task = root / sorted(harden_verifiers.task_ci.LEGACY_ROOT_AGENT_TASKS)[0]
        shutil.copytree(REPO_ROOT / "tasks" / task.name, task)
        tests = task / "tests"
        # Undo the wrapping to simulate a task that predates it.
        original = (tests / "grade.sh").read_text()
        (tests / "grade.sh").rename(tests / "test.sh")
        (tests / harden_verifiers.HELPER_NAME).unlink()
        self.assertTrue(harden_verifiers.check_task(task))

        self.assertEqual(harden_verifiers.apply_task(task), "wrapped")
        self.assertEqual((tests / "grade.sh").read_text(), original)
        self.assertEqual(harden_verifiers.check_task(task), [])
        self.assertTrue(os.stat(tests / "test.sh").st_mode & stat.S_IXUSR)
        self.assertIn("'root'", (tests / "test.sh").read_text())

        self.assertEqual(harden_verifiers.apply_task(task), "refreshed")
        self.assertEqual((tests / "grade.sh").read_text(), original)

        with (tests / harden_verifiers.HELPER_NAME).open("a") as handle:
            handle.write("# drift\n")
        self.assertTrue(any("differs" in p for p in harden_verifiers.check_task(task)))

    def test_natively_hardened_tasks_are_left_alone(self):
        task = REPO_ROOT / "tasks" / "mcp-streamable-http-session-recovery"
        self.assertFalse(harden_verifiers.is_wrapped(task / "tests"))
        self.assertTrue(harden_verifiers.natively_hardened(task / "tests"))
        self.assertEqual(harden_verifiers.check_task(task), [])


@unittest.skipUnless(BASH and HAS_PROC, "needs bash and /proc (Linux)")
class RewardFileTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.logs = self.dir / "logs"
        self.logs.mkdir()

    def test_sanitize_removes_every_kind_of_planted_reward(self):
        outside = self.dir / "outside.txt"
        outside.write_text("keep\n")
        (self.logs / "reward.json").mkdir()
        (self.logs / "reward.json" / "nested").write_text("1")
        (self.logs / "reward.txt").symlink_to(outside)
        result = run_helper(f'sanitize_verifier_log_dir "{self.logs}"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(os.listdir(self.logs)), [])
        self.assertEqual(outside.read_text(), "keep\n")

        os.mkfifo(self.logs / "reward.txt")
        self.assertEqual(run_helper(f'sanitize_verifier_log_dir "{self.logs}"').returncode, 0)
        self.assertFalse(os.path.lexists(self.logs / "reward.txt"))

    def test_publish_derives_json_and_replaces_files(self):
        reward_txt = self.logs / "reward.txt"
        reward_txt.write_text("1\n")
        reward_txt.chmod(0o666)
        before = reward_txt.stat().st_ino
        result = run_helper(f'publish_rewards_atomic "{self.logs}"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(reward_txt.read_text(), "1\n")
        self.assertNotEqual(reward_txt.stat().st_ino, before)
        self.assertEqual((self.logs / "reward.json").read_text(), '{"reward": 1}\n')
        for name in ("reward.txt", "reward.json"):
            mode = stat.S_IMODE((self.logs / name).stat().st_mode)
            self.assertEqual(mode, 0o644, name)
        self.assertEqual([p for p in os.listdir(self.logs) if p.startswith(".reward.")], [])

    def test_publish_keeps_verifier_json_and_rejects_bad_text(self):
        (self.logs / "reward.txt").write_text("0")
        (self.logs / "reward.json").write_text('{"reward": 0, "pytest_exit_code": 1}\n')
        self.assertEqual(run_helper(f'publish_rewards_atomic "{self.logs}"').returncode, 0)
        self.assertEqual((self.logs / "reward.json").read_text(), '{"reward": 0, "pytest_exit_code": 1}\n')

        (self.logs / "reward.json").unlink()
        for bad in ("yes\n", "01\n", "1; rm -rf /\n", ""):
            (self.logs / "reward.txt").write_text(bad)
            self.assertEqual(run_helper(f'publish_rewards_atomic "{self.logs}"').returncode, 0)
            self.assertFalse((self.logs / "reward.json").exists(), bad)

    def test_publish_discards_symlinked_rewards(self):
        outside = self.dir / "outside.json"
        outside.write_text('{"reward": 1}\n')
        (self.logs / "reward.json").symlink_to(outside)
        (self.logs / "reward.txt").write_text("0\n")
        self.assertEqual(run_helper(f'publish_rewards_atomic "{self.logs}"').returncode, 0)
        self.assertFalse((self.logs / "reward.json").is_symlink())
        self.assertEqual((self.logs / "reward.json").read_text(), '{"reward": 0}\n')
        self.assertEqual(outside.read_text(), '{"reward": 1}\n')

    def test_main_grades_without_stale_rewards_and_keeps_exit_code(self):
        (self.logs / "reward.json").write_text('{"reward": 1}\n')
        grade = self.dir / "grade.sh"
        grade.write_text(textwrap.dedent(f"""\
            test ! -e "{self.logs}/reward.json" || exit 9
            echo "args:$*"
            echo 0 > "{self.logs}/reward.txt"
            exit 3
            """))
        # Pick an existing non-root user so no processes are at risk.
        user = "nobody" if subprocess.run(["id", "-u", "nobody"], capture_output=True).returncode == 0 else "65534"
        own = str(os.geteuid())
        if own not in ("0", "65534"):
            user = own  # cannot signal another uid unprivileged; target ourselves is protected
        result = run_helper(f'verifier_hardening_main "{user}" "{self.logs}" "{grade}" a b')
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("args:a b", result.stdout)
        self.assertEqual((self.logs / "reward.json").read_text(), '{"reward": 0}\n')


SCENARIO = r"""
set -u
source "$HELPER"
pids_alive() { for p in "$@"; do if kill -0 "$p" 2>/dev/null && [ "$(awk '{print $3}' /proc/$p/stat)" != Z ]; then echo "$p"; fi; done; }
sleep infinity & keepalive=$!
sleep 0.2
setpriv --reuid 4242 --regid 4242 --clear-groups sleep 300 & agent_child=$!
setpriv --reuid 4242 --regid 4242 --clear-groups bash -c 'setsid sleep 301 >/dev/null 2>&1 < /dev/null & echo $! > /tmp/orphan' &
wait $!
orphan=$(cat /tmp/orphan)
setsid sleep 302 >/dev/null 2>&1 < /dev/null & bystander=$!
sleep 0.3
# Run the helper like Harbor does: in its own process, output piped to a sibling.
( bash -c 'source "$HELPER"; terminate_agent_processes "$1"; echo "rc=$?"' _ "$MODE_USER" | cat > /tmp/out )
echo "out=$(tr '\n' ' ' < /tmp/out)"
echo "alive=$(pids_alive $keepalive $agent_child $orphan $bystander | tr '\n' ' ')"
echo "ids keepalive=$keepalive agent=$agent_child orphan=$orphan bystander=$bystander"
"""


@unittest.skipUnless(CAN_UNSHARE, "needs Linux root with unshare and setpriv")
class TerminateTests(unittest.TestCase):
    def run_scenario(self, user: str) -> dict:
        env = dict(os.environ, HELPER=str(HELPER), MODE_USER=user)
        result = subprocess.run(
            ["unshare", "--pid", "--fork", "--mount-proc", BASH, "-c", SCENARIO],
            capture_output=True, text=True, timeout=120, env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line and not line.startswith("ids "))
        ids = dict(item.split("=") for item in next(l for l in result.stdout.splitlines() if l.startswith("ids "))[4:].split())
        alive = set(lines["alive"].split())
        return {"out": lines["out"], "alive": {name for name, pid in ids.items() if pid in alive}}

    def test_uid_mode_kills_agent_processes_only(self):
        result = self.run_scenario("4242")
        self.assertIn("rc=0", result["out"])
        self.assertEqual(result["alive"], {"keepalive", "bystander"})

    def test_root_agent_mode_kills_everything_outside_the_verifier(self):
        result = self.run_scenario("root")
        # The helper's output reached the sibling `cat`, so it survived too.
        self.assertIn("rc=0", result["out"])
        self.assertEqual(result["alive"], {"keepalive"})

    def test_unknown_agent_user_is_a_no_op(self):
        result = self.run_scenario("no-such-user-xyz")
        self.assertIn("rc=0", result["out"])
        self.assertEqual(result["alive"], {"keepalive", "agent", "orphan", "bystander"})


if __name__ == "__main__":
    unittest.main()
