"""Regression tests: no task image may put agent-writable directories on PATH.

Harbor runs root commands in the task container with the image-wide
environment (the verifier's `bash -c ...` and its `chmod +x` of tests/test.sh,
neither of which receives [verifier].env). vllm-runner-v2-selection used to
put the agent-owned /workspace/repo/.venv/bin first on PATH, so an agent could
plant `bash`/`id`/`mktemp` there and have them run as root. The image now keeps
root on the system PATH and gives non-root shells the venv through a root-owned
hook. The Docker test rebuilds that hook from the real Dockerfile and runs when
AI_INFRA_DOCKER_TESTS=1.
"""

from __future__ import annotations

import hashlib
import json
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

RUNNER_V2 = ROOT / "tasks/vllm-runner-v2-selection/environment/Dockerfile"


class ImagePathRuleTests(unittest.TestCase):
    def test_flags_agent_owned_venv_first_on_path(self) -> None:
        dockerfile = (
            "FROM scratch\n"
            "ENV PATH=/workspace/repo/.venv/bin:/usr/local/go/bin:${PATH} \\\n"
            "    VIRTUAL_ENV=/workspace/repo/.venv\n"
        )
        self.assertEqual(
            task_ci.image_path_violations(dockerfile),
            ["PATH entry /workspace/repo/.venv/bin is in an agent-writable tree"],
        )

    def test_flags_every_agent_writable_prefix_and_relative_entries(self) -> None:
        for entry in ("/home/agent/bin", "/tmp/x", "/app/bin", "/logs", "/workspace"):
            with self.subTest(entry=entry):
                self.assertTrue(task_ci.image_path_violations(f"ENV PATH={entry}:$PATH\n"))
        for entry in ("bin", ".", ""):
            with self.subTest(entry=entry):
                self.assertTrue(task_ci.image_path_violations(f"ENV PATH=/usr/bin:{entry}\n"))

    def test_legacy_form_quotes_comments_and_continuations(self) -> None:
        dockerfile = (
            "FROM scratch\n"
            "ENV A=1 \\\n"
            "# a comment inside the continuation\n"
            '    PATH="/home/agent/.local/bin:/usr/bin" \\\n'
            "    B=2\n"
            "ENV PATH /workspace/tools:$PATH\n"
            "RUN echo PATH=/workspace/not-an-env\n"
        )
        self.assertEqual(
            task_ci.image_path_violations(dockerfile),
            [
                "PATH entry /home/agent/.local/bin is in an agent-writable tree",
                "PATH entry /workspace/tools is in an agent-writable tree",
            ],
        )

    def test_allows_root_owned_tool_directories(self) -> None:
        dockerfile = (
            "ENV PATH=/opt/venv/bin:/root/.cargo/bin:/usr/local/go/bin:${PATH}\n"
            "ENV PYTHONPATH=/workspace/repo VIRTUAL_ENV=/workspace/repo/.venv\n"
        )
        self.assertEqual(task_ci.image_path_violations(dockerfile), [])

    def test_every_task_image_passes(self) -> None:
        for dockerfile in sorted((ROOT / "tasks").glob("*/environment/Dockerfile")):
            with self.subTest(task=dockerfile.parents[1].name):
                self.assertEqual(task_ci.image_path_violations(dockerfile.read_text()), [])

    def test_validate_rejects_a_task_that_reintroduces_the_venv_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp) / "vllm-runner-v2-selection"
            shutil.copytree(RUNNER_V2.parents[1], task, ignore=shutil.ignore_patterns("__pycache__"))
            dockerfile = task / "environment/Dockerfile"
            dockerfile.write_text(
                dockerfile.read_text().replace(
                    "ENV PATH=/usr/local/go/bin:${PATH}",
                    "ENV PATH=/workspace/repo/.venv/bin:/usr/local/go/bin:${PATH}",
                )
            )
            # Keep the image record consistent so only the PATH rule can fail.
            manifest_path = task / "environment/image-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"]["Dockerfile"] = hashlib.sha256(dockerfile.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            with self.assertRaisesRegex(task_ci.ContractError, "agent-writable"):
                task_ci.validate_task(task)


def _probe_dockerfile() -> str:
    """A small image with the runner-v2 layout plus the real hook and ENV block."""
    text = RUNNER_V2.read_text()
    hook = re.search(r"(# The agent owns /workspace/repo/\.venv.*?)\nENV PATH=", text, re.DOTALL).group(1)
    env = re.search(r"(ENV PATH=/usr/local/go/bin.*?TRANSFORMERS_OFFLINE=1)", text, re.DOTALL).group(1)
    return (
        "FROM debian:bookworm-slim\n"
        "RUN useradd --create-home --shell /bin/bash agent \\\n"
        " && mkdir -p /workspace/repo/.venv/bin /usr/local/go/bin \\\n"
        " && printf '#!/bin/sh\\necho venv\\n' > /workspace/repo/.venv/bin/python \\\n"
        " && chmod +x /workspace/repo/.venv/bin/python && chown -R agent:agent /workspace\n"
        f"{hook}\n{env}\n"
        "USER agent\nWORKDIR /workspace/repo\nCMD [\"sleep\", \"infinity\"]\n"
    )


PLANT = (
    'for n in bash chmod id mktemp env; do '
    'printf "#!/bin/sh\\ntouch /tmp/hijacked-$n\\nexec /usr/bin/$n \\"\\$@\\" 2>/dev/null || exec /bin/$n \\"\\$@\\"\\n" '
    '> /workspace/repo/.venv/bin/$n; chmod +x /workspace/repo/.venv/bin/$n; done'
)


@unittest.skipUnless(
    os.environ.get("AI_INFRA_DOCKER_TESTS") == "1" and shutil.which("docker"),
    "set AI_INFRA_DOCKER_TESTS=1 to probe the PATH hook in a real container",
)
class DockerPathHookTests(unittest.TestCase):
    def test_root_commands_ignore_planted_venv_binaries_and_agent_keeps_venv(self) -> None:
        tag = f"aib-image-path-test:{os.getpid()}"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "Dockerfile").write_text(_probe_dockerfile())
            subprocess.run(["docker", "build", "-q", "-t", tag, tmp], check=True, capture_output=True, timeout=600)
        container = ""
        try:
            container = subprocess.run(
                ["docker", "run", "-d", tag], check=True, capture_output=True, text=True,
            ).stdout.strip()

            def run(user: str, *argv: str) -> str:
                return subprocess.run(
                    ["docker", "exec", "-u", user, container, *argv],
                    check=True, capture_output=True, text=True, timeout=120,
                ).stdout.strip()

            run("agent", "/bin/sh", "-c", PLANT)
            # Exactly how Harbor starts root commands: a bare `bash -c` with the image env.
            run("root", "bash", "-c", "chmod +x /etc/hostname; id -u >/dev/null; mktemp >/dev/null; env >/dev/null")
            self.assertEqual(run("root", "/bin/sh", "-c", "ls /tmp | grep '^hijacked-' || true"), "")
            self.assertNotIn("/workspace", run("root", "bash", "-c", "echo $PATH"))
            venv_python = "/workspace/repo/.venv/bin/python"
            self.assertEqual(run("agent", "bash", "-c", "command -v python"), venv_python)
            self.assertEqual(run("agent", "bash", "-lc", "command -v python"), venv_python)
        finally:
            if container:
                subprocess.run(["docker", "rm", "-f", container], capture_output=True)
            subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)


if __name__ == "__main__":
    unittest.main()
