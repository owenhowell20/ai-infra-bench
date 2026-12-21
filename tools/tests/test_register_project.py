# SPDX-License-Identifier: Apache-2.0
"""Tests for registering upstream projects in projects.json and NOTICE."""

from contextlib import redirect_stderr, redirect_stdout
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
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
import register_project
import task_ci

LLAMA = ("llama-cpp", "ggml-org/llama.cpp", "llama.cpp", "inference", "MIT")


class RegisterProjectTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / ".github").mkdir()
        shutil.copy(REPO_ROOT / ".github" / "projects.json", self.root / ".github" / "projects.json")
        shutil.copy(REPO_ROOT / "NOTICE", self.root / "NOTICE")

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = register_project.main(["--repo-root", str(self.root), *args])
        return code, out.getvalue(), err.getvalue()

    def test_constants_match_task_ci(self):
        self.assertEqual(register_project.TASK_DOMAINS, task_ci.TASK_DOMAINS)

    def test_repository_registry_and_notice_agree(self):
        self.assertEqual(register_project.check(REPO_ROOT), [])

    def test_add_writes_registry_entry_and_notice_line(self):
        code, _, err = self.run_cli("add", LLAMA[0], "--repository", LLAMA[1], "--display-name", LLAMA[2],
                                    "--domain", LLAMA[3], "--license", LLAMA[4])
        self.assertEqual(code, 0, err)
        registry = json.loads((self.root / ".github" / "projects.json").read_text())
        self.assertEqual(registry["projects"]["llama-cpp"], {
            "repository": "ggml-org/llama.cpp", "displayName": "llama.cpp",
            "defaultDomain": "inference", "license": "MIT",
        })
        # Existing entries keep their order; the new one is appended.
        self.assertEqual(list(registry["projects"])[-1], "llama-cpp")
        notice = (self.root / "NOTICE").read_text()
        self.assertIn("- llama.cpp (`https://github.com/ggml-org/llama.cpp`) — MIT License\n", notice)
        # The new line stays inside the upstream project list, before the closing paragraph.
        self.assertLess(notice.index("llama.cpp"), notice.index("Each task pins"))
        self.assertEqual(register_project.check(self.root), [])

    def test_output_round_trips_through_task_ci_loader_rules(self):
        register_project.register(self.root, *LLAMA)
        text = (self.root / ".github" / "projects.json").read_text()
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n", text)

    def test_dry_run_changes_nothing(self):
        before = ((self.root / ".github" / "projects.json").read_text(), (self.root / "NOTICE").read_text())
        code, out, _ = self.run_cli("add", *LLAMA[:1], "--repository", LLAMA[1], "--display-name", LLAMA[2],
                                    "--domain", LLAMA[3], "--license", LLAMA[4], "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn('"llama-cpp"', out)
        after = ((self.root / ".github" / "projects.json").read_text(), (self.root / "NOTICE").read_text())
        self.assertEqual(before, after)

    def test_rejects_duplicates_and_bad_input(self):
        cases = [
            ("vllm", "someone/else", "X", "inference", "MIT"),            # keyword taken
            ("vllm-fork", "VLLM-Project/vLLM", "X", "inference", "MIT"),  # repository taken
            ("Llama_CPP", "ggml-org/llama.cpp", "X", "inference", "MIT"),
            ("llama-cpp", "llama.cpp", "X", "inference", "MIT"),
            ("llama-cpp", "ggml-org/llama.cpp", "  ", "inference", "MIT"),
            ("llama-cpp", "ggml-org/llama.cpp", "X", "serving", "MIT"),
            ("llama-cpp", "ggml-org/llama.cpp", "X", "inference", "MIT License"),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(register_project.RegistrationError):
                register_project.register(self.root, *case, dry_run=True)

    def test_check_reports_projects_missing_from_notice(self):
        notice = self.root / "NOTICE"
        notice.write_text(notice.read_text().replace("`https://github.com/huggingface/trl`", "`elsewhere`"))
        code, _, err = self.run_cli("check")
        self.assertEqual(code, 1)
        self.assertIn("FAIL trl", err)

    def test_existing_notice_line_is_not_duplicated(self):
        notice = self.root / "NOTICE"
        notice.write_text(notice.read_text().replace(
            "- TRL (", "- llama.cpp (`https://github.com/ggml-org/llama.cpp`) — MIT License\n- TRL ("))
        register_project.register(self.root, *LLAMA)
        self.assertEqual(notice.read_text().count("ggml-org/llama.cpp"), 1)


if __name__ == "__main__":
    unittest.main()
