# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the task distribution report."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR))
import benchctl
import task_distribution

PROJECTS = {
    "schema_version": "ai_infra_bench_projects.v1",
    "projects": {
        "vllm": {"displayName": "vLLM"},
        "pi": {"displayName": "pi"},
        "trl": {"displayName": "TRL"},
    },
}


def task_toml(project, domain=None, gpus=None, layer=None):
    lines = ["[task]", f"keywords = {json.dumps([project, 'topic'])}", "", "[metadata]"]
    if domain is not None:
        lines.append(f"domain = {json.dumps(domain)}")
    if layer is not None:
        lines.append(f"layer = {json.dumps(layer)}")
    lines += ["", "[environment]"]
    if gpus is not None:
        lines.append(f"gpus = {gpus}")
    return "\n".join(lines) + "\n"


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.tasks = root / "tasks"
        self.projects = root / "projects.json"
        self.projects.write_text(json.dumps(PROJECTS))
        fixtures = {
            "vllm-a": task_toml("vllm", "inference", 0, "L5"),
            "vllm-b": task_toml("vllm", "inference", 1, "L1"),
            "vllm-c": task_toml("vllm", "inference", 4),
            "pi-a": task_toml("pi", "agent_harness", 0),
            "trl-a": task_toml("trl", "training", 2, "L4"),
            "missing-fields": task_toml("unregistered"),
            "bad-gpus": task_toml("vllm", "inference", '"two"'),
        }
        for name, text in fixtures.items():
            (self.tasks / name).mkdir(parents=True)
            (self.tasks / name / "task.toml").write_text(text)
        (self.tasks / "not-a-task").mkdir()
        (self.tasks / "broken").mkdir()
        (self.tasks / "broken" / "task.toml").write_text("[task\n")

    def report(self):
        return task_distribution.build_report(self.tasks, self.projects)

    def test_counts_by_project_domain_and_layer(self):
        report = self.report()
        self.assertEqual(report["total"], 8)
        self.assertEqual(
            {key: value["count"] for key, value in report["projects"].items()},
            {"vllm": 4, "unknown": 2, "pi": 1, "trl": 1},
        )
        self.assertEqual(report["projects"]["vllm"]["name"], "vLLM")
        self.assertEqual(report["domains"], {"inference": 4, "unknown": 2, "agent_harness": 1, "training": 1})
        self.assertEqual(report["layers"], {"unclassified": 4, "Harness": 1, "L1": 1, "L4": 1, "L5": 1})

    def test_gpu_counts_and_share(self):
        report = self.report()
        # A missing gpus key means CPU-only (Harbor's default); a non-integer is unknown.
        self.assertEqual(report["gpus"], {"cpu": 3, "unknown": 2, "1": 1, "2": 1, "4": 1})
        self.assertEqual((report["gpu_tasks"], report["cpu_tasks"]), (3, 3))
        self.assertEqual(report["gpu_share_percent"], 37.5)

    def test_unknown_and_missing_fields(self):
        records = {record["task"]: record for record in self.report()["tasks"]}
        self.assertEqual(
            records["missing-fields"],
            {"task": "missing-fields", "project": "unknown", "domain": "unknown", "gpus": 0, "layer": "unclassified"},
        )
        self.assertIsNone(records["bad-gpus"]["gpus"])
        self.assertIn("error", records["broken"])
        self.assertNotIn("not-a-task", records)

    def test_missing_registry_and_empty_tasks_dir(self):
        report = task_distribution.build_report(Path(self.tmp.name) / "none", Path(self.tmp.name) / "none.json")
        self.assertEqual((report["total"], report["gpu_share_percent"], report["projects"]), (0, 0.0, {}))
        self.assertIn("Tasks: 0", task_distribution.render_text(report))

    def test_json_shape(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = task_distribution.main(["--json", "--tasks-dir", str(self.tasks), "--projects", str(self.projects)])
        self.assertEqual(status, 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["schema_version"], "ai_infra_bench_distribution.v1")
        self.assertEqual(
            set(data),
            {"schema_version", "total", "projects", "domains", "gpus", "gpu_tasks", "cpu_tasks",
             "gpu_share_percent", "layers", "tasks"},
        )
        self.assertEqual(len(data["tasks"]), data["total"])
        for record in data["tasks"]:
            self.assertLessEqual({"task", "project", "domain", "gpus", "layer"}, set(record))

    def test_text_output(self):
        output = io.StringIO()
        with redirect_stdout(output):
            task_distribution.main(["--tasks-dir", str(self.tasks), "--projects", str(self.projects)])
        text = output.getvalue()
        for expected in ("Tasks: 8", "By project", "vLLM (vllm)", "By domain", "CPU-only",
                         "4 GPU", "GPU share: 3/8 = 37.5%", "By layer", "unclassified",
                         "Unreadable task configs"):
            self.assertIn(expected, text)

    def test_help_and_benchctl_dispatch(self):
        result = subprocess.run([sys.executable, "-B", str(TOOLS_DIR / "task_distribution.py"), "--help"],
                                capture_output=True, text=True, check=True)
        self.assertIn("--json", result.stdout)
        with patch.object(benchctl.subprocess, "call", return_value=0) as run:
            self.assertEqual(benchctl.main(["distribution", "--json"]), 0)
        run.assert_called_once_with(
            [sys.executable, "-B", str(TOOLS_DIR / "task_distribution.py"), "--json"], cwd=benchctl.REPO_ROOT,
        )

    def test_repository_tasks_are_all_counted(self):
        report = task_distribution.build_report(benchctl.REPO_ROOT / "tasks", benchctl.REPO_ROOT / ".github/projects.json")
        expected = len(list((benchctl.REPO_ROOT / "tasks").glob("*/task.toml")))
        self.assertEqual(report["total"], expected)
        self.assertNotIn("unknown", report["projects"])
        self.assertNotIn("unknown", report["domains"])


if __name__ == "__main__":
    unittest.main()
