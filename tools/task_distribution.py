#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Report how benchmark tasks are distributed by project, domain, GPUs, and layer.

Reads every tasks/*/task.toml and .github/projects.json. The project is the
first [task].keywords entry, the domain is [metadata].domain, the GPU count is
[environment].gpus, and the layer is the optional [metadata].layer (L1-L5).
Tasks without a layer are reported as "Harness" when their domain is
agent_harness and as "unclassified" otherwise.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "ai_infra_bench_distribution.v1"
UNKNOWN = "unknown"
UNCLASSIFIED = "unclassified"
HARNESS = "Harness"


def load_projects(path: Path) -> dict[str, str]:
    """Map project keyword to display name; a missing or bad registry yields {}."""
    try:
        projects = json.loads(path.read_text()).get("projects", {})
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(projects, dict):
        return {}
    return {
        key: value.get("displayName", key) if isinstance(value, dict) else key
        for key, value in projects.items()
    }


def _table(config: dict, name: str) -> dict:
    value = config.get(name)
    return value if isinstance(value, dict) else {}


def task_record(path: Path, known_projects: dict[str, str]) -> dict:
    record = {"task": path.parent.name}
    try:
        config = tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return record | {"project": UNKNOWN, "domain": UNKNOWN, "gpus": None,
                         "layer": UNCLASSIFIED, "error": str(exc)}
    keywords = _table(config, "task").get("keywords")
    first = keywords[0] if isinstance(keywords, list) and keywords else None
    project = first if isinstance(first, str) and first in known_projects else UNKNOWN
    metadata = _table(config, "metadata")
    domain = metadata.get("domain")
    domain = domain if isinstance(domain, str) and domain else UNKNOWN
    gpus = _table(config, "environment").get("gpus", 0)
    gpus = gpus if type(gpus) is int and gpus >= 0 else None
    layer = metadata.get("layer")
    if not (isinstance(layer, str) and layer):
        layer = HARNESS if domain == "agent_harness" else UNCLASSIFIED
    return record | {"project": project, "domain": domain, "gpus": gpus, "layer": layer}


def _counts(counter: Counter) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], str(item[0]))))


def build_report(tasks_dir: Path, projects_path: Path) -> dict:
    known = load_projects(projects_path)
    paths = sorted(tasks_dir.glob("*/task.toml")) if tasks_dir.is_dir() else []
    records = [task_record(path, known) for path in paths]
    total = len(records)
    gpu_tasks = sum(1 for record in records if record["gpus"])
    gpu_counts = Counter(
        "unknown" if record["gpus"] is None else "cpu" if record["gpus"] == 0 else f"{record['gpus']}"
        for record in records
    )
    projects = Counter(record["project"] for record in records)
    return {
        "schema_version": SCHEMA_VERSION,
        "total": total,
        "projects": {
            key: {"name": known.get(key, key), "count": count}
            for key, count in _counts(projects).items()
        },
        "domains": _counts(Counter(record["domain"] for record in records)),
        "gpus": _counts(gpu_counts),
        "gpu_tasks": gpu_tasks,
        "cpu_tasks": gpu_counts.get("cpu", 0),
        "gpu_share_percent": round(100 * gpu_tasks / total, 1) if total else 0.0,
        "layers": _counts(Counter(record["layer"] for record in records)),
        "tasks": records,
    }


def _percent(count: int, total: int) -> str:
    return f"{100 * count / total:5.1f}%" if total else "  0.0%"


def render_text(report: dict) -> str:
    total = report["total"]
    lines = [f"Tasks: {total}"]

    def section(title: str, rows: list[tuple[str, int]]) -> None:
        lines.append("")
        lines.append(title)
        width = max((len(label) for label, _ in rows), default=0)
        for label, count in rows:
            lines.append(f"  {label:<{width}}  {count:>4}  {_percent(count, total)}")

    section("By project", [
        (f"{value['name']} ({key})" if value["name"] != key else key, value["count"])
        for key, value in report["projects"].items()
    ])
    section("By domain", list(report["domains"].items()))
    section("By GPU count", [
        ("CPU-only" if key == "cpu" else key if key == "unknown" else f"{key} GPU", count)
        for key, count in report["gpus"].items()
    ])
    lines.append(
        f"  GPU share: {report['gpu_tasks']}/{total} = {report['gpu_share_percent']:.1f}%"
    )
    section("By layer", list(report["layers"].items()))
    errors = [record for record in report["tasks"] if "error" in record]
    if errors:
        lines.append("")
        lines.append("Unreadable task configs")
        lines.extend(f"  {record['task']}: {record['error']}" for record in errors)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="Emit a machine-readable report")
    parser.add_argument("--tasks-dir", type=Path, default=REPO_ROOT / "tasks", help="Task directory to scan")
    parser.add_argument("--projects", type=Path, default=REPO_ROOT / ".github" / "projects.json",
                        help="Project registry used for project names")
    args = parser.parse_args(argv)
    report = build_report(args.tasks_dir, args.projects)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        sys.stdout.write(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
