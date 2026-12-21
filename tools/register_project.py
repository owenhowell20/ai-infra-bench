#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Register an upstream project in .github/projects.json and NOTICE in one step.

New projects should land in their own small PR before any task that uses them,
so task PRs for the same upstream stop conflicting on these two files.

  register_project.py add llama-cpp --repository ggml-org/llama.cpp \\
      --display-name llama.cpp --domain inference --license MIT
  register_project.py check   # every registered project is attributed in NOTICE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_RELATIVE = Path(".github/projects.json")
NOTICE_RELATIVE = Path("NOTICE")
SCHEMA_VERSION = "ai_infra_bench_projects.v1"
# Mirrors .github/scripts/task_ci.py (kept in sync by tools/tests/test_register_project.py).
TASK_DOMAINS = ("inference", "training", "agent_harness")
KEYWORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
REPOSITORY_RE = re.compile(r"[^/\s]+/[^/\s]+")
SPDX_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*")
LICENSE_NAMES = {
    "Apache-2.0": "Apache License 2.0",
    "MIT": "MIT License",
    "BSD-2-Clause": "BSD 2-Clause License",
    "BSD-3-Clause": "BSD 3-Clause License",
}


class RegistrationError(ValueError):
    pass


def github_url(repository: str) -> str:
    return f"https://github.com/{repository}"


def notice_line(display_name: str, repository: str, license_id: str) -> str:
    return f"- {display_name} (`{github_url(repository)}`) — {LICENSE_NAMES.get(license_id, license_id)}"


def load_registry(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("projects"), dict):
        raise RegistrationError(f"{path}: unsupported projects registry")
    return data


def missing_attributions(projects: dict, notice: str) -> list[str]:
    return [
        keyword for keyword, entry in projects.items()
        if f"`{github_url(entry['repository'])}`" not in notice
    ]


def add_notice_line(notice: str, line: str) -> str:
    lines = notice.splitlines()
    bullets = [index for index, text in enumerate(lines) if text.startswith("- ")]
    if not bullets:
        raise RegistrationError("NOTICE has no upstream project list to extend")
    lines.insert(bullets[-1] + 1, line)
    return "\n".join(lines) + ("\n" if notice.endswith("\n") else "")


def validate_entry(keyword: str, repository: str, display_name: str, domain: str, license_id: str) -> None:
    if not KEYWORD_RE.fullmatch(keyword):
        raise RegistrationError(f"keyword must be lowercase kebab-case: {keyword!r}")
    if not REPOSITORY_RE.fullmatch(repository):
        raise RegistrationError(f"repository must look like owner/name: {repository!r}")
    if not display_name.strip():
        raise RegistrationError("display name must not be empty")
    if domain not in TASK_DOMAINS:
        raise RegistrationError(f"domain must be one of {', '.join(TASK_DOMAINS)}")
    if not SPDX_RE.fullmatch(license_id):
        raise RegistrationError(f"license must be an SPDX identifier: {license_id!r}")


def register(
    repo_root: Path, keyword: str, repository: str, display_name: str, domain: str, license_id: str,
    *, dry_run: bool = False,
) -> tuple[str, str]:
    """Return the new projects.json and NOTICE text, writing them unless dry_run."""
    validate_entry(keyword, repository, display_name, domain, license_id)
    projects_path, notice_path = repo_root / PROJECTS_RELATIVE, repo_root / NOTICE_RELATIVE
    registry = load_registry(projects_path)
    projects = registry["projects"]
    if keyword in projects:
        raise RegistrationError(f"project keyword is already registered: {keyword}")
    clash = [name for name, entry in projects.items() if entry.get("repository", "").lower() == repository.lower()]
    if clash:
        raise RegistrationError(f"{repository} is already registered as {clash[0]}")
    projects[keyword] = {
        "repository": repository,
        "displayName": display_name.strip(),
        "defaultDomain": domain,
        "license": license_id,
    }
    projects_text = json.dumps(registry, indent=2, ensure_ascii=False) + "\n"
    notice = notice_path.read_text()
    if f"`{github_url(repository)}`" not in notice:
        notice = add_notice_line(notice, notice_line(display_name.strip(), repository, license_id))
    if not dry_run:
        projects_path.write_text(projects_text)
        notice_path.write_text(notice)
    return projects_text, notice


def check(repo_root: Path) -> list[str]:
    projects = load_registry(repo_root / PROJECTS_RELATIVE)["projects"]
    return missing_attributions(projects, (repo_root / NOTICE_RELATIVE).read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="Register a new upstream project")
    add.add_argument("keyword", help="lowercase kebab-case keyword used as keywords[0] in task.toml")
    add.add_argument("--repository", required=True, help="GitHub owner/name")
    add.add_argument("--display-name", required=True)
    add.add_argument("--domain", required=True, choices=TASK_DOMAINS)
    add.add_argument("--license", required=True, dest="license_id", help="SPDX identifier, e.g. Apache-2.0")
    add.add_argument("--dry-run", action="store_true", help="Print the changes instead of writing them")
    commands.add_parser("check", help="Verify every registered project is attributed in NOTICE")
    options = parser.parse_args(argv)

    try:
        if options.command == "check":
            missing = check(options.repo_root)
            for keyword in missing:
                print(f"FAIL {keyword}: repository URL is missing from NOTICE", file=sys.stderr)
            if not missing:
                print("OK every registered project is attributed in NOTICE")
            return 1 if missing else 0
        projects_text, notice = register(
            options.repo_root, options.keyword, options.repository, options.display_name,
            options.domain, options.license_id, dry_run=options.dry_run,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if options.dry_run:
        print(projects_text + "\n" + notice, end="")
    else:
        print(f"Registered {options.keyword}. Next: run the checks in docs/SECONDARY_DEV_GUIDE.md section 1, "
              "and open this as its own PR.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
