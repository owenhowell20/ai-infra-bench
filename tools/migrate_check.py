#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit tasks against the current hardening rules (#128, #134, #141, #144).

Prints one row per rule so contributors can see exactly what a task, or a task
on a PR branch checked out locally, still needs. Rules marked "heuristic" scan
tests/ for known idioms; confirm a FAIL by reading the verifier before acting.

  migrate_check.py vllm-asr-chunk-spacing
  migrate_check.py --all --json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
import task_ci  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harden_verifiers  # noqa: E402

TEST_SUFFIXES = {".sh", ".py", ".mjs", ".js", ".ts", ""}


@dataclass(frozen=True)
class Rule:
    name: str
    issue: str
    heuristic: bool
    check: Callable[[Path, dict, str], tuple[bool, str]]


def test_sources(task_dir: Path) -> str:
    tests = task_dir / "tests"
    if not tests.is_dir():
        return ""
    parts = []
    for path in sorted(tests.rglob("*")):
        if path.is_file() and path.suffix in TEST_SUFFIXES:
            try:
                parts.append(path.read_text(errors="replace"))
            except OSError:
                continue
    return "\n".join(parts)


def _contract(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    try:
        task_ci.validate_task(task_dir)
    except task_ci.ContractError as exc:
        return False, str(exc)
    return True, "task_ci.py validate passes"


def _non_root(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    user = str(config.get("agent", {}).get("user", ""))
    if not user:
        return False, "[agent].user is not set"
    if task_ci._is_root_agent_user(user):
        legacy = " (legacy allowlist, #144)" if task_dir.name in task_ci.LEGACY_ROOT_AGENT_TASKS else ""
        return False, f"[agent].user = {user!r}{legacy}"
    return True, f"[agent].user = {user!r}"


def _validation_v2(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    try:
        schema = json.loads((task_dir / "validation" / "ci-cases.json").read_text()).get("schema_version")
    except (OSError, ValueError, AttributeError) as exc:
        return False, f"cannot read validation/ci-cases.json: {exc}"
    return schema == "ai_infra_bench_validation_cases.v2", str(schema)


def _collect_hook(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    hooks = config.get("verifier", {}).get("collect")
    if not isinstance(hooks, list) or len(hooks) != 1 or not isinstance(hooks[0], dict):
        return False, "expected exactly one [[verifier.collect]] hook"
    user, agent = hooks[0].get("user"), config.get("agent", {}).get("user")
    return user == agent, f"collector user {user!r}, agent user {agent!r}"


CLEAR_RE = re.compile(
    r"sanitize_verifier_log_dir|^.*\brm\s+-\w*f\w*\b.*(reward|/logs/verifier/\*).*$", re.MULTILINE
)
# A path rename/unlink, not str.replace("literal", ...).
PATH_MOVE = r"\.replace\(\s*[^\"'\s)]"
PY_CLEAR_RE = re.compile(r"\.unlink\(|os\.remove\(|" + PATH_MOVE)
JSON_WRITE_RE = re.compile(
    r"write_reward_atomic|>\s*[\"']?\S*reward\.json"
    r"|^.*reward\.json.*(write_text|json\.dump|open\().*$",
    re.MULTILINE,
)
# A rename that targets the reward or the verifier log directory; renames in
# test fixtures do not count.
REWARD_TARGET = r"(reward|\bLOGS\b)"
ATOMIC_RE = re.compile(
    r"write_reward_atomic"
    r"|^.*(os\.replace\(|os\.rename\(|\bmv\s).*" + REWARD_TARGET + r".*$"
    r"|^.*" + REWARD_TARGET + r".*" + PATH_MOVE + r".*$",
    re.MULTILINE,
)
# Whole-user kills only; os.kill(pid) on a test's own child is not agent cleanup.
CLEANUP_RE = re.compile(r"terminate_agent_processes|\bpkill\b|\bkillall\b|\bkill\s+-(9|KILL)\s+-1\b")


def _shared_wrapper(task_dir: Path) -> tuple[bool, str] | None:
    """Verdict for tasks wrapped by tools/harden_verifiers.py, else None."""
    if not harden_verifiers.is_wrapped(task_dir / "tests"):
        return None
    problems = harden_verifiers.check_task(task_dir)
    if problems:
        return False, "; ".join(problems)
    return True, f"shared {harden_verifiers.HELPER_NAME} wrapper"


def _wrapper_aware(check: Callable[[Path, dict, str], tuple[bool, str]]):
    def wrapped(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
        verdict = _shared_wrapper(task_dir)
        return verdict if verdict is not None else check(task_dir, config, sources)
    return wrapped


def _clears_rewards(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    if CLEAR_RE.search(sources):
        return True, "removes stale reward files before grading"
    if "reward.json" in sources and PY_CLEAR_RE.search(sources):
        return True, "moves or unlinks stale reward files before grading"
    return False, "no removal of pre-existing /logs/verifier reward files found (#128)"


def _writes_json(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    if JSON_WRITE_RE.search(sources):
        return True, "writes reward.json"
    return False, "writes only reward.txt; an agent-planted reward.json would take priority (#128)"


def _atomic(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    if "reward" in sources and ATOMIC_RE.search(sources):
        return True, "publishes the reward by rename"
    return False, "reward is written in place; use write_reward_atomic (#141)"


def _cleanup(task_dir: Path, config: dict, sources: str) -> tuple[bool, str]:
    if CLEANUP_RE.search(sources):
        return True, "stops agent processes before grading"
    return False, "timed-out agent processes can keep editing during grading (#134)"


RULES = (
    Rule("contract", "CI", False, _contract),
    Rule("non_root_agent", "#144/#141", False, _non_root),
    Rule("validation_v2", "CI", False, _validation_v2),
    Rule("collect_hook", "CI", False, _collect_hook),
    Rule("clears_reward_files", "#128", True, _wrapper_aware(_clears_rewards)),
    Rule("writes_reward_json", "#128", True, _wrapper_aware(_writes_json)),
    Rule("atomic_reward_write", "#141", True, _wrapper_aware(_atomic)),
    Rule("agent_process_cleanup", "#134", True, _wrapper_aware(_cleanup)),
)


def audit(task_dir: Path) -> dict:
    try:
        config = task_ci.load_toml(task_dir / "task.toml")
    except (OSError, ValueError) as exc:
        return {"task": task_dir.name, "ok": False, "error": f"cannot read task.toml: {exc}", "rules": []}
    sources = test_sources(task_dir)
    rules = []
    for rule in RULES:
        ok, detail = rule.check(task_dir, config, sources)
        rules.append({"name": rule.name, "issue": rule.issue, "heuristic": rule.heuristic, "ok": ok, "detail": detail})
    return {"task": task_dir.name, "ok": all(item["ok"] for item in rules), "rules": rules}


def resolve(target: str) -> Path:
    path = Path(target)
    if (path / "task.toml").is_file():
        return path.resolve()
    candidate = task_ci.TASKS_DIR / target
    if (candidate / "task.toml").is_file():
        return candidate
    raise FileNotFoundError(f"no task.toml for {target!r} (pass a slug under tasks/ or a task directory)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", help="task slugs or task directories")
    parser.add_argument("--all", action="store_true", help="audit every task under tasks/")
    parser.add_argument("--json", action="store_true", help="emit a machine-readable report")
    options = parser.parse_args(argv)
    if bool(options.tasks) == options.all:
        parser.error("pass task slugs or --all")
    try:
        targets = task_ci.task_dirs() if options.all else [resolve(item) for item in options.tasks]
    except FileNotFoundError as exc:
        parser.error(str(exc))
    reports = [audit(target) for target in targets]
    if options.json:
        print(json.dumps({"schema_version": "ai_infra_bench_migrate_check.v1", "tasks": reports}, indent=2))
    else:
        for report in reports:
            print(f"{'OK  ' if report['ok'] else 'FAIL'} {report['task']}")
            if "error" in report:
                print(f"     error: {report['error']}")
            for item in report["rules"]:
                mark = "ok  " if item["ok"] else "FAIL"
                note = " (heuristic)" if item["heuristic"] else ""
                print(f"     {mark} {item['name']:24} {item['issue']:10} {item['detail']}{note}")
        failing = sum(not report["ok"] for report in reports)
        print(f"\n{len(reports) - failing}/{len(reports)} tasks pass every rule")
    return 0 if all(report["ok"] for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
