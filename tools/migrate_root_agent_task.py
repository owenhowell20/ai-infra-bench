#!/usr/bin/env python3
"""Migrate a legacy vllm-harbor-all-in-one task from a root agent to `agent` (#144).

For each task this:
  * adds the template's non-root stanza to environment/Dockerfile (create
    `agent`, uid 1000, and give it only the checkout);
  * sets [agent].user and the collector user to `agent`, and pins
    [verifier].user = "root" so grading keeps its privileges;
  * regenerates the shared verifier wrapper (tests/test.sh) for the new agent
    user via tools/harden_verifiers.py (#128, #134, #141);
  * refreshes the environment file hashes in image-manifest.json.

It does NOT rebuild the image. The recorded `image_id` keeps describing the old
build until `templates/vllm-harbor-all-in-one/build.py --task tasks/<task>` is
run. CI rebuilds and validates the changed environment on the PR either way.
Remove migrated tasks from LEGACY_ROOT_AGENT_TASKS in .github/scripts/task_ci.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from normalize_image_manifests import normalize_manifest
from normalize_task_configs import normalize_config
import harden_verifiers
from sync_collect_hooks import updated_config


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "templates" / "vllm-harbor-all-in-one" / "Dockerfile"
ANCHOR = 'ENTRYPOINT []\nCMD ["sleep", "infinity"]\n'
AGENT_USER = "agent"


def nonroot_stanza(template_text: str | None = None) -> str:
    """Return the template's non-root stanza: the comment block plus RUN before ANCHOR."""
    text = TEMPLATE.read_text() if template_text is None else template_text
    head, sep, _ = text.partition(ANCHOR)
    if not sep:
        raise ValueError("template Dockerfile is missing the ENTRYPOINT/CMD anchor")
    match = re.search(r"(# Run the agent phase as an unprivileged user \(#144\)\..*)\Z", head, re.DOTALL)
    if match is None:
        raise ValueError("template Dockerfile is missing the #144 non-root stanza")
    return match.group(1)


def migrate_dockerfile(text: str, stanza: str) -> str:
    if stanza in text:
        return text
    if text.count(ANCHOR) != 1:
        raise ValueError("Dockerfile must end with the template ENTRYPOINT/CMD anchor")
    return text.replace(ANCHOR, stanza + ANCHOR)


def _set_in_table(text: str, header: str, key: str, value: str) -> str:
    """Set `key = value` in the first table whose header line equals `header`."""
    lines = text.splitlines(keepends=True)
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == header)
    except StopIteration as exc:
        raise ValueError(f"task.toml is missing {header}") from exc
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
        len(lines),
    )
    pattern = re.compile(rf"^{re.escape(key)}\s*=")
    for i in range(start + 1, end):
        if pattern.match(lines[i]):
            lines[i] = f"{key} = {value}\n"
            return "".join(lines)
    lines.insert(start + 1, f"{key} = {value}\n")
    return "".join(lines)


def migrate_task_toml(text: str) -> str:
    text = _set_in_table(text, "[agent]", "user", f'"{AGENT_USER}"')
    text = _set_in_table(text, "[verifier]", "user", '"root"')
    text = _set_in_table(text, "[verifier]", "network_mode", '"no-network"')
    text = _set_in_table(text, "[[verifier.collect]]", "user", f'"{AGENT_USER}"')
    return updated_config(normalize_config(text))


def refresh_manifest(environment: Path) -> str:
    manifest = json.loads((environment / "image-manifest.json").read_text())
    for relative in manifest["files"]:
        manifest["files"][relative] = hashlib.sha256((environment / relative).read_bytes()).hexdigest()
    return json.dumps(normalize_manifest(manifest), ensure_ascii=False, indent=2) + "\n"


def migrate(task_dir: Path, *, stanza: str | None = None) -> list[Path]:
    """Migrate one task in place and return the files that changed."""
    stanza = nonroot_stanza() if stanza is None else stanza
    environment = task_dir / "environment"
    updates = {}
    dockerfile = environment / "Dockerfile"
    updates[dockerfile] = migrate_dockerfile(dockerfile.read_text(), stanza)
    task_toml = task_dir / "task.toml"
    updates[task_toml] = migrate_task_toml(task_toml.read_text())
    changed = []
    for path, content in updates.items():
        if path.read_text() != content:
            path.write_text(content)
            changed.append(path)
    # The wrapper reads [agent].user from task.toml, so regenerate it after the edit above.
    test_sh = task_dir / "tests" / "test.sh"
    before = test_sh.read_text()
    harden_verifiers.apply_task(task_dir)
    if test_sh.read_text() != before:
        changed.append(test_sh)
    manifest_path = environment / "image-manifest.json"
    manifest = refresh_manifest(environment)
    if manifest_path.read_text() != manifest:
        manifest_path.write_text(manifest)
        changed.append(manifest_path)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", nargs="+", help="task slugs under tasks/")
    args = parser.parse_args()
    stanza = nonroot_stanza()
    for slug in args.tasks:
        task_dir = REPO_ROOT / "tasks" / slug
        try:
            changed = migrate(task_dir, stanza=stanza)
        except (OSError, ValueError) as exc:
            parser.error(f"{slug}: {exc}")
        print(f"{slug}: {len(changed)} files updated")
    print(
        "Next: remove the migrated slugs from LEGACY_ROOT_AGENT_TASKS, then rebuild each image with "
        "templates/vllm-harbor-all-in-one/build.py to refresh its recorded image_id."
    )


if __name__ == "__main__":
    main()
