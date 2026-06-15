#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bump version across all version locations and verify consistency.

Updates pyproject.toml, all SKILL.md frontmatter, the workflow skill
body constraint, and every JSON plugin/extension manifest in
JSON_MANIFESTS. Exits non-zero if any location was not updated.

Usage:
  python bump_version.py <patch|minor|major>
  python bump_version.py --set 1.2.3
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(os.environ.get("GITHUB_WORKSPACE", Path.cwd()))
INIT_PY = REPO_ROOT / "src" / "google" / "agents" / "cli" / "__init__.py"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
SKILLS_DIR = REPO_ROOT / "skills"
WORKFLOW_SKILL = SKILLS_DIR / "google-agents-cli-workflow" / "SKILL.md"

# JSON manifests with a top-level "version" field that mark this repository
# as installable in third-party agent galleries (Claude Code marketplace,
# Gemini CLI gallery). Kept in sync with the wheel version on every release.
JSON_MANIFESTS = [
    REPO_ROOT / ".claude-plugin" / "plugin.json",
    REPO_ROOT / "gemini-extension.json",
]


def get_current_version() -> str:
    """Read version from pyproject.toml."""
    with open(PYPROJECT_TOML, "rb") as f:
        data = tomllib.load(f)
    return data["project"]["version"]


def compute_new_version(current: str, bump_type: str) -> str:
    """Compute new version from current version and bump type."""
    # Strip pre-release suffix (e.g. 0.0.1a1 -> 0.0.1)
    base = re.sub(r"[a-zA-Z].*", "", current)
    parts = base.split(".")
    if len(parts) != 3:
        print(f"ERROR: cannot parse version '{current}'")
        sys.exit(1)
    major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
    if bump_type == "major":
        major += 1
        minor = 0
        patch = 0
    elif bump_type == "minor":
        minor += 1
        patch = 0
    elif bump_type == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def update_pyproject_toml(new_version: str) -> bool:
    """
    Update version in pyproject.toml.
    Note that tomllib is read-only, so we use more primitive replacement
    rather than a typed field update.
    """
    text = PYPROJECT_TOML.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(?m)^version\s*=\s*"[^"]+"',
        f'version = "{new_version}"',
        text,
    )
    if count == 0:
        return False
    PYPROJECT_TOML.write_text(updated, encoding="utf-8")
    return True


def update_skill_frontmatter(skill_md: Path, new_version: str) -> bool:
    """Update metadata.version in a SKILL.md frontmatter."""
    text = skill_md.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"^(  version: ).+$",
        rf"\g<1>{new_version}",
        text,
        flags=re.MULTILINE,
    )
    if count == 0:
        return False
    skill_md.write_text(updated, encoding="utf-8")
    return True


def update_workflow_body(new_version: str) -> bool:
    """Update ~= constraint lines in the workflow skill body."""
    text = WORKFLOW_SKILL.read_text(encoding="utf-8")
    errors = 0

    # Update "google-agents-cli ~= X.Y.Z" constraint line
    updated, count = re.subn(
        r"google-agents-cli ~= .+",
        f"google-agents-cli ~= {new_version}",
        text,
    )
    if count == 0:
        errors += 1
    text = updated

    # Update "google-agents-cli~=X.Y.Z" in the install command
    updated, count = re.subn(
        r'google-agents-cli~=[^"]+',
        f"google-agents-cli~={new_version}",
        text,
    )
    if count == 0:
        errors += 1
    WORKFLOW_SKILL.write_text(updated, encoding="utf-8")

    return errors == 0


def update_json_manifest_version(manifest: Path, new_version: str) -> bool:
    """Update the top-level "version" field of a JSON manifest in place."""
    text = manifest.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(?m)^(\s*"version"\s*:\s*")[^"]+(")',
        rf"\g<1>{new_version}\g<2>",
        text,
    )
    if count == 0:
        return False
    manifest.write_text(updated, encoding="utf-8")
    return True


def update_release_notes(new_version: str) -> bool:
    """Update RELEASE_NOTES.md with commits since last tag."""
    notes_path = REPO_ROOT / "RELEASE_NOTES.md"
    if not notes_path.exists():
        print(f"WARNING: RELEASE_NOTES.md not found at {notes_path}")
        return False

    try:
        tag = subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        log_range = f"{tag}..HEAD"
    except subprocess.CalledProcessError:
        log_range = "HEAD"

    try:
        commits = subprocess.check_output(
            ["git", "log", "--pretty=format:%s", log_range],
            text=True,
        ).splitlines()
    except subprocess.CalledProcessError as e:
        print(f"ERROR: failed to get git log: {e}")
        return False

    text = notes_path.read_text(encoding="utf-8")

    if f"## [{new_version}]" in text:
        print(f"Release notes already contain a section for {new_version}. Skipping.")
        return True

    from datetime import date

    today = date.today().isoformat()
    new_section = f"## [{new_version}] - {today}\n"
    new_section += "\n### TODO_FOR_RELEASE: Update and clean release notes\n\n"

    if commits:
        for c in commits:
            c_clean = re.sub(r"\s*\(#\d+\)$", "", c)
            new_section += f"- {c_clean}\n"
    else:
        new_section += "- No changes listed.\n"
    new_section += "\n"

    match = re.search(r"(?m)^## ", text)
    if match:
        pos = match.start()
        updated_text = text[:pos] + new_section + text[pos:]
    else:
        updated_text = text + "\n" + new_section

    notes_path.write_text(updated_text, encoding="utf-8")
    print(f"Updated RELEASE_NOTES.md with entries for {new_version}")
    return True


def verify(new_version: str) -> list[str]:
    """Verify all locations contain the new version. Returns list of errors."""
    errors = []

    # Check pyproject.toml
    with open(PYPROJECT_TOML, "rb") as f:
        data = tomllib.load(f)
    if data["project"]["version"] != new_version:
        errors.append(
            f"{PYPROJECT_TOML}: version is {data['project']['version']}, expected {new_version}"
        )

    # Check every SKILL.md frontmatter
    for skill_md in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        text = skill_md.read_text(encoding="utf-8")
        if f"  version: {new_version}" not in text:
            errors.append(f"{skill_md}: missing version: {new_version} in frontmatter")

    # Check workflow skill body
    text = WORKFLOW_SKILL.read_text(encoding="utf-8")
    if f"google-agents-cli ~= {new_version}" not in text:
        errors.append(f"{WORKFLOW_SKILL}: missing ~= {new_version} constraint")
    if f"google-agents-cli~={new_version}" not in text:
        errors.append(
            f"{WORKFLOW_SKILL}: missing google-agents-cli~={new_version} install command"
        )

    # Check JSON plugin/extension manifests
    for manifest in JSON_MANIFESTS:
        text = manifest.read_text(encoding="utf-8")
        if f'"version": "{new_version}"' not in text:
            errors.append(f"{manifest}: missing version: {new_version}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Bump version across all locations")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("bump_type", nargs="?", choices=["patch", "minor", "major"])
    group.add_argument("--set", dest="set_version", help="Set an explicit version")
    args = parser.parse_args()

    current = get_current_version()
    print(f"Current version: {current}")

    if args.set_version:
        new_version = args.set_version
    else:
        new_version = compute_new_version(current, args.bump_type)
    print(f"New version:     {new_version}")

    # Update all locations
    if not update_pyproject_toml(new_version):
        print("ERROR: failed to update pyproject.toml")
        return 1

    for skill_md in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        if not update_skill_frontmatter(skill_md, new_version):
            print(f"ERROR: failed to update {skill_md}")
            return 1

    if not update_workflow_body(new_version):
        print("ERROR: failed to update workflow skill body")
        return 1

    for manifest in JSON_MANIFESTS:
        if not update_json_manifest_version(manifest, new_version):
            print(f"ERROR: failed to update {manifest}")
            return 1

    if not update_release_notes(new_version):
        print("ERROR: failed to update release notes")
        return 1

    # Verify
    errors = verify(new_version)
    if errors:
        print(f"\n{len(errors)} verification error(s):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"\nAll version locations updated and verified: {new_version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
