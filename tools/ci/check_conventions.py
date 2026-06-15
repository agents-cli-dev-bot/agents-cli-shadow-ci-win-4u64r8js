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

"""
Check project conventions across the codebase.

Enforces license headers and internal wrapper usage (e.g., _runner utilities).
"""

import argparse
import pathlib
import subprocess
import sys


def check_license_headers(fix: bool) -> bool:
    """Check and optionally fix missing license headers using addlicense."""
    ignore_patterns = [
        # Do not presume license headers for scaffold templates to avoid dictating end-user code
        "src/google/agents/cli/scaffold/agents/**",
        "src/google/agents/cli/scaffold/base_templates/**",
        "src/google/agents/cli/scaffold/deployment_targets/**",
        "src/google/agents/cli/scaffold/resources/**",
        "src/google/agents/cli/scaffold/sample_data/**",
        # pyproject.toml has a license field, no need for header text
        "pyproject.toml",
    ]

    # Get all git tracking files to avoid touching venvs, build dirs, etc.
    git_files_output = subprocess.check_output(["git", "ls-files"]).decode("utf-8")
    files = git_files_output.splitlines()

    files_to_check = []
    for f in files:
        path = pathlib.Path(f)

        # We might have files in the git tree that were deleted locally
        if path.is_file():
            files_to_check.append(str(path))

    if not files_to_check:
        print("No files to check for license headers.")
        return True

    # Build the addlicense command.
    cmd = [
        "go",
        "run",
        "github.com/google/addlicense@latest",
        "-c",
        "Google LLC",
        "-l",
        "apache",
        "-y",
        "2026",
    ]
    for pattern in ignore_patterns:
        cmd.extend(["-ignore", pattern])

    if not fix:
        cmd.append("-check")

    cmd.extend(files_to_check)

    try:
        if not fix:
            print("Checking license headers using addlicense...")
        else:
            print("Applying license headers using addlicense...")

        subprocess.run(cmd, check=True)

        if not fix:
            print("All files have license headers.")
        else:
            print("License headers applied successfully.")
        return True
    except subprocess.CalledProcessError as e:
        if e.returncode == 1 and not fix:
            print(
                "\nSome files are missing license headers. Run with --fix to automatically add them."
            )
        else:
            print(f"\nCommand failed with exit code: {e.returncode}", file=sys.stderr)
        return False
    except FileNotFoundError:
        print("Error: 'go' command is required to run addlicense.", file=sys.stderr)
        return False


def check_runner_wrappers() -> bool:
    """Enforce that developers use _runner wrappers instead of raw subprocess."""
    project_root = pathlib.Path(__file__).resolve().parent.parent.parent
    src_dir = project_root / "src" / "google" / "agents" / "cli"

    if not src_dir.exists():
        print(f"Error: Source directory not found at {src_dir}", file=sys.stderr)
        return False

    conventions = [
        ("subprocess.run", "run_resolved"),
        ("subprocess.Popen", "popen_resolved"),
    ]

    passed = True

    print("\nChecking runner wrapper conventions...")
    for search_string, recommended_func in conventions:
        offending_files = []
        for path in src_dir.rglob("*.py"):
            if path.name == "_runner.py":
                continue

            # Skip tests bundled in templates
            if "tests" in path.parts:
                continue

            lines = path.read_text(encoding="utf-8").splitlines()
            for line_num, line in enumerate(lines, start=1):
                if search_string in line:
                    rel_path = path.relative_to(project_root)
                    offending_files.append(f"{rel_path}:{line_num}")

        if offending_files:
            passed = False
            print(
                f"\nError: Found direct usages of `{search_string}` in:",
                file=sys.stderr,
            )
            for f in offending_files:
                print(f"  - {f}", file=sys.stderr)
            # NOTE: This check doesn't support --fix
            print(
                f"Please use `from google.agents.cli._runner import {recommended_func}` instead.",
                file=sys.stderr,
            )

    if passed:
        print("All runner wrapper convention checks passed.")

    return passed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Fix convention violations where possible",
    )
    args = parser.parse_args()

    headers_passed = check_license_headers(args.fix)
    runner_passed = check_runner_wrappers()

    if not (headers_passed and runner_passed):
        print("\nConvention checks failed.", file=sys.stderr)
        sys.exit(1)
    else:
        print("\nAll convention checks passed successfully.")


if __name__ == "__main__":
    main()
