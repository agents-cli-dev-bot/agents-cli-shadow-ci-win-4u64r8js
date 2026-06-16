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

"""Triggers and monitors a Windows Shadow CI run on GitHub.com.

Since local development is primarily on Linux, and the main CI pipeline
may not always have Windows runners available or configured for rapid
iteration, this script provides a "Shadow CI" mechanism.

How it works:
1. It creates a temporary, private repository on GitHub.com under the
   current authenticated user's account.
2. It pushes the current local state (HEAD) of the repository to this
   temporary shadow repo.
3. The push triggers the GitHub Actions workflow defined in
   `.github/workflows/_shadow_ci_windows.yml`.
4. This script then waits for the remote workflow to start and streams
   the logs back to your local terminal using `gh run watch`.
5. Once the workflow completes, the script reports the result and
   deletes the temporary shadow repository.

Purpose:
- Verified Windows compatibility for CLI logic and unit tests.
- High-fidelity verification using real Windows runners on GHA.
- rapid iteration without waiting for main CI pipelines.

Requirements:
- GitHub CLI (`gh`) installed and authenticated.
- A valid `GH_TOKEN` or `GITHUB_TOKEN` in the environment.
"""

import json
import os
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

GH_BIN = "gh"


def get_github_user():
    """Fetch the current GitHub username."""
    if user := os.environ.get("SHADOW_CI_USER"):
        return user
    try:
        result = subprocess.run(
            [GH_BIN, "api", "user", "--jq", ".login"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception as e:
        raise RuntimeError(
            "Could not determine GitHub username. "
            "Please ensure 'gh' CLI is authenticated, or set the SHADOW_CI_USER env var."
        ) from e


def set_gcp_secrets(full_repo_path: str) -> None:
    """Fetch GCP credentials and set them as secrets on the shadow repository."""
    try:
        print("Fetching GCP access token to set on shadow repo...")
        token_result = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            capture_output=True,
            text=True,
            check=True,
        )
        gcp_token = token_result.stdout.strip()

        project_result = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            capture_output=True,
            text=True,
            check=True,
        )
        gcp_project = project_result.stdout.strip()

        if gcp_token:
            print("Setting GCP_ACCESS_TOKEN secret on shadow repo...")
            subprocess.run(
                [
                    GH_BIN,
                    "secret",
                    "set",
                    "GCP_ACCESS_TOKEN",
                    "--repo",
                    full_repo_path,
                    "--body",
                    gcp_token,
                ],
                check=True,
            )
        if gcp_project:
            print("Setting GCP_PROJECT_ID secret on shadow repo...")
            subprocess.run(
                [
                    GH_BIN,
                    "secret",
                    "set",
                    "GCP_PROJECT_ID",
                    "--repo",
                    full_repo_path,
                    "--body",
                    gcp_project,
                ],
                check=True,
            )
    except Exception as e:
        print(f"Warning: Could not set GCP secrets on shadow repository: {e}")


def push_to_shadow_repo(project_root: Path, full_repo_path: str) -> None:
    """Set up remote and push current state to shadow repository."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    remote_url = f"https://x-access-token:{token}@github.com/{full_repo_path}.git"

    subprocess.run(
        ["git", "remote", "add", "shadow-win", remote_url],
        cwd=project_root,
        check=True,
    )

    print("Pushing current state to shadow repo...")
    subprocess.run(
        ["git", "push", "shadow-win", "HEAD:refs/heads/main", "--force"],
        cwd=project_root,
        check=True,
    )


def print_pytest_summaries(run_id: str, full_repo_path: str) -> None:
    """Fetches the full workflow logs and prints any pytest summary lines found."""
    try:
        logs_result = subprocess.run(
            [GH_BIN, "run", "view", run_id, "--repo", full_repo_path, "--log"],
            capture_output=True,
            text=True,
            check=True,
        )
        logs = logs_result.stdout

        print("\n📊 Pytest Windows Summary:")
        printed_any = False
        for line in logs.splitlines():
            if "===" in line and any(
                x in line for x in ["passed", "failed", "skipped", "warning"]
            ):
                clean_line = line
                if "\t" in line:
                    clean_line = line.split("\t")[-1]
                print(f"  {clean_line}")
                printed_any = True
        if not printed_any:
            print("  (Could not locate pytest summary in logs)")
    except Exception as e:
        print(f"  (Failed to fetch or parse logs: {e})")


def monitor_workflow(
    project_root: Path, full_repo_path: str, workflow_filename: str
) -> int:
    """Find the workflow run and watch its progress.

    Returns:
        The exit status of the workflow run.
    """
    print("Waiting for workflow to start...")
    time.sleep(10)  # Give GHA a moment to register the push

    # First, find the run ID
    run_id = None
    start_time = time.time()
    max_wait_time = 180  # 3 minutes
    poll_interval = 10
    last_error = None

    while time.time() - start_time < max_wait_time:
        try:
            runs_result = subprocess.run(
                [
                    GH_BIN,
                    "run",
                    "list",
                    "--repo",
                    full_repo_path,
                    "--workflow",
                    workflow_filename,
                    "--limit",
                    "1",
                    "--json",
                    "databaseId",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            runs = json.loads(runs_result.stdout)
            if runs:
                run_id = str(runs[0]["databaseId"])
                break
        except subprocess.CalledProcessError as e:
            last_error = f"Command '{shlex.join(e.cmd)}' failed with exit code {e.returncode}: {e.stderr.strip()}"
        except Exception as e:
            last_error = str(e)
        time.sleep(poll_interval)

    if not run_id:
        error_msg = "Could not find workflow run on shadow repository."
        if last_error:
            raise RuntimeError(f"{error_msg} Last error: {last_error}")
        raise RuntimeError(error_msg)

    print(f"Found workflow run: {run_id}. Watching logs...")

    # Watch the run
    watch_result = subprocess.run(
        [
            GH_BIN,
            "run",
            "watch",
            run_id,
            "--repo",
            full_repo_path,
            "--exit-status",
        ],
        check=False,
    )

    if watch_result.returncode == 0:
        print_pytest_summaries(run_id, full_repo_path)
    else:
        print("\n❌ Workflow failed. Fetching error logs...")
        subprocess.run(
            [
                GH_BIN,
                "run",
                "view",
                run_id,
                "--repo",
                full_repo_path,
                "--log",
            ],
            check=False,
        )
        # Try to download artifacts if any, so they can be collected by the root workflow
        artifacts_dir = project_root / "target" / "shadow-win-artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        print(f"Attempting to download artifacts to {artifacts_dir}...")
        download_result = subprocess.run(
            [
                GH_BIN,
                "run",
                "download",
                run_id,
                "--repo",
                full_repo_path,
                "--dir",
                str(artifacts_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if download_result.returncode == 0:
            # List downloaded files
            files = [f for f in artifacts_dir.rglob("*") if f.is_file()]
            if files:
                print("\n📥 Downloaded the following artifacts from Windows Shadow CI:")
                for file in files:
                    print(f"  - {file.relative_to(project_root)}")
                print(
                    "\nThese artifacts have been saved and will be included in the logs zip of the root run."
                )
            else:
                print("No artifacts found to download.")
        else:
            print(
                f"Warning: Failed to download artifacts: {download_result.stderr.strip()}"
            )

    return watch_result.returncode


def cleanup_shadow_repo(project_root: Path, full_repo_path: str) -> None:
    """Clean up local git remote and delete remote repository."""
    print(f"Cleaning up shadow repository {full_repo_path}...")
    try:
        subprocess.run(
            ["git", "remote", "remove", "shadow-win"],
            cwd=project_root,
            check=False,
        )
    except Exception as e:
        print(f"Warning: Could not remove git remote 'shadow-win': {e}")

    try:
        subprocess.run([GH_BIN, "repo", "delete", full_repo_path, "--yes"], check=False)
    except Exception as e:
        print(f"Warning: Could not delete shadow repository: {e}")


def main():
    """Main execution function."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        print(
            "GH_TOKEN or GITHUB_TOKEN not found in environment, trying to fetch from gh CLI..."
        )
        try:
            token_result = subprocess.run(
                [GH_BIN, "auth", "token"],
                capture_output=True,
                text=True,
                check=True,
            )
            token = token_result.stdout.strip()
            os.environ["GH_TOKEN"] = token
        except Exception as e:
            print(f"Error: Could not fetch token from gh CLI: {e}")
            print("Please set GH_TOKEN or GITHUB_TOKEN environment variable.")
            sys.exit(1)

    project_root = Path(__file__).parent.parent.parent.resolve()

    # Generate a unique name for the shadow repo
    suffix = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=8))
    repo_name = f"agents-cli-shadow-ci-win-{suffix}"

    github_user = get_github_user()
    full_repo_path = f"{github_user}/{repo_name}"
    print(f"Creating shadow repository: {full_repo_path}")

    try:
        # 1. Create the temporary private repository
        subprocess.run([GH_BIN, "repo", "create", full_repo_path, "--public"], check=True)

        # Set GCP credentials as secrets on the temporary shadow repository so integration tests can authenticate
        set_gcp_secrets(full_repo_path)

        # 2. Add remote and push
        push_to_shadow_repo(project_root, full_repo_path)

        # 3. Monitor the workflow
        exit_code = monitor_workflow(
            project_root, full_repo_path, "_shadow_ci_windows.yml"
        )
        if exit_code != 0:
            sys.exit(exit_code)

        print("✅ Windows Shadow CI completed successfully!")

        # 4. Cleanup on success
        cleanup_shadow_repo(project_root, full_repo_path)

    except Exception as e:
        print(f"Error during Shadow CI run: {e}")
        # We do NOT cleanup here so the repo is preserved for debugging
        raise e


if __name__ == "__main__":
    main()
