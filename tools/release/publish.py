#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Script for releasing `agents-cli` internally to OSS GitHub and OSS Exit Gate.
#
# Exactly one scope flag is required:
#   --publish-all   Full release: wheel + skills + docs (requires --version)
#   --publish-docs  Docs-only sync (independent lifecycle, no version needed)
#
# Both scopes default to dry run; pass --confirm to actually push.

import argparse
import datetime
import getpass
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")


# ── ANSI Styling ──


class Colors:
    BOLD = "\033[1m"
    CYAN = "\033[96m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RESET = "\033[0m"


def log_step(msg: str):
    logging.info(f"{Colors.BOLD}{Colors.CYAN}{msg}{Colors.RESET}")


def log_info(msg: str):
    logging.info(msg)


def log_success(msg: str):
    logging.info(f"{Colors.BOLD}{Colors.GREEN}{msg}{Colors.RESET}")


def log_warn(msg: str):
    logging.info(f"{Colors.BOLD}{Colors.YELLOW}{msg}{Colors.RESET}")


def log_error(msg: str):
    logging.error(f"{Colors.BOLD}{Colors.RED}ERROR: {msg}{Colors.RESET}")


# ── Shell helpers ──


def run_cmd(*args, cwd=None, capture=False):
    """Executes a command securely with error bubbling."""
    cmd_str = shlex.join(args)
    log_info(f"Running: {cmd_str}" + (f" (in {cwd})" if cwd else ""))
    try:
        return subprocess.run(
            args,
            cwd=cwd,
            check=True,
            text=True,
            capture_output=capture,
        )
    except subprocess.CalledProcessError as e:
        log_error(f"Command {cmd_str} : failed with: {e}")
        raise e


# ── Sync constants ──

DOCS_SYNC_PATHS = [
    "docs",
    "README.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "RELEASE_NOTES.md",
    ".github/workflows/docs.yml",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
]

CODE_SYNC_PATHS = [
    "src",
]

SKILLS_SYNC_PATHS = [
    "skills",
]

# Plugin/extension manifests at the repo root that mark this repository as
# installable in third-party agent galleries. Synced on full releases only
# so the public repo's manifest version matches the released wheel.
MANIFEST_SYNC_PATHS = [
    ".claude-plugin/plugin.json",
    "gemini-extension.json",
]

ALL_SYNC_PATHS = (
    SKILLS_SYNC_PATHS + MANIFEST_SYNC_PATHS + CODE_SYNC_PATHS + DOCS_SYNC_PATHS
)


def _sync_path(src_root: Path, dst_root: Path, rel_path: str):
    src = src_root / rel_path
    dst = dst_root / rel_path
    if not src.exists():
        log_error(f"Source path missing in internal repo: {rel_path}")
        sys.exit(1)
    if dst.exists():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def extract_release_notes(file_path: Path, version: str) -> str:
    """Extract release notes for a specific version."""
    if not file_path.exists():
        return ""
    text = file_path.read_text(encoding="utf-8")
    pattern = rf"(?m)^## \[{re.escape(version)}\].*$"
    match = re.search(pattern, text)
    if not match:
        return ""
    start_pos = match.end()
    next_match = re.search(r"(?m)^## ", text[start_pos:])
    if next_match:
        end_pos = start_pos + next_match.start()
        notes = text[start_pos:end_pos].strip()
    else:
        notes = text[start_pos:].strip()
    return notes


# ── Verify tools & auth ──


def poll_pypi(project_name, version, timeout_seconds=3600, interval_seconds=60):
    """Polls PyPI JSON API for version availability."""
    url = f"https://pypi.org/pypi/{project_name}/json"
    start_time = time.time()
    log_info(f"Polling {url} for version {version}...")
    while time.time() - start_time < timeout_seconds:
        try:
            with urllib.request.urlopen(url) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode())
                    if version in data.get("releases", {}):
                        log_success(f"Version {version} found on PyPI!")
                        return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                pass  # Project not found yet
            else:
                log_warn(f"HTTP error checking PyPI: {e}")
        except Exception as e:
            log_warn(f"Error checking PyPI: {e}")
        time.sleep(interval_seconds)
        log_info("Still waiting for PyPI update...")
    log_error("Polling timed out after 1 hour.")
    return False


def verify_tools(need_twine: bool = False):
    log_step(">>> Verifying local tools...")
    run_cmd("gh", "--version")
    run_cmd("ggh", "--version")
    run_cmd("git", "--version")
    if need_twine:
        run_cmd(
            "uv",
            "pip",
            "install",
            "-U",
            "keyring",
            "keyrings.google-artifactregistry-auth",
            "twine",
        )
        run_cmd("uv", "run", "twine", "--version")
    log_success("Local tools verification passed.")


def verify_auth(need_gcloud: bool = False):
    log_step(">>> Verifying github auth statuses...")
    run_cmd("gh", "auth", "status")
    run_cmd("ggh", "auth", "status")
    log_success("GitHub auth status checks passed.")
    if need_gcloud:
        log_info("Checking gcloud authentication...")
        res = subprocess.run(
            ["gcloud", "auth", "application-default", "print-access-token", "--quiet"],
            capture_output=True,
        )
        if res.returncode != 0:
            log_error(
                "gcloud auth failed. Run: `gcloud auth application-default login` and try again."
            )
            sys.exit(res.returncode)
        log_success("GCP auth status checks passed.")


def verify_access(version: str, check_gcs: bool = False):
    log_step(">>> Verifying write access permissions...")
    user = os.environ.get("USER") or getpass.getuser()
    acl_tool = "/google/bin/releases/ganpati-acls/tools/aclcheck"
    acl_name = "mdb/github-acl-repo-writers-google-repo-agents-cli"

    log_info(f"Checking agents-cli-releasers ACL membership for {user}...")
    if not Path(acl_tool).exists():
        log_warn(f"ACL check tool not found at {acl_tool}. Skipping internal ACL check.")
    else:
        res = subprocess.run([acl_tool, acl_name, user], capture_output=True, text=True)
        if res.returncode != 0:
            ver_str = version if version else "<release version>"
            log_error(
                "You do not have permissions in the agents-cli-releasers ACL group."
            )
            log_info("Please run the following command to request access:")
            log_info(f"  tools/release/aod.sh {ver_str}")
            log_info(
                "Get it approved, and then wait about five minutes for permissions to propagate."
            )
            sys.exit(1)
        else:
            log_success("Internal release ACL check passed.")

    log_info("Checking external GitHub repo write permissions...")
    try:
        gh_res = subprocess.run(
            [
                "gh",
                "api",
                "repos/google/agents-cli",
                "--template",
                "{{.permissions.push}}",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        if gh_res.stdout.strip() != "true":
            log_error(
                "You do not have write (push) permissions on the external github repo google/agents-cli."
            )
            sys.exit(1)
        log_success("External GitHub write permissions check passed.")
    except Exception as e:
        log_error(f"Failed to check GitHub permissions: {e}")
        sys.exit(1)

    if check_gcs:
        log_info("Checking GCS manifest bucket write access...")
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", encoding="utf-8"
            ) as tmp:
                tmp.write("access check")
                tmp.flush()

                gcs_dest = "gs://oss-exit-gate-prod-projects-bucket/agents-cli/testpypi/access_test.txt"
                subprocess.run(
                    ["gcloud", "storage", "cp", tmp.name, gcs_dest],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            log_success("GCS write access check passed.")
        except Exception as e:
            log_error(f"Failed to write to GCS bucket: {e}")
            sys.exit(1)


# ── Workspace setup ──


def setup_workspace(prefix: str = "agents-cli-release-"):
    log_step(">>> Setting up temporary workspace...")
    workspace = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp"))
    log_info(f"Workspace created at: {workspace}")
    internal_dir = workspace / "internal"
    external_dir = workspace / "external"
    log_step(">>> Cloning repositories...")
    run_cmd("ggh", "repo", "clone", "agent-platform/agents-cli", str(internal_dir))
    run_cmd("gh", "repo", "clone", "google/agents-cli", str(external_dir))
    return workspace, internal_dir, external_dir


# ── Full release (wheel + skills + docs) ──


def release_all(internal_dir, external_dir, workspace, version, testpypi, *, dryrun):
    tag_name = f"v{version}"
    branch_name = f"release/v{version}"

    log_step(f">>> Checking if internal release tag {tag_name} exists...")
    check_tag = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/tags/{tag_name}"],
        cwd=internal_dir,
    )
    if check_tag.returncode != 0:
        log_error(
            f"Internal release tag {tag_name} does not exist.\n"
            "Please run the release action workflow first to create the release and tag:\n"
            "  https://depot.code.corp.goog/agent-platform/agents-cli/actions/workflows/release.yml"
        )
        sys.exit(1)

    log_step(f">>> Checking out internal release tag {tag_name}...")
    run_cmd("git", "checkout", tag_name, cwd=internal_dir)

    log_step(f">>> Setting up external release branch {branch_name}...")
    check_res = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{branch_name}"],
        cwd=external_dir,
    )
    if check_res.returncode == 0:
        run_cmd("git", "checkout", branch_name, cwd=external_dir)
    else:
        run_cmd("git", "checkout", "-b", branch_name, cwd=external_dir)

    log_step(">>> Syncing paths from internal to external...")
    for rel in ALL_SYNC_PATHS:
        log_info(f"  -> {rel}")
        _sync_path(internal_dir, external_dir, rel)

    log_step(">>> Staging changes in external repo...")
    for rel in ALL_SYNC_PATHS:
        run_cmd("git", "add", rel, cwd=external_dir)
    timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    notes = extract_release_notes(internal_dir / "RELEASE_NOTES.md", version)

    run_cmd(
        "git",
        "commit",
        "-m",
        f"release v{version} at {timestamp}",
        "--allow-empty",
        cwd=external_dir,
    )

    tag_msg = f"Release v{version}"
    if notes:
        tag_msg += f"\n\n{notes}"

    run_cmd("git", "tag", "-a", "-f", "-m", tag_msg, tag_name, cwd=external_dir)

    log_step(f">>> Fetching release artifacts for {tag_name}...")
    wheel_dir = workspace / "wheel"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_cmd(
            "ggh",
            "release",
            "download",
            tag_name,
            "--repo",
            "agent-platform/agents-cli",
            cwd=wheel_dir,
        )
    except subprocess.CalledProcessError:
        log_error(
            f"Failed to download release artifacts for {tag_name}. Ensure Release workflow completed successfully."
        )
        sys.exit(1)

    wheel_files = list(wheel_dir.glob("*.whl"))
    if not wheel_files:
        log_error("No .whl file discovered in download archive.")
        sys.exit(1)
    wheel_file = wheel_files[0]

    sdist_files = list(wheel_dir.glob("*.tar.gz"))
    if not sdist_files:
        log_error("No .tar.gz (sdist) file discovered in download archive.")
        sys.exit(1)
    sdist_file = sdist_files[0]

    if dryrun:
        log_success(
            f">>> Full release v{version} staged successfully. Re-run with --confirm after reviewing."
        )
        log_info(f"External Git path: {external_dir}")
        log_info(f"Wheel path: {wheel_file}")
        log_info(f"Sdist path: {sdist_file}")
        return

    log_step(">>> Pushing packages via OSS Exit Gate...")
    ar_repo = "https://us-python.pkg.dev/oss-exit-gate-prod/agents-cli--pypi"
    manifest_dest = "gs://oss-exit-gate-prod-projects-bucket/agents-cli/pypi/manifests"
    if testpypi:
        ar_repo = "https://us-python.pkg.dev/oss-exit-gate-prod/agents-cli--testpypi"
        manifest_dest = (
            "gs://oss-exit-gate-prod-projects-bucket/agents-cli/testpypi/manifests"
        )

    log_info("Uploading to Artifact Registry...")
    run_cmd(
        "uv",
        "run",
        "twine",
        "upload",
        "--verbose",
        "--repository-url",
        ar_repo,
        str(wheel_file),
        str(sdist_file),
    )

    log_info("Uploading Gate Manifest...")
    manifest_file = "exit_gate_publish_manifest.txtpb"
    manifest_src = internal_dir / manifest_file
    run_cmd(
        "gcloud", "storage", "cp", str(manifest_src), f"{manifest_dest}/{manifest_file}"
    )
    log_info("OSS Exit Gate request submitted. Check email for status notifications.")

    log_step(">>> Polling PyPI for version availability...")
    if not poll_pypi("google-agents-cli", version):
        log_error("Polling timed out or failed. Aborting external GitHub push.")
        sys.exit(1)

    log_step(">>> Pushing external release branch and tag to remote...")
    run_cmd("git", "push", "origin", branch_name, cwd=external_dir)
    run_cmd("git", "push", "-f", "origin", tag_name, cwd=external_dir)

    log_step(">>> Advancing 'main' alias branch on external...")
    run_cmd("git", "checkout", "main", cwd=external_dir)
    run_cmd("git", "pull", "origin", "main", cwd=external_dir)
    try:
        run_cmd("git", "merge", "--ff-only", branch_name, cwd=external_dir)
    except subprocess.CalledProcessError:
        log_info("Fast-forward merge failed, resetting to release branch.")
        run_cmd("git", "reset", "--hard", branch_name, cwd=external_dir)
    run_cmd("git", "push", "origin", "main", cwd=external_dir)

    log_step(">>> Creating GitHub release on external repo...")
    run_cmd(
        "gh",
        "release",
        "create",
        tag_name,
        str(wheel_file),
        str(sdist_file),
        "--title",
        f"Release v{version}",
        "--notes-from-tag",
        cwd=external_dir,
    )

    log_success(f">>> Full release v{version} published to external GitHub and PyPI.")


# ── Docs sync ──


def release_docs(internal_dir, external_dir, ref, dryrun):
    log_step(f">>> Checking out internal ref {ref}...")
    run_cmd("git", "checkout", ref, cwd=internal_dir)
    sha_res = run_cmd(
        "git", "rev-parse", "--short", "HEAD", cwd=internal_dir, capture=True
    )
    internal_sha = sha_res.stdout.strip()
    log_info(f"Internal HEAD: {internal_sha}")

    log_step(">>> Checking out external main...")
    run_cmd("git", "checkout", "main", cwd=external_dir)
    run_cmd("git", "pull", "origin", "main", cwd=external_dir)

    log_step(">>> Mirroring docs paths from internal to external...")
    for rel in DOCS_SYNC_PATHS:
        log_info(f"  -> {rel}")
        _sync_path(internal_dir, external_dir, rel)

    log_step(">>> Staging and committing docs changes...")
    for rel in DOCS_SYNC_PATHS:
        run_cmd("git", "add", rel, cwd=external_dir)

    diff_check = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=external_dir)
    if diff_check.returncode == 0:
        log_success(">>> No docs changes to sync.")
        return

    commit_msg = f"docs: update site and workflow ({internal_sha})"
    run_cmd("git", "commit", "-m", commit_msg, cwd=external_dir)

    if dryrun:
        log_success(
            ">>> Docs sync staged successfully. Re-run with --confirm after reviewing."
        )
        log_info(f"External Git path: {external_dir}")
        return

    log_step(">>> Pushing docs to main...")
    run_cmd("git", "push", "origin", "main", cwd=external_dir)
    log_success(">>> Docs sync to main completed successfully.")


# ── Main ──


def main():
    parser = argparse.ArgumentParser(
        description="Release agents-cli to OSS GitHub. Default is dry run.",
    )
    parser.add_argument(
        "--version", help="Version string (e.g., 0.1.0). Required for --publish-all."
    )
    parser.add_argument(
        "--ref",
        default=None,
        help="Internal git ref for docs (default: v<version> if --version given, else main).",
    )
    parser.add_argument(
        "--testpypi", action="store_true", help="Target test PyPI endpoint."
    )

    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--publish-all",
        action="store_true",
        help="Scope: wheel + skills + docs (requires --version).",
    )
    scope.add_argument(
        "--publish-docs",
        action="store_true",
        help="Scope: docs-only sync to external repo.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Actually push. Without this flag, everything is a dry run.",
    )
    args = parser.parse_args()

    if args.publish_all and not args.version:
        parser.error("--publish-all requires --version")

    dryrun = not args.confirm
    docs_ref = args.ref or (f"v{args.version}" if args.version else "main")

    if dryrun:
        log_warn(
            ">>> DRY RUN — nothing will be pushed. Add --confirm to publish for real."
        )

    verify_tools(need_twine=args.publish_all)
    verify_auth(need_gcloud=args.publish_all)
    verify_access(version=args.version, check_gcs=args.publish_all)
    workspace, internal_dir, external_dir = setup_workspace()

    if args.publish_all:
        release_all(
            internal_dir,
            external_dir,
            workspace,
            args.version,
            args.testpypi,
            dryrun=dryrun,
        )
    else:
        release_docs(internal_dir, external_dir, docs_ref, dryrun=dryrun)


if __name__ == "__main__":
    main()
