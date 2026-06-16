# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import pathlib
import subprocess

from rich.console import Console

from google.agents.cli._runner import run

console = Console()

_CMD_PREFIX = ["python", "-m", "google.agents.cli.main"]


def inject_sitecustomize(cwd: pathlib.Path | None) -> None:
    """Injects sitecustomize.py into the .venv of the given directory if it exists."""
    import sys
    print(f"[DEBUG] inject_sitecustomize called with cwd: {cwd}", file=sys.stderr, flush=True)
    if not cwd:
        return
    import shutil
    from pathlib import Path

    # Check if .venv exists in the cwd
    venv_dir = cwd / ".venv"
    print(f"[DEBUG] Checking if .venv exists at {venv_dir}: {venv_dir.exists()}", file=sys.stderr, flush=True)
    if not venv_dir.exists() or not venv_dir.is_dir():
        return

    # Find site-packages directory
    site_packages_dirs = []
    # Windows style
    windows_sp = venv_dir / "Lib" / "site-packages"
    print(f"[DEBUG] Checking Windows site-packages at {windows_sp}: {windows_sp.exists()}", file=sys.stderr, flush=True)
    if windows_sp.exists() and windows_sp.is_dir():
        site_packages_dirs.append(windows_sp)
    # Unix style
    unix_lib = venv_dir / "lib"
    print(f"[DEBUG] Checking Unix lib at {unix_lib}: {unix_lib.exists()}", file=sys.stderr, flush=True)
    if unix_lib.exists() and unix_lib.is_dir():
        for py_dir in unix_lib.glob("python3.*"):
            unix_sp = py_dir / "site-packages"
            print(f"[DEBUG] Checking Unix site-packages at {unix_sp}: {unix_sp.exists()}", file=sys.stderr, flush=True)
            if unix_sp.exists() and unix_sp.is_dir():
                site_packages_dirs.append(unix_sp)

    print(f"[DEBUG] Found site-packages dirs: {site_packages_dirs}", file=sys.stderr, flush=True)
    if not site_packages_dirs:
        return

    # Path to our sitecustomize.py source
    source_path = (
        Path(__file__).resolve().parent.parent.parent
        / "tools"
        / "ci"
        / "sitecustomize.py"
    )
    print(f"[DEBUG] Source sitecustomize.py path: {source_path} (exists: {source_path.exists()})", file=sys.stderr, flush=True)
    if not source_path.exists():
        return

    for sp_dir in site_packages_dirs:
        target_path = sp_dir / "sitecustomize.py"
        try:
            shutil.copy2(source_path, target_path)
            print(f"[DEBUG] Successfully copied sitecustomize.py to {target_path}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"[DEBUG] Failed to copy sitecustomize.py to {target_path}: {e}", file=sys.stderr, flush=True)


def run_command(
    cmd: list[str],
    cwd: pathlib.Path | None,
    message: str,
    *,
    stream_output: bool = True,
    env: dict | None = None,
    capture: bool = True,
) -> subprocess.CompletedProcess:
    """Helper function to run commands using the unified runner."""
    console.print(f"\n[bold blue]{message}...[/]")

    # Try to inject sitecustomize before running the command
    try:
        inject_sitecustomize(cwd)
    except Exception:
        pass

    try:
        result = run(
            cmd,
            cwd=cwd,
            capture=capture,
            env=env,
            print_cmd=False,  # We print our own message
        )
        # Try to inject sitecustomize after running the command (e.g. after install/create)
        try:
            inject_sitecustomize(cwd)
        except Exception:
            pass

        console.print(f"[green]✓[/] {message} completed successfully")
        return result
    except Exception as e:
        console.print(f"[bold red]Error: {message}[/]")
        import sys

        cause = e.__cause__ or e.__context__
        if isinstance(cause, subprocess.CalledProcessError):
            out = sys.__stdout__
            if out is not None:
                out.write(f"\n--- FAILED COMMAND: {cause.cmd} ---\n")
                out.write(f"Exit code: {cause.returncode}\n")
                if cause.stdout:
                    stdout_str = (
                        cause.stdout
                        if isinstance(cause.stdout, str)
                        else cause.stdout.decode(errors="replace")
                    )
                    out.write(f"Stdout:\n{stdout_str}\n")
                if cause.stderr:
                    stderr_str = (
                        cause.stderr
                        if isinstance(cause.stderr, str)
                        else cause.stderr.decode(errors="replace")
                    )
                    out.write(f"Stderr:\n{stderr_str}\n")
                out.write("-----------------------------------\n")
        raise


def run_query(
    cwd: pathlib.Path,
    message: str,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess:
    """Run ``agents-cli run <message>`` and capture the output."""
    # Add --start-server by default so integration test queries can leverage
    # the same shared background server rather than creating a new one each time.
    cmd = [*_CMD_PREFIX, "run", "--start-server", message]
    if extra_args:
        cmd.extend(extra_args)

    try:
        return run_command(cmd, cwd, "Running agent query", capture=True)
    except subprocess.CalledProcessError as e:
        # Return instead of raising so callers can assert on returncode.
        return subprocess.CompletedProcess(
            cmd, e.returncode, e.stdout or "", e.stderr or ""
        )
