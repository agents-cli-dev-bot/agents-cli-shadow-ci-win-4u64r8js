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

"""Subprocess helpers for agents CLI."""

import io
import os
import shlex
import subprocess
import sys
from pathlib import Path

import backoff
import click

from google.agents.cli import _tools


def run(
    args: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict | None = None,
    capture: bool = False,
    print_cmd: bool = True,
    check: bool = True,
    check_err_msg: str | None = None,
    input_data: bytes | None = None,
    timeout: int | None = None,
    resolve_executable: bool = True,
    max_tries: int = 1,
) -> subprocess.CompletedProcess:
    """Run a subprocess, streaming output by default.

    Args:
        args: Command and arguments.
        cwd: Working directory for the subprocess.
        env: Extra environment variables. Merged with os.environ if provided.
        capture: If True, capture stdout/stderr instead of streaming.
            Defaults to False.
        print_cmd: If True, print the command before executing.
            Defaults to True.
        check: If True, raise ClickException on non-zero exit.
            Defaults to True.
        check_err_msg: Error message prefix for check failures.
        input_data: Bytes to feed to stdin of the subprocess.
        timeout: Timeout in seconds for the subprocess.
        resolve_executable: If True, resolve the executable path using require_tool.
            Defaults to True.
        max_tries: Maximum number of attempts (using exponential backoff).
            Defaults to 1 (no retries).


    Returns:
        CompletedProcess instance.
    """
    # Mask sensitive information in the displayed command
    redacted_cmd_list = list(args)
    for i, arg in enumerate(args):
        if arg == "--github-pat" and i + 1 < len(args):
            redacted_cmd_list[i + 1] = "[REDACTED]"
        elif any(
            secret in arg
            for secret in ["GITHUB_PAT", "GH_TOKEN", "GITHUB_TOKEN", "GITHUB_APP_KEY"]
        ):
            redacted_cmd_list[i] = "[REDACTED]"

    cmd_str = shlex.join(redacted_cmd_list)

    @backoff.on_exception(
        backoff.expo,
        subprocess.CalledProcessError,
        max_tries=max_tries,
        logger=None,  # click doesn't use standard logging by default
    )
    def _run_with_backoff() -> subprocess.CompletedProcess:
        if print_cmd:
            click.secho(f"  ▸ {cmd_str}", fg="cyan", dim=True)

        run_env = None
        if env is not None:
            run_env = {**os.environ, **env}

        if capture:
            result = run_resolved(
                args,
                resolve_executable=resolve_executable,
                capture_output=True,
                text=input_data is None,
                cwd=str(cwd) if cwd else None,
                input=input_data,
                env=run_env,
                timeout=timeout,
            )
        else:
            # Under click.testing.CliRunner, sys.stdout is a StringIO-like object
            # that doesn't have a fileno(). Subprocess on Windows requires a fileno.
            # We check carefully to avoid issues with mocks or unusual environments.
            use_fallback = True
            if hasattr(sys.stdout, "fileno") and callable(sys.stdout.fileno):
                try:
                    sys.stdout.fileno()
                    use_fallback = False
                except (io.UnsupportedOperation, AttributeError, OSError):
                    pass

            if not use_fallback:
                result = run_resolved(
                    args,
                    resolve_executable=resolve_executable,
                    stdout=sys.stdout,
                    stderr=sys.stderr,
                    cwd=str(cwd) if cwd else None,
                    input=input_data,
                    env=run_env,
                    timeout=timeout,
                )
            else:
                # Fallback to capture and manual emit for tests or environments without fileno
                result = run_resolved(
                    args,
                    resolve_executable=resolve_executable,
                    capture_output=True,
                    text=input_data is None,
                    cwd=str(cwd) if cwd else None,
                    input=input_data,
                    env=run_env,
                    timeout=timeout,
                )
                # Ensure result.stdout/stderr are strings or bytes before writing
                # This handles MagicMock returned by patched subprocess.run in tests
                if result.stdout:
                    if isinstance(result.stdout, str):
                        sys.stdout.write(result.stdout)
                    elif isinstance(result.stdout, bytes):
                        sys.stdout.write(result.stdout.decode(errors="replace"))
                if result.stderr:
                    if isinstance(result.stderr, str):
                        sys.stderr.write(result.stderr)
                    elif isinstance(result.stderr, bytes):
                        sys.stderr.write(result.stderr.decode(errors="replace"))

        if check and result.returncode != 0:
            # subprocess.run doesn't raise CalledProcessError unless check=True,
            # but we want to control the exception type and message.
            # We raise it here so backoff can catch it.
            raise subprocess.CalledProcessError(
                result.returncode, args, result.stdout, result.stderr
            )

        return result

    try:
        return _run_with_backoff()
    except subprocess.CalledProcessError as e:
        error_msg = check_err_msg or f"Command failed: {cmd_str}"
        raise click.ClickException(f"{error_msg} (exit code {e.returncode})") from e


def run_resolved(
    args: list[str], *, resolve_executable: bool = True, **kwargs
) -> subprocess.CompletedProcess:
    """Wrapper around subprocess.run with optional executable resolution.

    Args:
        args: Command and arguments as a list of strings.
        resolve_executable: If True, resolve the executable path using require_tool.
            Defaults to True.
        **kwargs: Additional keyword arguments passed to subprocess.run.

    Raises:
        ToolNotFoundError: If resolve_executable is True and the tool cannot be found.

    Returns:
        CompletedProcess instance.
    """
    if isinstance(args, str):
        raise ValueError("args must be a list of strings, not a single string.")

    if resolve_executable and args:
        executable = args[0]
        # Create a shallow copy to avoid modifying the original list passed by reference
        args = args.copy()
        args[0] = _tools.require_tool(executable)

    return subprocess.run(args, **kwargs)


def popen_resolved(
    args: list[str], *, resolve_executable: bool = True, **kwargs
) -> subprocess.Popen:
    """Wrapper around subprocess.Popen with optional executable resolution.

    Args:
        args: Command and arguments as a list of strings.
        resolve_executable: If True, resolve the executable path using require_tool.
            Defaults to True.
        **kwargs: Additional keyword arguments passed to subprocess.Popen.

    Raises:
        ToolNotFoundError: If resolve_executable is True and the tool cannot be found.

    Returns:
        Popen instance.
    """
    if isinstance(args, str):
        raise ValueError("args must be a list of strings, not a single string.")

    if resolve_executable and args:
        executable = args[0]
        # Create a shallow copy to avoid modifying the original list passed by reference
        args = args.copy()
        args[0] = _tools.require_tool(executable)

    return subprocess.Popen(args, **kwargs)
