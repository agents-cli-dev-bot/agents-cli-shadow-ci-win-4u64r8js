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

"""Integration tests for the ``agents-cli run`` command.

Tests scaffold a real agent project, start a local server, and
exercise the run command with various options (basic query, session
continuity, multimodal file attachment).
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import socket
import subprocess
import tempfile
import time
from datetime import datetime

import backoff
import click
import pytest
from rich.console import Console

from google.agents.cli.run._local_server import get_server_port
from tests.integration.utils import run_command, run_query

console = Console()

_CMD_PREFIX = ["python", "-m", "google.agents.cli.main"]
_SESSION_RE = re.compile(r"Session:\s+(\S+)")
# Use a non-default agent directory so URL-mode tests would catch any
# regression that hardcodes ``app_name`` to ``"app"``.
_AGENT_DIRECTORY = "my_agent"


@backoff.on_exception(backoff.expo, click.ClickException, max_tries=5, factor=6)
def start_local_server(cwd: pathlib.Path) -> None:
    """Start the local background server by sending a warmup query.

    Retries on failure because A2A servers may accept connections
    before their routes are fully registered.
    """
    run_command(
        [*_CMD_PREFIX, "run", "--start-server", "What can you help me with?"],
        cwd,
        "Starting local server",
    )


def stop_local_server(cwd: pathlib.Path) -> None:
    """Stop the local background server."""
    run_command([*_CMD_PREFIX, "run", "--stop-server"], cwd, "Stopping local server")


def extract_session_id(output: str) -> str | None:
    """Parse ``Session: <id>`` from run command output."""
    match = _SESSION_RE.search(output)
    return match.group(1) if match else None


def create_test_file(
    suffix: str = ".txt", content: bytes = b"test content"
) -> pathlib.Path:
    """Create a temporary file for multimodal tests."""
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    f.write(content)
    f.close()
    return pathlib.Path(f.name)


def read_local_server_port(project_dir: pathlib.Path) -> int:
    """Return the port of the background ``adk api_server``."""
    port = get_server_port(project_dir)
    assert port is not None, "Local server is not running"
    return port


def find_free_port() -> int:
    """Best-effort free port lookup (TOCTOU race possible under xdist)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_http(url: str, timeout: int = 60) -> None:
    """Poll *url* with HTTP GET until any response (or timeout).

    Stronger than a TCP connect: FastAPI's ``lifespan`` mounts routes
    (e.g. A2A endpoints) *after* the port opens.  Polling with HTTP
    ensures the route table is ready before we hand off to the test.
    """
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout
    last_exc: Exception | None = None
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except urllib.error.HTTPError:
            # Any HTTP response (404, 405, etc.) means routing is up.
            return
        except (urllib.error.URLError, OSError) as exc:
            last_exc = exc
            time.sleep(0.5)
    raise RuntimeError(
        f"Server at {url} not ready within {timeout}s (last error: {last_exc})"
    )


TARGET_DIR = "target"


def _get_combination() -> tuple[str, str, list[str] | None]:
    """Read the agent combination from ``_TEST_AGENT_COMBINATION``.

    Falls back to ``("adk", "cloud_run", None)`` when the env var is
    not set.  Session type defaults are handled by the CLI itself
    (``--auto-approve`` implies ``in_memory``).
    """
    env = os.environ.get("_TEST_AGENT_COMBINATION")
    if not env:
        return ("adk", "cloud_run", None)

    parts = env.split(",")
    agent, target = parts[0], parts[1]
    extra = parts[2:] if len(parts) > 2 else None
    return (agent, target, extra)


@pytest.fixture(scope="module")
def project_path() -> pathlib.Path:
    """Scaffold a project, install deps, start the local server.

    Yields the project path.  Stops the server on teardown.
    """
    agent, deployment_target, extra_params = _get_combination()
    timestamp = datetime.now().strftime("%H%M%S")
    project_name = f"r-{agent[:4]}-{deployment_target[:3]}-{timestamp}".replace("_", "-")
    project_dir = pathlib.Path(TARGET_DIR) / project_name

    os.makedirs(TARGET_DIR, exist_ok=True)

    # Scaffold the project.
    cmd = [
        "python",
        "-m",
        "google.agents.cli.main",
        "create",
        project_name,
        "--agent",
        agent,
        "--deployment-target",
        deployment_target,
        "--region",
        "europe-west4",
        "--auto-approve",
        "--skip-checks",
    ]
    if extra_params:
        cmd.extend(extra_params)
    # Default to a non-default agent directory so the URL-mode tests
    # exercise the ``app_name != "app"`` code path.  Skip when the
    # caller already supplied one via ``_TEST_AGENT_COMBINATION``.
    if not extra_params or "--agent-directory" not in extra_params:
        cmd.extend(["--agent-directory", _AGENT_DIRECTORY])

    run_command(cmd, pathlib.Path(TARGET_DIR), "Scaffolding project")

    # Install dependencies.
    run_command(
        ["python", "-m", "google.agents.cli.main", "install"],
        project_dir,
        "Installing dependencies",
        stream_output=False,
    )

    # Start the local server via a warmup query.
    start_local_server(project_dir)

    yield project_dir

    # Teardown — stop the server.
    try:
        stop_local_server(project_dir)
    except Exception as e:
        console.print(f"[yellow]Warning: failed to stop server: {e}[/]")


class TestRunBasic:
    """Basic run command smoke test."""

    def test_run_returns_response(self, project_path: pathlib.Path) -> None:
        result = run_query(project_path, "What can you help me with?")
        assert result.returncode == 0, (
            f"Run command failed (rc={result.returncode}):\n{result.stderr}"
        )
        assert len(result.stdout.strip()) > 0, "Expected non-empty agent response"


class TestRunWithSessionId:
    """Tests for the ``--session-id`` flag."""

    def test_run_with_session_id(self, project_path: pathlib.Path) -> None:
        # First query — capture session ID.
        result1 = run_query(project_path, "My name is Alice")
        assert result1.returncode == 0, (
            f"First query failed (rc={result1.returncode}):\n{result1.stderr}"
        )
        session_id = extract_session_id(result1.stdout)
        assert session_id is not None, f"Expected session ID in output:\n{result1.stdout}"

        # Second query with same session.
        result2 = run_query(
            project_path,
            "What is my name?",
            extra_args=["--session-id", session_id],
        )
        assert result2.returncode == 0, (
            f"Session query failed (rc={result2.returncode}):\n{result2.stderr}"
        )
        assert len(result2.stdout.strip()) > 0


class TestRunWithFile:
    """Tests for the ``--file`` flag."""

    def test_run_with_file(self, project_path: pathlib.Path) -> None:
        test_file = create_test_file(suffix=".txt", content=b"Hello world")
        try:
            result = run_query(
                project_path,
                "Describe this file",
                extra_args=["--file", str(test_file)],
            )
            assert result.returncode == 0, (
                f"Multimodal query failed (rc={result.returncode}):\n{result.stderr}"
            )
            assert len(result.stdout.strip()) > 0
        finally:
            test_file.unlink(missing_ok=True)


class TestRunUrlMode:
    """Tests for the ``--url --mode adk`` remote-dispatch flow.

    Points the CLI at the same local ``adk api_server`` started by the
    fixture, but exercises the remote code path (``_dispatch_query``
    with a URL).  Combined with the fixture's non-default
    ``--agent-directory``, this catches regressions where ``app_name``
    is hardcoded to ``"app"`` instead of being read from project
    config.
    """

    def test_run_url_adk_mode(self, project_path: pathlib.Path) -> None:
        port = read_local_server_port(project_path)
        result = run_query(
            project_path,
            "Hello over URL",
            extra_args=[
                "--url",
                f"http://localhost:{port}",
                "--mode",
                "adk",
            ],
        )
        assert result.returncode == 0, (
            f"--url --mode adk query failed (rc={result.returncode}):\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert len(result.stdout.strip()) > 0, "Expected non-empty agent response"


def _read_agent_directory(project_dir: pathlib.Path) -> str:
    """Read agent_directory from project configuration."""
    from google.agents.cli._project import read_project_config

    cfg = read_project_config(str(project_dir))
    return cfg.agent_directory


@pytest.fixture(scope="module")
def a2a_server_url(project_path: pathlib.Path):
    """Start uvicorn for the project's ``fast_api_app`` and yield its URL.

    Skips when the agent flavor doesn't expose A2A endpoints (only
    ``adk_a2a`` does).  The project's ``fast_api_app.py`` mounts
    ``/a2a/{agent_directory}`` routes that the bare ``adk api_server``
    used by the local fixture does not expose.

    Note: with the default ``_TEST_AGENT_COMBINATION`` (``adk``), this
    test is skipped — make sure your CI matrix schedules an
    ``adk_a2a`` combination so the A2A URL flow is actually exercised.
    """
    agent, _, _ = _get_combination()
    if agent != "adk_a2a":
        msg = (
            "A2A URL test requires _TEST_AGENT_COMBINATION='adk_a2a,...'. "
            "Skipping — schedule an adk_a2a combo in CI to cover this path."
        )
        console.print(f"[yellow]⚠ {msg}[/]")
        pytest.skip(msg)

    agent_directory = _read_agent_directory(project_path)
    # Agent Runtime targets ship ``agent_runtime_app.py`` instead of
    # ``fast_api_app.py``; the A2A endpoints only exist on the latter.
    if not (project_path / agent_directory / "fast_api_app.py").exists():
        pytest.skip("Project has no fast_api_app.py (likely agent_runtime target)")
    port = find_free_port()
    log_path = project_path / ".google-agents-cli" / "a2a_server.log"
    log_path.parent.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["APP_URL"] = f"http://127.0.0.1:{port}"
    env.setdefault("USE_IN_MEMORY_SESSION", "true")

    cmd = [
        "uv",
        "run",
        "uvicorn",
        f"{agent_directory}.fast_api_app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]

    with open(log_path, "a", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_path),
            stdout=log_file,
            stderr=log_file,
            env=env,
            start_new_session=True,
        )

    try:
        # Poll the agent-card endpoint to confirm A2A routes are mounted
        # (FastAPI's lifespan registers them after the port opens).
        wait_for_http(
            f"http://127.0.0.1:{port}/a2a/{agent_directory}/.well-known/agent-card.json"
        )
        yield f"http://127.0.0.1:{port}"
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass


class TestRunUrlA2aMode:
    """Tests for the ``--url --mode a2a`` remote-dispatch flow.

    Spins up the project's ``fast_api_app`` (which mounts
    ``/a2a/{agent_directory}`` routes) and queries it via the CLI.
    Catches regressions where ``app_name`` is hardcoded to ``"app"``
    in the A2A endpoint path.
    """

    def test_run_url_a2a_mode(
        self, project_path: pathlib.Path, a2a_server_url: str
    ) -> None:
        result = run_query(
            project_path,
            "Hello over A2A",
            extra_args=["--url", a2a_server_url, "--mode", "a2a"],
        )
        assert result.returncode == 0, (
            f"--url --mode a2a query failed (rc={result.returncode}):\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert len(result.stdout.strip()) > 0, "Expected non-empty agent response"
