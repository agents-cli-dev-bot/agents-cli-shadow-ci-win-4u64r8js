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

"""Tests for the _local_server module."""

import json
import subprocess
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from google.agents.cli.run._local_server import (
    _start_server,
    ensure_server,
    stop_server,
)

_PID_FILE = ".google-agents-cli/run_server.json"


def _write_pid(root, *, pid, port=18080, last_activity=None, trace_to_cloud=False):
    """Write a PID file directly for test setup."""
    now = last_activity or datetime.now(UTC).isoformat()
    path = root / _PID_FILE
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "pid": pid,
                "port": port,
                "started_at": now,
                "last_activity": now,
                "trace_to_cloud": trace_to_cloud,
            }
        )
    )


def _read_pid(root) -> dict | None:
    """Read PID file directly for test assertions."""
    path = root / _PID_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text())


@pytest.fixture
def project_root(tmp_path):
    """Create a temporary project root with .google-agents-cli directory."""
    adk_dir = tmp_path / ".google-agents-cli"
    adk_dir.mkdir()
    return tmp_path


class TestEnsureServer:
    @pytest.fixture(autouse=True)
    def mock_internal_helpers(self):
        """Mock internal helpers to avoid real network/process interactions."""
        with (
            patch("google.agents.cli.run._local_server._is_server_alive") as mock_alive,
            patch("google.agents.cli.run._local_server._wait_for_port") as mock_wait,
            patch("google.agents.cli.run._local_server._find_free_port") as mock_port,
            patch("google.agents.cli.run._local_server._start_server") as mock_start,
            patch("google.agents.cli.run._local_server._cleanup") as mock_cleanup,
        ):
            mock_alive.return_value = False
            mock_port.return_value = 18080
            mock_start.return_value = 12345
            yield {
                "alive": mock_alive,
                "wait": mock_wait,
                "port": mock_port,
                "start": mock_start,
                "cleanup": mock_cleanup,
            }

    def test_reuses_existing_server(self, project_root, mock_internal_helpers):
        """When a server is already running, ensure_server returns its port."""
        mock_internal_helpers["alive"].return_value = True
        _write_pid(project_root, pid=777, port=19950)

        port, started = ensure_server(project_root, "app")
        assert port == 19950
        assert started is False
        mock_internal_helpers["start"].assert_not_called()

    def test_reuses_server_updates_activity(self, project_root, mock_internal_helpers):
        """Reusing a server should update last_activity timestamp."""
        mock_internal_helpers["alive"].return_value = True
        _write_pid(project_root, pid=777, port=19951)
        info_before = _read_pid(project_root)

        ensure_server(project_root, "app")
        info_after = _read_pid(project_root)

        assert info_after is not None
        assert info_before is not None
        assert info_after["last_activity"] >= info_before["last_activity"]

    def test_starts_new_when_no_pid_file(self, project_root, mock_internal_helpers):
        """When no PID file exists, ensure_server starts a new server."""
        port, started = ensure_server(project_root, "app")
        assert port == 18080
        assert started is True
        info = _read_pid(project_root)
        assert info is not None
        assert info["pid"] == 12345
        assert info["port"] == 18080

    def test_replaces_stale_server(self, project_root, mock_internal_helpers):
        """When PID file points to a dead process, starts a new server."""
        # _is_server_alive returns False by default in our mock fixture
        _write_pid(project_root, pid=9999, port=19952)

        ensure_server(project_root, "app")
        info = _read_pid(project_root)
        assert info is not None
        assert info["pid"] == 12345
        mock_internal_helpers["cleanup"].assert_called_once()

    def test_replaces_idle_server(self, project_root, mock_internal_helpers):
        """When a server has been idle beyond the timeout, replace it."""
        mock_internal_helpers["alive"].return_value = True
        # Create a server with last_activity 1 hour ago
        old_time = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        _write_pid(project_root, pid=777, port=19953, last_activity=old_time)

        # Use a short idle timeout so the old server is considered stale
        ensure_server(project_root, "app", idle_timeout=60)

        # Should have started a new server
        info = _read_pid(project_root)
        assert info is not None
        assert info["pid"] == 12345
        mock_internal_helpers["cleanup"].assert_called_once()

    def test_keeps_active_server(self, project_root, mock_internal_helpers):
        """A server within idle timeout should be reused, not replaced."""
        mock_internal_helpers["alive"].return_value = True
        _write_pid(project_root, pid=777, port=19954)

        port, started = ensure_server(project_root, "app", idle_timeout=60)
        assert port == 19954
        assert started is False
        info = _read_pid(project_root)
        assert info is not None
        assert info["pid"] == 777


class TestStartServerTraceToCloud:
    @patch.object(subprocess, "Popen")
    def test_trace_to_cloud_appends_flag(self, mock_popen, project_root):
        """_start_server includes --trace_to_cloud when trace_to_cloud=True."""
        mock_popen.return_value = MagicMock(pid=12345)
        _start_server(project_root, "app", 18080, trace_to_cloud=True)
        cmd = mock_popen.call_args[0][0]
        assert "--trace_to_cloud" in cmd
        assert cmd[-1] == "."

    @patch("google.agents.cli.run._local_server._is_server_alive", return_value=False)
    @patch("google.agents.cli.run._local_server._wait_for_port")
    @patch("google.agents.cli.run._local_server._start_server", return_value=12345)
    def test_ensure_server_forwards_trace_to_cloud(
        self, mock_start, _mock_wait, _mock_alive, project_root
    ):
        """ensure_server passes trace_to_cloud through to _start_server."""
        ensure_server(project_root, "app", trace_to_cloud=True)
        mock_start.assert_called_once()
        assert mock_start.call_args.kwargs.get("trace_to_cloud") is True

    @patch("google.agents.cli.run._local_server._is_server_alive", return_value=True)
    def test_reuse_warns_when_trace_to_cloud_requested(
        self, _mock_alive, project_root, capsys
    ):
        """Reusing a non-tracing server with trace_to_cloud=True should warn."""
        _write_pid(project_root, pid=777, port=19955, trace_to_cloud=False)

        port, started = ensure_server(project_root, "app", trace_to_cloud=True)
        assert port == 19955
        assert started is False
        captured = capsys.readouterr()
        assert "without --trace-to-cloud" in captured.err


class TestStopServer:
    def test_returns_false_when_no_server(self, project_root):
        """stop_server returns False when no PID file exists."""
        assert stop_server(project_root) is False

    @patch("google.agents.cli.run._local_server._cleanup")
    def test_stops_running_server(self, mock_cleanup, project_root):
        """stop_server terminates processes and removes PID file."""
        _write_pid(project_root, pid=999, port=18080)
        result = stop_server(project_root)
        assert result is True
        mock_cleanup.assert_called_once()
