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

"""Tests for the ``agents-cli run`` command."""

import base64
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner

from google.agents.cli.main import main
from google.agents.cli.run._local_server import ServerInfo
from google.agents.cli.run.cmd_run import _is_agent_runtime_url


@pytest.fixture(autouse=True)
def setup_project_root(fs):
    fs.create_file("agents-cli-manifest.yaml", contents="{}")
    fs.create_dir("app")


def _mock_project_config(**kwargs):
    """Create a mock ProjectConfig with defaults."""
    from google.agents.cli._project import ProjectConfig

    return ProjectConfig(**kwargs)


class TestRunCommand:
    def test_run_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["run", "--help"])
        assert result.exit_code == 0
        assert "--file" in result.output
        assert "--session-id" in result.output

    def test_run_local_starts_server_and_queries(self):
        """Local run should ensure a server is up and query via ADK SSE."""
        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=True))
        mock_query = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "Hello agent"])
            assert result.exit_code == 0
            mock_ensure.assert_called_once()
            mock_query.assert_called_once()
            # Verify it queried 127.0.0.1 on the port returned by ensure_server
            assert mock_query.call_args.kwargs["service_url"] == "http://127.0.0.1:18080"

    def test_run_local_stops_server_by_default(self):
        """Local run without --start-server should stop the server at the end."""
        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=True))
        mock_query = MagicMock()
        mock_stop = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
            patch("google.agents.cli.run.cmd_run.stop_server", mock_stop),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "Hello"])
            assert result.exit_code == 0
            mock_stop.assert_called_once()

    def test_run_local_persists_server_with_start_server_flag(self):
        """Local run with --start-server should NOT stop the server at the end."""
        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=True))
        mock_query = MagicMock()
        mock_stop = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
            patch("google.agents.cli.run.cmd_run.stop_server", mock_stop),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "--start-server", "Hello"])
            assert result.exit_code == 0
            mock_stop.assert_not_called()

    def test_run_local_keeps_reused_server(self):
        """A plain run that reuses an already-running server (e.g. one started
        with --start-server) must NOT tear it down at the end."""
        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=False))
        mock_query = MagicMock()
        mock_stop = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
            patch("google.agents.cli.run.cmd_run.stop_server", mock_stop),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "Hello"])
            assert result.exit_code == 0
            mock_stop.assert_not_called()

    def test_run_local_stops_server_on_exception(self):
        """Local run should stop the server if a connection error occurs."""
        import requests

        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=True))
        mock_query = MagicMock(side_effect=requests.ConnectionError("Connection refused"))
        mock_stop = MagicMock()

        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
            patch("google.agents.cli.run.cmd_run.stop_server", mock_stop),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "Hello agent"])
            # The exception is raised, so result.exit_code should be non-zero
            assert result.exit_code != 0
            mock_stop.assert_called_once()

    def test_run_force_stops_reused_server_on_connection_error(self):
        """A connection error means the (even reused) local server is wedged,
        so it should be force-stopped to let a retry start fresh."""
        import requests

        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=False))
        mock_query = MagicMock(side_effect=requests.ConnectionError("Connection refused"))
        mock_stop = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
            patch("google.agents.cli.run.cmd_run.stop_server", mock_stop),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "Hello agent"])
            assert result.exit_code != 0
            mock_stop.assert_called_once()

    def test_run_keeps_reused_server_on_app_error(self):
        """An app-level error (e.g. an HTTP 500 surfaced as a ClickException)
        does NOT mean the server is wedged, so a reused server must be left
        alive rather than torn down."""
        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=False))
        mock_query = MagicMock(side_effect=click.ClickException("Failed to run agent"))
        mock_stop = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
            patch("google.agents.cli.run.cmd_run.stop_server", mock_stop),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "Hello agent"])
            assert result.exit_code != 0
            mock_stop.assert_not_called()

    def test_run_prints_project_root_once(self, fs):
        """The project-root line must print exactly once — the teardown path
        must not re-resolve (and re-print) the root after the response. Run
        from a subdirectory so resolving the root actually emits the line."""
        fs.create_dir("sub")
        os.chdir("sub")
        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=True))
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", MagicMock()),
            patch("google.agents.cli.run.cmd_run.stop_server", MagicMock()),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "Hello"])
            assert result.exit_code == 0
            assert result.output.count("Using project root directory") == 1

    def test_run_stop_server(self):
        """--stop-server should call stop_server and exit."""
        mock_stop = MagicMock(return_value=True)
        with (
            patch("google.agents.cli.run.cmd_run.stop_server", mock_stop),
        ):
            runner = CliRunner()
            runner.invoke(main, ["run", "--stop-server"])
            mock_stop.assert_called_once()

    def test_run_url_requires_mode(self):
        """--url without --mode should fail with a usage error."""
        runner = CliRunner()
        result = runner.invoke(
            main, ["run", "--url", "https://my-agent.run.app", "Hello"]
        )
        assert result.exit_code != 0
        assert "--mode is required" in result.output

    def test_run_url_a2a_mode(self):
        """--url --mode a2a should dispatch via A2A protocol."""
        mock_dispatch = MagicMock()

        with (
            patch(
                "google.agents.cli.run.cmd_run._build_remote_headers",
                return_value={"Authorization": "Bearer fake"},
            ),
            patch(
                "google.agents.cli.run.cmd_run._dispatch_query",
                mock_dispatch,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                ["run", "--url", "https://my-agent.run.app", "--mode", "a2a", "Hello"],
            )
            assert result.exit_code == 0, result.output
            assert (
                mock_dispatch.call_args.kwargs["service_url"]
                == "https://my-agent.run.app"
            )
            assert mock_dispatch.call_args.kwargs["mode"] == "a2a"

    def test_run_url_adk_mode(self):
        """--url --mode adk should dispatch via ADK SSE."""
        mock_dispatch = MagicMock()

        with (
            patch(
                "google.agents.cli.run.cmd_run._build_remote_headers",
                return_value={"Authorization": "Bearer fake"},
            ),
            patch(
                "google.agents.cli.run.cmd_run._dispatch_query",
                mock_dispatch,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                ["run", "--url", "https://my-agent.run.app", "--mode", "adk", "Hello"],
            )
            assert result.exit_code == 0, result.output
            assert mock_dispatch.call_args.kwargs["mode"] == "adk"

    def test_is_agent_runtime_url(self):
        """Agent Runtime URL detection."""
        ae = "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/reasoningEngines/123"
        assert _is_agent_runtime_url(ae) is True
        assert _is_agent_runtime_url("https://my-agent.run.app") is False
        assert _is_agent_runtime_url("http://localhost:8080") is False

    def test_run_url_adk_mode_agent_runtime(self):
        """--url --mode adk with an Agent Runtime URL should dispatch via ADK."""
        mock_dispatch = MagicMock()

        with (
            patch(
                "google.agents.cli.run.cmd_run._build_remote_headers",
                return_value={"Authorization": "Bearer fake"},
            ),
            patch(
                "google.agents.cli.run.cmd_run._dispatch_query",
                mock_dispatch,
            ),
        ):
            ae_url = "https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1/reasoningEngines/123"
            runner = CliRunner()
            result = runner.invoke(
                main, ["run", "--url", ae_url, "--mode", "adk", "Hello"]
            )
            assert result.exit_code == 0, result.output
            assert mock_dispatch.call_args.kwargs["service_url"] == ae_url
            assert mock_dispatch.call_args.kwargs["mode"] == "adk"

    def test_run_url_custom_headers(self):
        """--header should override auto-detected auth."""
        mock_dispatch = MagicMock()

        with (
            patch(
                "google.agents.cli.run.cmd_run._dispatch_query",
                mock_dispatch,
            ),
            patch(
                "google.agents.cli.run.cmd_run.get_id_token",
                side_effect=Exception("no creds"),
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "run",
                    "--url",
                    "https://example.com",
                    "--mode",
                    "a2a",
                    "-H",
                    "Authorization: Bearer custom-token",
                    "Hello",
                ],
            )
            assert result.exit_code == 0, result.output
            headers = mock_dispatch.call_args.kwargs["headers"]
            assert headers["Authorization"] == "Bearer custom-token"

    def test_run_url_with_app_name_skips_project_root(self, fs):
        """--url + --app-name should not require agents-cli-manifest.yaml."""
        # Re-create an empty cwd with NO agents-cli-manifest.yaml to verify the
        # project-root requirement is bypassed when --app-name is given.
        fs.reset()
        fs.create_dir("/empty")
        os.chdir("/empty")
        mock_dispatch = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run._build_remote_headers",
                return_value={"Authorization": "Bearer fake"},
            ),
            patch(
                "google.agents.cli.run.cmd_run._dispatch_query",
                mock_dispatch,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "run",
                    "--url",
                    "https://my-agent.run.app",
                    "--mode",
                    "adk",
                    "--app-name",
                    "their_agent",
                    "Hello",
                ],
            )
            assert result.exit_code == 0, result.output
            assert mock_dispatch.call_args[1]["app_name"] == "their_agent"

    def test_run_trace_to_cloud_forwards_to_ensure_server(self):
        """--trace-to-cloud should be forwarded to ensure_server."""
        mock_ensure = MagicMock(return_value=ServerInfo(18080, started=True))
        mock_query = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch("google.agents.cli.run.cmd_run.ensure_server", mock_ensure),
            patch("google.agents.cli.run.cmd_run._query_adk_sse", mock_query),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["run", "--trace-to-cloud", "Hello"])
            assert result.exit_code == 0
            assert mock_ensure.call_args.kwargs.get("trace_to_cloud") is True

    def test_run_trace_to_cloud_warns_with_url(self):
        """--trace-to-cloud with --url should emit a warning."""
        mock_dispatch = MagicMock()
        with (
            patch(
                "google.agents.cli.run.cmd_run._build_remote_headers",
                return_value={"Authorization": "Bearer fake"},
            ),
            patch(
                "google.agents.cli.run.cmd_run._dispatch_query",
                mock_dispatch,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "run",
                    "--url",
                    "https://my-agent.run.app",
                    "--mode",
                    "adk",
                    "--trace-to-cloud",
                    "Hello",
                ],
            )
            assert result.exit_code == 0, result.output
            assert "--trace-to-cloud has no effect" in result.output

    def test_run_url_missing_mode_errors_before_project_lookup(self, fs):
        """--url without --mode should fail with a usage error, not a project-not-found error."""
        fs.reset()
        fs.create_dir("/empty")
        os.chdir("/empty")
        runner = CliRunner()
        result = runner.invoke(
            main, ["run", "--url", "https://my-agent.run.app", "Hello"]
        )
        assert result.exit_code != 0
        assert "--mode is required" in result.output
        assert "manifest" not in result.output.lower()


# A 1x1 transparent PNG, the smallest valid PNG payload. Used as the inline
# artifact body in artifact-saving tests so we exercise the URL-safe base64
# decode path with real bytes.
_TINY_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xfc\xff"
    b"\xff?\x03\x00\x05\xfe\x02\xfe\xa3\xf6\x9b\x9b\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _sse_event(parts: list[dict], author: str = "root_agent") -> str:
    """Build a single ``data: {...}`` SSE line for the given content parts."""
    payload = {"content": {"parts": parts, "role": "model"}, "author": author}
    return f"data: {json.dumps(payload)}"


def _mock_run_sse(sse_lines: list[str]) -> MagicMock:
    """Build a ``requests.post`` side effect that handles the two calls
    ``_query_adk_sse`` makes: session-create (returns JSON) and run_sse
    (returns a streaming response yielding *sse_lines*).
    """
    session_resp = MagicMock(ok=True, status_code=200)
    session_resp.json.return_value = {"id": "test-session-id"}

    stream_resp = MagicMock(ok=True, status_code=200)
    stream_resp.iter_lines.return_value = iter(sse_lines)
    stream_resp.__enter__ = lambda self: self
    stream_resp.__exit__ = lambda self, *a: None

    def post_side_effect(url, *args, **kwargs):
        if url.endswith("/run_sse"):
            return stream_resp
        return session_resp

    return MagicMock(side_effect=post_side_effect)


class TestRunArtifactSaving:
    """End-to-end tests for inline artifact handling in ``agents-cli run``.

    These exercise the public ``run`` Click command — mocking only the HTTP
    boundary (``requests.post``) so the real SSE parsing, base64 decoding,
    and on-disk artifact writing run inside the test.
    """

    def _invoke_with_sse(self, sse_lines: list[str]):
        with (
            patch(
                "google.agents.cli.run.cmd_run.read_project_config",
                return_value=_mock_project_config(),
            ),
            patch(
                "google.agents.cli.run.cmd_run.ensure_server",
                return_value=ServerInfo(18080, started=True),
            ),
            patch(
                "google.agents.cli.run.cmd_run.requests.post",
                _mock_run_sse(sse_lines),
            ),
        ):
            return CliRunner().invoke(main, ["run", "Generate an image"])

    def test_inline_image_saves_to_project_artifacts_dir(self, fs):
        """A single inline image should be saved under
        ``.google-agents-cli/artifacts/`` and listed in the footer."""
        b64 = base64.urlsafe_b64encode(_TINY_PNG_BYTES).decode()
        result = self._invoke_with_sse(
            [_sse_event([{"inlineData": {"mimeType": "image/png", "data": b64}}])]
        )
        assert result.exit_code == 0, result.output
        assert "Artifacts:" in result.output

        # Exactly one .png artifact, in the expected directory, with our bytes.
        artifacts_dir = Path(".google-agents-cli/artifacts")
        pngs = list(artifacts_dir.glob("*.png"))
        assert len(pngs) == 1
        assert pngs[0].read_bytes() == _TINY_PNG_BYTES
        # Path printed in footer should match the file we found.
        assert str(pngs[0]) in result.output

    def test_corrupt_base64_warns_and_continues(self, fs):
        """Undecodable inline data should print a warning, save no file, and
        leave the CLI exit code at 0 (the run as a whole still succeeded)."""
        result = self._invoke_with_sse(
            [
                _sse_event(
                    [{"inlineData": {"mimeType": "image/png", "data": "not!base64@@"}}]
                )
            ]
        )
        assert result.exit_code == 0, result.output
        assert "Warning: could not decode inline image/png artifact" in result.output
        # No file written, no footer printed.
        artifacts_dir = Path(".google-agents-cli/artifacts")
        if artifacts_dir.exists():
            assert list(artifacts_dir.iterdir()) == []
        assert "Artifacts:" not in result.output

    def test_session_footer_prints_resume_command(self, fs):
        """The session footer should surface the id and a copy-pasteable
        resume command (so users don't have to reconstruct it)."""
        result = self._invoke_with_sse([_sse_event([{"text": "hi"}])])
        assert result.exit_code == 0, result.output
        # Labelled id line — relied on by the integration/e2e `Session:` regex.
        assert "Session: test-session-id" in result.output
        # Runnable resume command with the id baked in.
        assert (
            'Resume with: agents-cli run "<message>" --session-id test-session-id'
            in result.output
        )
