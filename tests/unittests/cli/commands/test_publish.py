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

"""Tests for publish command."""

import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest
import requests
from click.testing import CliRunner

from google.agents.cli.publish.cmd_publish import (
    get_discovery_engine_endpoint,
    get_gemini_enterprise_console_url,
    get_project_number,
    list_gemini_enterprise_apps,
    parse_agent_runtime_id,
    register_gemini_enterprise,
)


def _last_json_line(output: str) -> dict:
    """Return the parsed last JSON object emitted on stdout."""
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{"):
            return json.loads(stripped)
    raise AssertionError(f"No JSON line found in output:\n{output}")


class TestPublishGeminiEnterpriseCommand:
    """Tests for register_gemini_enterprise command."""

    @patch("google.agents.cli.publish.cmd_publish.list_gemini_enterprise_apps")
    @patch("google.agents.cli.publish.cmd_publish.get_project_number")
    def test_publish_list_apps_success(
        self,
        mock_get_project_number: MagicMock,
        mock_list_apps: MagicMock,
    ) -> None:
        """Non-interactive --list emits a JSON apps payload."""
        mock_get_project_number.return_value = "12345"
        mock_list_apps.return_value = [
            {
                "name": "projects/123/locations/global/collections/default_collection/engines/engine1",
                "displayName": "App 1",
            }
        ]
        runner = CliRunner()

        result = runner.invoke(
            register_gemini_enterprise,
            ["--list", "--project-id", "test-project"],
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        payload = _last_json_line(result.output)
        # The same app is surfaced across all 3 searched locations
        assert len(payload["apps"]) == 3
        assert payload["apps"][0]["display_name"] == "App 1"
        assert payload["apps"][0]["name"].startswith("projects/123")
        assert mock_list_apps.call_count == 3

    @patch("google.agents.cli.publish.cmd_publish.list_gemini_enterprise_apps")
    @patch("google.agents.cli.publish.cmd_publish.get_project_number")
    def test_publish_list_apps_no_apps(
        self,
        mock_get_project_number: MagicMock,
        mock_list_apps: MagicMock,
    ) -> None:
        """Non-interactive --list emits an empty apps payload when none exist."""
        mock_get_project_number.return_value = "12345"
        mock_list_apps.return_value = []
        runner = CliRunner()

        result = runner.invoke(
            register_gemini_enterprise,
            ["--list", "--project-id", "test-project"],
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        assert _last_json_line(result.output) == {"apps": []}
        assert mock_list_apps.call_count == 3

    @patch("google.agents.cli.publish.cmd_publish.list_gemini_enterprise_apps")
    @patch("google.agents.cli.publish.cmd_publish.get_project_number")
    def test_publish_list_apps_interactive_table(
        self,
        mock_get_project_number: MagicMock,
        mock_list_apps: MagicMock,
    ) -> None:
        """Interactive --list renders a table instead of JSON."""
        mock_get_project_number.return_value = "12345"
        mock_list_apps.side_effect = [
            [
                {
                    "name": "projects/123/locations/global/collections/default_collection/engines/engine1",
                    "displayName": "App 1",
                }
            ],
            [],
            [],
        ]
        runner = CliRunner()

        result = runner.invoke(
            register_gemini_enterprise,
            ["--list", "--interactive", "--project-id", "test-project"],
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        assert "Gemini Enterprise Apps" in result.output
        assert "App 1" in result.output
        assert '"apps"' not in result.output  # no JSON emitted in interactive mode

    @patch("google.agents.cli.publish.cmd_publish.list_gemini_enterprise_apps")
    @patch("google.agents.cli.publish.cmd_publish.get_project_number")
    def test_publish_list_stdout_is_pure_json(
        self,
        mock_get_project_number: MagicMock,
        mock_list_apps: MagicMock,
    ) -> None:
        """Non-interactive --list: stdout is JSON only, prose goes to stderr."""
        mock_get_project_number.return_value = "12345"
        mock_list_apps.side_effect = [
            [
                {
                    "name": "projects/123/locations/global/collections/default_collection/engines/engine1",
                    "displayName": "App 1",
                }
            ],
            [],
            [],
        ]
        runner = CliRunner(mix_stderr=False)

        result = runner.invoke(
            register_gemini_enterprise,
            ["--list", "--project-id", "test-project"],
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        # The whole of stdout parses as one JSON object — no prose to strip.
        payload = json.loads(result.stdout)
        assert payload["apps"][0]["display_name"] == "App 1"

    @patch("google.agents.cli.publish.cmd_publish.resolve_gcp_project")
    @patch("google.agents.cli.publish.cmd_publish.get_agent_runtime_metadata")
    @patch("google.agents.cli.publish.cmd_publish.register_agent")
    @patch(
        "google.agents.cli.publish.cmd_publish.check_and_upgrade_sdk_for_agent_runtime"
    )
    def test_publish_register_stdout_is_pure_json(
        self,
        mock_check_sdk: MagicMock,
        mock_register: MagicMock,
        mock_get_metadata: MagicMock,
        mock_resolve_project: MagicMock,
    ) -> None:
        """Non-interactive register: stdout is the JSON result only, prose to stderr.

        Deliberately does not mock display_welcome_banner: the real banner prints
        to stdout, so this guards that it is suppressed in non-interactive mode.
        """
        mock_check_sdk.return_value = True
        mock_get_metadata.return_value = ("My Agent", "AI Agent")
        mock_register.return_value = ({"name": "agents/xyz"}, "created")
        mock_resolve_project.return_value = "test-project"
        runner = CliRunner(mix_stderr=False)

        result = runner.invoke(
            register_gemini_enterprise,
            [
                "--registration-type",
                "adk",
                "--agent-runtime-id",
                "projects/123/locations/us-central1/reasoningEngines/456",
                "--gemini-enterprise-app-id",
                "projects/123/locations/global/collections/default_collection/engines/my-app",
                "--project-id",
                "test-project",
            ],
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["status"] == "ok"
        assert payload["agent_name"] == "agents/xyz"
        # Human prose is on stderr, not stdout.
        assert "registration mode" in result.stderr
        assert "registration mode" not in result.stdout

    @patch("google.agents.cli.publish.cmd_publish.get_project_number")
    def test_publish_list_apps_no_project_number(
        self, mock_get_project_number: MagicMock
    ) -> None:
        """Test that --list flag fails when project number lookup fails."""
        mock_get_project_number.return_value = None
        runner = CliRunner()

        result = runner.invoke(
            register_gemini_enterprise,
            ["--list", "--project-id", "test-project"],
        )

        assert result.exit_code != 0
        assert "Could not resolve project number for 'test-project'" in result.output

    @patch("google.agents.cli.publish.cmd_publish.fetch_agent_card_from_url")
    @patch("google.agents.cli.publish.cmd_publish.register_a2a_agent")
    @patch("google.agents.cli.publish.cmd_publish.display_welcome_banner")
    def test_publish_a2a_non_interactive_success(
        self,
        mock_welcome: MagicMock,
        mock_register: MagicMock,
        mock_fetch_card: MagicMock,
    ) -> None:
        """Test successful A2A registration in non-interactive mode."""
        runner = CliRunner()

        mock_fetch_card.return_value = {
            "name": "Test Agent",
            "description": "A test agent",
        }
        mock_register.return_value = ({"name": "agents/registered-a2a"}, "created")

        result = runner.invoke(
            register_gemini_enterprise,
            [
                "--registration-type",
                "a2a",
                "--agent-card-url",
                "http://example.com/card.json",
                "--gemini-enterprise-app-id",
                "projects/123/locations/global/collections/default_collection/engines/my-app",
                "--project-id",
                "test-project",
            ],
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        assert "✓ Fetched agent card: Test Agent" in result.output
        mock_fetch_card.assert_called_once_with("http://example.com/card.json")
        mock_register.assert_called_once()
        # Verify arguments passed to register_a2a_agent
        _, kwargs = mock_register.call_args
        assert kwargs["display_name"] == "Test Agent"
        assert kwargs["description"] == "A test agent"
        assert kwargs["project_id"] == "test-project"
        # Non-interactive mode emits a structured JSON result line
        payload = _last_json_line(result.output)
        assert payload["status"] == "ok"
        assert payload["action"] == "created"
        assert payload["registration_type"] == "a2a"
        assert payload["agent_name"] == "agents/registered-a2a"

    @patch("google.agents.cli.publish.cmd_publish.get_agent_runtime_metadata")
    @patch("google.agents.cli.publish.cmd_publish.register_agent")
    @patch(
        "google.agents.cli.publish.cmd_publish.check_and_upgrade_sdk_for_agent_runtime"
    )
    @patch("google.agents.cli.publish.cmd_publish.display_welcome_banner")
    def test_publish_adk_non_interactive_success(
        self,
        mock_welcome: MagicMock,
        mock_check_sdk: MagicMock,
        mock_register: MagicMock,
        mock_get_metadata: MagicMock,
    ) -> None:
        """Test successful ADK registration in non-interactive mode."""
        runner = CliRunner()

        mock_check_sdk.return_value = True
        mock_get_metadata.return_value = ("My Agent", "AI Agent")
        mock_register.return_value = ({"name": "agents/registered-adk"}, "updated")

        result = runner.invoke(
            register_gemini_enterprise,
            [
                "--registration-type",
                "adk",
                "--agent-runtime-id",
                "projects/123/locations/us-central1/reasoningEngines/456",
                "--gemini-enterprise-app-id",
                "projects/123/locations/global/collections/default_collection/engines/my-app",
                "--project-id",
                "test-project",
            ],
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        mock_register.assert_called_once()
        # Verify arguments passed to register_agent
        _, kwargs = mock_register.call_args
        assert (
            kwargs["agent_runtime_id"]
            == "projects/123/locations/us-central1/reasoningEngines/456"
        )
        assert kwargs["display_name"] == "My Agent"
        assert kwargs["description"] == "AI Agent"
        assert kwargs["project_id"] == "test-project"
        # Non-interactive mode emits a structured JSON result line
        payload = _last_json_line(result.output)
        assert payload["status"] == "ok"
        assert payload["action"] == "updated"
        assert payload["registration_type"] == "adk"
        assert payload["agent_name"] == "agents/registered-adk"

    @patch(
        "google.agents.cli.publish.cmd_publish.prompt_for_agent_card_url_with_auto_construct"
    )
    @patch(
        "google.agents.cli.publish.cmd_publish.prompt_for_gemini_enterprise_components"
    )
    @patch("google.agents.cli.publish.cmd_publish.fetch_agent_card_from_url")
    @patch("google.agents.cli.publish.cmd_publish.register_a2a_agent")
    @patch("google.agents.cli.publish.cmd_publish.display_welcome_banner")
    def test_publish_a2a_interactive_success(
        self,
        mock_welcome: MagicMock,
        mock_register: MagicMock,
        mock_fetch_card: MagicMock,
        mock_prompt_components: MagicMock,
        mock_prompt_url: MagicMock,
    ) -> None:
        """Test successful A2A registration in interactive mode."""
        runner = CliRunner()

        mock_prompt_url.return_value = "http://example.com/card.json"
        mock_prompt_components.return_value = (
            "projects/123/locations/global/collections/default_collection/engines/my-app"
        )
        mock_fetch_card.return_value = {
            "name": "Test Agent",
            "description": "A test agent",
        }
        mock_register.return_value = ({"name": "agents/registered-a2a"}, "created")

        result = runner.invoke(
            register_gemini_enterprise,
            ["--interactive"],
            input="1\nMy Agent\nMy Description\n",  # Select A2A, then Display Name, then Description
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        assert "→ A2A registration mode" in result.output
        # Interactive mode does not emit the JSON result line
        assert '"status": "ok"' not in result.output
        mock_prompt_url.assert_called_once()
        mock_prompt_components.assert_called_once()
        mock_fetch_card.assert_called_once_with("http://example.com/card.json")
        mock_register.assert_called_once()

    @patch("google.agents.cli.publish.cmd_publish.prompt_for_agent_runtime_id")
    @patch(
        "google.agents.cli.publish.cmd_publish.prompt_for_gemini_enterprise_components"
    )
    @patch("google.agents.cli.publish.cmd_publish.get_agent_runtime_metadata")
    @patch("google.agents.cli.publish.cmd_publish.register_agent")
    @patch(
        "google.agents.cli.publish.cmd_publish.check_and_upgrade_sdk_for_agent_runtime"
    )
    @patch("google.agents.cli.publish.cmd_publish.display_welcome_banner")
    def test_publish_adk_interactive_success(
        self,
        mock_welcome: MagicMock,
        mock_check_sdk: MagicMock,
        mock_register: MagicMock,
        mock_get_metadata: MagicMock,
        mock_prompt_components: MagicMock,
        mock_prompt_ae_id: MagicMock,
    ) -> None:
        """Test successful ADK registration in interactive mode."""
        runner = CliRunner()

        mock_check_sdk.return_value = True
        mock_prompt_ae_id.return_value = (
            "projects/123/locations/us-central1/reasoningEngines/456"
        )
        mock_prompt_components.return_value = (
            "projects/123/locations/global/collections/default_collection/engines/my-app"
        )
        mock_get_metadata.return_value = ("My Agent", "AI Agent")
        mock_register.return_value = ({"name": "agents/registered-adk"}, "created")

        result = runner.invoke(
            register_gemini_enterprise,
            ["--interactive"],
            input="2\n",  # Select ADK registration type
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        assert "→ ADK registration mode" in result.output
        mock_prompt_ae_id.assert_called_once()
        mock_prompt_components.assert_called_once()
        mock_register.assert_called_once()

    def test_publish_missing_registration_type_non_interactive(self) -> None:
        """Test that missing registration type in non-interactive mode fails."""
        runner = CliRunner()

        result = runner.invoke(
            register_gemini_enterprise,
            [],
            catch_exceptions=False,
        )

        assert result.exit_code == 2
        assert "Usage: gemini-enterprise" in result.output
        assert "--registration-type is required in programmatic mode" in result.output

    @patch("google.agents.cli.publish.cmd_publish.fetch_agent_card_from_url")
    @patch("google.agents.cli.publish.cmd_publish.display_welcome_banner")
    def test_publish_a2a_fetch_card_failure(
        self,
        mock_welcome: MagicMock,
        mock_fetch_card: MagicMock,
    ) -> None:
        """Test that failure to fetch agent card raises ClickException."""
        runner = CliRunner()

        mock_fetch_card.return_value = None

        result = runner.invoke(
            register_gemini_enterprise,
            [
                "--registration-type",
                "a2a",
                "--agent-card-url",
                "http://example.com/card.json",
                "--gemini-enterprise-app-id",
                "projects/123/locations/global/collections/default_collection/engines/my-app",
            ],
            catch_exceptions=False,
        )

        assert result.exit_code == 1
        assert "Failed to fetch agent card" in result.output

    @patch("google.agents.cli.publish.cmd_publish.display_welcome_banner")
    def test_publish_adk_invalid_engine_id(
        self,
        mock_welcome: MagicMock,
    ) -> None:
        """Test that invalid Agent Runtime ID raises ClickException."""
        runner = CliRunner()

        result = runner.invoke(
            register_gemini_enterprise,
            [
                "--registration-type",
                "adk",
                "--agent-runtime-id",
                "invalid-id",
                "--gemini-enterprise-app-id",
                "projects/123/locations/global/collections/default_collection/engines/my-app",
            ],
            catch_exceptions=False,
        )

        assert result.exit_code == 1
        assert "Invalid Agent Runtime ID format" in result.output


class TestGetProjectNumber:
    """Tests for get_project_number function."""

    @patch("google.agents.cli.scaffold.utils.command.subprocess.run")
    @patch(
        "shutil.which", return_value="gcloud"
    )  # Mock shutil.which for consistent test behavior
    def test_get_project_number_from_id(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        """Test getting project number from project ID."""
        mock_result = MagicMock()
        mock_result.stdout = "123456789\n"
        mock_run.return_value = mock_result

        result = get_project_number("my-project-id")

        assert result == "123456789"
        mock_run.assert_called_once_with(
            [
                "gcloud",
                "projects",
                "describe",
                "my-project-id",
                "--format=value(projectNumber)",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=None,
            encoding="utf-8",
            errors="replace",
        )

    @patch("google.agents.cli.scaffold.utils.command.subprocess.run")
    def test_get_project_number_already_number(self, mock_run: MagicMock) -> None:
        """Test that numeric input is returned as-is when lookup fails."""
        mock_run.side_effect = subprocess.CalledProcessError(1, "gcloud")

        result = get_project_number("123456789")

        assert result == "123456789"

    @patch("google.agents.cli.scaffold.utils.command.subprocess.run")
    def test_get_project_number_lookup_fails(self, mock_run: MagicMock) -> None:
        """Test that None is returned when lookup fails for non-numeric input."""
        mock_run.side_effect = subprocess.CalledProcessError(1, "gcloud")

        result = get_project_number("invalid-project")

        assert result is None


class TestGetGeminiEnterpriseConsoleUrl:
    """Tests for get_gemini_enterprise_console_url function."""

    def test_console_url_global(self) -> None:
        """Test console URL construction for global location."""
        ge_app_id = "projects/123456/locations/global/collections/default_collection/engines/my-engine"
        project_id = "my-project"

        result = get_gemini_enterprise_console_url(ge_app_id, project_id)

        expected = (
            "https://console.cloud.google.com/gemini-enterprise/locations/global/"
            "engines/my-engine/overview/dashboard?project=my-project"
        )
        assert result == expected

    def test_console_url_regional(self) -> None:
        """Test console URL construction for regional location."""
        ge_app_id = "projects/123456/locations/eu/collections/default_collection/engines/my-eu-engine"
        project_id = "my-eu-project"

        result = get_gemini_enterprise_console_url(ge_app_id, project_id)

        expected = (
            "https://console.cloud.google.com/gemini-enterprise/locations/eu/"
            "engines/my-eu-engine/overview/dashboard?project=my-eu-project"
        )
        assert result == expected

    def test_console_url_invalid_format(self) -> None:
        """Test that invalid GE app ID returns None."""
        ge_app_id = "invalid-format"
        project_id = "my-project"

        result = get_gemini_enterprise_console_url(ge_app_id, project_id)

        assert result is None


class TestDiscoveryEngineEndpoint:
    """Tests for get_discovery_engine_endpoint function."""

    @pytest.mark.parametrize(
        "location,expected",
        [
            ("global", "https://discoveryengine.googleapis.com"),
            ("eu", "https://eu-discoveryengine.googleapis.com"),
            ("us", "https://us-discoveryengine.googleapis.com"),
        ],
    )
    def test_discovery_engine_endpoints(self, location: str, expected: str) -> None:
        """Test that supported locations return correct endpoints."""
        endpoint = get_discovery_engine_endpoint(location)
        assert endpoint == expected


class TestParseAgentEngineId:
    """Tests for parse_agent_runtime_id function."""

    def test_valid_agent_runtime_id(self) -> None:
        """Test parsing a valid Agent Runtime resource name."""
        agent_id = "projects/123456789/locations/us-central1/reasoningEngines/9876543210"
        result = parse_agent_runtime_id(agent_id)

        assert result is not None
        assert result["project"] == "123456789"
        assert result["location"] == "us-central1"
        assert result["engine_id"] == "9876543210"

    def test_invalid_agent_runtime_id_wrong_format(self) -> None:
        """Test that invalid format returns None."""
        invalid_id = "projects/123/locations/us-central1/engines/123"
        result = parse_agent_runtime_id(invalid_id)
        assert result is None

    def test_invalid_agent_runtime_id_too_short(self) -> None:
        """Test that too short ID returns None."""
        invalid_id = "projects/123/locations/us-central1"
        result = parse_agent_runtime_id(invalid_id)
        assert result is None

    def test_invalid_agent_runtime_id_wrong_keywords(self) -> None:
        """Test that wrong keywords return None."""
        invalid_id = "projects/123/regions/us-central1/reasoningEngines/456"
        result = parse_agent_runtime_id(invalid_id)
        assert result is None


class TestListGeminiEnterpriseApps:
    """Tests for list_gemini_enterprise_apps function."""

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_list_apps_success(
        self, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """Test successfully listing Gemini Enterprise apps."""
        mock_get_token.return_value = "fake-token"
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "engines": [
                {
                    "name": "projects/123/locations/global/collections/default_collection/engines/engine1",
                    "displayName": "Test App 1",
                    "appType": "APP_TYPE_INTRANET",
                },
                {
                    "name": "projects/123/locations/global/collections/default_collection/engines/engine2",
                    "displayName": "Test App 2",
                    "appType": "APP_TYPE_INTRANET",
                },
                {
                    "name": "projects/123/locations/global/collections/default_collection/engines/engine3",
                    "displayName": "Test App 3",
                },
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = list_gemini_enterprise_apps("123", "global")

        assert result is not None
        assert len(result) == 2
        assert result[0]["displayName"] == "Test App 1"
        assert result[1]["displayName"] == "Test App 2"

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_list_apps_empty(
        self, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """Test listing when no apps exist."""
        mock_get_token.return_value = "fake-token"
        mock_response = MagicMock()
        mock_response.json.return_value = {"engines": []}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = list_gemini_enterprise_apps("123", "global")

        assert result is not None
        assert len(result) == 0

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_list_apps_404_returns_empty(
        self, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """Test that 404 error returns empty list."""
        mock_get_token.return_value = "fake-token"
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        http_error = requests.exceptions.HTTPError()
        http_error.response = mock_response
        mock_get.return_value.raise_for_status.side_effect = http_error

        result = list_gemini_enterprise_apps("123", "global")

        assert result == []

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_list_apps_other_error_returns_none(
        self, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """Test that other HTTP errors return None."""
        mock_get_token.return_value = "fake-token"
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_get.return_value = mock_response

        http_error = requests.exceptions.HTTPError()
        http_error.response = mock_response
        mock_get.return_value.raise_for_status.side_effect = http_error

        result = list_gemini_enterprise_apps("123", "global")

        assert result is None


class TestGetSdkVersionFromLockFile:
    """Tests for get_sdk_version_from_lock_file function."""

    def test_get_sdk_version_success(self, fs) -> None:
        """Test reading SDK version from uv.lock."""
        fs.create_file(
            "uv.lock",
            contents="""
[[package]]
name = "google-cloud-aiplatform"
version = "1.127.0"
""",
        )
        from google.agents.cli.publish.cmd_publish import get_sdk_version_from_lock_file

        version, is_git = get_sdk_version_from_lock_file()
        assert version == "1.127.0"
        assert is_git is False

    def test_get_sdk_version_git(self, fs) -> None:
        """Test reading SDK version from git source in uv.lock."""
        fs.create_file(
            "uv.lock",
            contents="""
[[package]]
name = "google-cloud-aiplatform"
version = "1.128.0"
source = { git = "https://github.com/..." }
""",
        )
        from google.agents.cli.publish.cmd_publish import get_sdk_version_from_lock_file

        version, is_git = get_sdk_version_from_lock_file()
        assert version == "1.128.0"
        assert is_git is True

    def test_get_sdk_version_missing_file(self, fs) -> None:
        """Test when uv.lock is missing."""
        from google.agents.cli.publish.cmd_publish import get_sdk_version_from_lock_file

        version, is_git = get_sdk_version_from_lock_file()
        assert version is None
        assert is_git is False


class TestFetchAgentCardFromUrl:
    """Tests for fetch_agent_card_from_url function."""

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_fetch_card_agent_runtime_success(
        self, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """Test fetching card for agent_runtime target."""
        mock_get_token.return_value = "fake-token"
        mock_response = MagicMock()
        mock_response.json.return_value = {"name": "Test Agent"}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from google.agents.cli.publish.cmd_publish import (
            fetch_agent_card_from_url,
        )

        result = fetch_agent_card_from_url(
            "https://some-service.googleapis.com/card.json"
        )

        assert result == {"name": "Test Agent"}
        mock_get.assert_called_once_with(
            "https://some-service.googleapis.com/card.json",
            headers={"Authorization": "Bearer fake-token"},
            timeout=10,
        )

    @patch("google.agents.cli.publish.cmd_publish.get_id_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_fetch_card_cloud_run_fallback_success(
        self,
        mock_get: MagicMock,
        mock_get_id_token: MagicMock,
    ) -> None:
        """Test fetching card for cloud_run target falling back to gcloud."""
        mock_get_id_token.return_value = "fake-identity-token"

        mock_response = MagicMock()
        mock_response.json.return_value = {"name": "Test Agent"}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from google.agents.cli.publish.cmd_publish import (
            fetch_agent_card_from_url,
        )

        result = fetch_agent_card_from_url("http://example.com/card.json")

        assert result == {"name": "Test Agent"}
        mock_get.assert_called_once_with(
            "http://example.com/card.json",
            headers={"Authorization": "Bearer fake-identity-token"},
            timeout=10,
        )

    @patch("google.agents.cli.publish.cmd_publish.get_id_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_fetch_card_cloud_run_iam_success(
        self,
        mock_get: MagicMock,
        mock_get_id_token: MagicMock,
    ) -> None:
        """Test fetching card for cloud_run target via IAM API."""
        mock_get_id_token.return_value = "fake-identity-token"

        mock_response = MagicMock()
        mock_response.json.return_value = {"name": "Test Agent"}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from google.agents.cli.publish.cmd_publish import (
            fetch_agent_card_from_url,
        )

        result = fetch_agent_card_from_url("http://example.com/card.json")

        assert result == {"name": "Test Agent"}
        mock_get.assert_called_once_with(
            "http://example.com/card.json",
            headers={"Authorization": "Bearer fake-identity-token"},
            timeout=10,
        )

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_fetch_card_http_error_401(
        self, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """Test handling of 401 HTTP error."""
        mock_get_token.return_value = "fake-token"
        mock_response = MagicMock()
        mock_response.status_code = 401

        http_error = requests.exceptions.HTTPError()
        http_error.response = mock_response
        mock_response.raise_for_status.side_effect = http_error
        mock_get.return_value = mock_response

        from google.agents.cli.publish.cmd_publish import (
            fetch_agent_card_from_url,
        )

        result = fetch_agent_card_from_url("http://example.com/card.json")

        assert result is None


class TestRegisterA2AAgent:
    """Tests for register_a2a_agent function."""

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    @patch("google.agents.cli.publish.cmd_publish.requests.post")
    def test_register_a2a_agent_success(
        self, mock_post: MagicMock, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """Test A2A registration creates a new agent when none exists."""
        mock_get_token.return_value = "fake-token"

        # No existing agents -> create path
        mock_list = MagicMock()
        mock_list.json.return_value = {"agents": []}
        mock_list.raise_for_status = MagicMock()
        mock_get.return_value = mock_list

        mock_response = MagicMock()
        mock_response.json.return_value = {"name": "registered-agent-name"}
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        from google.agents.cli.publish.cmd_publish import register_a2a_agent

        ge_app_id = (
            "projects/123/locations/global/collections/default_collection/engines/my-app"
        )
        agent_card = {"name": "Test Agent"}

        result, action = register_a2a_agent(
            agent_card=agent_card,
            agent_card_url="http://example.com/card.json",
            gemini_enterprise_app_id=ge_app_id,
            display_name="My Agent",
            description="AI Agent",
            project_id="test-project",
        )

        assert result == {"name": "registered-agent-name"}
        assert action == "created"
        mock_get.assert_called_once()
        mock_post.assert_called_once()

    def test_register_a2a_agent_invalid_id(self) -> None:
        """Test that invalid Gemini Enterprise App ID raises ValueError."""
        from google.agents.cli.publish.cmd_publish import register_a2a_agent

        with pytest.raises(ValueError, match="Invalid GEMINI_ENTERPRISE_APP_ID format"):
            register_a2a_agent(
                agent_card={"name": "Test"},
                agent_card_url="http://example.com",
                gemini_enterprise_app_id="invalid-id",
                display_name="Name",
                description="Desc",
            )

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.post")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    @patch("google.agents.cli.publish.cmd_publish.requests.patch")
    def test_register_a2a_agent_update_flow(
        self,
        mock_patch: MagicMock,
        mock_get: MagicMock,
        mock_post: MagicMock,
        mock_get_token: MagicMock,
    ) -> None:
        """Test A2A registration updates in place when a matching agent exists."""
        mock_get_token.return_value = "fake-token"

        # List returns an agent whose card URL matches -> update path (no POST)
        mock_get_response = MagicMock()
        mock_get_response.json.return_value = {
            "agents": [
                {
                    "name": "projects/123/locations/global/collections/default_collection/engines/my-app/assistants/default_assistant/agents/existing-agent",
                    "a2aAgentDefinition": {
                        "jsonAgentCard": json.dumps(
                            {"url": "http://example.com/card.json"}
                        )
                    },
                }
            ]
        }
        mock_get_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_get_response

        # Mock patch to succeed
        mock_patch_response = MagicMock()
        mock_patch_response.json.return_value = {"name": "updated-agent-name"}
        mock_patch_response.raise_for_status = MagicMock()
        mock_patch.return_value = mock_patch_response

        from google.agents.cli.publish.cmd_publish import register_a2a_agent

        ge_app_id = (
            "projects/123/locations/global/collections/default_collection/engines/my-app"
        )
        agent_card = {"name": "Test Agent"}

        result, action = register_a2a_agent(
            agent_card=agent_card,
            agent_card_url="http://example.com/card.json",
            gemini_enterprise_app_id=ge_app_id,
            display_name="My Agent",
            description="AI Agent",
            project_id="test-project",
        )

        assert result == {"name": "updated-agent-name"}
        assert action == "updated"
        mock_get.assert_called_once()
        mock_patch.assert_called_once()
        mock_post.assert_not_called()


class TestRegisterAgent:
    """Tests for register_agent (ADK upsert)."""

    ADK_RUNTIME_ID = "projects/123/locations/us-central1/reasoningEngines/456"
    ADK_APP_ID = (
        "projects/123/locations/global/collections/default_collection/engines/my-app"
    )

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    @patch("google.agents.cli.publish.cmd_publish.requests.post")
    def test_register_agent_create(
        self, mock_post: MagicMock, mock_get: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """No existing agent -> create path (POST)."""
        mock_get_token.return_value = "fake-token"

        mock_list = MagicMock()
        mock_list.json.return_value = {"agents": []}
        mock_list.raise_for_status = MagicMock()
        mock_get.return_value = mock_list

        mock_response = MagicMock()
        mock_response.json.return_value = {"name": "new-agent"}
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        from google.agents.cli.publish.cmd_publish import register_agent

        result, action = register_agent(
            agent_runtime_id=self.ADK_RUNTIME_ID,
            gemini_enterprise_app_id=self.ADK_APP_ID,
            display_name="My Agent",
            description="AI Agent",
            tool_description="Does things",
            project_id="test-project",
        )

        assert result == {"name": "new-agent"}
        assert action == "created"
        mock_get.assert_called_once()
        mock_post.assert_called_once()

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.post")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    @patch("google.agents.cli.publish.cmd_publish.requests.patch")
    def test_register_agent_update_camelcase_match(
        self,
        mock_patch: MagicMock,
        mock_get: MagicMock,
        mock_post: MagicMock,
        mock_get_token: MagicMock,
    ) -> None:
        """Existing agent in a camelCase list response is found and updated in place."""
        mock_get_token.return_value = "fake-token"

        mock_get_response = MagicMock()
        mock_get_response.json.return_value = {
            "agents": [
                {
                    "name": "projects/123/.../agents/existing",
                    "adkAgentDefinition": {
                        "provisionedReasoningEngine": {
                            "reasoningEngine": self.ADK_RUNTIME_ID
                        }
                    },
                }
            ]
        }
        mock_get_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_get_response

        mock_patch_response = MagicMock()
        mock_patch_response.json.return_value = {"name": "updated-agent"}
        mock_patch_response.raise_for_status = MagicMock()
        mock_patch.return_value = mock_patch_response

        from google.agents.cli.publish.cmd_publish import register_agent

        result, action = register_agent(
            agent_runtime_id=self.ADK_RUNTIME_ID,
            gemini_enterprise_app_id=self.ADK_APP_ID,
            display_name="My Agent",
            description="AI Agent",
            tool_description="Does things",
        )

        assert result == {"name": "updated-agent"}
        assert action == "updated"
        mock_patch.assert_called_once()
        mock_post.assert_not_called()

    @patch("google.agents.cli.publish.cmd_publish.get_access_token")
    @patch("google.agents.cli.publish.cmd_publish.requests.post")
    @patch("google.agents.cli.publish.cmd_publish.requests.get")
    def test_register_agent_list_failure_does_not_create(
        self, mock_get: MagicMock, mock_post: MagicMock, mock_get_token: MagicMock
    ) -> None:
        """A failed list aborts (fails closed) instead of creating a duplicate."""
        mock_get_token.return_value = "fake-token"

        mock_list = MagicMock()
        http_error = requests.exceptions.HTTPError()
        http_error.response = MagicMock(status_code=500)
        mock_list.raise_for_status.side_effect = http_error
        mock_get.return_value = mock_list

        from google.agents.cli.publish.cmd_publish import register_agent

        with pytest.raises(requests.exceptions.HTTPError):
            register_agent(
                agent_runtime_id=self.ADK_RUNTIME_ID,
                gemini_enterprise_app_id=self.ADK_APP_ID,
                display_name="My Agent",
                description="AI Agent",
                tool_description="Does things",
            )

        mock_post.assert_not_called()


class TestPromptForGeminiEnterpriseComponents:
    """Tests for prompt_for_gemini_enterprise_components function."""

    @patch("google.agents.cli.publish.cmd_publish.resolve_gcp_project")
    @patch("google.agents.cli.publish.cmd_publish.get_project_number")
    @patch("google.agents.cli.publish.cmd_publish.list_gemini_enterprise_apps")
    @patch("google.agents.cli.publish.cmd_publish.click.confirm")
    @patch("google.agents.cli.publish.cmd_publish.click.prompt")
    def test_prompt_components_select_existing(
        self,
        mock_prompt: MagicMock,
        mock_confirm: MagicMock,
        mock_list_apps: MagicMock,
        mock_get_project_number: MagicMock,
        mock_resolve_project: MagicMock,
    ) -> None:
        """Test selecting an existing app."""
        mock_resolve_project.return_value = "current-project"
        mock_confirm.side_effect = [
            True,
            True,
        ]  # Use current project, confirm selection
        mock_get_project_number.return_value = "12345"

        mock_list_apps.side_effect = [
            [
                {
                    "name": "projects/123/locations/global/collections/default_collection/engines/engine1",
                    "displayName": "App 1",
                }
            ],
            [],
            [],  # us and eu empty
        ]

        mock_prompt.return_value = 1  # Select first app

        from google.agents.cli.publish.cmd_publish import (
            prompt_for_gemini_enterprise_components,
        )

        result = prompt_for_gemini_enterprise_components()

        assert (
            result
            == "projects/123/locations/global/collections/default_collection/engines/engine1"
        )


class TestPromptForAgentCardUrlWithAutoConstruct:
    """Tests for prompt_for_agent_card_url_with_auto_construct function."""

    @patch("google.agents.cli.publish.cmd_publish.click.confirm")
    def test_prompt_url_use_default(self, mock_confirm: MagicMock) -> None:
        """Test using default URL."""
        mock_confirm.return_value = True

        from google.agents.cli.publish.cmd_publish import (
            prompt_for_agent_card_url_with_auto_construct,
        )

        result = prompt_for_agent_card_url_with_auto_construct(
            metadata=None, default_url="http://example.com/card.json"
        )

        assert result == "http://example.com/card.json"
        mock_confirm.assert_called_once()

    @patch("google.agents.cli.publish.cmd_publish.construct_agent_card_url_from_metadata")
    @patch("google.agents.cli.publish.cmd_publish.click.confirm")
    def test_prompt_url_use_auto(
        self, mock_confirm: MagicMock, mock_construct: MagicMock
    ) -> None:
        """Test using auto-constructed URL."""
        mock_construct.return_value = "http://auto.example.com/card.json"
        mock_confirm.return_value = True

        from google.agents.cli.publish.cmd_publish import (
            prompt_for_agent_card_url_with_auto_construct,
        )

        result = prompt_for_agent_card_url_with_auto_construct(
            metadata={"some": "data"}, default_url=None
        )

        assert result == "http://auto.example.com/card.json"
        mock_confirm.assert_called_once()
