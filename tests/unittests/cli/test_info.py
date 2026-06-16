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

"""Tests for agents-cli info command."""

import json
import os
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from google.agents.cli.main import main


class TestInfoCommand:
    @pytest.fixture(autouse=True)
    def mock_platform(self):
        with (
            patch(
                "google.agents.cli.info.cmd_info.platform.platform",
                return_value="Linux-5.0-test",
            ),
            patch(
                "google.agents.cli.info.cmd_info.get_installed_skills",
                return_value=[],
            ),
        ):
            yield

    def test_info_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["info", "--help"])
        assert result.exit_code == 0
        assert "project configuration" in result.output.lower() or "JSON" in result.output

    def test_info_no_project(self, fs):
        """Shows message when no agents-cli-manifest.yaml exists."""
        runner = CliRunner()
        result = runner.invoke(main, ["info"])
        assert result.exit_code == 0
        assert "No agent project found" in result.output
        assert "OS info" in result.output

    def test_info_no_project_json(self, fs):
        """JSON output when no project found."""
        runner = CliRunner()
        result = runner.invoke(main, ["info", "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "cli_version" in data
        assert "cli_install_path" in data
        assert "os_info" in data
        assert data["project"] is None

    def test_info_with_project(self, fs):
        """Shows project config when pyproject.toml exists."""
        fs.create_file(
            "agents-cli-manifest.yaml",
            contents=(
                'name: "test-agent"\n'
                'agent_directory: "app"\n'
                'region: "us-east1"\n'
                "create_params:\n"
                '  deployment_target: "cloud_run"\n'
            ),
        )
        runner = CliRunner()
        result = runner.invoke(main, ["info"])
        assert result.exit_code == 0
        assert "test-agent" in result.output
        assert "cloud_run" in result.output
        assert "CLI version" in result.output
        assert "OS info" in result.output

    def test_info_with_project_json(self, fs):
        """JSON output with project config."""
        fs.create_file(
            "agents-cli-manifest.yaml",
            contents=(
                'name: "test-agent"\n'
                'agent_directory: "my_agent"\n'
                "create_params:\n"
                '  deployment_target: "agent_runtime"\n'
                "  is_a2a: true\n"
            ),
        )
        runner = CliRunner()
        result = runner.invoke(main, ["info", "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["project_name"] == "test-agent"
        assert data["deployment_target"] == "agent_runtime"
        assert data["agent_directory"] == "my_agent"
        assert data["is_a2a"] is True
        assert data["os_info"] == "Linux-5.0-test"
        assert "cli_version" in data
        assert "project_root" in data

    def test_info_installed_skills_displayed(self, fs):
        """Installed skills appear in output grouped by scope."""
        runner = CliRunner()
        mock_skills = [
            {"name": "google-agents-cli-workflow", "scope": "global", "path": "/x"},
            {"name": "google-agents-cli-deploy", "scope": "global", "path": "/y"},
            {"name": "google-agents-cli-eval", "scope": "workspace", "path": "/z"},
        ]
        fs.create_file("agents-cli-manifest.yaml", contents="{}")
        with patch(
            "google.agents.cli.info.cmd_info.get_installed_skills",
            return_value=mock_skills,
        ):
            result = runner.invoke(main, ["info"])
            assert result.exit_code == 0
            assert "google-agents-cli-workflow" in result.output
            assert "2 (global)" in result.output
            assert "1 (workspace)" in result.output

            # JSON output also includes skills
            result = runner.invoke(main, ["info", "--json"])
            data = json.loads(result.output)
            assert data["installed_skills"] == mock_skills

    def test_info_no_skills_installed(self, fs):
        """Shows 'none' when no skills are installed."""
        runner = CliRunner()
        fs.create_file("agents-cli-manifest.yaml", contents="{}")
        with patch(
            "google.agents.cli.info.cmd_info.get_installed_skills",
            return_value=[],
        ):
            result = runner.invoke(main, ["info"])
            assert result.exit_code == 0
            assert "none" in result.output

    def test_info_skills_query_failure(self, fs):
        """Shows fallback message when npx fails."""
        runner = CliRunner()
        fs.create_file("agents-cli-manifest.yaml", contents="{}")
        with patch(
            "google.agents.cli.info.cmd_info.get_installed_skills",
            return_value=None,
        ):
            result = runner.invoke(main, ["info"])
            assert result.exit_code == 0
            assert "could not query" in result.output

    def test_info_nested_directory(self, fs):
        """Shows project config when running from a subdirectory."""
        fs.create_file(
            "/mock_root/agents-cli-manifest.yaml",
            contents=(
                'name: "test-agent"\ncreate_params:\n  deployment_target: "cloud_run"\n'
            ),
        )
        nested = "/mock_root/app/tools"
        fs.create_dir(nested)
        os.chdir(nested)
        runner = CliRunner()
        result = runner.invoke(main, ["info"])
        assert result.exit_code == 0
        assert "Project root:" in result.output
        # On Windows, /mock_root becomes C:\mock_root
        # Normalize both to be safe
        output_normalized = result.output.replace("\\", "/")
        assert "/mock_root" in output_normalized
