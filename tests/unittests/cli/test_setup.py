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

"""Tests for agents setup/remove/update commands."""

import os
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
import yaml
from click.testing import CliRunner

from google.agents.cli._skills_check import SKILLS_NPX_PACKAGE
from google.agents.cli.main import main
from google.agents.cli.setup.cmd_setup import _DEFAULT_SKILLS_SOURCE


def _parse_frontmatter(content):
    """Parse YAML frontmatter from a SKILL.md file."""
    if not content.startswith("---"):
        return None
    parts = content.split("---", 2)
    if len(parts) < 3:
        return None
    try:
        return yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return None


def _mock_npx_skills_popen(
    stdout_text="Installed 6 skills to Claude Code\n", returncode=0
):
    """Return a mock Popen instance simulating npx skills output."""
    mock_proc = MagicMock()
    mock_proc.stdout = StringIO(stdout_text)
    mock_proc.stderr = MagicMock()
    mock_proc.stderr.read.return_value = ""
    mock_proc.wait.return_value = returncode
    mock_proc.returncode = returncode
    return mock_proc


def _mock_npx_success():
    """Return a mock subprocess result simulating npx skills success."""
    result = MagicMock(returncode=0)
    result.stdout = "Installed 6 skills to Claude Code\n"
    result.stderr = ""
    return result


class TestMainGroupRegistration:
    """Tests that main group and subcommands are properly registered."""

    def test_main_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "agents" in result.output.lower() or "Agent" in result.output

    def test_setup_command_exists(self):
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--help"])
        assert result.exit_code == 0
        assert "Install agents-cli and skills" in result.output

    def test_update_command_exists(self):
        runner = CliRunner()
        result = runner.invoke(main, ["update", "--help"])
        assert result.exit_code == 0


class TestSetupCallsNpxSkills:
    """Tests that setup delegates to npx skills."""

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")  # CLI Installation step uses run()
    def test_setup_calls_npx_skills_add(self, mock_run, mock_popen):
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert result.exit_code == 0
        call_args = mock_popen.call_args[0][0]
        assert "npx" in call_args[0]
        assert SKILLS_NPX_PACKAGE in call_args
        assert "add" in call_args
        assert _DEFAULT_SKILLS_SOURCE in call_args
        assert "-g" in call_args
        assert "-y" in call_args
        assert "--all" not in call_args
        assert "--agent" not in call_args

    @patch("google.agents.cli._tools.require_tool")
    def test_setup_fails_when_npx_missing(self, mock_require):
        """Test that setup fails when npx is not found."""
        mock_require.side_effect = click.ClickException(
            "npx is not installed or not on PATH."
        )
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert result.exit_code != 0
        assert "npx is not installed or not on PATH." in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_workspace_omits_global_flag(self, mock_run, mock_popen):
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--workspace", "--skip-auth"])
        assert result.exit_code == 0
        call_args = mock_popen.call_args[0][0]
        assert "-g" not in call_args

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_always_programmatic(self, mock_run, mock_popen):
        """Setup always runs in non-interactive mode."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert result.exit_code == 0
        call_args = mock_popen.call_args[0][0]
        assert "-y" in call_args
        assert "--all" not in call_args

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_with_specific_agent(self, mock_run, mock_popen):
        """Test that specifying an agent installs only for that agent."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--agent", "claude-code"])
        assert result.exit_code == 0
        call_args = mock_popen.call_args[0][0]
        assert call_args == [
            "npx",
            "-y",
            SKILLS_NPX_PACKAGE,
            "add",
            _DEFAULT_SKILLS_SOURCE,
            "-y",
            "--agent",
            "claude-code",
            "-g",
        ]

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_with_multiple_agents(self, mock_run, mock_popen):
        """Test that specifying multiple agents installs only for those agents."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(
            main, ["setup", "--skip-auth", "--agent", "claude-code", "--agent", "cursor"]
        )
        assert result.exit_code == 0
        call_args = mock_popen.call_args[0][0]
        assert call_args == [
            "npx",
            "-y",
            SKILLS_NPX_PACKAGE,
            "add",
            _DEFAULT_SKILLS_SOURCE,
            "-y",
            "--agent",
            "claude-code",
            "--agent",
            "cursor",
            "-g",
        ]

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_with_agent_all(self, mock_run, mock_popen):
        """Test that specifying agent 'all' installs for all agents."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--agent", "all"])
        assert result.exit_code == 0
        call_args = mock_popen.call_args[0][0]
        assert call_args == [
            "npx",
            "-y",
            SKILLS_NPX_PACKAGE,
            "add",
            _DEFAULT_SKILLS_SOURCE,
            "-y",
            "--all",
            "-g",
        ]

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_shows_logo(self, mock_run, mock_popen):
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert "█" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_shows_key_output(self, mock_run, mock_popen):
        """Key lines from npx skills are shown to the user."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert "Installed 6 skills" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_shows_error_on_failure(self, mock_run, mock_popen):
        """A non-zero npx skills exit aborts setup with a clear error."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_proc = _mock_npx_skills_popen(stdout_text="", returncode=1)
        mock_popen.return_value = mock_proc
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert result.exit_code != 0
        assert "npx skills failed" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_filters_npm_noise(self, mock_run, mock_popen):
        """npx boilerplate lines are filtered out."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen(
            stdout_text=(
                "npm warn old lockfile\n"
                "npx: installed 42 in 1.2s\n"
                "Installed 6 skills to Claude Code\n"
            )
        )
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert "npm warn" not in result.output
        assert "npx:" not in result.output
        assert "Installed 6 skills" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_shows_section_headers(self, mock_run, mock_popen):
        """Setup displays numbered section headers."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert "Authentication" in result.output
        assert "Skills Installation" in result.output
        assert "Summary" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_shows_summary_with_scope(self, mock_run, mock_popen):
        """Summary section shows scope and skills info."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert "Scope:" in result.output
        assert "global" in result.output
        assert "Done." in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_summary_shows_workspace_scope(self, mock_run, mock_popen):
        """Summary shows workspace scope when --workspace is used."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--workspace", "--skip-auth"])
        assert "workspace" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_summary_shows_auth_skipped(self, mock_run, mock_popen):
        """Summary shows auth skipped when --skip-auth is used."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])
        assert "Auth:" in result.output
        assert "Skipped" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_normalizes_skills_source_path(self, mock_run, mock_popen):
        """skills_source path is normalized to absolute before npx skills invocation."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()

        # Use a relative path
        result = runner.invoke(
            main, ["setup", "--skip-auth", "--skills-source", "./my-skills"]
        )
        assert result.exit_code == 0

        # Verify the path was normalized to absolute
        call_args = mock_popen.call_args[0][0]
        source_arg = call_args[4]  # args = ["npx", "-y", "skills", "add", source, ...]
        assert Path(source_arg).is_absolute()
        assert source_arg.endswith("my-skills")


class TestSetupLegacySkillDetection:
    """Tests for legacy ADK skill detection in setup."""

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_warns_on_legacy_skills(self, mock_run, mock_popen):
        """Test that setup warns when legacy ADK skills are found."""
        mock_popen.return_value = _mock_npx_skills_popen()

        def sub_run_side_effect(args, **kwargs):
            if len(args) >= 4 and args[:4] == ["npx", "-y", "skills", "list"]:
                mock_proc = MagicMock(returncode=0)
                mock_proc.stdout = """[
                    {"name": "adk-cheatsheet", "path": "/some/path"},
                    {"name": "google-agents-cli-workflow", "path": "/another/path"}
                ]"""
                return mock_proc
            return MagicMock(returncode=0, stdout="Default success\n")

        mock_run.side_effect = sub_run_side_effect

        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])

        assert result.exit_code == 0
        assert (
            "⚠️  Warning: Found legacy ADK skills installed: adk-cheatsheet"
            in result.output
        )
        assert "These may conflict with the new `agents-cli` skills" in result.output
        assert "npx skills remove adk-cheatsheet" in result.output

    @patch("google.agents.cli.setup.cmd_setup.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_setup_no_warning_when_no_legacy_skills(self, mock_run, mock_popen):
        """Test that setup does not warn when no legacy skills are found."""
        mock_popen.return_value = _mock_npx_skills_popen()

        def sub_run_side_effect(args, **kwargs):
            if len(args) >= 4 and args[:4] == ["npx", "-y", "skills", "list"]:
                mock_proc = MagicMock(returncode=0)
                mock_proc.stdout = """[
                    {"name": "google-agents-cli-workflow", "path": "/another/path"}
                ]"""
                return mock_proc
            return MagicMock(returncode=0, stdout="Default success\n")

        mock_run.side_effect = sub_run_side_effect

        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth"])

        assert result.exit_code == 0
        assert "⚠️  Warning: Found legacy ADK skills" not in result.output


class TestSetupDryRun:
    """Tests for --dry-run flag."""

    def test_dry_run_shows_command(self):
        """Dry run shows the command that would be executed."""
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dry-run"])
        assert result.exit_code == 0
        assert "npx" in result.output
        assert "skills" in result.output
        assert "add" in result.output
        assert "No changes made (dry run)" in result.output

    def test_dry_run_shows_scope(self):
        """Dry run shows scope information."""
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dry-run"])
        assert "Scope: global" in result.output

    def test_dry_run_workspace_scope(self):
        """Dry run with --workspace shows workspace scope."""
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dry-run", "--workspace"])
        assert "Scope: workspace" in result.output

    def test_dry_run_shows_auth_skipped(self):
        """Dry run shows auth status as skipped when --skip-auth."""
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dry-run"])
        assert "Auth:" in result.output
        assert "Skipped" in result.output

    @patch(
        "google.agents.cli.auth.is_authenticated",
        return_value=(True, "test@example.com"),
    )
    def test_dry_run_shows_auth_status(self, mock_auth):
        """Dry run shows current auth status when auth is not skipped."""
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--dry-run"])
        assert result.exit_code == 0
        assert "test@example.com" in result.output

    def test_dry_run_does_not_run_npx(self):
        """Dry run does not execute npx skills."""
        runner = CliRunner()
        with patch("google.agents.cli.setup.cmd_setup.subprocess.Popen") as mock_popen:
            result = runner.invoke(main, ["setup", "--skip-auth", "--dry-run"])
            assert result.exit_code == 0
            mock_popen.assert_not_called()

    def test_dry_run_shows_section_header(self):
        """Dry run shows the Dry Run section header."""
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dry-run"])
        assert "Dry Run" in result.output


class TestSetupDev:
    """Tests for --dev flag."""

    @pytest.fixture(autouse=True)
    def setup_repo_root(self, fs):
        fs.create_dir("/fake/agents-cli")
        fs.create_file(
            "/fake/agents-cli/pyproject.toml",
            contents='name = "google-agents-cli"\n',
        )
        orig_dir = os.getcwd()
        os.chdir("/fake/agents-cli")
        yield "/fake/agents-cli"
        os.chdir(orig_dir)

    @patch("google.agents.cli._skills_check.get_installed_skills")
    @patch("google.agents.cli.setup.cmd_setup._get_source_root")
    @patch("google.agents.cli._runner.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_dev_installs_editable_from_source(
        self, mock_run, mock_popen, mock_root, mock_get_skills
    ):
        """--dev uses editable install when running from a source checkout."""
        mock_root.return_value = Path("/fake/agents-cli")
        mock_get_skills.return_value = []  # Return empty list to avoid conflicts
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dev"])
        assert result.exit_code == 0

        # Normalize paths in calls for cross-platform comparison
        calls = [
            [
                (arg.replace("\\", "/") if isinstance(arg, str) else arg)
                for arg in call[0][0]
            ]
            for call in mock_run.call_args_list
        ]
        uv_cmd = ["uv", "tool", "install", "--force", "--editable", "/fake/agents-cli"]
        assert uv_cmd in calls

    def test_dev_errors_when_not_in_repo_root(self):
        """--dev errors out when not running from the repo root."""
        os.chdir("/")
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dev"])
        assert result.exit_code != 0
        assert "--dev requires running from the root" in result.output

    @patch("google.agents.cli.setup.cmd_setup._get_source_root")
    @patch("google.agents.cli._runner.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_dev_shows_cli_tool_install_section(self, mock_run, mock_popen, mock_root):
        """--dev shows CLI Tool Install section header."""
        mock_root.return_value = Path("/fake/agents-cli")
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dev"])
        assert result.exit_code == 0
        assert "CLI Installation" in result.output

    @patch("google.agents.cli.setup.cmd_setup._get_source_root")
    @patch("google.agents.cli._runner.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_dev_shows_summary_cli_status(self, mock_run, mock_popen, mock_root):
        """--dev summary shows CLI install status."""
        mock_root.return_value = Path("/fake/agents-cli")
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Installed agents-cli\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dev"])
        assert result.exit_code == 0
        assert "CLI:" in result.output
        assert "agents-cli installed" in result.output

    @patch("google.agents.cli.setup.cmd_setup._get_source_root")
    @patch("google.agents.cli.scaffold.utils.version.check_for_updates")
    @patch("google.agents.cli._runner.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_dev_handles_already_installed(
        self, mock_run, mock_popen, mock_check, mock_root
    ):
        """--dev handles already installed gracefully."""
        mock_root.return_value = Path("/fake/agents-cli")
        mock_run.return_value = MagicMock(
            returncode=1, stdout="", stderr="agents-cli is already installed"
        )
        mock_check.return_value = (False, "1.0.0", "1.0.0")
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dev"])
        assert result.exit_code == 0
        assert "up to date" in result.output

    @patch("google.agents.cli.setup.cmd_setup._get_source_root")
    @patch("google.agents.cli.scaffold.utils.version.check_for_updates")
    @patch("google.agents.cli._runner.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_dev_already_installed_shows_upgrade_hint(
        self, mock_run, mock_popen, mock_check, mock_root
    ):
        """--dev shows upgrade hint when a newer version is available."""
        mock_root.return_value = Path("/fake/agents-cli")
        mock_run.return_value = MagicMock(
            returncode=1, stdout="", stderr="agents-cli is already installed"
        )
        mock_check.return_value = (True, "1.0.0", "2.0.0")
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dev"])
        assert result.exit_code == 0
        assert "2.0.0" in result.output
        assert "uv tool upgrade google-agents-cli" in result.output

    @patch("google.agents.cli.setup.cmd_setup._get_source_root")
    def test_dev_dry_run_shows_uv_command(self, mock_root):
        """--dev --dry-run shows the uv tool install command."""
        mock_root.return_value = Path("/fake/agents-cli")
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dry-run", "--dev"])
        assert result.exit_code == 0
        assert "uv tool install" in result.output
        assert "No changes made (dry run)" in result.output

    @patch("google.agents.cli.setup.cmd_setup._get_source_root")
    @patch("google.agents.cli._runner.subprocess.Popen")
    @patch("google.agents.cli._runner.subprocess.run")
    def test_dev_failure_warns_and_continues(self, mock_run, mock_popen, mock_root):
        """--dev warns and continues when uv tool install fails (best-effort)."""
        mock_root.return_value = Path("/fake/agents-cli")
        mock_run.return_value = MagicMock(
            returncode=1, stdout="", stderr="error: could not find package"
        )
        mock_popen.return_value = _mock_npx_skills_popen()
        runner = CliRunner()
        result = runner.invoke(main, ["setup", "--skip-auth", "--dev"])
        assert result.exit_code == 0
        assert "Could not install agents-cli automatically" in result.output
        assert "could not find package" in result.output


# npx skills update uses popen, CLI upgrade step uses run()
@patch("google.agents.cli._runner.subprocess.Popen")
@patch("google.agents.cli._runner.subprocess.run")
class TestUpdate:
    """Tests that update works correctly"""

    def test_update_calls_npx_skills_update(self, mock_run, mock_popen):
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        mock_popen.return_value = _mock_npx_skills_popen()

        runner = CliRunner()
        result = runner.invoke(main, ["update"])
        assert result.exit_code == 0

        call_args = mock_popen.call_args[0][0]
        assert "npx" in call_args[0]
        assert SKILLS_NPX_PACKAGE in call_args
        assert "update" in call_args
        assert "-g" in call_args

    def test_update_workspace_omits_global_flag_for_skills(self, mock_run, mock_popen):
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        mock_popen.return_value = _mock_npx_skills_popen()

        runner = CliRunner()
        result = runner.invoke(main, ["update", "--workspace"])
        assert result.exit_code == 0

        call_args = mock_popen.call_args[0][0]
        assert "-g" not in call_args

    def test_update_upgrades_cli(self, mock_run, mock_popen):
        """Update also upgrades the CLI on a best-effort basis."""
        mock_run.return_value = MagicMock(
            returncode=0, stdout="Upgraded agents-cli 1.0.0 -> 2.0.0\n", stderr=""
        )
        mock_popen.return_value = _mock_npx_skills_popen()

        runner = CliRunner()
        result = runner.invoke(main, ["update"])
        assert result.exit_code == 0

        # Verify uv tool upgrade was called
        upgrade_call = mock_run.call_args[0][0]
        assert upgrade_call == ["uv", "tool", "upgrade", "google-agents-cli"]
        assert "Upgraded agents-cli 1.0.0 -> 2.0.0" in mock_run.return_value.stdout

    def test_update_cli_upgrade_failure(self, mock_run, mock_popen):
        """Test that update command fails when CLI upgrade fails."""
        mock_run.return_value = MagicMock(
            returncode=1,
            stderr="error: upgrade failed",
        )
        mock_popen.return_value = _mock_npx_skills_popen()

        runner = CliRunner()
        result = runner.invoke(main, ["update"])
        assert result.exit_code != 0
        assert "Command failed: uv tool upgrade google-agents-cli" in result.output


class TestParseFrontmatter:
    """Tests for _parse_frontmatter() YAML parsing."""

    def test_parses_valid_frontmatter(self):
        content = "---\nname: test\nversion: 1.0\n---\n# Body\n"
        result = _parse_frontmatter(content)
        assert result == {"name": "test", "version": 1.0}

    def test_returns_none_without_leading_dashes(self):
        assert _parse_frontmatter("no frontmatter") is None

    def test_returns_none_with_single_delimiter(self):
        assert _parse_frontmatter("---\nname: test\n") is None

    def test_returns_none_for_invalid_yaml(self):
        content = "---\n: invalid: yaml: [unclosed\n---\n"
        assert _parse_frontmatter(content) is None

    def test_parses_nested_metadata(self):
        content = "---\nmetadata:\n  version: 2.0\n  managed-by: test\n---\n"
        result = _parse_frontmatter(content)
        assert result["metadata"]["version"] == 2.0
        assert result["metadata"]["managed-by"] == "test"
