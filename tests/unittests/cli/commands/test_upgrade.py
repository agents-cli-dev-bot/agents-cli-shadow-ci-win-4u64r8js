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

"""Tests for upgrade command."""

import json
import pathlib
import re
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from google.agents.cli.scaffold.commands.upgrade import upgrade


def strip_ansi(text: str) -> str:
    """Remove ANSI escape codes from text."""
    ansi_pattern = re.compile(r"\x1b\[[0-9;]*m")
    return ansi_pattern.sub("", text)


class TestUpgradeErrorCases:
    """Test error handling in upgrade command."""

    def test_missing_acli_metadata(self, tmp_path: pathlib.Path) -> None:
        """Test error when agents-cli-manifest.yaml is missing."""
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 1
        assert "Ensure agents-cli-manifest.yaml exists in your project root." in output

    def test_missing_acli_version(self, tmp_path: pathlib.Path) -> None:
        """Test error when metadata exists but acli_version is missing."""
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text("\nbase_template: adk")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 1
        assert "No acli_version found" in output

    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_already_at_latest_version(
        self, mock_version, tmp_path: pathlib.Path
    ) -> None:
        """Test message when project is already at latest version."""
        mock_version.return_value = "0.31.0"
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text("\nacli_version: 0.31.0\nbase_template: adk")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "already at version 0.31.0" in output

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_uvx_not_available(
        self, mock_version, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test error when uvx is not installed."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = False
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text("\nacli_version: 0.30.0\nbase_template: adk")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 1
        assert "uvx" in output
        assert "required" in output.lower()


class TestUpgradeDryRun:
    """Test dry-run mode."""

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_dry_run_no_changes_applied(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that dry-run doesn't modify files."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, _version=None):
            del _args, _version
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            (template_dir / "pyproject.toml").write_text(
                '\n[project]\nname = "test-project"\ndependencies = []\n'
            )
            (template_dir / "agents-cli-manifest.yaml").write_text(
                "\nname: test-project\nacli_version: 0.31.0\nbase_template: adk"
            )
            (template_dir / "README.md").write_text("# Test")
            return True

        mock_create.side_effect = create_template
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            '\n[project]\nname = "test-project"\nversion = "0.1.0"\ndependencies = []\n'
        )
        manifest = tmp_path / "agents-cli-manifest.yaml"
        original_manifest = (
            "\nname: test-project\nacli_version: 0.30.0\nbase_template: adk"
        )
        manifest.write_text(original_manifest)
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--dry-run"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Dry run complete" in output
        assert manifest.read_text() == original_manifest


class TestUpgradeE2E:
    """End-to-end tests for upgrade command."""

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_upgrade_in_subdirectory_finds_project_root(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that running upgrade from a subdirectory successfully resolves to the project root."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.return_value = True
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test"\nbase_template: "adk"\nacli_version: "0.30.0"\n'
        )
        nested = tmp_path / "app" / "nested" / "deep"
        nested.mkdir(parents=True)
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(nested), "--auto-approve"])
        assert result.exit_code == 0
        output = strip_ansi(result.output)
        assert "Upgrade complete" in output or "No changes needed" in output

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_auto_update_unchanged_files(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that unchanged files are auto-updated."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nbase_template: "adk"\nacli_version: "{v}"\n'
            )
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old README")
            else:
                (template_dir / "README.md").write_text("# New README with updates")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test"\nbase_template: "adk"\nacli_version: "0.30.0"\n'
        )
        readme = tmp_path / "README.md"
        readme.write_text("# Old README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Upgrade complete" in output
        assert "New README with updates" in readme.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_preserve_user_modified_files_when_acli_unchanged(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that user-modified files are preserved when ACLI didn't change them."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nbase_template: "adk"\nacli_version: "{v}"\n'
            )
            (template_dir / "README.md").write_text("# Template README")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test"\nbase_template: "adk"\nacli_version: "0.30.0"\n'
        )
        readme = tmp_path / "README.md"
        readme.write_text("# My custom README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "My custom README" in readme.read_text()
        assert "Preserving" in output or "preserve" in output.lower()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_detects_conflict_when_both_changed(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that conflicts are detected when both user and ACLI changed a file."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nbase_template: "adk"\nacli_version: "{v}"\n'
            )
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old template")
            else:
                (template_dir / "README.md").write_text("# New template")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test"\nbase_template: "adk"\nacli_version: "0.30.0"\n'
        )
        readme = tmp_path / "README.md"
        readme.write_text("# User modified")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Conflict" in output
        assert "User modified" in readme.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_structural_refactor_removes_old_entrypoint_and_updates_terraform(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """A version that deleted a file and rewrote another applies both.

        Mirrors the runtime refactor: the old version shipped
        app/agent_runtime_app.py and a python_spec service.tf; the new one drops
        the entrypoint and switches service.tf to image_spec. With a genuine old
        baseline, the entrypoint is removed and service.tf is auto-updated.

        This guards that upgrade *threads* old_version into the merge (the
        version-branched mock relies on it). That run_create_command actually
        routes a real version to the uvx path is guarded separately in
        test_merge.py::TestRunCreateCommandRouting.
        """
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        old_service_tf = (
            'python_spec {\n  entrypoint_module = "app.agent_runtime_app"\n}\n'
        )
        new_service_tf = "image_spec {}\n"

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            (template_dir / "app").mkdir(parents=True)
            tf_dir = template_dir / "deployment" / "terraform" / "single-project"
            tf_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nbase_template: "adk"\nacli_version: "{v}"\n'
            )
            if version == "0.30.0":
                (template_dir / "app" / "agent_runtime_app.py").write_text("# old\n")
                (tf_dir / "service.tf").write_text(old_service_tf)
            else:
                (template_dir / "app" / "fast_api_app.py").write_text("# new\n")
                (tf_dir / "service.tf").write_text(new_service_tf)
            return True

        mock_create.side_effect = create_template

        # Current project == what 0.30.0 generated, untouched by the user.
        (tmp_path / "app").mkdir()
        tf_dir = tmp_path / "deployment" / "terraform" / "single-project"
        tf_dir.mkdir(parents=True)
        (tmp_path / "app" / "agent_runtime_app.py").write_text("# old\n")
        (tf_dir / "service.tf").write_text(old_service_tf)
        (tmp_path / "agents-cli-manifest.yaml").write_text(
            'name: "test"\nbase_template: "adk"\nacli_version: "0.30.0"\n'
        )

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        assert result.exit_code == 0, strip_ansi(result.output)

        # Old entrypoint removed; new container entrypoint added.
        assert not (tmp_path / "app" / "agent_runtime_app.py").exists()
        assert (tmp_path / "app" / "fast_api_app.py").exists()
        # service.tf upgraded to the container layout.
        service_tf = (tf_dir / "service.tf").read_text()
        assert "image_spec" in service_tf
        assert "entrypoint_module" not in service_tf

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_skips_agent_code(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that agent code files are never modified."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nbase_template: "adk"\nacli_version: "{v}"\n'
            )
            (template_dir / "app").mkdir()
            (template_dir / "app/agent.py").write_text("# Template agent")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test"\nbase_template: "adk"\nacli_version: "0.30.0"\n'
        )
        app_dir = tmp_path / "app"
        app_dir.mkdir()
        agent_file = app_dir / "agent.py"
        agent_file.write_text("# My custom agent code")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Skipping" in output
        assert "My custom agent code" in agent_file.read_text()


class TestGoProjectUpgrade:
    """Test upgrade command for Go projects."""

    def test_go_project_missing_version(self, tmp_path: pathlib.Path) -> None:
        """Test error when Go project has no version in agents-cli-manifest.yaml."""
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            "\nname: test-go-project\nlanguage: go\nbase_template: adk_go"
        )
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 1
        assert "No acli_version found" in output

    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_go_project_already_at_latest(
        self, mock_version, tmp_path: pathlib.Path
    ) -> None:
        """Test message when Go project is already at latest version."""
        mock_version.return_value = "0.31.0"
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            "\nname: test-go-project\nacli_version: 0.31.0\nlanguage: go\nbase_template: adk_go"
        )
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "already at version 0.31.0" in output

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_go_project_dry_run(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that dry-run doesn't modify Go project files."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "go"\nacli_version: "{v}"'
            )
            (template_dir / "go.mod").write_text("module test\n\ngo 1.21")
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old README")
            else:
                (template_dir / "README.md").write_text("# New README")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        original_content = "\nname: test-go-project\nacli_version: 0.30.0\nlanguage: go\nbase_template: adk_go"
        manifest.write_text(original_content)
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        readme = tmp_path / "README.md"
        original_readme = "# Old README"
        readme.write_text(original_readme)
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--dry-run"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Dry run complete" in output
        assert manifest.read_text() == original_content
        assert readme.read_text() == original_readme

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_go_project_auto_update_unchanged_files(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that unchanged Go files are auto-updated."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "go"\nacli_version: "{v}"'
            )
            (template_dir / "go.mod").write_text("module test\n\ngo 1.21")
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old README")
            else:
                (template_dir / "README.md").write_text("# New README with updates")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text('name: "test"\nlanguage: "go"\nacli_version: "0.30.0"')
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        readme = tmp_path / "README.md"
        readme.write_text("# Old README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Upgrade complete" in output
        assert "New README with updates" in readme.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_go_project_preserve_user_modified_files(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that user-modified Go files are preserved when ACLI didn't change."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "go"\nacli_version: "{v}"'
            )
            (template_dir / "go.mod").write_text("module test\n\ngo 1.21")
            (template_dir / "README.md").write_text("# Template README")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text('name: "test"\nlanguage: "go"\nacli_version: "0.30.0"')
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        readme = tmp_path / "README.md"
        readme.write_text("# My custom Go README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "My custom Go README" in readme.read_text()
        assert "Preserving" in output or "preserve" in output.lower()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_go_project_detects_conflict(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that conflicts are detected in Go projects."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "go"\nacli_version: "{v}"'
            )
            (template_dir / "go.mod").write_text("module test\n\ngo 1.21")
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old template")
            else:
                (template_dir / "README.md").write_text("# New template")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text('name: "test"\nlanguage: "go"\nacli_version: "0.30.0"')
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        readme = tmp_path / "README.md"
        readme.write_text("# User modified Go README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Conflict" in output
        assert "User modified Go README" in readme.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_go_project_skips_agent_code(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that Go agent code files are never modified."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "go"\nacli_version: "{v}"\nagent_directory: "agent"'
            )
            (template_dir / "go.mod").write_text("module test\n\ngo 1.21")
            (template_dir / "agent").mkdir()
            (template_dir / "agent/agent.go").write_text("// Template agent")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test-go-project"\nlanguage: "go"\nbase_template: "adk_go"\nacli_version: "0.30.0"\nagent_directory: "agent"\n'
        )
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        agent_file = agent_dir / "agent.go"
        agent_file.write_text("// My custom Go agent code")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Skipping" in output
        assert "// My custom Go agent code" in agent_file.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_go_project_updates_version_in_acli_config(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that Go project version is updated in agents-cli-manifest.yaml config."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "go"\nacli_version: "{v}"'
            )
            (template_dir / "go.mod").write_text("module test\n\ngo 1.21")
            (template_dir / "README.md").write_text(
                "# Template README" if version == "0.30.0" else "# Updated README"
            )
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text("\nname: test-go-project\nacli_version: 0.30.0\nlanguage: go")
        (tmp_path / "go.mod").write_text("module test\n\ngo 1.21")
        (tmp_path / "README.md").write_text("# Template README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Upgrade complete" in output
        import yaml

        with open(manifest, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert data["acli_version"] == "0.31.0"


class TestJavaProjectUpgrade:
    """Test upgrade command for Java projects."""

    def test_java_project_missing_version(self, tmp_path: pathlib.Path) -> None:
        """Test error when Java project has no version in agents-cli-manifest.yaml."""
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            "\nname: test-java-project\nlanguage: java\nbase_template: adk_java"
        )
        (tmp_path / "pom.xml").write_text("<project></project>")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 1
        assert "No acli_version found" in output

    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_java_project_already_at_latest(
        self, mock_version, tmp_path: pathlib.Path
    ) -> None:
        """Test message when Java project is already at latest version."""
        mock_version.return_value = "0.31.0"
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            "\nname: test-java-project\nacli_version: 0.31.0\nlanguage: java\nbase_template: adk_java"
        )
        (tmp_path / "pom.xml").write_text("<project></project>")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path)])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "already at version 0.31.0" in output

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_java_project_dry_run(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that dry-run doesn't modify Java project files."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "java"\nacli_version: "{v}"'
            )
            (template_dir / "pom.xml").write_text("<project></project>")
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old README")
            else:
                (template_dir / "README.md").write_text("# New README")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        original_content = "\nname: test-java-project\nacli_version: 0.30.0\nlanguage: java\nbase_template: adk_java"
        manifest.write_text(original_content)
        (tmp_path / "pom.xml").write_text("<project></project>")
        readme = tmp_path / "README.md"
        original_readme = "# Old README"
        readme.write_text(original_readme)
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--dry-run"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Dry run complete" in output
        assert manifest.read_text() == original_content
        assert readme.read_text() == original_readme

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_java_project_auto_update_unchanged_files(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that unchanged Java files are auto-updated."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "java"\nacli_version: "{v}"'
            )
            (template_dir / "pom.xml").write_text("<project></project>")
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old README")
            else:
                (template_dir / "README.md").write_text("# New README with updates")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text('name: "test"\nlanguage: "java"\nacli_version: "0.30.0"')
        (tmp_path / "pom.xml").write_text("<project></project>")
        readme = tmp_path / "README.md"
        readme.write_text("# Old README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Upgrade complete" in output
        assert "New README with updates" in readme.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_java_project_preserve_user_modified_files(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that user-modified Java files are preserved when ACLI didn't change."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "java"\nacli_version: "{v}"'
            )
            (template_dir / "pom.xml").write_text("<project></project>")
            (template_dir / "README.md").write_text("# Template README")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text('name: "test"\nlanguage: "java"\nacli_version: "0.30.0"')
        (tmp_path / "pom.xml").write_text("<project></project>")
        readme = tmp_path / "README.md"
        readme.write_text("# My custom Java README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "My custom Java README" in readme.read_text()
        assert "Preserving" in output or "preserve" in output.lower()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_java_project_detects_conflict(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that conflicts are detected in Java projects."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "java"\nacli_version: "{v}"'
            )
            (template_dir / "pom.xml").write_text("<project></project>")
            if version == "0.30.0":
                (template_dir / "README.md").write_text("# Old template")
            else:
                (template_dir / "README.md").write_text("# New template")
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text('name: "test"\nlanguage: "java"\nacli_version: "0.30.0"')
        (tmp_path / "pom.xml").write_text("<project></project>")
        readme = tmp_path / "README.md"
        readme.write_text("# User modified Java README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Conflict" in output
        assert "User modified Java README" in readme.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_java_project_skips_agent_code(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that Java agent code files are never modified."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "java"\nacli_version: "{v}"\nagent_directory: "src/main/java"'
            )
            (template_dir / "pom.xml").write_text("<project></project>")
            (template_dir / "src/main/java/myagent").mkdir(parents=True)
            (template_dir / "src/main/java/myagent/RootAgent.java").write_text(
                "// Template agent"
            )
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test-java-project"\nlanguage: "java"\nbase_template: "adk_java"\nacli_version: "0.30.0"\nagent_directory: "src/main/java"\n'
        )
        (tmp_path / "pom.xml").write_text("<project></project>")
        agent_dir = tmp_path / "src/main/java/myagent"
        agent_dir.mkdir(parents=True)
        agent_file = agent_dir / "RootAgent.java"
        agent_file.write_text("// My custom Java agent code")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Skipping" in output
        assert "My custom Java agent code" in agent_file.read_text()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_java_project_updates_version_in_pom_xml(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        """Test that Java project version is updated in agents-cli-manifest.yaml config."""
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True

        def create_template(_args, output_dir, project_name, version=None):
            del _args
            template_dir = output_dir / project_name
            template_dir.mkdir(parents=True)
            v = version or "0.31.0"
            (template_dir / "agents-cli-manifest.yaml").write_text(
                f'name: "test"\nlanguage: "java"\nacli_version: "{v}"'
            )
            (template_dir / "pom.xml").write_text("<project></project>")
            (template_dir / "README.md").write_text(
                "# Template README" if version == "0.30.0" else "# Updated README"
            )
            return True

        mock_create.side_effect = create_template
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            "\nname: test-java-project\nacli_version: 0.30.0\nlanguage: java"
        )
        (tmp_path / "pom.xml").write_text("<project></project>")
        (tmp_path / "README.md").write_text("# Template README")
        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Upgrade complete" in output
        import yaml

        with open(manifest, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert data["acli_version"] == "0.31.0"


class TestUpgradeLegacyPythonConfigMigration:
    """Verify upgrade command execution on a legacy project triggers config migration."""

    @pytest.fixture(autouse=True)
    def _setup_mocks(self):
        with (
            patch(
                "google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available",
                return_value=True,
            ),
            patch(
                "google.agents.cli.scaffold.commands.upgrade.get_current_version",
                return_value="0.31.0",
            ),
            patch(
                "google.agents.cli.scaffold.utils.merge.run_create_command"
            ) as mock_create,
        ):

            def create_template(_args, output_dir, project_name, version=None):
                del _args
                template_dir = output_dir / project_name
                template_dir.mkdir(parents=True)
                v = version or "0.31.0"
                (template_dir / "agents-cli-manifest.yaml").write_text(
                    f'name: "test"\nbase_template: "adk"\nacli_version: "{v}"\n'
                )
                return True

            mock_create.side_effect = create_template
            yield

    @pytest.fixture(autouse=True)
    def _setup_legacy_project(self, tmp_path):
        runner = CliRunner()
        with runner.isolated_filesystem(temp_dir=tmp_path):
            pyproject = pathlib.Path("pyproject.toml")
            pyproject.write_text(
                "[project]\n"
                'name = "test"\n'
                "dependencies = []\n"
                "\n"
                "[tool.agents-cli]\n"
                'name = "test-project"\n'
                'agent_directory = "app"\n'
                'region = "us-east1"\n'
                'acli_version = "0.30.0"\n'
                "\n"
                "[tool.agents-cli.create_params]\n"
                'deployment_target = "agent_runtime"\n'
                'cicd_runner = "skip"\n',
                encoding="utf-8",
            )

            pathlib.Path("app").mkdir()
            pathlib.Path("app/agent.py").write_text("root_agent = None", encoding="utf-8")
            yield runner

    def test_upgrade_triggers_legacy_python_config_migration(
        self, _setup_legacy_project
    ) -> None:
        runner = _setup_legacy_project
        pyproject = pathlib.Path("pyproject.toml")

        # Run the upgrade command
        result = runner.invoke(upgrade, [".", "--auto-approve"])

        # Assert success
        assert result.exit_code == 0

        # Assert manifest file was successfully created
        manifest = pathlib.Path("agents-cli-manifest.yaml")
        assert manifest.exists()

        import yaml

        with open(manifest, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        assert data["name"] == "test"
        assert data["agent_directory"] == "app"
        assert data["region"] == "us-east1"
        assert data["create_params"]["deployment_target"] == "agent_runtime"
        assert data["acli_version"] == "0.30.0"

        # Assert pyproject.toml was successfully parsed and legacy keys removed
        pyproject_cleaned = pyproject.read_text(encoding="utf-8")
        assert "[tool.agents-cli]" not in pyproject_cleaned
        assert "[project]" in pyproject_cleaned

    def test_upgrade_dry_run_does_not_trigger_migration(
        self, _setup_legacy_project
    ) -> None:
        runner = _setup_legacy_project
        pyproject = pathlib.Path("pyproject.toml")

        # Run the upgrade command with --dry-run
        result = runner.invoke(upgrade, [".", "--dry-run"])

        # Assert success
        assert result.exit_code == 0

        # Assert manifest file was NOT created
        manifest = pathlib.Path("agents-cli-manifest.yaml")
        assert not manifest.exists()

        # Assert pyproject.toml was not modified
        pyproject_cleaned = pyproject.read_text(encoding="utf-8")
        assert "[tool.agents-cli]" in pyproject_cleaned

        # Assert output mentions dry run migration
        output = strip_ansi(result.output)
        assert (
            "Legacy pyproject.toml configuration would be migrated to agents-cli-manifest.yaml"
            in output
        )

    def test_upgrade_with_both_configs_shows_warning(self, _setup_legacy_project) -> None:
        runner = _setup_legacy_project
        pyproject = pathlib.Path("pyproject.toml")
        manifest = pathlib.Path("agents-cli-manifest.yaml")

        # Create manifest file so both exist
        manifest.write_text(
            'name: "existing-manifest"\nacli_version: "0.30.0"\n', encoding="utf-8"
        )

        # Run the upgrade command
        result = runner.invoke(upgrade, [".", "--auto-approve"])

        # Assert success
        assert result.exit_code == 0

        # Assert manifest file was not overwritten by legacy config
        import yaml

        with open(manifest, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert data["name"] == "existing-manifest"

        # Assert pyproject.toml was not modified
        pyproject_content = pyproject.read_text(encoding="utf-8")
        assert "[tool.agents-cli]" in pyproject_content

        # Assert output mentions the warning
        output = strip_ansi(result.output)
        assert (
            "Legacy [tool.agents-cli] section found in pyproject.toml but agents-cli-manifest.yaml already exists"
            in output
        )

    def test_upgrade_triggers_migration_when_create_params_before_tool(
        self, tmp_path
    ) -> None:
        runner = CliRunner()
        with runner.isolated_filesystem(temp_dir=tmp_path):
            pyproject = pathlib.Path("pyproject.toml")
            pyproject.write_text(
                "[project]\n"
                'name = "test"\n'
                "dependencies = []\n"
                "\n"
                "[tool.agents-cli.create_params]\n"
                'deployment_target = "agent_runtime"\n'
                'cicd_runner = "skip"\n'
                "\n"
                "[tool.agents-cli]\n"
                'name = "test-project"\n'
                'agent_directory = "app"\n'
                'region = "us-east1"\n'
                'acli_version = "0.30.0"\n',
                encoding="utf-8",
            )

            pathlib.Path("app").mkdir()
            pathlib.Path("app/agent.py").write_text("root_agent = None", encoding="utf-8")

            result = runner.invoke(upgrade, [".", "--auto-approve"])

            assert result.exit_code == 0

            # Assert manifest file was successfully created
            manifest = pathlib.Path("agents-cli-manifest.yaml")
            assert manifest.exists()

            import yaml

            with open(manifest, encoding="utf-8") as f:
                data = yaml.safe_load(f)

            assert data["name"] == "test"
            assert data["create_params"]["deployment_target"] == "agent_runtime"

            # Assert pyproject.toml was successfully parsed and legacy keys removed
            pyproject_cleaned = pyproject.read_text(encoding="utf-8")
            assert "[tool.agents-cli]" not in pyproject_cleaned
            assert "[tool.agents-cli.create_params]" not in pyproject_cleaned
            assert "[project]" in pyproject_cleaned


class TestLegacyEvalsetMigration:
    """Tests for the legacy ADK EvalSet auto-migration during upgrade."""

    @staticmethod
    def _make_template(_args, output_dir, project_name, _version=None):
        del _args, _version
        template_dir = output_dir / project_name
        template_dir.mkdir(parents=True)
        (template_dir / "pyproject.toml").write_text(
            '[project]\nname = "test"\ndependencies = []'
        )
        (template_dir / "agents-cli-manifest.yaml").write_text(
            "\nname: test\nacli_version: 0.31.0\nbase_template: adk"
        )
        return True

    @staticmethod
    def _write_project(tmp_path: pathlib.Path) -> None:
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "test"\ndependencies = []\n'
        )
        (tmp_path / "agents-cli-manifest.yaml").write_text(
            'name: "test"\nbase_template: "adk"\nacli_version: "0.30.0"\n'
        )

    @staticmethod
    def _write_legacy_evalset(
        tmp_path: pathlib.Path, name: str, payload: dict
    ) -> pathlib.Path:
        evalsets_dir = tmp_path / "tests" / "eval" / "evalsets"
        evalsets_dir.mkdir(parents=True, exist_ok=True)
        path = evalsets_dir / name
        path.write_text(json.dumps(payload))
        return path

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_no_legacy_evalsets_no_output(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)

        assert result.exit_code == 0
        assert "Migrated" not in output
        assert "legacy eval" not in output.lower()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_single_turn_case_migrates_to_shape_a(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        self._write_legacy_evalset(
            tmp_path,
            "basic.evalset.json",
            {
                "eval_set_id": "basic_eval",
                "name": "Basic Agent Evaluation",
                "eval_cases": [
                    {
                        "eval_id": "greeting",
                        "conversation": [
                            {
                                "user_content": {
                                    "parts": [
                                        {"text": "Hello, what can you help me with?"}
                                    ]
                                }
                            }
                        ],
                        "session_input": {"app_name": "app", "user_id": "u", "state": {}},
                    }
                ],
            },
        )

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Migrated 1 legacy eval file" in output

        dest = tmp_path / "tests" / "eval" / "datasets" / "basic-dataset.json"
        assert dest.exists()
        payload = json.loads(dest.read_text())
        assert payload == {
            "eval_cases": [
                {
                    "eval_case_id": "greeting",
                    "prompt": {
                        "role": "user",
                        "parts": [{"text": "Hello, what can you help me with?"}],
                    },
                }
            ]
        }

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_multi_turn_case_migrates_to_shape_b(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        self._write_legacy_evalset(
            tmp_path,
            "flight.evalset.json",
            {
                "eval_cases": [
                    {
                        "eval_id": "follow_up",
                        "conversation": [
                            {
                                "user_content": {
                                    "parts": [{"text": "Book a flight to Paris."}]
                                },
                                "final_response": {"parts": [{"text": "What dates?"}]},
                            },
                            {
                                "user_content": {
                                    "parts": [{"text": "Next Monday, returning Friday."}]
                                }
                            },
                        ],
                    }
                ]
            },
        )

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        assert result.exit_code == 0

        dest = tmp_path / "tests" / "eval" / "datasets" / "flight-dataset.json"
        assert dest.exists()
        payload = json.loads(dest.read_text())
        case = payload["eval_cases"][0]
        assert case["eval_case_id"] == "follow_up"
        assert "prompt" not in case
        assert "reference" not in case
        events = case["agent_data"]["turns"][0]["events"]
        assert [(e["author"], e["content"]["role"]) for e in events] == [
            ("user", "user"),
            ("agent", "model"),
            ("user", "user"),
        ]
        assert events[0]["content"]["parts"] == [{"text": "Book a flight to Paris."}]
        assert events[1]["content"]["parts"] == [{"text": "What dates?"}]
        assert events[2]["content"]["parts"] == [
            {"text": "Next Monday, returning Friday."}
        ]

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_trailing_final_response_becomes_reference(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        self._write_legacy_evalset(
            tmp_path,
            "basic.evalset.json",
            {
                "eval_cases": [
                    {
                        "eval_id": "qa",
                        "conversation": [
                            {
                                "user_content": {"parts": [{"text": "2+2?"}]},
                                "final_response": {"parts": [{"text": "4"}]},
                            }
                        ],
                    }
                ]
            },
        )

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        assert result.exit_code == 0

        dest = tmp_path / "tests" / "eval" / "datasets" / "basic-dataset.json"
        case = json.loads(dest.read_text())["eval_cases"][0]
        assert case["reference"] == {
            "response": {"role": "model", "parts": [{"text": "4"}]}
        }

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_existing_destination_is_skipped(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        self._write_legacy_evalset(
            tmp_path,
            "basic.evalset.json",
            {
                "eval_cases": [
                    {"eval_id": "g", "conversation": [{"user_content": {"parts": []}}]}
                ]
            },
        )
        datasets_dir = tmp_path / "tests" / "eval" / "datasets"
        datasets_dir.mkdir(parents=True)
        existing = datasets_dir / "basic-dataset.json"
        existing.write_text('{"eval_cases": [{"user_edited": true}]}')

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "did NOT migrate 1 legacy eval file" in output
        assert json.loads(existing.read_text()) == {"eval_cases": [{"user_edited": True}]}

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_dry_run_does_not_write(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        self._write_legacy_evalset(
            tmp_path,
            "basic.evalset.json",
            {
                "eval_cases": [
                    {"eval_id": "g", "conversation": [{"user_content": {"parts": []}}]}
                ]
            },
        )

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--dry-run"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "[Dry run]" in output
        assert "would be migrated" in output
        assert not (tmp_path / "tests" / "eval" / "datasets").exists()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_malformed_legacy_file_reports_and_continues(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        evalsets_dir = tmp_path / "tests" / "eval" / "evalsets"
        evalsets_dir.mkdir(parents=True)
        (evalsets_dir / "broken.evalset.json").write_text("{not valid json")
        self._write_legacy_evalset(
            tmp_path,
            "good.evalset.json",
            {
                "eval_cases": [
                    {"eval_id": "g", "conversation": [{"user_content": {"parts": []}}]}
                ]
            },
        )

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Failed to migrate broken.evalset.json" in output
        good_dest = tmp_path / "tests" / "eval" / "datasets" / "good-dataset.json"
        assert good_dest.exists()

    @staticmethod
    def _make_template_with_stock_dataset(_args, output_dir, project_name, _version=None):
        """Template that ships a stock basic-dataset.json (real-world case)."""
        del _args, _version
        template_dir = output_dir / project_name
        template_dir.mkdir(parents=True)
        (template_dir / "pyproject.toml").write_text(
            '[project]\nname = "test"\ndependencies = []'
        )
        (template_dir / "agents-cli-manifest.yaml").write_text(
            "\nname: test\nacli_version: 0.31.0\nbase_template: adk"
        )
        datasets_dir = template_dir / "tests" / "eval" / "datasets"
        datasets_dir.mkdir(parents=True)
        (datasets_dir / "basic-dataset.json").write_text(
            json.dumps(
                {
                    "eval_cases": [
                        {"eval_case_id": "greeting"},
                        {"eval_case_id": "weather_query"},
                    ]
                }
            )
        )
        return True

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_customized_default_evalset_survives_merge(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template_with_stock_dataset
        self._write_project(tmp_path)

        self._write_legacy_evalset(
            tmp_path,
            "basic.evalset.json",
            {
                "eval_cases": [
                    {
                        "eval_id": "MY_CRITICAL_REGRESSION_CASE",
                        "conversation": [
                            {"user_content": {"parts": [{"text": "do not lose me"}]}}
                        ],
                    }
                ]
            },
        )

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "Conflict" not in output

        dest = tmp_path / "tests" / "eval" / "datasets" / "basic-dataset.json"
        payload = json.loads(dest.read_text())
        case_ids = [c.get("eval_case_id") for c in payload["eval_cases"]]
        assert "MY_CRITICAL_REGRESSION_CASE" in case_ids
        assert "weather_query" not in case_ids

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_legacy_eval_config_json_warns(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        eval_dir = tmp_path / "tests" / "eval"
        eval_dir.mkdir(parents=True)
        legacy = eval_dir / "eval_config.json"
        legacy.write_text('{"metrics_to_run": ["my_custom"]}')

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "legacy tests/eval/eval_config.json" in output
        assert "eval-dataset-migration" in output
        assert legacy.exists()

    @patch("google.agents.cli.scaffold.commands.upgrade._ensure_uvx_available")
    @patch("google.agents.cli.scaffold.utils.merge.run_create_command")
    @patch("google.agents.cli.scaffold.commands.upgrade.get_current_version")
    def test_no_legacy_eval_config_no_warning(
        self, mock_version, mock_create, mock_uvx, tmp_path: pathlib.Path
    ) -> None:
        mock_version.return_value = "0.31.0"
        mock_uvx.return_value = True
        mock_create.side_effect = self._make_template
        self._write_project(tmp_path)

        runner = CliRunner()
        result = runner.invoke(upgrade, [str(tmp_path), "--auto-approve"])
        output = strip_ansi(result.output)
        assert result.exit_code == 0
        assert "legacy tests/eval/eval_config.json" not in output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
