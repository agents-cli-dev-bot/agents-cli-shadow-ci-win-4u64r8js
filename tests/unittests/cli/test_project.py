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

"""Tests for project config reader and prerequisite guards."""

import os
from pathlib import Path
from unittest.mock import patch

import click
import pytest
import yaml

from google.agents.cli._project import (
    ProjectConfig,
    chdir_project_root,
    find_project_config,
    find_project_root,
    is_project_moved,
    read_project_config,
    require_a2a_project,
    require_agent_directory,
    require_deployment_target,
    resolve_gcp_project,
)


class TestProjectConfig:
    """Tests for ProjectConfig dataclass."""

    def test_default_values(self):
        cfg = ProjectConfig()
        assert cfg.project_name == ""
        assert cfg.deployment_target == "none"
        assert cfg.agent_directory == "app"
        assert cfg.is_a2a is False
        assert cfg.requires_data_ingestion is False
        assert cfg.region == "us-east1"
        assert cfg.datastore == ""
        assert cfg.session_type == "none"
        assert cfg.cicd_runner == "skip"
        assert cfg.agent_guidance_filename == "GEMINI.md"
        assert cfg.create_params == {
            "agent_guidance_filename": "GEMINI.md",
            "cicd_runner": "skip",
            "datastore": "",
            "deployment_target": "none",
            "include_data_ingestion": False,
            "is_a2a": False,
            "session_type": "none",
        }


class TestReadProjectConfig:
    """Tests for read_project_config()."""

    def test_returns_defaults_when_no_manifest(self, fs):
        cfg = read_project_config("/mock_root")
        assert cfg.deployment_target == "none"
        assert cfg.agent_directory == "app"

    def test_reads_project_name_from_manifest(self, fs):
        contents = 'name: "my-patched-agent"\n'
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents=contents)
        cfg = read_project_config("/mock_root")
        assert cfg.project_name == "my-patched-agent"

    def test_reads_asp_config(self, fs):
        contents = (
            'name: "test"\n'
            'agent_directory: "my_agent"\n'
            'region: "europe-west1"\n'
            "create_params:\n"
            '  deployment_target: "cloud_run"\n'
        )
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents=contents)
        cfg = read_project_config("/mock_root")
        assert cfg.deployment_target == "cloud_run"
        assert cfg.agent_directory == "my_agent"
        assert cfg.region == "europe-west1"

    def test_defaults_when_section_missing(self, fs):
        contents = 'name: "test"\n'
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents=contents)
        cfg = read_project_config("/mock_root")
        assert cfg.deployment_target == "none"
        assert cfg.agent_directory == "app"

    def test_uses_cwd_when_no_arg(self, fs):
        contents = 'name: "cwd-test"\n'
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents=contents)
        os.chdir("/mock_root")
        cfg = read_project_config()
        assert cfg.project_name == "cwd-test"


class TestChdirProjectRoot:
    def test_passes_and_stays_when_in_root(self, fs, capsys):
        fs.create_file(
            "/mock_root/agents-cli-manifest.yaml",
            contents='name: "ok"\n',
        )
        os.chdir("/mock_root")
        chdir_project_root()
        # Use as_posix() and endswith for platform-agnostic check
        assert Path.cwd().as_posix().endswith("/mock_root")
        # Already at the root — no move, so nothing is announced.
        assert "Using project root directory" not in capsys.readouterr().out

    def test_changes_dir_when_in_subdir(self, fs, capsys):
        fs.create_file(
            "/mock_root/agents-cli-manifest.yaml",
            contents='name: "ok"\n',
        )
        fs.create_dir("/mock_root/subdir/nested")
        os.chdir("/mock_root/subdir/nested")
        chdir_project_root()
        assert Path.cwd().as_posix().endswith("/mock_root")
        # Moved up from a subdir — surface which root was used.
        assert "Using project root directory" in capsys.readouterr().out

    def test_chdir_with_explicit_dir(self, fs):
        fs.create_file(
            "/mock_root/agents-cli-manifest.yaml",
            contents='name: "ok"\n',
        )
        fs.create_dir("/mock_root/subdir/nested")
        os.chdir("/")
        chdir_project_root(Path("/mock_root/subdir/nested"))
        assert Path.cwd().as_posix().endswith("/mock_root")

    def test_fails_when_no_manifest_found(self, fs):
        fs.create_dir("/mock_root")
        os.chdir("/mock_root")
        with pytest.raises(click.ClickException):
            chdir_project_root()


class TestRequireAgentDirectory:
    def test_passes_when_directory_exists(self, fs):
        fs.create_dir("/mock_root/app")
        os.chdir("/mock_root")
        cfg = ProjectConfig(agent_directory="app")
        require_agent_directory(cfg)  # should not raise

    def test_fails_when_directory_missing(self, fs):
        fs.create_dir("/mock_root")
        os.chdir("/mock_root")
        cfg = ProjectConfig(agent_directory="nonexistent")
        with pytest.raises(click.ClickException):
            require_agent_directory(cfg)


class TestRequireDeploymentTarget:
    def test_passes_with_valid_target(self):
        cfg = ProjectConfig(deployment_target="cloud_run")
        require_deployment_target(cfg)  # should not raise

    def test_fails_with_none_target(self):
        cfg = ProjectConfig(deployment_target="none")
        with pytest.raises(click.ClickException):
            require_deployment_target(cfg)

    def test_fails_with_empty_target(self):
        cfg = ProjectConfig(deployment_target="")
        with pytest.raises(click.ClickException):
            require_deployment_target(cfg)


class TestRequireA2aProject:
    def test_passes_when_a2a(self):
        cfg = ProjectConfig(is_a2a=True)
        require_a2a_project(cfg)  # should not raise

    def test_fails_when_not_a2a(self):
        cfg = ProjectConfig(is_a2a=False)
        with pytest.raises(click.ClickException):
            require_a2a_project(cfg)


class TestFindProjectRoot:
    """Tests for find_project_root()."""

    def test_finds_root_in_current_dir(self, fs):
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents="")
        os.chdir("/mock_root")
        result = find_project_root()
        assert result is not None
        assert result.as_posix().endswith("/mock_root")

    def test_finds_root_in_parent_dir(self, fs):
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents="")
        fs.create_dir("/mock_root/subdir/nested")
        os.chdir("/mock_root/subdir/nested")
        result = find_project_root()
        assert result is not None
        assert result.as_posix().endswith("/mock_root")

    def test_finds_root_with_explicit_dir(self, fs):
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents="")
        fs.create_dir("/mock_root/subdir/nested")
        os.chdir("/")
        result = find_project_root(Path("/mock_root/subdir/nested"))
        assert result is not None
        assert result.as_posix().endswith("/mock_root")

    def test_ignores_pyproject(self, fs):
        fs.create_file("/mock_root/pyproject.toml", contents="[project]\n")
        os.chdir("/mock_root")
        assert find_project_root() is None

    def test_returns_none_when_no_manifest(self, fs):
        fs.create_dir("/mock_root")
        os.chdir("/mock_root")
        assert find_project_root() is None


class TestProjectConfigBackwardsCompatibility:
    """Tests backwards-compatibility with the old project config format."""

    def test_read_project_config_reads_legacy_python_config(self, fs):
        pyproject_content = (
            "[project]\n"
            'name = "test-project"\n'
            "dependencies = []\n"
            "\n"
            "[tool.agents-cli]\n"
            'agent_directory = "agent_code"\n'
            'region = "us-east1"\n'
            "\n"
            "[tool.agents-cli.create_params]\n"
            'deployment_target = "agent_runtime"\n'
        )
        fs.create_file("/mock_root/pyproject.toml", contents=pyproject_content)

        cfg = read_project_config("/mock_root")

        # Verify instantiated ProjectConfig is correct
        assert cfg.project_name == "test-project"
        assert cfg.agent_directory == "agent_code"
        assert cfg.region == "us-east1"
        assert cfg.deployment_target == "agent_runtime"


class TestIsProjectMoved:
    """Tests for is_project_moved()."""

    def test_returns_true_when_venv_path_mismatch(self, fs):
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents="")
        # Try both common activate script locations
        activate_path = "/mock_root/.venv/bin/activate"
        if os.name == "nt":
            activate_path = "/mock_root/.venv/Scripts/activate"

        fs.create_file(
            activate_path,
            contents="VIRTUAL_ENV='/different/path/.venv'\n",
        )
        os.chdir("/mock_root")

        assert is_project_moved() is True

    def test_returns_false_when_venv_path_matches(self, fs):
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents="")
        # Use a path that is consistent with what resolve() returns in pyfakefs
        root = "/mock_root"
        venv_path = "/mock_root/.venv"

        activate_path = "/mock_root/.venv/bin/activate"
        if os.name == "nt":
            activate_path = "/mock_root/.venv/Scripts/activate"

        # On Windows, use backslashes for the VIRTUAL_ENV path to match Scripts/activate
        if os.name == "nt":
            venv_path = venv_path.replace("/", "\\")

        fs.create_file(
            activate_path,
            contents=f"VIRTUAL_ENV='{venv_path}'\n",
        )
        os.chdir(root)

        assert is_project_moved() is False

    def test_returns_false_when_no_venv(self, fs):
        fs.create_file("/mock_root/agents-cli-manifest.yaml", contents="")
        os.chdir("/mock_root")

        assert is_project_moved() is False

    def test_returns_false_when_not_in_project(self, fs):
        fs.create_dir("/mock_root")
        os.chdir("/mock_root")

        assert is_project_moved() is False


class TestVersionSync:
    """CI guardrail: all skill versions must match CLI __version__."""

    _SKILLS_DIR = Path(__file__).parent.parent.parent.parent / "skills"

    def test_all_skill_versions_match_cli(self):
        from google.agents.cli import __version__

        mismatched = []
        for skill_dir in sorted(self._SKILLS_DIR.iterdir()):
            if not skill_dir.name.startswith("google-agents-cli-"):
                continue
            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                continue
            content = skill_md.read_text(encoding="utf-8")
            parts = content.split("---", 2)
            if len(parts) < 3:
                continue
            frontmatter = yaml.safe_load(parts[1])
            skill_version = str(
                (frontmatter or {}).get("metadata", {}).get("version", "")
            )
            if skill_version != __version__:
                mismatched.append(f"{skill_dir.name}: {skill_version}")

        assert not mismatched, (
            f"Skill version(s) != CLI __version__ {__version__}."
            f" Update both together: {', '.join(mismatched)}"
        )

    def test_workflow_skill_body_constraint_matches_cli(self):
        from google.agents.cli import __version__

        skill_md = self._SKILLS_DIR / "google-agents-cli-workflow" / "SKILL.md"
        content = skill_md.read_text(encoding="utf-8")
        assert f"google-agents-cli ~= {__version__}" in content, (
            f"Workflow skill body must contain 'google-agents-cli ~= {__version__}'"
        )


class TestFindProjectConfig:
    """Tests for find_project_config."""

    def test_reads_manifest_create_params(self, tmp_path: Path) -> None:
        """Test that find_project_config correctly extracts nested create_params."""
        manifest = tmp_path / "agents-cli-manifest.yaml"
        manifest.write_text(
            'name: "test-agent"\n'
            'base_template: "test-template"\n'
            'acli_version: "0.30.0"\n'
            'agent_directory: "agent-dir"\n'
            "create_params:\n"
            '  deployment_target: "cloud_run"\n'
            '  session_type: "cloud_sql"\n'
            '  cicd_runner: "github_actions"\n'
            "  include_data_ingestion: true\n"
            "  is_a2a: true\n"
            '  datastore: "agent_platform_vector_search"\n'
            '  agent_guidance_filename: "CUSTOM_GUIDANCE.md"\n',
            encoding="utf-8",
        )

        config = find_project_config(tmp_path)

        assert config is not None
        assert config.project_name == "test-agent"
        assert config.base_template == "test-template"
        assert config.acli_version == "0.30.0"
        assert config.agent_directory == "agent-dir"
        assert config.deployment_target == "cloud_run"
        assert config.session_type == "cloud_sql"
        assert config.cicd_runner == "github_actions"
        assert config.requires_data_ingestion is True
        assert config.is_a2a is True
        assert config.datastore == "agent_platform_vector_search"
        assert config.agent_guidance_filename == "CUSTOM_GUIDANCE.md"
        assert config.create_params == {
            "deployment_target": "cloud_run",
            "session_type": "cloud_sql",
            "cicd_runner": "github_actions",
            "include_data_ingestion": True,
            "is_a2a": True,
            "datastore": "agent_platform_vector_search",
            "agent_guidance_filename": "CUSTOM_GUIDANCE.md",
        }

    def test_returns_none_when_no_config(self, tmp_path: Path) -> None:
        """Test that find_project_config returns None when no config exists."""
        assert find_project_config(tmp_path) is None


class TestResolveGcpProject:
    """Tests for resolve_gcp_project function."""

    def test_resolve_gcp_project_override(self):
        """Test resolve_gcp_project with explicit override."""
        assert resolve_gcp_project("override-proj") == "override-proj"

    @patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": "env-proj"}, clear=True)
    def test_resolve_gcp_project_env_var(self):
        """Test resolve_gcp_project with GOOGLE_CLOUD_PROJECT env var."""
        assert resolve_gcp_project() == "env-proj"

    @patch.dict(os.environ, {}, clear=True)
    @patch("google.agents.cli.auth._get_adc_project")
    def test_resolve_gcp_project_adc_fallback(self, mock_get_adc_project):
        """Test resolve_gcp_project falling back to ADC project."""
        mock_get_adc_project.return_value = "adc-proj"

        assert resolve_gcp_project() == "adc-proj"
        mock_get_adc_project.assert_called_once()

    @patch.dict(os.environ, {}, clear=True)
    @patch("google.agents.cli.auth._get_adc_project")
    def test_resolve_gcp_project_none(self, mock_get_adc_project):
        """Test resolve_gcp_project when no project can be resolved."""
        mock_get_adc_project.return_value = None

        assert resolve_gcp_project() == ""

    @patch.dict(os.environ, {}, clear=True)
    @patch("google.agents.cli.auth._get_adc_project")
    def test_resolve_gcp_project_required_raises(self, mock_get_adc_project):
        """Test resolve_gcp_project raises ClickException when required and not found."""
        mock_get_adc_project.return_value = None

        with pytest.raises(click.ClickException) as excinfo:
            resolve_gcp_project(required=True)

        assert "Could not determine GCP project" in str(excinfo.value)
