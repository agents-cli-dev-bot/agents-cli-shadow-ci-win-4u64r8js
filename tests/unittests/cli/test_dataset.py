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

"""Tests for agents eval dataset synthesize command."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from google.agents.cli._project import ProjectConfig
from google.agents.cli.main import main


@pytest.fixture(autouse=True)
def stub_gcp_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with patch(
        "google.agents.cli.auth._get_adc_project",
        return_value="test-project",
    ):
        yield


@pytest.fixture(autouse=True)
def setup_project_root(fs):
    fs.create_file(
        "pyproject.toml",
        contents='[tool.agents-cli]\nagent_directory = "app"',
    )
    fs.create_dir("app")
    # cmd_synthesize stages a copy of `_synthesize_runner.py` from the
    # installed package into the project's .agents-cli-scripts/ dir via
    # importlib.resources. Make the real package file visible to pyfakefs
    # so that copy succeeds.
    runner_path = resources.files("google.agents.cli.eval").joinpath(
        "_synthesize_runner.py"
    )
    with resources.as_file(runner_path) as p:
        fs.add_real_file(str(p), read_only=True)


def _find_synthesize_call(mock_run):
    """Locate the call that invokes the synthesize runner script.

    cmd_synthesize makes two subprocess calls:
      1. ``uv sync --dev --extra eval``
      2. ``uv run python -u <runner> <agent> <config_json> <output> <max_turns>``

    This returns the second call by matching on argv content rather than
    relying on the call ordering or count.
    """
    for call in mock_run.call_args_list:
        argv = call[0][0] if call[0] else []
        if (
            len(argv) >= 5
            and argv[0:4] == ["uv", "run", "python", "-u"]
            and argv[4].endswith("_synthesize_runner.py")
        ):
            return call
    raise AssertionError(
        f"No synthesize runner subprocess call found in {mock_run.call_args_list!r}"
    )


def _get_script_args(mock_run):
    """Argv of the synthesize runner subprocess call."""
    return _find_synthesize_call(mock_run)[0][0]


def _get_script_env(mock_run):
    """Env dict of the synthesize runner subprocess call."""
    return _find_synthesize_call(mock_run).kwargs.get("env") or {}


class TestDatasetGroupHelp:
    def test_dataset_group_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "dataset", "--help"])
        assert result.exit_code == 0
        assert "synthesize" in result.output.lower()

    def test_eval_help_lists_dataset(self):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "--help"])
        assert result.exit_code == 0
        assert "dataset" in result.output.lower()


# Class-level @patch decorators are applied to every test method.
# Innermost decorator becomes the first injected argument, so the
# signature is: (self, mock_run, mock_cfg, mock_req, ...)
@patch("google.agents.cli.eval.cmd_dataset.require_agent_directory")
@patch(
    "google.agents.cli.eval.cmd_dataset.read_project_config",
    return_value=ProjectConfig(agent_directory="app", region="us-east1"),
)
@patch(
    "google.agents.cli._runner.subprocess.run",
    return_value=MagicMock(returncode=0),
)
class TestSynthesizeCommand:
    """Tests for the ``agents-cli eval dataset synthesize`` command.

    Subprocess positional args (mirrors cmd_dataset.cmd_synthesize):
      [0]=uv [1]=run [2]=python [3]=-u [4]=script_path
      [5]=agent [6]=config_json [7]=output [8]=max_turns
    Project / region are passed via the subprocess env, not argv.
    """

    _SCRIPT_IDX = 4
    _AGENT_IDX = 5
    _CONFIG_IDX = 6
    _OUTPUT_IDX = 7
    _MAX_TURNS_IDX = 8

    def test_synthesize_help(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "--help"],
        )
        assert result.exit_code == 0
        assert "adk" in result.output.lower()
        assert "--max-turns" in result.output
        assert "--region" in result.output

    def test_synthesize_runs_uv_script(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "-n", "3"],
        )

        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        assert script_args[0:4] == ["uv", "run", "python", "-u"]
        runner_path = Path(script_args[self._SCRIPT_IDX])
        assert runner_path.parts[-2:] == (".agents-cli-scripts", "_synthesize_runner.py")
        agent_path = Path(script_args[self._AGENT_IDX])
        assert agent_path.name == "app"
        config = json.loads(script_args[self._CONFIG_IDX])
        assert config["count"] == 3
        assert script_args[self._MAX_TURNS_IDX] == "5"

        script_env = _get_script_env(mock_run)
        assert script_env["GOOGLE_CLOUD_PROJECT"] == "test-project"
        assert script_env["GOOGLE_CLOUD_LOCATION"] == "global"

    def test_synthesize_default_count_and_max_turns(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "dataset", "synthesize"])
        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        config = json.loads(script_args[self._CONFIG_IDX])
        assert config["count"] == 3
        assert script_args[self._MAX_TURNS_IDX] == "5"

    def test_synthesize_default_output_is_timestamped(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "dataset", "synthesize"])
        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        output = script_args[self._OUTPUT_IDX]
        output_path = Path(output)
        assert "traces_" in output_path.name
        assert output_path.parent.parts[-2:] == ("artifacts", "traces")
        assert output_path.suffix == ".json"

    def test_synthesize_all_options(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "dataset",
                "synthesize",
                "-n",
                "10",
                "--max-turns",
                "5",
                "--instruction",
                "Test cancellations",
                "--environment-context",
                "Today is Friday",
                "--model",
                "gemini-3-flash-preview",
                "-o",
                "my_dataset.json",
            ],
        )
        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        config = json.loads(script_args[self._CONFIG_IDX])
        assert config["count"] == 10
        assert config["generation_instruction"] == "Test cancellations"
        assert config["environment_context"] == "Today is Friday"
        assert config["model_name"] == "gemini-3-flash-preview"
        assert script_args[self._OUTPUT_IDX].endswith("my_dataset.json")
        assert script_args[self._MAX_TURNS_IDX] == "5"

    def test_synthesize_omits_none_config_fields(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "dataset", "synthesize"])
        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        config = json.loads(script_args[self._CONFIG_IDX])
        assert "count" in config
        assert "generation_instruction" not in config
        assert "environment_context" not in config
        assert "model_name" not in config

    def test_synthesize_custom_max_turns(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "--max-turns", "8"],
        )
        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        assert script_args[self._MAX_TURNS_IDX] == "8"

    def test_synthesize_invalid_count(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "-n", "0"],
        )
        assert result.exit_code != 0
        assert "is not in the range" in result.output

    def test_synthesize_invalid_max_turns(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "--max-turns", "0"],
        )
        assert result.exit_code != 0
        assert "is not in the range" in result.output

    def test_synthesize_output_existing_directory_gets_timestamped_filename(
        self, mock_run, mock_cfg, mock_req, fs
    ):
        fs.create_dir("my-out")
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "-o", "my-out"],
        )
        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        output = script_args[self._OUTPUT_IDX]
        output_path = Path(output)
        assert "traces_" in output_path.name
        assert output_path.parent.name == "my-out"
        assert output_path.suffix == ".json"

    def test_synthesize_output_nonexistent_path_treated_as_file(
        self, mock_run, mock_cfg, mock_req
    ):
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "-o", "new-file.json"],
        )
        assert result.exit_code == 0

        script_args = _get_script_args(mock_run)
        output = script_args[self._OUTPUT_IDX]
        assert output.endswith("new-file.json")

    def test_synthesize_echoes_progress(self, mock_run, mock_cfg, mock_req):
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "dataset",
                "synthesize",
                "-n",
                "7",
                "--max-turns",
                "4",
                "--instruction",
                "my instruction",
            ],
        )
        assert result.exit_code == 0
        assert "7 scenarios" in result.output
        assert "4-turn" in result.output
        assert "Using agent: app" in result.output
        assert "test-project" in result.output
        assert "global" in result.output
        assert "Instruction: my instruction" in result.output
        assert "Traces saved to:" in result.output


class TestRegionResolution:
    @patch("google.agents.cli.eval.cmd_dataset.require_agent_directory")
    @patch(
        "google.agents.cli.eval.cmd_dataset.read_project_config",
        return_value=ProjectConfig(agent_directory="app", region="us-east1"),
    )
    @patch(
        "google.agents.cli._runner.subprocess.run",
        return_value=MagicMock(returncode=0),
    )
    def test_synthesize_defaults_to_global_ignoring_cfg(
        self, mock_run, mock_cfg, mock_req
    ):
        """Without --region, eval uses global and ignores the deploy region."""
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "dataset", "synthesize"])
        assert result.exit_code == 0

        script_env = mock_run.call_args_list[-1].kwargs.get("env") or {}
        assert script_env["GOOGLE_CLOUD_LOCATION"] == "global"

    @patch("google.agents.cli.eval.cmd_dataset.require_agent_directory")
    @patch(
        "google.agents.cli.eval.cmd_dataset.read_project_config",
        return_value=ProjectConfig(agent_directory="app", region="us-east1"),
    )
    @patch(
        "google.agents.cli._runner.subprocess.run",
        return_value=MagicMock(returncode=0),
    )
    def test_synthesize_region_flag_overrides_cfg(self, mock_run, mock_cfg, mock_req):
        """--region overrides the project config region."""
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["eval", "dataset", "synthesize", "--region", "us-west1"],
        )
        assert result.exit_code == 0
        script_env = mock_run.call_args_list[-1].kwargs.get("env") or {}
        assert script_env["GOOGLE_CLOUD_LOCATION"] == "us-west1"


class TestProjectOverride:
    @patch("google.agents.cli.eval.cmd_dataset.require_agent_directory")
    @patch(
        "google.agents.cli.eval.cmd_dataset.read_project_config",
        return_value=ProjectConfig(agent_directory="app", region="us-east1"),
    )
    @patch(
        "google.agents.cli._runner.subprocess.run",
        return_value=MagicMock(returncode=0),
    )
    def test_synthesize_project_flag_overrides_resolver(
        self, mock_run, mock_cfg, mock_req
    ):
        """--project overrides resolve_gcp_project()."""
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "dataset",
                "synthesize",
                "--project",
                "override-proj",
            ],
        )
        assert result.exit_code == 0
        script_env = mock_run.call_args_list[-1].kwargs.get("env") or {}
        assert script_env["GOOGLE_CLOUD_PROJECT"] == "override-proj"

    @patch("google.agents.cli.eval.cmd_dataset.resolve_gcp_project", return_value=None)
    @patch("google.agents.cli.eval.cmd_dataset.require_agent_directory")
    @patch(
        "google.agents.cli.eval.cmd_dataset.read_project_config",
        return_value=ProjectConfig(agent_directory="app", region="us-east1"),
    )
    @patch(
        "google.agents.cli._runner.subprocess.run",
        return_value=MagicMock(returncode=0),
    )
    def test_synthesize_project_flag_works_when_resolver_returns_none(
        self, mock_run, mock_cfg, mock_req, mock_resolve_project
    ):
        """--project works even when no project can be auto-resolved."""
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "dataset",
                "synthesize",
                "--project",
                "override-proj",
            ],
        )
        assert result.exit_code == 0
        script_env = mock_run.call_args_list[-1].kwargs.get("env") or {}
        assert script_env["GOOGLE_CLOUD_PROJECT"] == "override-proj"
