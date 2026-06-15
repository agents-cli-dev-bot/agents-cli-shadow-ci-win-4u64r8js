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

"""Tests for the ``agents-cli eval generate`` command."""

from __future__ import annotations

import json
import os
import subprocess
from importlib import resources
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from google.agents.cli._project import ProjectConfig
from google.agents.cli.main import main


@pytest.fixture(autouse=True)
def setup_project_root(fs):
    fs.create_file(
        "pyproject.toml",
        contents='[tool.agents-cli]\nagent_directory = "app"',
    )
    fs.create_dir("app")
    runner_path = resources.files("google.agents.cli.eval").joinpath(
        "_inference_runner.py"
    )
    with resources.as_file(runner_path) as p:
        fs.add_real_file(str(p))


_VALID_DATASET = json.dumps(
    {
        "eval_cases": [
            {
                "agent_data": {
                    "agents": {
                        "agent": {
                            "agent_id": "agent",
                            "agent_type": "LlmAgent",
                        }
                    },
                    "turns": [
                        {
                            "turn_index": 0,
                            "events": [
                                {
                                    "author": "user",
                                    "content": {
                                        "role": "user",
                                        "parts": [{"text": "What is the weather?"}],
                                    },
                                }
                            ],
                        }
                    ],
                }
            },
            {
                "agent_data": {
                    "agents": {
                        "agent": {
                            "agent_id": "agent",
                            "agent_type": "LlmAgent",
                        }
                    },
                    "turns": [
                        {
                            "turn_index": 0,
                            "events": [
                                {
                                    "author": "user",
                                    "content": {
                                        "role": "user",
                                        "parts": [{"text": "What time is it?"}],
                                    },
                                }
                            ],
                        }
                    ],
                }
            },
        ]
    }
)


def _find_inference_call(mock_run):
    for call in mock_run.call_args_list:
        argv = call[0][0] if call[0] else []
        if (
            len(argv) >= 5
            and argv[0:4] == ["uv", "run", "python", "-u"]
            and argv[4].endswith("_inference_runner.py")
        ):
            return call
    raise AssertionError(
        f"No inference runner subprocess call found in {mock_run.call_args_list!r}"
    )


def _get_script_args(mock_run):
    return _find_inference_call(mock_run)[0][0]


def _get_script_env(mock_run):
    return _find_inference_call(mock_run).kwargs.get("env") or {}


@pytest.fixture(autouse=True)
def stub_gcp_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with patch(
        "google.agents.cli.auth._get_adc_project",
        return_value="test-project",
    ):
        yield


@patch(
    "google.agents.cli.eval.cmd_generate.read_project_config",
    return_value=ProjectConfig(agent_directory="app", region="us-east1"),
)
@patch(
    "google.agents.cli._runner.subprocess.run",
    return_value=MagicMock(returncode=0),
)
class TestGenerateCommand:
    """Tests for ``agents-cli eval generate``.

    Subprocess positional args (mirrors the script call in cmd_generate.cmd_generate):
      [0]=uv [1]=run [2]=python [3]=-u [4]=script_path
      [5]=agent [6]=dataset [7]=output
    Project / region are passed via env, not argv.
    """

    _SCRIPT_IDX = 4
    _AGENT_IDX = 5
    _DATASET_IDX = 6
    _OUTPUT_IDX = 7

    def test_generate_help(self, mock_run, mock_cfg):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "generate", "--help"])
        assert result.exit_code == 0
        assert "--dataset" in result.output
        assert "--output" in result.output
        assert "--project" in result.output
        assert "--region" in result.output

    def test_generate_uses_default_dataset_when_flag_omitted(
        self, mock_run, mock_cfg, fs
    ):
        fs.create_file(
            "tests/eval/datasets/basic-dataset.json",
            contents=_VALID_DATASET,
        )
        result = CliRunner().invoke(main, ["eval", "generate"])
        assert result.exit_code == 0, result.output

        script_args = _get_script_args(mock_run)
        dataset_path = Path(script_args[self._DATASET_IDX])
        assert dataset_path.parts[-4:] == (
            "tests",
            "eval",
            "datasets",
            "basic-dataset.json",
        )

    def test_generate_no_dataset_no_default_fails_clearly(self, mock_run, mock_cfg, fs):
        result = CliRunner().invoke(main, ["eval", "generate"])
        assert result.exit_code != 0
        assert "No --dataset specified" in result.output
        assert "tests/eval/datasets/basic-dataset.json" in result.output

    def test_generate_rejects_missing_eval_cases(self, mock_run, mock_cfg, fs):
        fs.create_file("bad.json", contents="{}")
        result = CliRunner().invoke(main, ["eval", "generate", "--dataset", "bad.json"])
        assert result.exit_code != 0
        assert "eval_cases" in result.output

    def test_generate_rejects_empty_eval_cases(self, mock_run, mock_cfg, fs):
        fs.create_file("empty.json", contents='{"eval_cases": []}')
        result = CliRunner().invoke(main, ["eval", "generate", "--dataset", "empty.json"])
        assert result.exit_code != 0
        assert "eval_cases" in result.output

    def test_generate_rejects_invalid_json(self, mock_run, mock_cfg, fs):
        fs.create_file("broken.json", contents="not json{{{")
        result = CliRunner().invoke(
            main, ["eval", "generate", "--dataset", "broken.json"]
        )
        assert result.exit_code != 0
        assert "not valid JSON" in result.output

    def test_generate_accepts_prompt_only_case(self, mock_run, mock_cfg, fs):
        """A case with only a top-level `prompt` (no agent_data) is valid input."""
        prompt_only = json.dumps(
            {
                "eval_cases": [
                    {
                        "prompt": {
                            "role": "user",
                            "parts": [{"text": "hello"}],
                        }
                    }
                ]
            }
        )
        fs.create_file("prompt_only.json", contents=prompt_only)
        result = CliRunner().invoke(
            main, ["eval", "generate", "--dataset", "prompt_only.json"]
        )
        assert result.exit_code == 0, result.output

    def test_generate_rejects_case_with_neither_prompt_nor_agent_data(
        self, mock_run, mock_cfg, fs
    ):
        """A case with neither `prompt` nor `agent_data` is invalid."""
        bad_dataset = json.dumps({"eval_cases": [{"eval_case_id": "x"}]})
        fs.create_file("neither.json", contents=bad_dataset)
        result = CliRunner().invoke(
            main, ["eval", "generate", "--dataset", "neither.json"]
        )
        assert result.exit_code != 0
        assert "missing both 'prompt' and 'agent_data'" in result.output

    def test_generate_runs_uv_script(self, mock_run, mock_cfg, fs):
        fs.create_file("dataset.json", contents=_VALID_DATASET)
        fs.create_dir("out")
        result = CliRunner().invoke(
            main,
            [
                "eval",
                "generate",
                "--dataset",
                "dataset.json",
                "--output",
                "out",
            ],
        )
        assert result.exit_code == 0, result.output

        script_args = _get_script_args(mock_run)
        assert script_args[0:4] == ["uv", "run", "python", "-u"]
        runner_path = Path(script_args[self._SCRIPT_IDX])
        assert runner_path.parts[-2:] == (".agents-cli-scripts", "_inference_runner.py")
        agent_path = Path(script_args[self._AGENT_IDX])
        assert agent_path.name == "app"
        dataset_path = Path(script_args[self._DATASET_IDX])
        assert dataset_path.name == "dataset.json"
        assert "traces_" in script_args[self._OUTPUT_IDX]
        assert script_args[self._OUTPUT_IDX].endswith(".json")

        script_env = _get_script_env(mock_run)
        assert script_env["GOOGLE_CLOUD_PROJECT"] == "test-project"

        assert script_env["GOOGLE_CLOUD_LOCATION"] == "us-east1"
        assert script_env["PYTHONUNBUFFERED"] == "1"

    def test_generate_resolves_relative_dataset_to_absolute(self, mock_run, mock_cfg, fs):
        fs.create_dir("subdir")
        fs.create_file("subdir/cases.json", contents=_VALID_DATASET)
        result = CliRunner().invoke(
            main, ["eval", "generate", "--dataset", "subdir/cases.json"]
        )
        assert result.exit_code == 0, result.output

        dataset_arg = _get_script_args(mock_run)[self._DATASET_IDX]
        dataset_path = Path(dataset_arg)
        assert dataset_path.parts[-2:] == ("subdir", "cases.json")

    def test_generate_default_output_is_timestamped(self, mock_run, mock_cfg, fs):
        fs.create_file("dataset.json", contents=_VALID_DATASET)
        result = CliRunner().invoke(
            main,
            ["eval", "generate", "--dataset", "dataset.json"],
        )
        assert result.exit_code == 0, result.output

        script_args = _get_script_args(mock_run)
        output = script_args[self._OUTPUT_IDX]
        output_path = Path(output)
        assert "traces_" in output_path.name
        assert output_path.parent.parts[-2:] == ("artifacts", "traces")
        assert output_path.suffix == ".json"

    def test_generate_output_nonexistent_path_treated_as_file(
        self, mock_run, mock_cfg, fs
    ):
        fs.create_file("dataset.json", contents=_VALID_DATASET)
        result = CliRunner().invoke(
            main,
            [
                "eval",
                "generate",
                "--dataset",
                "dataset.json",
                "--output",
                "new-file.json",
            ],
        )
        assert result.exit_code == 0, result.output
        script_args = _get_script_args(mock_run)
        assert script_args[self._OUTPUT_IDX].endswith("new-file.json")


class TestGenerateCleanup:
    def test_generate_temp_script_is_cleaned_up(self, fs):
        fs.create_file("dataset.json", contents=_VALID_DATASET)

        created_scripts = []

        def capture_run(args, **kwargs):
            if len(args) > 4 and args[0:3] == ["uv", "run", "python"] and args[3] == "-u":
                created_scripts.append(args[4])
            return subprocess.CompletedProcess(args=args, returncode=0)

        cfg = ProjectConfig(agent_directory="app")
        with (
            patch(
                "google.agents.cli.eval.cmd_generate.run",
                side_effect=capture_run,
            ),
            patch(
                "google.agents.cli.eval.cmd_generate.read_project_config",
                return_value=cfg,
            ),
        ):
            CliRunner().invoke(
                main,
                ["eval", "generate", "--dataset", "dataset.json"],
            )

        assert len(created_scripts) == 1
        assert not os.path.exists(created_scripts[0])


class TestRegionResolution:
    @patch(
        "google.agents.cli.eval.cmd_generate.read_project_config",
        return_value=ProjectConfig(agent_directory="app", region="us-east1"),
    )
    @patch(
        "google.agents.cli._runner.subprocess.run",
        return_value=MagicMock(returncode=0),
    )
    def test_generate_region_flag_overrides_cfg(self, mock_run, mock_cfg, fs):
        fs.create_file("dataset.json", contents=_VALID_DATASET)
        result = CliRunner().invoke(
            main,
            [
                "eval",
                "generate",
                "--dataset",
                "dataset.json",
                "--region",
                "us-west1",
            ],
        )
        assert result.exit_code == 0, result.output
        script_env = _get_script_env(mock_run)
        assert script_env["GOOGLE_CLOUD_LOCATION"] == "us-west1"


class TestRunnerFailurePropagation:
    """``cmd_generate`` must surface a non-zero exit from the inference
    runner as a ClickException, and must NOT claim success when the runner
    failed."""

    @patch(
        "google.agents.cli.eval.cmd_generate.read_project_config",
        return_value=ProjectConfig(agent_directory="app", region="us-east1"),
    )
    def test_runner_nonzero_exit_surfaces_as_click_exception(self, mock_cfg, fs):
        fs.create_file("dataset.json", contents=_VALID_DATASET)

        def fake_subprocess_run(args, **kwargs):
            is_inference = (
                len(args) > 4
                and args[0:3] == ["uv", "run", "python"]
                and args[3] == "-u"
                and args[4].endswith("_inference_runner.py")
            )
            return MagicMock(returncode=1 if is_inference else 0)

        with patch(
            "google.agents.cli._runner.subprocess.run",
            side_effect=fake_subprocess_run,
        ):
            result = CliRunner().invoke(
                main,
                ["eval", "generate", "--dataset", "dataset.json"],
            )

        assert result.exit_code != 0
        assert "Inference failed" in result.output
        assert "Traces saved to" not in result.output
