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

"""Tests for agents eval commands."""

import json
import os
from unittest import mock

import pytest
from click.testing import CliRunner

from google.agents.cli.main import main


@pytest.fixture
def mock_genai(fs):
    fs.create_file(
        "/mock_project/pyproject.toml",
        contents='[tool.agents-cli]\nagent_directory = "app"\n',
    )
    fs.create_dir("/mock_project/app")
    os.chdir("/mock_project")

    # Mock the isolated loader to avoid importing vertexai/litellm
    with (
        mock.patch("google.agents.cli.eval._vertex_loader.Client") as mock_client_cls,
        mock.patch(
            "google.agents.cli.eval._vertex_loader.EvaluationDataset"
        ) as mock_eval_dataset_cls,
    ):
        mock_client = mock.MagicMock()
        mock_client_cls.return_value = mock_client

        # Configure EvaluationDataset mock to behave like a class
        mock_eval_dataset_instance = mock.MagicMock()
        mock_eval_dataset_cls.return_value = mock_eval_dataset_instance
        # Mock model_validate_json to return something with eval_cases
        mock_dataset_part = mock.MagicMock()
        mock_dataset_part.eval_cases = [{}]
        mock_eval_dataset_cls.model_validate_json.return_value = mock_dataset_part

        # Create a mock metric result that has a model_dump method
        mock_metric_result = mock.MagicMock()
        mock_metric_result.model_dump.return_value = {
            "final_response_quality": 0.85,
            "grounding": 0.90,
        }

        mock_ds = mock.MagicMock()
        mock_ds.eval_dataset_df = None
        mock_ds.eval_cases = []

        mock_eval_result = mock.MagicMock()
        mock_eval_result.summary_metrics = [mock_metric_result]
        mock_eval_result.evaluation_dataset = [mock_ds]
        mock_eval_result.model_dump.return_value = {
            "summary_metrics": [{"metric_name": "final_response_quality", "score": 0.85}]
        }

        mock_client.evals.evaluate.return_value = mock_eval_result
        yield mock_client


@pytest.fixture(autouse=True)
def stub_gcp_project(monkeypatch):
    """Stub GCP project resolution so grade tests don't depend on the environment.

    Server-side metrics make `grade` resolve a GCP project via
    `resolve_gcp_project()` (GOOGLE_CLOUD_PROJECT, then ADC/gcloud). Unit tests
    run under pyfakefs, which hides gcloud's ADC/config files, and set no
    project env var, so resolution would otherwise fail. Tests that exercise
    resolution directly override this with their own patch.
    """
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with mock.patch(
        "google.agents.cli.auth._get_adc_project",
        return_value="test-project",
    ):
        yield


class TestEvalCommand:
    def test_eval_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "grade", "--help"])
        assert result.exit_code == 0
        assert "traces" in result.output.lower()

    def test_run_trace_eval_success(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--metrics",
                "final_response_quality, grounding",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0

        # Verify the SDK was called
        mock_genai.evals.evaluate.assert_called_once()

        # Assert call arguments
        call_kwargs = mock_genai.evals.evaluate.call_args.kwargs
        assert call_kwargs["metrics"] == ["final_response_quality", "grounding"]
        assert call_kwargs["dataset"] is not None

    def test_run_trace_eval_default_metric(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
            ],
        )
        assert result.exit_code == 0
        mock_genai.evals.evaluate.assert_called_once()
        call_kwargs = mock_genai.evals.evaluate.call_args.kwargs
        assert call_kwargs["metrics"] == ["final_response_quality"]

    def test_run_trace_eval_no_files(self, mock_genai, fs):
        fs.create_dir("/fake/empty_dataset")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/empty_dataset",
            ],
        )
        assert result.exit_code != 0
        assert "No JSON trace files found" in result.output

    @pytest.fixture
    def mock_metrics(self):
        with (
            mock.patch("vertexai._genai.types.common.LLMMetric") as mock_llm_metric_cls,
            mock.patch(
                "vertexai._genai.types.common.CodeExecutionMetric"
            ) as mock_code_metric_cls,
        ):
            mock_llm_metric = mock.MagicMock()
            mock_llm_metric.name = "my_llm_metric"
            mock_llm_metric_cls.model_validate.return_value = mock_llm_metric

            mock_code_metric = mock.MagicMock()
            mock_code_metric.name = "my_code_metric"
            mock_code_metric_cls.model_validate.return_value = mock_code_metric

            yield (
                mock_llm_metric_cls,
                mock_code_metric_cls,
                mock_llm_metric,
                mock_code_metric,
            )

    def test_run_trace_eval_custom_metrics_only(self, mock_genai, mock_metrics, fs):
        _mock_llm_cls, _mock_code_cls, _mock_llm, _mock_code = mock_metrics
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_file(
            "eval_config.yaml",
            contents="metrics_to_run:\n  - custom_metric_1\n",
        )

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--config",
                "eval_config.yaml",
            ],
        )
        assert result.exit_code == 0
        mock_genai.evals.evaluate.assert_called_once()
        call_kwargs = mock_genai.evals.evaluate.call_args.kwargs
        assert call_kwargs["metrics"] == ["custom_metric_1"]

    def test_run_trace_eval_custom_metric_remote_opt_in(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_file(
            "eval_config.yaml",
            contents=(
                "custom_metrics:\n"
                "  - name: remote_metric\n"
                "    execution: remote\n"
                "    criteria: Test criteria\n"
            ),
        )

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--config",
                "eval_config.yaml",
                "--metrics",
                "remote_metric",
            ],
        )
        assert result.exit_code == 0
        mock_genai.evals.evaluate.assert_called_once()
        call_args = mock_genai.evals.evaluate.call_args
        metrics = call_args.kwargs["metrics"]
        assert len(metrics) == 1

    def test_run_trace_eval_invalid_execution_value(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_file(
            "eval_config.yaml",
            contents=("custom_metrics:\n  - name: bad_metric\n    execution: invalid\n"),
        )

        runner = CliRunner()
        # Mock prepare_eval_metrics in the cmd_grade namespace
        with mock.patch(
            "google.agents.cli.eval.cmd_grade.prepare_eval_metrics",
            side_effect=ValueError("invalid 'execution' value"),
        ):
            result = runner.invoke(
                main,
                [
                    "eval",
                    "grade",
                    "--traces",
                    "/fake/dataset",
                    "--config",
                    "eval_config.yaml",
                    "--metrics",
                    "bad_metric",
                ],
            )
        assert result.exit_code != 0
        assert "invalid 'execution' value" in result.output.lower()

    def test_run_trace_eval_custom_function_missing_evaluate(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        config_content = {
            "metrics_to_run": ["broken"],
            "custom_metrics": [{"name": "broken", "custom_function": "x = 1"}],
        }
        fs.create_file("/fake/config.json", contents=json.dumps(config_content))

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
                "--config",
                "/fake/config.json",
            ],
        )
        assert result.exit_code != 0
        assert "must define a callable" in result.output

    def test_run_trace_eval_custom_function_syntax_error(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        config_content = {
            "metrics_to_run": ["broken"],
            "custom_metrics": [{"name": "broken", "custom_function": "def evaluate(:"}],
        }
        fs.create_file("/fake/config.json", contents=json.dumps(config_content))

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
                "--config",
                "/fake/config.json",
            ],
        )
        assert result.exit_code != 0
        assert "Failed to compile custom_function" in result.output

    @mock.patch("google.agents.cli.eval._vertex_loader.Client")
    @mock.patch("google.agents.cli._project.resolve_gcp_project")
    def test_local_only_skips_gcp_resolution(
        self,
        mock_resolve_project,
        mock_client_cls_local,
        mock_genai,
        mock_metrics,
        fs,
    ):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        config_content = {
            "metrics_to_run": ["local_only"],
            "custom_metrics": [
                {
                    "name": "local_only",
                    "custom_function": "def evaluate(instance): return 1.0",
                },
            ],
        }
        fs.create_file("/fake/config.json", contents=json.dumps(config_content))
        mock_client_cls_local.return_value = mock_genai

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--config",
                "/fake/config.json",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0

        mock_resolve_project.assert_not_called()
        mock_client_cls_local.assert_called_once_with(project=None, location=None)

    @mock.patch("google.agents.cli.eval._vertex_loader.Client")
    @mock.patch(
        "google.agents.cli._project.resolve_gcp_project",
        return_value=None,
    )
    def test_local_metric_grades_without_any_project(
        self,
        mock_client_cls,
        mock_genai,
        mock_metrics,
        fs,
    ):
        """A local-only metric grades end-to-end even when no GCP project exists."""
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        config_content = {
            "metrics_to_run": ["local_only"],
            "custom_metrics": [
                {
                    "name": "local_only",
                    "custom_function": "def evaluate(instance): return 1.0",
                },
            ],
        }
        fs.create_file("/fake/config.json", contents=json.dumps(config_content))
        mock_client_cls.return_value = mock_genai

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--config",
                "/fake/config.json",
            ],
            catch_exceptions=False,
        )
        # No project is resolvable, yet grading runs to completion project-free.
        assert result.exit_code == 0
        mock_client_cls.assert_called_once_with(project=None, location=None)
        mock_genai.evals.evaluate.assert_called_once()

    @mock.patch("google.agents.cli.eval._vertex_loader.Client")
    @mock.patch(
        "google.agents.cli._project.resolve_gcp_project",
        return_value="my-proj",
    )
    def test_predefined_metric_still_resolves_gcp(
        self, mock_resolve_project, mock_client_cls, mock_genai, fs
    ):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        mock_client_cls.return_value = mock_genai

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
                "--metrics",
                "bleu",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        # Predefined metric: resolves the project; region defaults to global.
        mock_client_cls.assert_called_once_with(project="my-proj", location="global")

    @mock.patch("google.agents.cli.eval._vertex_loader.Client")
    @mock.patch(
        "google.agents.cli._project.resolve_gcp_project",
        return_value="resolved-proj",
    )
    def test_grade_project_flag_overrides_resolver(
        self,
        mock_client_cls,
        mock_genai,
        fs,
    ):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        mock_client_cls.return_value = mock_genai

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
                "--metrics",
                "bleu",
                "--project",
                "override-proj",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        # No --region: defaults to global.
        mock_client_cls.assert_called_once_with(
            project="override-proj", location="global"
        )

    @mock.patch("google.agents.cli.eval._vertex_loader.Client")
    @mock.patch(
        "google.agents.cli._project.resolve_gcp_project",
        return_value="my-proj",
    )
    def test_grade_region_flag_overrides_resolver(
        self,
        mock_client_cls,
        mock_genai,
        fs,
    ):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        mock_client_cls.return_value = mock_genai

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
                "--metrics",
                "bleu",
                "--region",
                "us-central1",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        mock_client_cls.assert_called_once_with(project="my-proj", location="us-central1")

    @mock.patch("google.agents.cli.auth._get_adc_project", return_value="")
    def test_grade_no_project_fails_clearly(self, mock_get_adc, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
                "--metrics",
                "bleu",
            ],
        )
        assert result.exit_code != 0
        assert "Could not determine GCP project" in result.output
        assert "GOOGLE_CLOUD_PROJECT" in result.output

    def test_run_trace_eval_combined_metrics(self, mock_genai, mock_metrics, fs):
        _mock_llm_cls, _mock_code_cls, mock_llm, _mock_code = mock_metrics

        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        config_content = {"custom_metrics": [{"name": "metric1"}]}
        fs.create_file("/fake/config.json", contents=json.dumps(config_content))

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--metrics",
                "final_response_quality, metric1",
                "--config",
                "/fake/config.json",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0

        mock_genai.evals.evaluate.assert_called_once()
        call_kwargs = mock_genai.evals.evaluate.call_args.kwargs
        assert call_kwargs["metrics"] == ["final_response_quality", mock_llm]

    def test_run_trace_eval_custom_metric_overlap_warning(
        self, mock_genai, mock_metrics, fs
    ):
        _mock_llm_cls, _mock_code_cls, _mock_llm, _mock_code = mock_metrics

        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        config_content = {"custom_metrics": [{"name": "final_response_quality"}]}
        fs.create_file("/fake/config.json", contents=json.dumps(config_content))

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--config",
                "/fake/config.json",
                "--metrics",
                "final_response_quality",
            ],
        )
        assert result.exit_code == 0
        assert "shares name with a built-in" in result.output.lower()

    def test_run_trace_eval_invalid_config_format(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_file("eval_config.yaml", contents="not valid yaml: [")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--config",
                "eval_config.yaml",
            ],
        )
        assert result.exit_code != 0
        assert "failed to load eval configuration" in result.output.lower()

    def test_run_trace_eval_config_empty(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_file("eval_config.yaml", contents="{}")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--config",
                "eval_config.yaml",
            ],
        )
        # Should fallback to default metric if config is empty and no --metrics
        assert result.exit_code == 0
        mock_genai.evals.evaluate.assert_called_once()

    def test_run_trace_eval_evaluation_failure(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        mock_genai.evals.evaluate.side_effect = Exception("Vertex Eval Service Error")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
            ],
        )
        assert result.exit_code != 0
        assert "evaluation failed" in result.output.lower()

    def test_eval_with_output_param(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_dir("/fake/output")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
            ],
        )
        assert result.exit_code == 0
        # Output files are now timestamped, so check for presence of results files
        output_files = os.listdir("/fake/output")
        assert any(f.startswith("results_") and f.endswith(".json") for f in output_files)

    def test_eval_non_agent_validation_failure(self, mock_genai, fs):
        """Test that eval fails if we are not in an agent project and didn't specify traces/output."""
        # Clear the pyproject.toml created by mock_genai
        os.remove("/mock_project/pyproject.toml")

        runner = CliRunner()
        result = runner.invoke(main, ["eval", "grade"])
        assert result.exit_code != 0
        assert "must be in a valid agent project directory" in result.output.lower()

    def test_default_traces_path_is_project_root_anchored(self, mock_genai, fs):
        fs.create_file(
            "/mock_project/artifacts/traces/traces_20260101_000000.json",
            contents='{"eval_cases": [{}]}',
        )

        runner = CliRunner()
        result = runner.invoke(main, ["eval", "grade"])
        assert result.exit_code == 0
        assert "Loading trace file(s) from" in result.output
        assert os.path.join("artifacts", "traces") in result.output

    def test_default_output_path_is_project_root_anchored(self, mock_genai, fs):
        fs.create_file(
            "/mock_project/artifacts/traces/traces_20260101_000000.json",
            contents='{"eval_cases": [{}]}',
        )

        runner = CliRunner()
        result = runner.invoke(main, ["eval", "grade", "--metrics", "general_quality"])

        if result.exit_code != 0:
            print(result.output)
            if result.exception:
                raise result.exception
        assert result.exit_code == 0
        assert os.path.exists("/mock_project/artifacts/grade_results")

    def test_default_config_path_is_project_root_anchored(self, mock_genai, fs):
        fs.create_file(
            "/mock_project/artifacts/traces/traces_20260101_000000.json",
            contents='{"eval_cases": [{}]}',
        )
        fs.create_file(
            "/mock_project/tests/eval/eval_config.yaml",
            contents="metrics_to_run:\n  - general_quality\n",
        )

        runner = CliRunner()
        result = runner.invoke(main, ["eval", "grade"])
        assert result.exit_code == 0
        # Verify it used the config from tests/eval/eval_config.yaml
        mock_genai.evals.evaluate.assert_called_once()
        call_kwargs = mock_genai.evals.evaluate.call_args.kwargs
        assert call_kwargs["metrics"] == ["general_quality"]

    def test_html_report_rendering(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_dir("/fake/output")

        # Configure mock dataset on mock_genai to return an eval case that real _extract_dataset_rows can process
        mock_prompt = mock.MagicMock()
        mock_prompt.model_dump.return_value = "test_prompt"

        mock_resp_cand = mock.MagicMock()
        mock_resp_cand.response.model_dump.return_value = "test_response"

        mock_ref_cand = mock.MagicMock()
        mock_ref_cand.response.model_dump.return_value = "test_reference"

        mock_case = mock.MagicMock()
        mock_case.prompt = mock_prompt
        mock_case.responses = [mock_resp_cand]
        mock_case.reference = mock_ref_cand
        mock_case.agent_data = None
        mock_case.intermediate_events = None

        mock_ds = mock.MagicMock()
        mock_ds.eval_dataset_df = None
        mock_ds.eval_cases = [mock_case]

        mock_eval_result = mock_genai.evals.evaluate.return_value
        mock_eval_result.evaluation_dataset = [mock_ds]

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "grade",
                "--traces",
                "/fake/dataset",
                "--output",
                "/fake/output",
                "--metrics",
                "final_response_quality",
            ],
        )
        assert result.exit_code == 0
        output_files = os.listdir("/fake/output")
        assert any(f.startswith("results_") and f.endswith(".html") for f in output_files)

    def test_html_failure_does_not_fail_grade(self, mock_genai, fs):
        fs.create_file("/fake/dataset/dataset1.json", contents='{"eval_cases": [{}]}')
        fs.create_dir("/fake/output")

        runner = CliRunner()
        with mock.patch(
            "google.agents.cli.eval.eval_utils._evals_visualization._get_evaluation_html",
            side_effect=RuntimeError("boom"),
        ):
            result = runner.invoke(
                main,
                [
                    "eval",
                    "grade",
                    "--traces",
                    "/fake/dataset",
                    "--output",
                    "/fake/output",
                    "--metrics",
                    "final_response_quality",
                ],
            )

        assert result.exit_code == 0
        assert "warning: failed to save html results" in result.output.lower()
