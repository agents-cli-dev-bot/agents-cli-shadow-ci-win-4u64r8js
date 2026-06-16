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

"""Tests for agents eval submit, status, and results commands."""

import os
from unittest import mock

import pytest
from click.testing import CliRunner
from google.api_core.exceptions import GoogleAPICallError
from vertexai._genai.types.common import (
    AggregatedMetricResult,
    CodeExecutionMetric,
    EvaluationDataset,
    EvaluationResult,
    EvaluationRun,
    EvaluationRunState,
    LLMMetric,
)

from google.agents.cli.main import main


@pytest.fixture(autouse=True)
def stub_gcp_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with mock.patch(
        "google.agents.cli.auth._get_adc_project",
        return_value="test-project",
    ):
        yield


@pytest.fixture(autouse=True)
def mock_fs_setup(fs):
    main.commands.clear()

    fs.create_file(
        "/mock_project/pyproject.toml",
        contents='[tool.agents-cli]\nagent_directory = "app"\n',
    )
    fs.create_dir("/mock_project/app")
    os.chdir("/mock_project")


@pytest.fixture
def mock_extract():
    with mock.patch(
        "vertexai._genai._evals_visualization._extract_dataset_rows"
    ) as mock_extract_fn:
        mock_extract_fn.return_value = []
        yield mock_extract_fn


@pytest.fixture
def mock_html():
    with mock.patch(
        "vertexai._genai._evals_visualization._get_evaluation_html"
    ) as mock_html_fn:
        mock_html_fn.return_value = "<html><script>{}</script></html>"
        yield mock_html_fn


@pytest.fixture
def mock_genai(mock_extract, mock_html):
    mock_client = mock.MagicMock()
    mock_client_cls = mock.MagicMock(return_value=mock_client)

    with mock.patch("vertexai.Client", new=mock_client_cls):
        # For create_evaluation_run
        mock_run_res = EvaluationRun(
            name="projects/123/locations/us-central1/evaluationRuns/456"
        )
        mock_client.evals.create_evaluation_run.return_value = mock_run_res

        # For get_evaluation_run (status and results)
        mock_get_run = EvaluationRun(
            name="projects/123/locations/us-central1/evaluationRuns/456",
            display_name="my-eval-run",
            state=EvaluationRunState.SUCCEEDED,
            evaluation_item_results=EvaluationResult(
                summary_metrics=[
                    AggregatedMetricResult(
                        metric_name="final_response_quality", mean_score=0.85
                    )
                ],
                evaluation_dataset=[EvaluationDataset(eval_cases=[])],
            ),
        )
        mock_client.evals.get_evaluation_run.return_value = mock_get_run

        yield mock_client


class TestSubmitCommand:
    @pytest.fixture
    def mock_metrics(self):
        with (
            mock.patch("vertexai._genai.types.common.LLMMetric") as mock_llm_metric_cls,
            mock.patch(
                "vertexai._genai.types.common.CodeExecutionMetric"
            ) as mock_code_metric_cls,
        ):
            real_llm_metric = LLMMetric(
                name="my_llm_metric", prompt_template="You are an expert judge."
            )
            mock_llm_metric_cls.model_validate.return_value = real_llm_metric

            real_code_metric = CodeExecutionMetric(
                name="my_code_metric",
                custom_function="def evaluate(instance):\n    pass",
            )
            mock_code_metric_cls.model_validate.return_value = real_code_metric

            yield (
                mock_llm_metric_cls,
                mock_code_metric_cls,
                real_llm_metric,
                real_code_metric,
            )

    def test_submit_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "submit", "--help"])
        assert result.exit_code == 0
        assert "dataset" in result.output.lower()
        assert "dest" in result.output.lower()

    def test_submit_success(self, mock_genai, fs):
        fs.create_file("/fake/dataset.json", contents='{"eval_cases": [{}]}')

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "submit",
                "--dataset",
                "/fake/dataset.json",
                "--dest",
                "gs://dest-bucket",
                "--metrics",
                "final_response_quality,grounding",
                "--resource-name",
                "projects/123/re/456",
            ],
            # catch_exceptions=False,
        )
        if result.exit_code != 0:
            print(result.output)
            if result.exception:
                raise result.exception
        assert result.exit_code == 0
        assert "Evaluation run submitted successfully!" in result.output

        mock_genai.evals.create_evaluation_run.assert_called_once()
        call_kwargs = mock_genai.evals.create_evaluation_run.call_args.kwargs
        assert call_kwargs["metrics"] == ["final_response_quality", "grounding"]
        assert call_kwargs["dest"] == "gs://dest-bucket"
        assert call_kwargs["agent"] == "projects/123/re/456"

    def test_submit_default_metric(self, mock_genai, fs):
        fs.create_file("/fake/dataset.json", contents='{"eval_cases": [{}]}')

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "submit",
                "--dataset",
                "/fake/dataset.json",
                "--dest",
                "gs://dest-bucket",
            ],
        )
        assert result.exit_code == 0

        mock_genai.evals.create_evaluation_run.assert_called_once()
        call_kwargs = mock_genai.evals.create_evaluation_run.call_args.kwargs
        assert call_kwargs["metrics"] == ["final_response_quality"]

    def test_submit_invalid_dataset(self, fs):
        fs.create_file("/fake/dataset.json", contents="invalid json")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "submit",
                "--dataset",
                "/fake/dataset.json",
                "--dest",
                "gs://dest-bucket",
            ],
        )
        assert result.exit_code != 0
        assert "Failed to load evaluation dataset" in result.output

    def test_submit_custom_metrics(self, mock_genai, mock_metrics, fs):
        _mock_llm_cls, _mock_code_cls, mock_llm, mock_code = mock_metrics

        fs.create_file("/fake/dataset.json", contents='{"eval_cases": [{}]}')
        fs.create_file(
            "/fake/config.json",
            contents=(
                '{"metrics_to_run": ["my_llm_metric", "my_code_metric"],'
                ' "custom_metrics": [{"name": "my_llm_metric"}, {"name":'
                ' "my_code_metric", "execution": "remote",'
                ' "custom_function": "def evaluate(instance): pass"}]}'
            ),
        )

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "submit",
                "--dataset",
                "/fake/dataset.json",
                "--dest",
                "gs://dest-bucket",
                "--config",
                "/fake/config.json",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0

        mock_genai.evals.create_evaluation_run.assert_called_once()
        call_kwargs = mock_genai.evals.create_evaluation_run.call_args.kwargs
        assert call_kwargs["metrics"] == [mock_llm, mock_code]

    def test_submit_unknown_name(self, mock_genai, fs):
        fs.create_file("/fake/dataset.json", contents='{"eval_cases": [{}]}')
        res_obj = mock.MagicMock()
        del res_obj.name
        mock_genai.evals.create_evaluation_run.return_value = res_obj

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "submit",
                "--dataset",
                "/fake/dataset.json",
                "--dest",
                "gs://dest-bucket",
            ],
        )
        assert result.exit_code == 0
        assert "Resource Name: Unknown" in result.output

    def test_submit_api_error(self, mock_genai, fs):
        fs.create_file("/fake/dataset.json", contents='{"eval_cases": [{}]}')
        mock_genai.evals.create_evaluation_run.side_effect = GoogleAPICallError(
            "API Error"
        )

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "submit",
                "--dataset",
                "/fake/dataset.json",
                "--dest",
                "gs://dest-bucket",
            ],
        )
        assert result.exit_code != 0
        assert "Failed to submit cloud evaluation run." in result.output

    def test_results_success(self, mock_genai, fs):
        runner = CliRunner()
        result = runner.invoke(
            main, ["eval", "results", "--run-id", "run-123"], catch_exceptions=False
        )
        assert result.exit_code == 0
        mock_genai.evals.get_evaluation_run.assert_called_once()
        assert "Evaluation Run Status" in result.output
        assert "Saved full results to" in result.output

    def test_results_with_output_dir(self, mock_genai, fs):
        fs.create_dir("/fake/out")
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "results",
                "--run-id",
                "run-123",
                "--output",
                "/fake/out",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "Evaluation Run Status" in result.output
        assert os.path.exists("/fake/out")

    def test_results_no_summary_metrics(self, mock_genai):
        mock_get_run = mock_genai.evals.get_evaluation_run.return_value
        mock_get_run.evaluation_item_results = None

        runner = CliRunner()
        result = runner.invoke(main, ["eval", "results", "--run-id", "run-123"])
        assert result.exit_code == 0
        assert "Evaluation Run Status" in result.output
        assert "Run does not have summary metrics yet (current state:" in result.output

    def test_results_no_project_root_failure(self, mock_genai, fs):
        fs.create_dir("/no_project")
        os.chdir("/no_project")

        runner = CliRunner()
        result = runner.invoke(main, ["eval", "results", "--run-id", "run-123"])
        assert result.exit_code != 0
        assert "Must be in a valid agent project directory" in result.output

    @mock.patch("vertexai.Client")
    def test_submit_project_region_override(self, mock_client_cls, fs):
        fs.create_file("/fake/dataset.json", contents='{"eval_cases": [{}]}')
        mock_client = mock.MagicMock()
        mock_client_cls.return_value = mock_client
        mock_run_res = EvaluationRun(
            name="projects/123/locations/us-central1/evaluationRuns/456"
        )
        mock_client.evals.create_evaluation_run.return_value = mock_run_res

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "submit",
                "--dataset",
                "/fake/dataset.json",
                "--dest",
                "gs://dest-bucket",
                "--project",
                "my-overridden-project",
                "--region",
                "us-west4",
            ],
        )
        assert result.exit_code == 0
        mock_client_cls.assert_called_once_with(
            project="my-overridden-project", location="us-west4"
        )

    @mock.patch("vertexai.Client")
    def test_results_project_region_override(self, mock_client_cls, fs):
        mock_client = mock.MagicMock()
        mock_client_cls.return_value = mock_client
        mock_get_run = EvaluationRun(evaluation_item_results=None)
        mock_client.evals.get_evaluation_run.return_value = mock_get_run

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "results",
                "--run-id",
                "run-123",
                "--project",
                "my-overridden-project",
                "--region",
                "us-west4",
            ],
        )
        assert result.exit_code == 0
        mock_client_cls.assert_called_once_with(
            project="my-overridden-project", location="us-west4"
        )
