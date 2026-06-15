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

"""Tests for agents eval analyze command."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import vertexai
from click.testing import CliRunner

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
    fs.create_file("pyproject.toml", contents="[tool.agents-cli]")


class TestAnalyzeCommand:
    def test_analyze_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "analyze", "--help"])
        assert result.exit_code == 0
        assert "--eval-result" in result.output

    @patch("vertexai.Client")
    def test_analyze_subcommand_success(self, mock_client_cls, fs):
        eval_file = "result.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )
        fs.create_dir("my_agent")

        # Mock Client but return actual Pydantic objects
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        taxonomy = vertexai.types.LossTaxonomyEntry(
            l1_category="TaskFailure",
            l2_category="Hallucination",
            description="Unprompted response output",
        )
        cluster = vertexai.types.LossCluster(
            item_count=5,
            taxonomy_entry=taxonomy,
        )
        res_config = vertexai.types.LossAnalysisConfig(
            metric="test_metric",
            candidate="test_candidate",
        )
        analysis_result = vertexai.types.LossAnalysisResult(
            clusters=[cluster],
            config=res_config,
        )
        real_response = vertexai.types.GenerateLossClustersResponse(
            results=[analysis_result]
        )

        mock_client.evals.generate_loss_clusters.return_value = real_response

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--metric",
                "multi_turn_task_success",
                "--top-k",
                "3",
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code == 0
        expected_path = "artifacts/analysis_"
        # Normalize slashes for path-agnostic check on Windows
        output_normalized = result.output.replace("\\", "/")
        assert f"Detailed analysis results saved to {expected_path}" in output_normalized
        assert "Analyzed clusters for metric: test_metric" in result.output
        assert "TaskFailure" in result.output
        assert "Hallucination" in result.output

        artifacts_dir = Path("artifacts")
        assert artifacts_dir.exists()
        files = list(artifacts_dir.glob("analysis_*.json"))
        assert len(files) == 1

    @patch("vertexai._genai.client.Client")
    def test_analyze_subcommand_with_output_json(self, mock_client_cls, fs):
        eval_file = "result.json"
        output_file = "output.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        real_response = vertexai.types.GenerateLossClustersResponse(results=[])
        mock_client.evals.generate_loss_clusters.return_value = real_response

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--output",
                output_file,
                "--output-format",
                "json",
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code == 0
        assert (
            f"Detailed analysis results saved to {os.path.abspath(output_file)}"
            in result.output
        )
        assert Path(output_file).exists()
        assert json.loads(Path(output_file).read_text(encoding="utf-8")) == {
            "results": []
        }

    def test_analyze_missing_eval_result(self):
        runner = CliRunner()
        result = runner.invoke(main, ["eval", "analyze"])
        assert result.exit_code != 0
        assert "Error: Missing option '--eval-result'" in result.output

    def test_analyze_subcommand_invalid_metric(self, fs):
        eval_file = "result.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--metric",
                "invalid_metric",
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code != 0
        assert "Unsupported metric: 'invalid_metric'" in result.output

    @patch("vertexai._genai.client.Client")
    def test_analyze_subcommand_valid_versioned_metric(self, mock_client_cls, fs):
        eval_file = "result.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )
        fs.create_dir("my_agent")

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        real_response = vertexai.types.GenerateLossClustersResponse(results=[])
        mock_client.evals.generate_loss_clusters.return_value = real_response

        runner = CliRunner()
        # Valid suffix
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--metric",
                "multi_turn_task_success_v1",
                "--project",
                "test-project",
            ],
        )
        assert result.exit_code == 0

        # Valid suffix case-insensitive
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--metric",
                "Multi_Turn_Tool_Use_Quality_V2",
                "--project",
                "test-project",
            ],
        )
        assert result.exit_code == 0

        # Invalid prefix (should be rejected)
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--metric",
                "_v1_multi_turn_task_success",
                "--project",
                "test-project",
            ],
        )
        assert result.exit_code != 0
        assert "Unsupported metric: '_v1_multi_turn_task_success'" in result.output

    @patch("vertexai._genai.client.Client")
    def test_analyze_subcommand_table_rendering(self, mock_client_cls, fs):
        eval_file = "result.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )
        fs.create_dir("my_agent")

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        taxonomy = vertexai.types.LossTaxonomyEntry(
            l1_category="TaskFailure",
            l2_category="Hallucination",
            description="Unprompted response output",
        )
        cluster = vertexai.types.LossCluster(
            item_count=5,
            taxonomy_entry=taxonomy,
        )
        res_config = vertexai.types.LossAnalysisConfig(
            metric="test_metric",
            candidate="test_candidate",
        )
        analysis_result = vertexai.types.LossAnalysisResult(
            clusters=[cluster],
            config=res_config,
        )
        real_response = vertexai.types.GenerateLossClustersResponse(
            results=[analysis_result]
        )
        mock_client.evals.generate_loss_clusters.return_value = real_response

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--metric",
                "multi_turn_task_success",
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code == 0
        assert "L1 Category" in result.output
        assert "L2 Category" in result.output
        assert "Count" in result.output
        assert "Percentage" in result.output
        assert "Description" in result.output

    @patch("google.agents.cli.auth._get_adc_project", return_value="")
    def test_analyze_missing_project(self, mock_get_adc, fs):
        fs.create_file("/tmp/analyze_missing/result.json", contents="{}")
        fs.create_file(
            "/tmp/analyze_missing/pyproject.toml",
            contents='[tool.agents-cli]\nagent_directory = "my_agent"\n',
        )
        fs.create_dir("/tmp/analyze_missing/my_agent")

        old_cwd = os.getcwd()
        os.chdir("/tmp/analyze_missing")
        try:
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "eval",
                    "analyze",
                    "--eval-result",
                    "result.json",
                ],
            )
        finally:
            os.chdir(old_cwd)

        assert result.exit_code != 0
        assert "Could not determine GCP project" in result.output

    @patch("google.agents.cli.eval.cmd_analyze.vertexai.Client")
    @patch(
        "google.agents.cli.eval.cmd_analyze._evals_visualization._get_loss_analysis_html"
    )
    def test_analyze_subcommand_with_output_html(
        self, mock_get_html, mock_client_cls, fs
    ):
        eval_file = "result.json"
        output_file = "output.html"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )
        fs.create_dir("my_agent")

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        real_response = vertexai.types.GenerateLossClustersResponse(results=[])
        mock_client.evals.generate_loss_clusters.return_value = real_response

        mock_get_html.return_value = "<html>mocked</html>"

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--output",
                output_file,
                "--output-format",
                "html",
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code == 0
        assert (
            f"Detailed analysis results saved to {os.path.abspath(output_file)}"
            in result.output
        )
        assert Path(output_file).exists()
        assert Path(output_file).read_text(encoding="utf-8") == "<html>mocked</html>"
        mock_get_html.assert_called_once()

    @patch("vertexai._genai.client.Client")
    def test_analyze_subcommand_top_k(self, mock_client_cls, fs):
        eval_file = "result.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )
        fs.create_dir("my_agent")

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        real_response = vertexai.types.GenerateLossClustersResponse(results=[])
        mock_client.evals.generate_loss_clusters.return_value = real_response

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--top-k",
                "5",
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code == 0
        mock_client.evals.generate_loss_clusters.assert_called_once_with(
            eval_result=vertexai.types.EvaluationResult(),
            metric=None,
            config={"max_top_cluster_count": 5},
        )

    @patch("vertexai._genai.client.Client")
    def test_analyze_client_failure(self, mock_client_cls, fs):
        eval_file = "result.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )
        fs.create_dir("my_agent")

        mock_client_cls.side_effect = Exception("Connection error")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code != 0
        assert "Failed to instantiate Vertex AI Client" in result.output

    @patch("vertexai._genai.client.Client")
    def test_analyze_clustering_failure(self, mock_client_cls, fs):
        eval_file = "result.json"
        fs.create_file(eval_file, contents="{}")
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml", contents='[tool.agents-cli]\nagent_directory = "my_agent"\n'
        )
        fs.create_dir("my_agent")

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_client.evals.generate_loss_clusters.side_effect = Exception("API Error")

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code != 0
        assert "Failed to execute loss clustering analysis" in result.output

    @patch("vertexai._genai.client.Client")
    def test_analyze_accepts_grade_output_with_metadata_dataset(
        self, mock_client_cls, fs
    ):
        eval_file = "result.json"
        fs.create_file(
            eval_file,
            contents=json.dumps(
                {
                    "eval_case_results": [],
                    "summary_metrics": [],
                    "metadata": {
                        "candidate_names": ["root_agent"],
                        "dataset": [
                            {"eval_case_id": "case_0", "response_display_text": "ok"}
                        ],
                    },
                }
            ),
        )
        if os.path.exists("pyproject.toml"):
            os.remove("pyproject.toml")
        fs.create_file(
            "pyproject.toml",
            contents='[tool.agents-cli]\nagent_directory = "my_agent"\n',
        )
        fs.create_dir("my_agent")

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.evals.generate_loss_clusters.return_value = (
            vertexai.types.GenerateLossClustersResponse(results=[])
        )

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "eval",
                "analyze",
                "--eval-result",
                eval_file,
                "--project",
                "test-project",
            ],
        )

        assert result.exit_code == 0, result.output
        assert "Failed to parse evaluation results JSON file" not in result.output
