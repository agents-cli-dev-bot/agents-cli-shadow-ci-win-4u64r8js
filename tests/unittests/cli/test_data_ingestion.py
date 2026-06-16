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

"""Tests for google-agents data-ingestion command."""

from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner

from google.agents.cli._project import ProjectConfig
from google.agents.cli.main import main


@pytest.fixture(autouse=True)
def setup_project_root(fs):
    fs.create_file("agents-cli-manifest.yaml", contents="{}")
    fs.create_dir("app")


def _rag_config(datastore_type="agent_platform_vector_search"):
    """Create a ProjectConfig for a RAG project."""
    return ProjectConfig(
        project_name="testproject",
        requires_data_ingestion=True,
        base_template="agentic_rag",
        datastore=datastore_type,
    )


class TestDataIngestionCommand:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["data-ingestion", "--help"])
        assert result.exit_code == 0
        assert "agent_platform_vector_search" in result.output

    def test_vector_search_runs_locally_by_default(self):
        mock_result = MagicMock(returncode=0)
        mock_path = MagicMock()
        mock_path.return_value.is_dir.return_value = True
        with (
            patch(
                "google.agents.cli._runner.subprocess.run", return_value=mock_result
            ) as mock_run,
            patch(
                "google.agents.cli.data.cmd_data_ingestion.read_project_config",
                return_value=_rag_config("agent_platform_vector_search"),
            ),
            patch("google.agents.cli.data.cmd_data_ingestion.Path", mock_path),
            patch(
                "google.agents.cli.data.cmd_data_ingestion.require_project_id",
                return_value="auto-proj",
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["data-ingestion"])
            assert result.exit_code == 0, result.output

            call_cwd_pairs = [(c[0][0], c[1].get("cwd")) for c in mock_run.call_args_list]
            sync_call_entry = (["uv", "sync"], "data_ingestion/data_ingestion_pipeline")
            run_call_entry = next(
                (
                    c
                    for c in call_cwd_pairs
                    if c[0][:4] == ["uv", "run", "python", "submit_pipeline.py"]
                    and c[1] == "data_ingestion/data_ingestion_pipeline"
                ),
                None,
            )
            assert sync_call_entry in call_cwd_pairs
            assert run_call_entry is not None
            assert call_cwd_pairs.index(sync_call_entry) < call_cwd_pairs.index(
                run_call_entry
            )
            run_call_args = run_call_entry[0]
            assert "--local" in run_call_args
            assert "--project" in run_call_args
            assert "auto-proj" in run_call_args
            assert "--collection-id" in run_call_args
            assert "testproject-collection" in run_call_args
            # Remote-only params should NOT be present in local mode
            assert "--service-account" not in run_call_args
            assert "--pipeline-root" not in run_call_args
            assert "--pipeline-name" not in run_call_args

    def test_vector_search_remote_passes_all_params(self):
        mock_result = MagicMock(returncode=0)
        mock_path = MagicMock()
        mock_path.return_value.is_dir.return_value = True
        with (
            patch(
                "google.agents.cli._runner.subprocess.run", return_value=mock_result
            ) as mock_run,
            patch(
                "google.agents.cli.data.cmd_data_ingestion.read_project_config",
                return_value=_rag_config("agent_platform_vector_search"),
            ),
            patch("google.agents.cli.data.cmd_data_ingestion.Path", mock_path),
            patch(
                "google.agents.cli.data.cmd_data_ingestion.require_project_id",
                return_value="my-proj",
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "data-ingestion",
                    "--remote",
                    "--project",
                    "my-proj",
                    "--region",
                    "us-east1",
                ],
            )
            assert result.exit_code == 0, result.output

            calls = [c[0][0] for c in mock_run.call_args_list]
            assert any(
                call_args[:4] == ["uv", "run", "python", "submit_pipeline.py"]
                and "--project" in call_args
                and "my-proj" in call_args
                and "--region" in call_args
                and "us-east1" in call_args
                and "--service-account" in call_args
                and "testproject-rag@my-proj.iam.gserviceaccount.com" in call_args
                and "--pipeline-root" in call_args
                and "gs://my-proj-testproject-rag" in call_args
                and "--pipeline-name" in call_args
                and "--local" not in call_args
                for call_args in calls
            ), f"Expected call not found. Calls: {calls}"

    def test_agent_platform_search_runs_connector_sync(self):
        mock_result = MagicMock(returncode=0)
        with (
            patch(
                "google.agents.cli._runner.subprocess.run", return_value=mock_result
            ) as mock_run,
            patch(
                "google.agents.cli.data.cmd_data_ingestion.read_project_config",
                return_value=_rag_config("agent_platform_search"),
            ),
            patch(
                "google.agents.cli.data.cmd_data_ingestion.require_project_id",
                return_value="auto-proj",
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["data-ingestion"])
            assert result.exit_code == 0, result.output

            call_cwd_pairs = [(c[0][0], c[1].get("cwd")) for c in mock_run.call_args_list]

            # We expect the connector sync call (and potentially skills check or other unrelated calls).
            # Verify no uv sync or submit_pipeline calls
            assert not any(c[0][:2] == ["uv", "sync"] for c in call_cwd_pairs)
            assert not any(
                "submit_pipeline.py" in arg for c in call_cwd_pairs for arg in c[0]
            )

            # Verify the expected call
            assert any(
                any("start_connector_run.py" in arg for arg in call_args)
                and "--project" in call_args
                and "auto-proj" in call_args
                and "--region" in call_args
                and "--collection-id" in call_args
                and cwd is None
                for call_args, cwd in call_cwd_pairs
            ), f"Expected call not found. Call pairs: {call_cwd_pairs}"

    def test_missing_data_ingestion_dir_raises_error(self):
        with (
            patch(
                "google.agents.cli.data.cmd_data_ingestion.read_project_config",
                return_value=_rag_config("agent_platform_vector_search"),
            ),
            patch("google.agents.cli.data.cmd_data_ingestion.Path") as mock_path,
            patch(
                "google.agents.cli.data.cmd_data_ingestion.require_project_id",
                return_value="test-proj",
            ),
        ):
            mock_path.return_value.is_dir.return_value = False
            runner = CliRunner()
            result = runner.invoke(main, ["data-ingestion"])
            assert result.exit_code != 0
            assert "data_ingestion/" in result.output
            assert "enhance" in result.output

    def test_no_datastore_type_raises_error(self):
        cfg = ProjectConfig(
            requires_data_ingestion=True,
            base_template="agentic_rag",
        )
        with patch(
            "google.agents.cli.data.cmd_data_ingestion.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["data-ingestion"])
            assert result.exit_code != 0
            assert "No datastore type configured" in result.output

    def test_non_rag_project_raises_error(self):
        cfg = ProjectConfig(base_template="adk")
        with patch(
            "google.agents.cli.data.cmd_data_ingestion.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["data-ingestion"])
            assert result.exit_code != 0
            assert "RAG" in result.output

    def test_fails_when_project_unresolvable(self):
        with (
            patch(
                "google.agents.cli.data.cmd_data_ingestion.read_project_config",
                return_value=_rag_config("agent_platform_vector_search"),
            ),
            patch(
                "google.agents.cli.data.cmd_data_ingestion.require_project_id",
                side_effect=click.ClickException("Could not determine GCP project ID."),
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["data-ingestion"])
            assert result.exit_code != 0
            assert "project" in result.output.lower()
