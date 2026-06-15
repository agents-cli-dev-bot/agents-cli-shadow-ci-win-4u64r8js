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

"""Tests for agents deploy command."""

import json
import os
import subprocess
from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner
from vertexai._genai.types import AgentEngineOperation

from google.agents.cli._project import ProjectConfig
from google.agents.cli.deploy._operation import (
    METADATA_FILE,
    clear_operation,
    read_operation,
    write_operation,
)
from google.agents.cli.deploy._utils import resolve_service_name
from google.agents.cli.deploy.agent_runtime import (
    _build_runtime_env_vars,
    _generate_requirements_file,
    _introspect_agent_via_subprocess,
    write_deployment_metadata,
)
from google.agents.cli.deploy.cmd_deploy import _build_psc_interface_config
from google.agents.cli.main import main


class TestResolveServiceName:
    """Precedence: override > project_name > 'agent'."""

    def test_falls_back_to_generic_name(self):
        assert resolve_service_name(ProjectConfig(), None) == "agent"

    def test_uses_project_name(self):
        cfg = ProjectConfig(project_name="horizon")
        assert resolve_service_name(cfg, None) == "horizon"

    def test_override_beats_project_name(self):
        cfg = ProjectConfig(project_name="horizon")
        assert resolve_service_name(cfg, "ad-hoc") == "ad-hoc"


class TestServiceNameFlag:
    """--service-name overrides the derived service name across all targets."""

    @patch("google.agents.cli.deploy.cmd_deploy.read_project_config")
    # Cloud Run deploy reads the project number to build APP_URL via
    # subprocess.run; raising here makes that lookup fail so the deploy skips
    # APP_URL injection and we can assert on the gcloud run deploy command
    # without a real GCP call.
    @patch(
        "google.agents.cli.deploy.cmd_deploy.subprocess.run",
        side_effect=subprocess.CalledProcessError(1, "gcloud"),
    )
    @patch("google.agents.cli.deploy.cmd_deploy.subprocess.Popen")
    def test_cloud_run_flag_sets_service_name(
        self, mock_popen, _mock_run, mock_read_config
    ):
        mock_read_config.return_value = ProjectConfig(
            deployment_target="cloud_run", project_name="horizon"
        )
        mock_popen.return_value = MagicMock(returncode=0)
        mock_popen.return_value.stderr.read.return_value = ""

        runner = CliRunner()
        runner.invoke(main, ["deploy", "--no-confirm-project", "--service-name", "lha"])

        call_args = mock_popen.call_args[0][0]
        assert call_args[:4] == ["gcloud", "run", "deploy", "lha"]

    @patch("google.agents.cli.deploy.cmd_deploy.read_project_config")
    @patch("google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime")
    def test_agent_runtime_flag_sets_display_name(self, mock_deploy, mock_read_config):
        mock_read_config.return_value = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="horizon",
        )

        runner = CliRunner()
        runner.invoke(main, ["deploy", "--no-confirm-project", "--service-name", "lha"])

        assert mock_deploy.call_args[1]["display_name"] == "lha"

    @patch("google.agents.cli.deploy.cmd_deploy.read_project_config")
    @patch("google.agents.cli.deploy.cmd_deploy.run")
    def test_cloud_run_status_describes_overridden_service(
        self, mock_run, mock_read_config
    ):
        # --status must check the same service --service-name deployed to.
        mock_read_config.return_value = ProjectConfig(
            deployment_target="cloud_run", project_name="horizon"
        )
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=json.dumps(
                {"status": {"conditions": [{"type": "Ready", "status": "True"}]}}
            ),
        )

        runner = CliRunner()
        runner.invoke(
            main,
            [
                "deploy",
                "--status",
                "--no-confirm-project",
                "--project",
                "my-proj",
                "--service-name",
                "lha",
            ],
        )

        describe_args = mock_run.call_args[0][0]
        assert "describe" in describe_args
        assert "lha" in describe_args

    @patch("google.agents.cli.deploy.cmd_deploy.read_project_config")
    def test_gke_rejects_service_name_flag(self, mock_read_config):
        # GKE resource names are owned by Terraform, so --service-name can't
        # rename them — the flag is rejected rather than silently ignored.
        mock_read_config.return_value = ProjectConfig(
            deployment_target="gke", project_name="horizon"
        )

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "deploy",
                "--no-confirm-project",
                "--project",
                "my-proj",
                "--image",
                "gcr.io/proj/img:v1",
                "--service-name",
                "lha",
            ],
        )

        assert result.exit_code != 0
        assert "not supported for GKE" in result.output

    @patch("google.agents.cli.deploy.cmd_deploy.read_project_config")
    @patch("google.agents.cli.deploy.cmd_deploy.run")
    def test_gke_uses_project_name(self, mock_run, mock_read_config):
        # GKE deploys under the project name to stay in lockstep with
        # Terraform's var.project_name.
        mock_read_config.return_value = ProjectConfig(
            deployment_target="gke", project_name="horizon"
        )
        mock_run.return_value = MagicMock(returncode=0, stdout="10.0.0.1")

        runner = CliRunner()
        runner.invoke(
            main,
            [
                "deploy",
                "--no-confirm-project",
                "--project",
                "my-proj",
                "--image",
                "gcr.io/proj/img:v1",
            ],
        )

        cmd_strs = [
            " ".join(str(a) for a in call[0][0]) for call in mock_run.call_args_list
        ]
        assert any("deployment/horizon" in s for s in cmd_strs)


@pytest.fixture(autouse=True)
def mock_console_width():
    """Force Rich console to have a large width in tests to avoid truncation."""
    from rich.console import Console

    with patch(
        "rich.console.Console",
        return_value=Console(width=200),
    ):
        yield


@pytest.fixture(autouse=True)
def setup_project_root(fs):
    fs.create_file("agents-cli-manifest.yaml", contents="{}")
    fs.create_file("uv.lock", contents="")
    fs.create_dir("app")


@pytest.fixture(autouse=True)
def _mock_resolve_project(monkeypatch):
    """All deploy tests get a resolved project by default.

    Tests that exercise project resolution directly should mock
    ``_get_adc_project`` to return "" or another stub instead of relying on
    the default value. The fixture is an ``autouse`` convenience so that the
    majority of tests don't need to care about project resolution.
    """
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with patch(
        "google.agents.cli.auth._get_adc_project",
        return_value="test-project",
    ):
        yield


class TestGenerateRequirementsFile:
    """Tests for _generate_requirements_file."""

    def test_generate_requirements_file(self, fs):
        """Verifies uv export is called and file is written."""
        fs.create_dir("/app/app_utils")
        req_path = "/app/app_utils/.requirements.txt"
        mock_result = MagicMock(returncode=0, stdout="google-adk==1.0\nvertexai==2.0\n")

        with patch(
            "google.agents.cli.deploy.agent_runtime.subprocess.run",
            return_value=mock_result,
        ) as mock_run:
            _generate_requirements_file(req_path)

        # Should try with --no-annotate first
        first_call = mock_run.call_args_list[0]
        cmd = first_call[0][0]
        assert "uv" in cmd
        assert "export" in cmd
        assert "--no-annotate" in cmd
        assert "--no-hashes" in cmd
        assert "--no-sources" in cmd
        assert "--no-header" in cmd
        assert "--no-dev" in cmd
        assert "--no-emit-project" in cmd
        assert "--locked" in cmd

        # Verify file was written
        with open(req_path, encoding="utf-8") as f:
            content = f.read()
        assert content == "google-adk==1.0\nvertexai==2.0\n"

    def test_generate_requirements_file_fallback(self, fs):
        """Verifies fallback when --no-annotate fails."""
        fs.create_dir("/app/app_utils")
        req_path = "/app/app_utils/.requirements.txt"
        fail_result = MagicMock(returncode=1, stderr="unknown flag")
        ok_result = MagicMock(returncode=0, stdout="google-adk==1.0\n")

        with patch(
            "google.agents.cli.deploy.agent_runtime.subprocess.run",
            side_effect=[fail_result, ok_result],
        ) as mock_run:
            _generate_requirements_file(req_path)

        assert mock_run.call_count == 2
        # Second call should NOT have --no-annotate
        second_cmd = mock_run.call_args_list[1][0][0]
        assert "--no-annotate" not in second_cmd

        with open(req_path, encoding="utf-8") as f:
            assert f.read() == "google-adk==1.0\n"

    def test_generate_requirements_file_failure(self, fs):
        """Verifies ClickException on total failure."""
        fs.create_dir("/app/app_utils")
        req_path = "/app/app_utils/.requirements.txt"
        fail_result = MagicMock(returncode=1, stderr="no lockfile found")

        with patch(
            "google.agents.cli.deploy.agent_runtime.subprocess.run",
            return_value=fail_result,
        ):
            with pytest.raises(
                click.ClickException, match="Failed to generate requirements"
            ):
                _generate_requirements_file(req_path)

    def test_generate_requirements_file_no_lockfile(self, fs):
        """Verifies that if uv.lock does not exist, uv sync is called first."""
        if fs.exists("uv.lock"):
            fs.remove("uv.lock")

        fs.create_dir("/app/app_utils")
        req_path = "/app/app_utils/.requirements.txt"

        def mock_run(args, **kwargs):
            if len(args) > 1 and args[1] == "sync":
                fs.create_file("uv.lock", contents="")
                return MagicMock(returncode=0)
            elif len(args) > 1 and args[1] == "export":
                assert fs.exists("uv.lock"), (
                    "uv.lock should be created before calling uv export"
                )
                return MagicMock(returncode=0, stdout="google-adk==1.0\nvertexai==2.0\n")
            raise ValueError(f"Unexpected command in mock: {args}")

        with patch(
            "google.agents.cli.deploy.agent_runtime.subprocess.run",
            side_effect=mock_run,
        ):
            _generate_requirements_file(req_path)

    def test_generate_requirements_file_no_lockfile_sync_fails(self, fs):
        """Verifies that if uv.lock does not exist and uv sync fails, ClickException is raised."""
        if fs.exists("uv.lock"):
            fs.remove("uv.lock")

        fs.create_dir("/app/app_utils")
        req_path = "/app/app_utils/.requirements.txt"

        def mock_run(args, **kwargs):
            if len(args) > 1 and args[1] == "sync":
                raise subprocess.CalledProcessError(
                    returncode=1, cmd=args, stderr="some resolution error"
                )
            elif len(args) > 1 and args[1] == "export":
                raise AssertionError("uv export should not be called if uv sync fails")
            raise ValueError(f"Unexpected command in mock: {args}")

        with patch(
            "google.agents.cli.deploy.agent_runtime.subprocess.run",
            side_effect=mock_run,
        ):
            with pytest.raises(click.ClickException, match="Failed to run 'uv sync'"):
                _generate_requirements_file(req_path)

    def test_deploy_agent_runtime_auto_generates_requirements(self):
        """Verifies deploy_agent_runtime calls _generate_requirements_file when no explicit file."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            assert mock_deploy.called
            call_kwargs = mock_deploy.call_args[1]
            # requirements_file should be None (not passed), triggering auto-generation
            assert call_kwargs.get("requirements_file") is None

    def test_deploy_agent_runtime_skips_generation_with_explicit_file(self):
        """Verifies auto-generation is skipped when requirements_file is explicitly provided."""
        # This tests deploy_agent_runtime directly since the CLI doesn't expose --requirements-file
        import google.agents.cli.deploy.agent_runtime as _ae_module

        with (
            patch(
                "google.agents.cli.deploy.agent_runtime._generate_requirements_file"
            ) as mock_gen,
            patch("google.agents.cli.deploy.agent_runtime.vertexai"),
            patch(
                "google.agents.cli.deploy.agent_runtime._introspect_agent_via_subprocess",
                return_value=[],
            ),
            patch.object(_ae_module, "write_deployment_metadata"),
            patch.object(_ae_module, "write_operation"),
            patch.object(_ae_module, "clear_operation"),
        ):
            # Mock the client and agent engine operations
            mock_client = MagicMock()
            mock_client.agent_engines.list.return_value = []
            mock_remote = MagicMock()
            mock_remote.api_resource.name = (
                "projects/123/locations/us-east1/reasoningEngines/456"
            )
            mock_remote.api_resource.spec.service_account = None
            mock_remote.name = (
                "projects/123/locations/us-east1/reasoningEngines/456/operations/789"
            )
            mock_client.agent_engines._create.return_value = mock_remote
            mock_op = MagicMock()
            mock_op.error = None
            mock_client.agent_engines._get_agent_operation.return_value = mock_op
            with patch(
                "google.agents.cli.deploy.agent_runtime.vertexai.Client",
                return_value=mock_client,
            ):
                from google.agents.cli.deploy.agent_runtime import deploy_agent_runtime

                cfg = ProjectConfig(
                    deployment_target="agent_runtime",
                    agent_directory="app",
                    project_name="test-agent",
                )
                deploy_agent_runtime(
                    cfg=cfg,
                    project="test-project",
                    display_name="test-agent",
                    requirements_file="/tmp/reqs.txt",
                )
                mock_gen.assert_not_called()


class TestDeployCommand:
    def test_deploy_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["deploy", "--no-confirm-project", "--help"])
        assert result.exit_code == 0
        assert "Deploy" in result.output

    def test_deploy_agent_runtime(self):
        """Agent Runtime target calls deploy_agent_runtime() directly."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            assert mock_deploy.called
            call_kwargs = mock_deploy.call_args[1]
            assert call_kwargs["cfg"] is cfg

    @patch("google.agents.cli.deploy.cmd_deploy.read_project_config")
    @patch("google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime")
    def test_deploy_agent_runtime_forwards_machine_shape(self, mock_deploy, mock_read):
        """Machine-shape flags are forwarded to deploy_agent_runtime()."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        mock_read.return_value = cfg
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "deploy",
                "--no-confirm-project",
                "--cpu",
                "8",
                "--memory",
                "16Gi",
                "--min-instances",
                "2",
                "--max-instances",
                "20",
                "--concurrency",
                "4",
                "--num-workers",
                "2",
            ],
        )
        assert result.exit_code == 0, result.output
        call_kwargs = mock_deploy.call_args[1]
        assert call_kwargs["cpu"] == "8"
        assert call_kwargs["memory"] == "16Gi"
        assert call_kwargs["min_instances"] == 2
        assert call_kwargs["max_instances"] == 20
        assert call_kwargs["container_concurrency"] == 4
        assert call_kwargs["num_workers"] == 2

    def test_deploy_machine_shape_defaults_applied(self):
        """Unset shape flags are resolved to the shared defaults and forwarded."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            call_kwargs = mock_deploy.call_args[1]
            assert call_kwargs["cpu"] == "1"
            assert call_kwargs["memory"] == "4Gi"
            assert call_kwargs["min_instances"] == 1
            assert call_kwargs["max_instances"] == 10
            assert call_kwargs["container_concurrency"] == 8
            assert call_kwargs["num_workers"] == 1

    def _run_cloud_run_deploy(self, cfg, extra_args):
        """Invoke a Cloud Run deploy and return the gcloud arg list passed to Popen."""
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_popen,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project", *extra_args])
            return mock_popen.call_args[0][0]

    def test_deploy_cloud_run_forwards_machine_shape(self):
        """Sizing flags are forwarded to gcloud run deploy on Cloud Run."""
        cfg = ProjectConfig(deployment_target="cloud_run", project_name="test-agent")
        args = self._run_cloud_run_deploy(
            cfg,
            [
                "--cpu",
                "8",
                "--memory",
                "16Gi",
                "--min-instances",
                "2",
                "--max-instances",
                "20",
                "--concurrency",
                "4",
            ],
        )
        assert args[args.index("--cpu") + 1] == "8"
        assert args[args.index("--memory") + 1] == "16Gi"
        assert args[args.index("--min-instances") + 1] == "2"
        assert args[args.index("--max-instances") + 1] == "20"
        assert args[args.index("--concurrency") + 1] == "4"

    def test_deploy_cloud_run_applies_shared_defaults(self):
        """With no sizing flags, Cloud Run gets the shared defaults (matching Agent Runtime)."""
        cfg = ProjectConfig(deployment_target="cloud_run", project_name="test-agent")
        args = self._run_cloud_run_deploy(cfg, [])
        assert args[args.index("--cpu") + 1] == "1"
        assert args[args.index("--memory") + 1] == "4Gi"
        assert args[args.index("--min-instances") + 1] == "1"
        assert args[args.index("--max-instances") + 1] == "10"
        assert args[args.index("--concurrency") + 1] == "8"

    def test_deploy_cloud_run_min_instances_zero_forwarded(self):
        """--min-instances 0 (falsy) is forwarded, not dropped for the default."""
        cfg = ProjectConfig(deployment_target="cloud_run", project_name="test-agent")
        args = self._run_cloud_run_deploy(cfg, ["--min-instances", "0"])
        assert args[args.index("--min-instances") + 1] == "0"

    def test_deploy_num_workers_rejected_on_cloud_run(self):
        """--num-workers is Agent-Runtime-only."""
        cfg = ProjectConfig(deployment_target="cloud_run", project_name="test-agent")
        with patch(
            "google.agents.cli.deploy.cmd_deploy.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(
                main, ["deploy", "--no-confirm-project", "--num-workers", "2"]
            )
            assert result.exit_code != 0
            assert "--num-workers" in result.output
            assert "Agent Runtime" in result.output

    def test_deploy_machine_shape_rejected_on_gke(self):
        """Sizing flags are rejected on GKE (configured via Terraform/HPA)."""
        cfg = ProjectConfig(deployment_target="gke", project_name="test-agent")
        with patch(
            "google.agents.cli.deploy.cmd_deploy.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--no-confirm-project", "--cpu", "8"])
            assert result.exit_code != 0
            assert "--cpu" in result.output
            assert "GKE" in result.output

            mem_result = runner.invoke(
                main, ["deploy", "--no-confirm-project", "--memory", "8Gi"]
            )
            assert mem_result.exit_code != 0
            assert "--memory" in mem_result.output
            assert "GKE" in mem_result.output

    def test_deploy_cloud_run(self):
        """Cloud Run target dispatches to gcloud."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            call_args = mock_run.call_args[0][0]
            assert "gcloud" in call_args
            assert "run" in call_args
            assert "deploy" in call_args

    def test_deploy_filenoless_stdout_does_not_crash(self, fs):
        """Verify that deploy doesn't crash when stdout has no fileno (like in CliRunner)."""
        import sys

        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )

        from google.agents.cli._runner import popen_resolved as real_popen_resolved

        # Intercept popen_resolved and run a dummy command instead of gcloud,
        # but keep other kwargs (like stdout if it was passed).
        def mock_popen_resolved(args, **kwargs):
            dummy_args = [sys.executable, "-c", "import sys; sys.exit(0)"]
            fs.pause()
            try:
                return real_popen_resolved(dummy_args, **kwargs)
            finally:
                fs.resume()

        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.popen_resolved",
                side_effect=mock_popen_resolved,
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            # This runs with CliRunner's captured stdout (fileno-less)
            result = runner.invoke(main, ["deploy", "--no-confirm-project"])
            assert result.exit_code == 0

    def test_deploy_no_target_fails(self):
        """No deployment target raises error suggesting enhance."""
        cfg = ProjectConfig(deployment_target="none")
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--no-confirm-project"])
            assert result.exit_code != 0
            assert "enhance" in result.output

    def test_rollback_command_removed(self):
        """Rollback command should not be registered."""
        runner = CliRunner()
        result = runner.invoke(main, ["rollback"])
        assert result.exit_code != 0
        assert "No such command" in result.output

    def test_secrets_rejected_for_gke(self):
        """--secrets raises for GKE, which has no simple deploy-flag for secrets."""
        cfg = ProjectConfig(deployment_target="gke", project_name="test-agent")
        with patch(
            "google.agents.cli.deploy.cmd_deploy.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--project",
                    "my-project",
                    "--secrets",
                    "API_KEY=my-secret",
                ],
            )
            assert result.exit_code != 0
            assert "GKE" in result.output

    def test_secrets_allowed_for_agent_runtime(self):
        """--secrets is forwarded to deploy_agent_runtime without error."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                ["deploy", "--no-confirm-project", "--secrets", "API_KEY=my-secret"],
            )
            assert result.exit_code == 0
            assert mock_deploy.call_args[1]["set_secrets"] == "API_KEY=my-secret"

    def test_secrets_forwarded_to_cloud_run(self):
        """--secrets becomes gcloud --update-secrets (version defaults to latest)."""
        cfg = ProjectConfig(deployment_target="cloud_run", project_name="test-agent")
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--secrets",
                    "API_KEY=my-secret,TOKEN=tok:3",
                ],
            )
            call_args = mock_run.call_args[0][0]
            idx = call_args.index("--update-secrets")
            secret_str = call_args[idx + 1]
            assert "API_KEY=my-secret:latest" in secret_str
            assert "TOKEN=tok:3" in secret_str

    def test_secrets_env_var_collision_rejected_on_cloud_run(self):
        """A key set as both an env var and a secret is rejected with a clear error."""
        cfg = ProjectConfig(deployment_target="cloud_run", project_name="test-agent")
        with patch(
            "google.agents.cli.deploy.cmd_deploy.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--update-env-vars",
                    "API_KEY=plain",
                    "--secrets",
                    "API_KEY=my-secret",
                ],
            )
            assert result.exit_code != 0
            assert "API_KEY" in result.output
            assert "one or the other" in result.output

    def test_secrets_in_cloud_run_dry_run(self):
        """--dry-run prints the --update-secrets reference (names, not values)."""
        cfg = ProjectConfig(deployment_target="cloud_run", project_name="test-agent")
        with patch(
            "google.agents.cli.deploy.cmd_deploy.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--dry-run",
                    "--secrets",
                    "API_KEY=my-secret",
                ],
            )
            assert result.exit_code == 0
            assert "--update-secrets" in result.output
            assert "API_KEY=my-secret:latest" in result.output

    def test_deploy_cloud_run_with_service_account(self):
        """Verify --service-account is appended to gcloud command."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--service-account",
                    "sa@proj.iam.gserviceaccount.com",
                ],
            )
            call_args = mock_run.call_args[0][0]
            assert "--service-account" in call_args
            assert "sa@proj.iam.gserviceaccount.com" in call_args

    def test_deploy_agent_runtime_with_service_account(self):
        """Verify service_account kwarg is passed to deploy_agent_runtime()."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--service-account",
                    "sa@proj.iam.gserviceaccount.com",
                ],
            )
            assert mock_deploy.called
            call_kwargs = mock_deploy.call_args[1]
            assert call_kwargs["service_account"] == "sa@proj.iam.gserviceaccount.com"


class TestDeployTargetFlag:
    """Tests for the --deployment-target flag and manifest-optional dispatch."""

    @patch("google.agents.cli.deploy.cmd_deploy.read_project_config")
    @patch("google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime")
    def test_flag_overrides_manifest_target(self, mock_deploy, mock_read_config):
        """--deployment-target wins over the target read from the manifest."""
        mock_read_config.return_value = ProjectConfig(
            deployment_target="cloud_run",
            agent_directory="app",
            project_name="test-agent",
        )
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "deploy",
                "--no-confirm-project",
                "--deployment-target",
                "agent_runtime",
            ],
        )
        assert result.exit_code == 0
        assert mock_deploy.called

    @patch(
        "google.agents.cli.deploy.cmd_deploy.subprocess.run",
        side_effect=subprocess.CalledProcessError(1, "gcloud"),
    )
    @patch("google.agents.cli.deploy.cmd_deploy.subprocess.Popen")
    def test_flag_dispatches_without_manifest(self, mock_popen, _mock_run, fs, caplog):
        """With no manifest, --deployment-target still dispatches (runs from cwd)."""
        fs.remove("agents-cli-manifest.yaml")
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        mock_popen.return_value = mock_result
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "deploy",
                "--no-confirm-project",
                "--deployment-target",
                "cloud_run",
            ],
        )
        assert result.exit_code == 0
        call_args = mock_popen.call_args[0][0]
        # No manifest and no --service-name → deploys under the generic default.
        assert call_args[:4] == ["gcloud", "run", "deploy", "agent"]
        # The missing-manifest defaults (including the generic name) should be
        # surfaced, not silent.
        assert "No agents-cli-manifest.yaml found" in caplog.text
        assert "service name:    agent" in caplog.text

    def test_no_manifest_no_flag_still_fails(self, fs):
        """With no manifest and no flag, the project-root gate raises as before."""
        fs.remove("agents-cli-manifest.yaml")
        runner = CliRunner()
        result = runner.invoke(main, ["deploy", "--no-confirm-project"])
        assert result.exit_code != 0
        assert "No agents-cli-manifest.yaml" in result.output

    def test_deploy_help_shows_deployment_target(self):
        """--help output includes --deployment-target."""
        runner = CliRunner()
        result = runner.invoke(main, ["deploy", "--no-confirm-project", "--help"])
        assert "--deployment-target" in result.output


class TestIntrospectAgentViaSubprocess:
    """Tests for _introspect_agent_via_subprocess."""

    def test_introspect_agent_via_subprocess(self):
        """Verifies subprocess is called with uv run python and returns parsed JSON."""
        class_methods = [{"name": "query", "api_mode": "oneshot"}]
        mock_result = MagicMock(stdout=json.dumps(class_methods), stderr="", returncode=0)

        with patch(
            "google.agents.cli.deploy.agent_runtime.subprocess.run",
            return_value=mock_result,
        ) as mock_run:
            result = _introspect_agent_via_subprocess(
                "app.agent_runtime_app", "agent_runtime"
            )

        assert result == class_methods
        call_args = mock_run.call_args[0][0]
        assert call_args[0] == "uv"
        assert call_args[1] == "run"
        assert call_args[2] == "python"
        # Script path is a temp file
        assert call_args[3].endswith(".py")
        assert call_args[4] == "app.agent_runtime_app"
        assert call_args[5] == "agent_runtime"
        assert mock_run.call_args[1]["check"] is True
        assert mock_run.call_args[1]["capture_output"] is True

    def test_introspect_agent_subprocess_failure(self):
        """Verifies ClickException with stderr on subprocess failure."""
        with patch(
            "google.agents.cli.deploy.agent_runtime.subprocess.run",
            side_effect=subprocess.CalledProcessError(
                1, "uv", stderr="ModuleNotFoundError: No module named 'app'"
            ),
        ):
            with pytest.raises(click.ClickException, match="Failed to introspect agent"):
                _introspect_agent_via_subprocess("app.agent_runtime_app", "agent_runtime")

    def test_deploy_agent_runtime_uses_subprocess(self):
        """Verifies deploy uses subprocess delegation."""
        import google.agents.cli.deploy.agent_runtime as _ae_module

        with (
            patch("google.agents.cli.deploy.agent_runtime._generate_requirements_file"),
            patch("google.agents.cli.deploy.agent_runtime.vertexai"),
            patch(
                "google.agents.cli.deploy.agent_runtime._introspect_agent_via_subprocess",
                return_value=[],
            ) as mock_introspect,
            patch.object(_ae_module, "write_deployment_metadata"),
            patch.object(_ae_module, "write_operation"),
            patch.object(_ae_module, "clear_operation"),
            patch(
                "google.agents.cli.deploy.agent_runtime._agent_engines_utils._await_operation"
            ),
            patch("google.agents.cli.deploy.agent_runtime.AgentEngine"),
        ):
            mock_client = MagicMock()
            mock_client.agent_engines.list.return_value = []
            operation = AgentEngineOperation(
                name="projects/123/locations/us-east1/reasoningEngines/456/operations/789",
                done=True,
                error=None,
            )
            mock_client.agent_engines._create.return_value = operation
            mock_client.agent_engines._get_agent_operation.return_value = operation
            mock_agent = MagicMock()
            mock_agent.api_resource.name = (
                "projects/123/locations/us-east1/reasoningEngines/456"
            )
            mock_client.agent_engines.get.return_value = mock_agent
            with patch(
                "google.agents.cli.deploy.agent_runtime.vertexai.Client",
                return_value=mock_client,
            ):
                from google.agents.cli.deploy.agent_runtime import deploy_agent_runtime

                cfg = ProjectConfig(
                    deployment_target="agent_runtime",
                    agent_directory="app",
                    project_name="test-agent",
                )
                deploy_agent_runtime(
                    cfg=cfg, project="test-project", display_name="test-agent"
                )
                mock_introspect.assert_called_once_with(
                    "app.agent_runtime_app", "agent_runtime"
                )


class TestDeployAgentRuntime:
    """Tests for deploy_agent_runtime logic."""

    def test_deploy_agent_runtime_early_exit_on_global(self):
        """Verifies early exit with click.ClickException when location is global."""
        from google.agents.cli.deploy.agent_runtime import deploy_agent_runtime

        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with pytest.raises(
            click.ClickException, match="Region 'global' is not supported"
        ):
            deploy_agent_runtime(
                cfg=cfg,
                project="test-project",
                display_name="test-agent",
                location="global",
            )

    def test_deploy_agent_runtime_operation_failure(self):
        """Verifies exception is raised when the deployment operation fails."""
        import google.agents.cli.deploy.agent_runtime as _ae_module

        with (
            patch("google.agents.cli.deploy.agent_runtime._generate_requirements_file"),
            patch("google.agents.cli.deploy.agent_runtime.vertexai"),
            patch(
                "google.agents.cli.deploy.agent_runtime._introspect_agent_via_subprocess",
                return_value=[],
            ),
            patch.object(_ae_module, "write_deployment_metadata"),
            patch.object(_ae_module, "write_operation"),
            patch.object(_ae_module, "clear_operation"),
            patch(
                "google.agents.cli.deploy.agent_runtime._agent_engines_utils._await_operation"
            ),
        ):
            mock_client = MagicMock()
            mock_client.agent_engines.list.return_value = []
            operation = AgentEngineOperation(
                name="projects/123/locations/us-east1/reasoningEngines/456/operations/789",
                done=True,
                error={"code": 13, "message": "failed internally"},
            )
            mock_client.agent_engines._create.return_value = operation
            mock_client.agent_engines._get_agent_operation.return_value = operation

            with patch(
                "google.agents.cli.deploy.agent_runtime.vertexai.Client",
                return_value=mock_client,
            ):
                from google.agents.cli.deploy.agent_runtime import deploy_agent_runtime

                cfg = ProjectConfig(
                    deployment_target="agent_runtime",
                    agent_directory="app",
                    project_name="test-agent",
                )
                with pytest.raises(
                    click.ClickException, match=r"Deployment failed:.*failed internally"
                ):
                    deploy_agent_runtime(
                        cfg=cfg,
                        project="test-project",
                        display_name="test-agent",
                        location="us-east1",
                    )

                # Assert get() was never called since deployment failed
                mock_client.agent_engines.get.assert_not_called()


class TestBuildRuntimeEnvVars:
    """Tests for _build_runtime_env_vars (pure env-var assembly helper)."""

    def test_user_agent_version_overrides_pyproject(self):
        """User-provided AGENT_VERSION wins, and the pyproject version isn't read."""
        with patch(
            "google.agents.cli.deploy.agent_runtime.get_project_version",
            return_value="9.9.9",
        ) as mock_version:
            env_vars = _build_runtime_env_vars(
                set_env_vars="AGENT_VERSION=custom",
                secrets={},
                num_workers=1,
            )
        assert env_vars["AGENT_VERSION"] == "custom"
        mock_version.assert_not_called()

    def test_agent_version_defaults_to_pyproject(self):
        """Without a user value, AGENT_VERSION comes from the pyproject.toml version."""
        with patch(
            "google.agents.cli.deploy.agent_runtime.get_project_version",
            return_value="9.9.9",
        ):
            env_vars = _build_runtime_env_vars(
                set_env_vars=None, secrets={}, num_workers=1
            )
        assert env_vars["AGENT_VERSION"] == "9.9.9"

    def test_user_num_workers_overrides_default(self):
        """A user-supplied NUM_WORKERS is not clobbered by the default."""
        with patch(
            "google.agents.cli.deploy.agent_runtime.get_project_version",
            return_value="9.9.9",
        ):
            env_vars = _build_runtime_env_vars(
                set_env_vars="NUM_WORKERS=4",
                secrets={},
                num_workers=1,
            )
        assert env_vars["NUM_WORKERS"] == "4"

    def test_region_is_not_baked_in(self):
        """GOOGLE_CLOUD_REGION is not set; the agent reads GOOGLE_CLOUD_LOCATION at runtime."""
        with patch(
            "google.agents.cli.deploy.agent_runtime.get_project_version",
            return_value="9.9.9",
        ):
            env_vars = _build_runtime_env_vars(
                set_env_vars=None, secrets={}, num_workers=1
            )
        assert "GOOGLE_CLOUD_REGION" not in env_vars

    def test_secrets_merged_into_env_vars(self):
        """Parsed secrets are merged alongside plain env vars."""
        with patch(
            "google.agents.cli.deploy.agent_runtime.get_project_version",
            return_value="9.9.9",
        ):
            env_vars = _build_runtime_env_vars(
                set_env_vars="FOO=bar",
                secrets={"API_KEY": {"secret": "my-secret", "version": "latest"}},
                num_workers=1,
            )
        assert env_vars["FOO"] == "bar"
        assert env_vars["API_KEY"] == {"secret": "my-secret", "version": "latest"}


class TestOperationFile:
    """Tests for _operation.py helpers."""

    def test_write_and_read_operation(self, fs):
        write_operation(
            operation_name="projects/123/locations/us-east1/reasoningEngines/456/operations/789",
            project="my-project",
            location="us-east1",
            deployment_target="agent_runtime",
        )
        data = read_operation()
        assert data is not None
        assert data["operation_name"].endswith("operations/789")
        assert data["project"] == "my-project"
        assert data["deployment_target"] == "agent_runtime"
        assert "started_at" in data

    def test_read_operation_returns_none_when_missing(self, fs):
        assert read_operation() is None

    def test_clear_operation(self, fs):
        fs.create_file(
            METADATA_FILE,
            contents=json.dumps(
                {"remote_agent_runtime_id": "x", "pending_operation": {"op": 1}}
            ),
        )
        clear_operation()
        with open(METADATA_FILE, encoding="utf-8") as f:
            data = json.loads(f.read())
        assert "pending_operation" not in data
        assert data["remote_agent_runtime_id"] == "x"

    def test_clear_operation_noop_when_missing(self, fs):
        clear_operation()  # should not raise

    def test_deployment_timestamp_is_tz_aware(self, fs):
        """deployment_timestamp must be timezone-aware (b/517950555)."""
        import datetime

        remote_agent = MagicMock()
        remote_agent.api_resource.name = (
            "projects/p/locations/us-east1/reasoningEngines/1"
        )
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        write_deployment_metadata(remote_agent, cfg)
        with open(METADATA_FILE, encoding="utf-8") as f:
            data = json.loads(f.read())
        parsed = datetime.datetime.fromisoformat(data["deployment_timestamp"])
        assert parsed.tzinfo is not None

    def test_write_operation_recovers_from_corrupt_file(self, fs):
        """A corrupt metadata file must not block a new deploy (b/517949324)."""
        fs.create_file(METADATA_FILE, contents="{not valid json")
        write_operation(
            operation_name="projects/123/locations/us-east1/reasoningEngines/456/operations/789",
            project="my-project",
            location="us-east1",
            deployment_target="agent_runtime",
        )
        data = read_operation()
        assert data is not None
        assert data["project"] == "my-project"

    def test_write_operation_recovers_from_empty_file(self, fs):
        """A zero-byte file (interrupted write) is treated as empty."""
        fs.create_file(METADATA_FILE, contents="")
        write_operation(
            operation_name="op/operations/1",
            project="p",
            location="us-east1",
            deployment_target="agent_runtime",
        )
        assert read_operation() is not None

    def test_read_operation_returns_none_on_corrupt_file(self, fs):
        fs.create_file(METADATA_FILE, contents="garbage")
        assert read_operation() is None

    def test_clear_operation_noop_on_corrupt_file(self, fs):
        fs.create_file(METADATA_FILE, contents="garbage")
        clear_operation()  # should not raise

    def test_write_operation_recovers_from_non_dict_json(self, fs):
        """Valid JSON that isn't an object (e.g. a list) is treated as empty."""
        fs.create_file(METADATA_FILE, contents="[1, 2, 3]")
        write_operation(
            operation_name="op/operations/1",
            project="p",
            location="us-east1",
            deployment_target="agent_runtime",
        )
        assert read_operation() is not None


class TestDeployNoWait:
    """Tests for --no-wait flag."""

    def test_no_wait_agent_runtime_passes_flag(self):
        """--no-wait is forwarded to deploy_agent_runtime()."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project", "--no-wait"])
            assert mock_deploy.called
            assert mock_deploy.call_args[1]["no_wait"] is True

    def test_no_wait_cloud_run_appends_async(self):
        """--no-wait appends --async to gcloud args for Cloud Run."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project", "--no-wait"])
            call_args = mock_run.call_args[0][0]
            assert "--async" in call_args

    def test_no_wait_gke_raises(self):
        """--no-wait raises ClickException for GKE."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--no-confirm-project", "--no-wait"])
            assert result.exit_code != 0
            assert "not supported for GKE" in result.output


class TestDeployStatus:
    """Tests for --status flag."""

    def test_status_agent_runtime_dispatches(self):
        """--status calls check_agent_runtime_operation for agent_runtime target."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.check_agent_runtime_operation"
            ) as mock_check,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project", "--status"])
            assert mock_check.called
            call_kwargs = mock_check.call_args[1]
            assert call_kwargs["cfg"] is cfg

    def test_status_gke_raises(self):
        """--status raises ClickException for GKE."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--no-confirm-project", "--status"])
            assert result.exit_code != 0
            assert "not supported for GKE" in result.output

    def test_status_cloud_run_describes_service(self):
        """--status calls gcloud run services describe for Cloud Run."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        svc_json = json.dumps(
            {
                "status": {
                    "conditions": [{"type": "Ready", "status": "True"}],
                    "url": "https://test-agent-abc123.run.app",
                }
            }
        )
        mock_result = MagicMock(returncode=0, stdout=svc_json)
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.run",
                return_value=mock_result,
            ) as mock_run_fn,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--no-confirm-project", "--status"])
            assert mock_run_fn.called
            call_args = mock_run_fn.call_args[0][0]
            assert "describe" in call_args
            assert "test-agent" in call_args
            assert "is ready" in result.output

    def test_deploy_help_shows_no_wait_and_status(self):
        """--help output includes --no-wait and --status."""
        runner = CliRunner()
        result = runner.invoke(main, ["deploy", "--no-confirm-project", "--help"])
        assert "--no-wait" in result.output
        assert "--status" in result.output


class TestDeployImageFlag:
    """Tests for --image flag."""

    def test_cloud_run_uses_image_instead_of_source(self):
        """--image replaces --source . in gcloud command."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main,
                ["deploy", "--no-confirm-project", "--image", "gcr.io/proj/img:latest"],
            )
            call_args = mock_run.call_args[0][0]
            assert "--image" in call_args
            assert "gcr.io/proj/img:latest" in call_args
            assert "--source" not in call_args

    def test_cloud_run_uses_source_without_image(self):
        """Without --image, --source . is used."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            call_args = mock_run.call_args[0][0]
            assert "--source" in call_args
            assert "--image" not in call_args

    def test_gke_image_skips_terraform(self):
        """--image on GKE skips terraform but still retrieves internal IP."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0, stdout="34.56.78.90")
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.run",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--image",
                    "gcr.io/proj/img:v1",
                    "--project",
                    "my-proj",
                ],
            )
            all_cmds = [call[0][0] for call in mock_run.call_args_list]
            cmd_strs = [" ".join(str(a) for a in cmd) for cmd in all_cmds]
            assert any("get-credentials" in s for s in cmd_strs)
            assert any("set image" in s for s in cmd_strs)
            # Should NOT have terraform
            assert not any("terraform" in s for s in cmd_strs)
            # Should set APP_URL
            assert any("set env" in s for s in cmd_strs)
            assert "34.56.78.90" in result.output

    def test_gke_dry_run_with_image(self):
        """--image --dry-run on GKE prints simplified output."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--image",
                    "gcr.io/proj/img:v1",
                    "--dry-run",
                    "--project",
                    "my-proj",
                ],
            )
            assert "kubectl set image" in result.output
            assert "terraform" not in result.output.lower()
            assert "APP_URL" in result.output
            assert "service IP" in result.output

    def test_gke_without_image_runs_targeted_terraform(self):
        """Without --image, GKE runs targeted terraform before kubectl."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0, stdout="10.0.0.1")
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.run",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main, ["deploy", "--no-confirm-project", "--project", "my-proj"]
            )
            all_cmds = [call[0][0] for call in mock_run.call_args_list]
            cmd_strs = [" ".join(str(a) for a in cmd) for cmd in all_cmds]
            # Should have terraform with -target flags and project var
            assert any("terraform" in s for s in cmd_strs)
            tf_apply_cmds = [s for s in cmd_strs if "terraform" in s and "apply" in s]
            assert len(tf_apply_cmds) == 1
            tf_apply = tf_apply_cmds[0]
            assert "-target" in tf_apply
            assert "google_container_cluster.app" in tf_apply
            assert "kubernetes_deployment_v1.app" in tf_apply
            assert "project_id=my-proj" in tf_apply
            # Should have kubectl commands
            assert any("set image" in s for s in cmd_strs)
            assert any("rollout status" in s for s in cmd_strs)

    def test_gke_without_project_resolves_from_gcloud(self):
        """Without --project, project is resolved from gcloud config."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0, stdout="10.0.0.1")

        with (
            patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": "resolved-proj"}),
            patch(
                "google.agents.cli.deploy.cmd_deploy.run",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            all_cmds = [call[0][0] for call in mock_run.call_args_list]
            cmd_strs = [" ".join(str(a) for a in cmd) for cmd in all_cmds]
            # Terraform should use resolved project
            tf_apply_cmds = [s for s in cmd_strs if "terraform" in s and "apply" in s]
            assert len(tf_apply_cmds) == 1
            assert "project_id=resolved-proj" in tf_apply_cmds[0]
            # Image should use Artifact Registry with resolved project
            build_cmds = [s for s in cmd_strs if "builds submit" in s]
            assert len(build_cmds) == 1
            assert "docker.pkg.dev/resolved-proj/" in build_cmds[0]

    def test_gke_without_project_and_no_gcloud_default_fails(self):
        """Without --project and no gcloud default, deploy fails."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.auth._get_adc_project",
                return_value="",
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--no-confirm-project"])
            assert result.exit_code != 0
            assert "Could not determine GCP project" in result.output

    def test_deploy_help_shows_image(self):
        """--help output includes --image."""
        runner = CliRunner()
        result = runner.invoke(main, ["deploy", "--no-confirm-project", "--help"])
        assert "--image" in result.output


class TestDeployGkeEnvVars:
    """Tests for env-var injection on GKE deployments (kubectl set env)."""

    def _run_gke(self, args, *, version, ip):
        """Invoke a GKE deploy in --image mode and return the kubectl set env command."""
        cfg = ProjectConfig(deployment_target="gke", project_name="test-agent")
        mock_result = MagicMock(returncode=0, stdout=ip)
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.run",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.get_project_version",
                return_value=version,
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--image",
                    "gcr.io/proj/img:v1",
                    "--project",
                    "my-proj",
                    *args,
                ],
            )
            assert result.exit_code == 0, result.output
        cmd_strs = [
            " ".join(str(a) for a in call[0][0]) for call in mock_run.call_args_list
        ]
        set_env_cmds = [s for s in cmd_strs if "set env" in s]
        assert len(set_env_cmds) == 1, set_env_cmds
        return set_env_cmds[0]

    def test_injects_agent_version_from_pyproject(self):
        """AGENT_VERSION from pyproject.toml is injected via kubectl set env."""
        assert "AGENT_VERSION=1.2.3" in self._run_gke(
            [], version="1.2.3", ip="34.56.78.90"
        )

    def test_user_overrides_agent_version(self):
        """A user-supplied AGENT_VERSION wins over the pyproject.toml value."""
        cmd = self._run_gke(
            ["--update-env-vars", "AGENT_VERSION=custom"],
            version="1.2.3",
            ip="34.56.78.90",
        )
        assert "AGENT_VERSION=custom" in cmd
        assert "AGENT_VERSION=1.2.3" not in cmd

    def test_injects_user_env_vars(self):
        """Arbitrary --update-env-vars values are injected on GKE."""
        cmd = self._run_gke(
            ["--update-env-vars", "FOO=bar"], version="1.2.3", ip="34.56.78.90"
        )
        assert "FOO=bar" in cmd
        assert "AGENT_VERSION=1.2.3" in cmd

    def test_app_url_injected_with_agent_version(self):
        """APP_URL (from LB IP) and AGENT_VERSION are set in the same call."""
        cmd = self._run_gke([], version="1.2.3", ip="34.56.78.90")
        assert "APP_URL=http://34.56.78.90:8080" in cmd
        assert "AGENT_VERSION=1.2.3" in cmd

    def test_agent_version_injected_without_service_ip(self):
        """AGENT_VERSION is still injected when the LB IP is unavailable."""
        cmd = self._run_gke([], version="1.2.3", ip="")
        assert "AGENT_VERSION=1.2.3" in cmd
        assert "APP_URL" not in cmd

    def test_dry_run_mentions_agent_version(self):
        """--dry-run output advertises the AGENT_VERSION env injection."""
        cfg = ProjectConfig(deployment_target="gke", project_name="test-agent")
        with patch(
            "google.agents.cli.deploy.cmd_deploy.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--image",
                    "gcr.io/proj/img:v1",
                    "--dry-run",
                    "--project",
                    "my-proj",
                ],
            )
            assert "AGENT_VERSION" in result.output


class TestDeployEnvVars:
    """Tests for environment variable injection in deploy."""

    def test_cloud_run_update_env_vars_injected(self):
        """Cloud Run deploy includes --update-env-vars with AGENT_VERSION."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.get_project_version",
                return_value="1.0.0",
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            call_args = mock_run.call_args[0][0]
            idx = call_args.index("--update-env-vars")
            env_str = call_args[idx + 1]
            assert "AGENT_VERSION=1.0.0" in env_str

    def test_cloud_run_user_env_vars_merged(self):
        """User-provided env vars are merged with AGENT_VERSION."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.get_project_version",
                return_value="2.0.0",
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main, ["deploy", "--no-confirm-project", "--update-env-vars", "FOO=bar"]
            )
            call_args = mock_run.call_args[0][0]
            idx = call_args.index("--update-env-vars")
            env_str = call_args[idx + 1]
            assert "FOO=bar" in env_str
            assert "AGENT_VERSION=2.0.0" in env_str

    def test_cloud_run_user_overrides_agent_version(self):
        """User-provided AGENT_VERSION wins over auto-injected value."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        mock_result = MagicMock(returncode=0)
        mock_result.stderr.read.return_value = ""
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.Popen",
                return_value=mock_result,
            ) as mock_run,
            patch(
                "google.agents.cli.deploy.cmd_deploy.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "gcloud"),
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.get_project_version",
                return_value="2.0.0",
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--update-env-vars",
                    "AGENT_VERSION=custom",
                ],
            )
            call_args = mock_run.call_args[0][0]
            idx = call_args.index("--update-env-vars")
            env_str = call_args[idx + 1]
            assert "AGENT_VERSION=custom" in env_str
            assert "AGENT_VERSION=2.0.0" not in env_str


class TestDeployList:
    """Tests for --list flag."""

    def test_list_agent_runtime(self):
        """Verifies Agent Runtime deployments are listed."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            project_name="test-agent",
        )
        mock_client = MagicMock()
        mock_agent = MagicMock()
        mock_agent.api_resource.display_name = "my-agent"
        mock_agent.api_resource.name = (
            "projects/123/locations/us-central1/reasoningEngines/456"
        )
        import datetime

        mock_agent.api_resource.create_time = datetime.datetime(2026, 4, 9, 22, 0)
        mock_client.agent_engines.list.return_value = [mock_agent]

        with (
            patch("vertexai.Client", return_value=mock_client),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--list"])
            assert result.exit_code == 0
            assert "my-agent" in result.output
            assert "projects/123" in result.output

    def test_list_cloud_run(self):
        """Verifies Cloud Run services are listed."""
        cfg = ProjectConfig(
            deployment_target="cloud_run",
            project_name="test-agent",
        )
        svc_json = json.dumps(
            [
                {
                    "metadata": {
                        "name": "my-service",
                        "labels": {"cloud.googleapis.com/location": "us-central1"},
                    },
                    "status": {
                        "url": "https://my-service-url.run.app",
                        "conditions": [
                            {
                                "type": "Ready",
                                "status": "True",
                                "lastTransitionTime": "2026-04-09T22:00:00Z",
                            }
                        ],
                    },
                }
            ]
        )
        mock_result = MagicMock(returncode=0, stdout=svc_json)

        with (
            patch("google.agents.cli.deploy.cmd_deploy.run", return_value=mock_result),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--list"])
            assert result.exit_code == 0
            assert "my-service" in result.output
            assert "my-service-url" in result.output

    def test_list_gke(self):
        """Verifies GKE deployments are listed."""
        cfg = ProjectConfig(
            deployment_target="gke",
            project_name="test-agent",
        )
        gke_json = json.dumps(
            {
                "items": [
                    {
                        "metadata": {
                            "name": "my-deployment",
                            "namespace": "my-namespace",
                            "creationTimestamp": "2026-04-09T22:00:00Z",
                        },
                        "status": {"readyReplicas": 1, "replicas": 1},
                    }
                ]
            }
        )
        mock_result = MagicMock(returncode=0, stdout=gke_json)

        with (
            patch("google.agents.cli.deploy.cmd_deploy.run", return_value=mock_result),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--list"])
            assert result.exit_code == 0
            assert "my-deployment" in result.output
            assert "my-namespace" in result.output
            assert "1/1" in result.output


class TestDeployInteractivePrompt:
    """Tests for interactive confirmation prompts."""

    def test_prompt_confirmed(self):
        """Verifies deployment proceeds when user confirms."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            project_name="test-agent",
        )
        with (
            patch("click.confirm", return_value=True),
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--interactive"])
            assert result.exit_code == 0
            assert mock_deploy.called

    def test_prompt_denied_aborts(self):
        """Verifies deployment aborts when user denies confirmation."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            project_name="test-agent",
        )
        with (
            patch("click.confirm", return_value=False),
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--interactive"])
            assert result.exit_code != 0
            assert "Aborted by user" in result.output
            assert not mock_deploy.called

    def test_non_interactive_auto_resolved_fails(self):
        """Verifies failure in non-interactive mode with auto-resolved project."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.sys.stdin.isatty", return_value=False
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy"])
            assert result.exit_code != 0
            assert "About to deploy to Google Cloud project" in result.output
            assert "--no-confirm-project" in result.output

    def test_non_interactive_explicit_project_succeeds(self):
        """Verifies success in non-interactive mode with explicit project."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.sys.stdin.isatty", return_value=False
            ),
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["deploy", "--project", "my-project"])
            assert result.exit_code == 0
            assert mock_deploy.called


class TestDeployPscInterfaceConfig:
    """Tests for PSC interface config (--network-attachment, --dns-peering-*)."""

    def test_build_psc_config_none_when_no_flags(self):
        """No networking flags returns None."""
        result = _build_psc_interface_config(
            network_attachment=None,
            dns_peering_domain=None,
            dns_peering_project=None,
            dns_peering_network=None,
        )
        assert result is None

    def test_build_psc_config_network_attachment_only(self):
        """--network-attachment alone produces config with just network_attachment."""
        result = _build_psc_interface_config(
            network_attachment="projects/p/regions/r/networkAttachments/na",
            dns_peering_domain=None,
            dns_peering_project=None,
            dns_peering_network=None,
        )
        assert result == {
            "network_attachment": "projects/p/regions/r/networkAttachments/na",
        }

    def test_build_psc_config_with_dns_peering(self):
        """--network-attachment + all DNS peering flags produces full config."""
        result = _build_psc_interface_config(
            network_attachment="projects/p/regions/r/networkAttachments/na",
            dns_peering_domain="my.corp.",
            dns_peering_project="my-project",
            dns_peering_network="my-vpc",
        )
        assert result == {
            "network_attachment": "projects/p/regions/r/networkAttachments/na",
            "dns_peering_configs": [
                {
                    "domain": "my.corp.",
                    "target_project": "my-project",
                    "target_network": "my-vpc",
                }
            ],
        }

    def test_build_psc_config_dns_peering_without_network_attachment_errors(self):
        """DNS peering flags without --network-attachment raises ClickException."""
        with pytest.raises(click.ClickException, match="require --network-attachment"):
            _build_psc_interface_config(
                network_attachment=None,
                dns_peering_domain="my.corp.",
                dns_peering_project="my-project",
                dns_peering_network="my-vpc",
            )

    def test_build_psc_config_incomplete_dns_peering_errors(self):
        """Partial DNS peering flags raises ClickException listing missing flags."""
        with pytest.raises(click.ClickException, match="--dns-peering-network") as exc:
            _build_psc_interface_config(
                network_attachment="projects/p/regions/r/networkAttachments/na",
                dns_peering_domain="my.corp.",
                dns_peering_project="my-project",
                dns_peering_network=None,
            )
        assert "Incomplete DNS peering" in str(exc.value)

    def test_build_psc_config_missing_multiple_dns_fields(self):
        """Multiple missing DNS peering flags are all listed in the error."""
        with pytest.raises(click.ClickException, match="--dns-peering-project") as exc:
            _build_psc_interface_config(
                network_attachment="projects/p/regions/r/networkAttachments/na",
                dns_peering_domain="my.corp.",
                dns_peering_project=None,
                dns_peering_network=None,
            )
        assert "--dns-peering-network" in str(exc.value)

    def test_network_attachment_flag_forwarded(self):
        """--network-attachment value round-trips into deploy_agent_runtime kwargs."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--network-attachment",
                    "projects/p/regions/r/networkAttachments/na",
                ],
            )
            assert mock_deploy.called
            call_kwargs = mock_deploy.call_args[1]
            psc = call_kwargs["psc_interface_config"]
            assert psc is not None
            assert (
                psc["network_attachment"] == "projects/p/regions/r/networkAttachments/na"
            )

    def test_network_attachment_with_dns_peering_forwarded(self):
        """--network-attachment + DNS peering flags round-trip into deploy_agent_runtime."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--network-attachment",
                    "projects/p/regions/r/networkAttachments/na",
                    "--dns-peering-domain",
                    "my.corp.",
                    "--dns-peering-project",
                    "my-project",
                    "--dns-peering-network",
                    "my-vpc",
                ],
            )
            assert mock_deploy.called
            call_kwargs = mock_deploy.call_args[1]
            psc = call_kwargs["psc_interface_config"]
            assert (
                psc["network_attachment"] == "projects/p/regions/r/networkAttachments/na"
            )
            assert len(psc["dns_peering_configs"]) == 1
            assert psc["dns_peering_configs"][0]["domain"] == "my.corp."
            assert psc["dns_peering_configs"][0]["target_project"] == "my-project"
            assert psc["dns_peering_configs"][0]["target_network"] == "my-vpc"

    def test_no_network_attachment_sends_none(self):
        """Without --network-attachment, psc_interface_config is None."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.deploy_agent_runtime"
            ) as mock_deploy,
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            runner.invoke(main, ["deploy", "--no-confirm-project"])
            assert mock_deploy.called
            call_kwargs = mock_deploy.call_args[1]
            assert call_kwargs["psc_interface_config"] is None

    def test_network_attachment_in_dry_run(self):
        """--network-attachment + --dry-run includes PSC info in output."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--dry-run",
                    "--network-attachment",
                    "projects/p/regions/r/networkAttachments/na",
                ],
            )
            assert result.exit_code == 0
            assert "projects/p/regions/r/networkAttachments/na" in result.output

    def test_dry_run_with_dns_peering(self):
        """--dry-run with DNS peering shows peering config in output."""
        cfg = ProjectConfig(
            deployment_target="agent_runtime",
            agent_directory="app",
            project_name="test-agent",
        )
        with (
            patch(
                "google.agents.cli.deploy.cmd_deploy.read_project_config",
                return_value=cfg,
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--dry-run",
                    "--network-attachment",
                    "projects/p/regions/r/networkAttachments/na",
                    "--dns-peering-domain",
                    "my.corp.",
                    "--dns-peering-project",
                    "my-project",
                    "--dns-peering-network",
                    "my-vpc",
                ],
            )
            assert result.exit_code == 0
            assert "my.corp." in result.output
            assert "my-project/my-vpc" in result.output

    def test_psc_config_round_trips_to_sdk(self):
        """deploy_agent_runtime passes psc_interface_config to _create_config."""
        import google.agents.cli.deploy.agent_runtime as _ae_module

        with (
            patch("google.agents.cli.deploy.agent_runtime._generate_requirements_file"),
            patch("google.agents.cli.deploy.agent_runtime.vertexai"),
            patch(
                "google.agents.cli.deploy.agent_runtime._introspect_agent_via_subprocess",
                return_value=[],
            ),
            patch.object(_ae_module, "write_deployment_metadata"),
            patch.object(_ae_module, "write_operation"),
            patch.object(_ae_module, "clear_operation"),
            patch(
                "google.agents.cli.deploy.agent_runtime._agent_engines_utils._await_operation"
            ),
            patch("google.agents.cli.deploy.agent_runtime.AgentEngine"),
        ):
            mock_client = MagicMock()
            mock_client.agent_engines.list.return_value = []
            operation = AgentEngineOperation(
                name="projects/123/locations/us-east1/reasoningEngines/456/operations/789",
                done=True,
                error=None,
            )
            mock_client.agent_engines._create.return_value = operation
            mock_client.agent_engines._get_agent_operation.return_value = operation
            mock_agent = MagicMock()
            mock_agent.api_resource.name = (
                "projects/123/locations/us-east1/reasoningEngines/456"
            )
            mock_client.agent_engines.get.return_value = mock_agent
            with patch(
                "google.agents.cli.deploy.agent_runtime.vertexai.Client",
                return_value=mock_client,
            ):
                from google.agents.cli.deploy.agent_runtime import deploy_agent_runtime

                cfg = ProjectConfig(
                    deployment_target="agent_runtime",
                    agent_directory="app",
                    project_name="test-agent",
                )
                psc_config = {
                    "network_attachment": "projects/p/regions/r/networkAttachments/na",
                    "dns_peering_configs": [
                        {
                            "domain": "my.corp.",
                            "target_project": "my-proj",
                            "target_network": "my-vpc",
                        }
                    ],
                }
                deploy_agent_runtime(
                    cfg=cfg,
                    project="test-project",
                    display_name="test-agent",
                    psc_interface_config=psc_config,
                )
                # Verify _create_config was called with psc_interface_config
                create_config_call = mock_client.agent_engines._create_config
                assert create_config_call.called
                call_kwargs = create_config_call.call_args[1]
                # The PSC config should be on the AgentEngineConfig object
                # passed through config.psc_interface_config
                assert call_kwargs.get("psc_interface_config") is not None

    @pytest.mark.parametrize("target", ["cloud_run", "gke"])
    def test_network_attachment_rejected_for_non_agent_runtime(self, target):
        """--network-attachment raises an error for non-Agent Runtime targets."""
        cfg = ProjectConfig(
            deployment_target=target,
            agent_directory="app",
            project_name="test-agent",
        )
        with patch(
            "google.agents.cli.deploy.cmd_deploy.read_project_config",
            return_value=cfg,
        ):
            runner = CliRunner()
            result = runner.invoke(
                main,
                [
                    "deploy",
                    "--no-confirm-project",
                    "--project",
                    "my-project",
                    "--network-attachment",
                    "projects/p/regions/r/networkAttachments/na",
                ],
            )
            assert result.exit_code != 0
            assert "only supported for Agent Runtime" in result.output

    def test_deploy_help_shows_network_attachment(self):
        """--help output includes --network-attachment."""
        runner = CliRunner()
        result = runner.invoke(main, ["deploy", "--no-confirm-project", "--help"])
        assert "--network-attachment" in result.output
        assert "--dns-peering-domain" in result.output
        assert "--dns-peering-project" in result.output
        assert "--dns-peering-network" in result.output
