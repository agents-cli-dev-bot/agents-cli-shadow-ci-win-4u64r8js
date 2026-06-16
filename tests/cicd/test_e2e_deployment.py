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

"""
End-to-end deployment tests for CICD pipelines.

These tests cover the full deployment lifecycle, including:
- Project creation using the CLI
- CICD setup using the CLI
- Triggering deployments via Git
- Verification of deployed services

The tests are parameterized using a test matrix defined in `CICD_TEST_MATRIX`.
Each entry in the matrix represents a combination of:
- Agent type
- Deployment target

The tests require the following environment variables to be set:
- GITHUB_PAT: GitHub Personal Access Token with repo and workflow scopes
- GITHUB_APP_INSTALLATION_ID: GitHub App Installation ID
"""

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import backoff
import pytest
import vertexai
from vertexai import agent_engines

from google.agents.cli._runner import run
from tests.integration.utils import run_query

DEFAULT_REGION = "europe-west1"


def _run_query_with_retry(
    cwd: Path,
    message: str,
    extra_args: list[str],
    max_attempts: int = 3,
    initial_delay: float = 10.0,
) -> subprocess.CompletedProcess:
    """Run a query with exponential backoff for cold-start resilience."""
    result = None
    for attempt in range(1, max_attempts + 1):
        result = run_query(cwd, message, extra_args=extra_args)
        if result.returncode == 0 or attempt == max_attempts:
            return result
        delay = initial_delay * (2 ** (attempt - 1))
        logger.info(
            f"⏳ Query failed (attempt {attempt}/{max_attempts}), "
            f"retrying in {delay:.0f}s..."
        )
        time.sleep(delay)
    return result


def _wait_for_cb_repo_visibility(
    project: str,
    region: str,
    connection_name: str,
    repo_name: str,
    timeout: int = 300,
    poll_interval: int = 10,
) -> None:
    """Poll until the Cloud Build host connection sees the GitHub repo.

    Why: terraform creates the `google_cloudbuildv2_repository` binding
    during `agents-cli infra cicd`, but the GitHub App's repo visibility
    can lag — without this poll, the first build triggered by a push
    can fail with `error fetching git source: Repository not found`.
    """
    deadline = time.monotonic() + timeout
    last_err = ""
    while time.monotonic() < deadline:
        result = subprocess.run(
            [
                "gcloud",
                "builds",
                "repositories",
                "list",
                f"--connection={connection_name}",
                f"--project={project}",
                f"--region={region}",
                "--format=value(name)",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and repo_name in (result.stdout or ""):
            logger.info(
                f"✅ Cloud Build connection '{connection_name}' sees repo '{repo_name}'"
            )
            return
        last_err = (result.stderr or result.stdout or "").strip()
        time.sleep(poll_interval)
    raise RuntimeError(
        f"Cloud Build connection '{connection_name}' never saw repo "
        f"'{repo_name}' within {timeout}s. Last gcloud output: {last_err}"
    )


@dataclass
class CICDTestConfig:
    """Configuration for CICD test cases"""

    agent: str
    deployment_target: str
    extra_params: str
    use_enhance: bool = False


def get_test_matrix() -> list[CICDTestConfig]:
    """
    Get the test matrix to run, either from environment or predefined combinations.

    If _TEST_AGENT_COMBINATION environment variable is set with format "agent,deployment_target[,extra_params]",
    returns a matrix with just that combination. Otherwise returns the full test matrix.
    """
    if os.environ.get("_TEST_AGENT_COMBINATION"):
        env_combo_parts = os.environ.get("_TEST_AGENT_COMBINATION", "").split(",")
        if len(env_combo_parts) >= 2:
            extra_params = ""
            if len(env_combo_parts) > 2:
                extra_params = ",".join(env_combo_parts[2:])

            env_combo = CICDTestConfig(
                agent=env_combo_parts[0],
                deployment_target=env_combo_parts[1],
                extra_params=extra_params,
                use_enhance=os.environ.get("_E2E_USE_ENHANCE", "") == "1",
            )
            logging.info(f"Running test for combination from environment: {env_combo}")
            return [env_combo]
        else:
            logging.warning(f"Invalid environment combination format: {env_combo_parts}")

    # Define default test matrix (Python-only agents)
    return [
        CICDTestConfig(
            agent="agentic_rag",
            deployment_target="agent_runtime",
            extra_params="--datastore,agent_platform_search",
        ),
    ]


# Get the test matrix based on environment or defaults
CICD_TEST_MATRIX: list[CICDTestConfig] = get_test_matrix()


@backoff.on_exception(backoff.expo, subprocess.CalledProcessError, max_tries=2)
def run_command(
    cmd: list[str],
    check: bool = True,
    cwd: Path | None = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess:
    """Run a command using the unified runner."""
    try:
        return run(
            cmd,
            check=check,
            cwd=cwd,
            capture=capture_output,
            max_tries=1,  # Retries are handled by the @backoff decorator here
        )
    except Exception as e:
        logger.error(f"Command failed: {e}")
        raise


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@pytest.mark.skipif(
    not os.environ.get("RUN_E2E_TESTS"),
    reason="E2E tests are skipped by default. Set RUN_E2E_TESTS=1 to run.",
)
class TestE2EDeployment:
    """Test class for E2E deployment using the refactored E2EDeployment class"""

    def get_existing_projects(self) -> tuple[str, str, str, str] | None:
        """Get existing projects from environment variables if they exist"""
        env_vars = {
            "dev": "E2E_DEV_PROJECT",
            "staging": "E2E_STAGING_PROJECT",
            "prod": "E2E_PROD_PROJECT",
            "cicd": "E2E_CICD_PROJECT",
        }

        projects = {}
        for env, var_name in env_vars.items():
            projects[env] = os.environ.get(var_name)

        if not all(projects.values()):
            return None

        logger.info("\n📁 Using existing projects from environment variables:")
        for env, project_id in projects.items():
            logger.info(f"✓ {env.upper()}: {project_id}")

        return (
            projects["dev"],
            projects["staging"],
            projects["prod"],
            projects["cicd"],
        )

    def setup_projects(self, config: CICDTestConfig) -> tuple[str, str, str, str]:
        """Get projects from environment variables"""
        existing_projects = self.get_existing_projects()
        if not existing_projects:
            raise ValueError(
                "Required environment variables not set. Please set:\n"
                "- E2E_DEV_PROJECT\n"
                "- E2E_STAGING_PROJECT\n"
                "- E2E_PROD_PROJECT\n"
                "- E2E_CICD_PROJECT"
            )
        return existing_projects

    def monitor_build_logs(
        self, build_id: str, project_id: str, region: str, environment: str
    ) -> None:
        """Monitor Cloud Build logs and check final status."""
        run_command(
            [
                "gcloud",
                "builds",
                "log",
                build_id,
                f"--project={project_id}",
                f"--region={region}",
                "--stream",
            ]
        )

        build_result = run_command(
            [
                "gcloud",
                "builds",
                "describe",
                build_id,
                f"--project={project_id}",
                f"--region={region}",
                "--format=json",
            ],
            capture_output=True,
        )

        build_info = json.loads(build_result.stdout)
        if build_info.get("status") == "FAILURE":
            failure_info = build_info.get("failureInfo", {})
            failure_detail = failure_info.get("detail", "Unknown failure")
            raise Exception(f"Build {build_id} failed: {failure_detail}")

    @backoff.on_exception(backoff.expo, Exception, max_tries=5)
    def monitor_cb_deployment(
        self,
        project_id: str,
        region: str,
        environment: str,
        max_wait_minutes: int = 1,
        repo_owner: str | None = None,
        repo_name: str | None = None,
    ) -> None:
        """Monitor deployment for either staging or production, handling both running and pending states"""
        logger.info(f"\n🔍 Monitoring {environment} deployment...")

        start_time = time.time()
        build_found = False

        while (time.time() - start_time) < (max_wait_minutes * 60):
            filter_cmd = "status=WORKING OR status=PENDING"

            result = run_command(
                [
                    "gcloud",
                    "builds",
                    "list",
                    f"--project={project_id}",
                    f"--region={region}",
                    "--filter",
                    filter_cmd,
                    "--format=json",
                ],
                capture_output=True,
                check=True,
            )

            builds = json.loads(result.stdout)
            logger.debug(f"Found builds: {json.dumps(builds, indent=2)}")

            active_builds = False
            pending_builds = []
            working_builds = []

            for build in builds:
                if "id" not in build:
                    continue
                if repo_owner and repo_name:
                    source = build.get("source", {})
                    git_source = source.get("gitSource", {})
                    repo_url = git_source.get("url", "")

                    if f"github.com/{repo_owner}/{repo_name}" not in repo_url:
                        logger.debug(
                            f"Skipping build from different repository: {repo_url}"
                        )
                        continue

                active_builds = True
                build_found = True
                build_id = build["name"]
                build_status = build.get("status")
                trigger_id = build.get("buildTriggerId", "")

                logger.info(
                    f"\n🔎 Found build: ID={build_id}, Status={build_status}, Trigger={trigger_id}"
                )

                if build_status == "PENDING":
                    pending_builds.append(build)
                else:
                    working_builds.append(build)

            for build in working_builds:
                build_id = build["name"]
                logger.info(
                    f"\n🔎 Found active {environment} deployment build: {build_id}"
                )

                logger.info(f"⏳ Monitoring {environment} deployment...")
                self.monitor_build_logs(build_id, project_id, region, environment)
                logger.info(f"✅ {environment} deployment completed")

                if environment == "production":
                    return

            for build in pending_builds:
                build_id = build["name"]
                logger.info(
                    f"\n🔎 Found pending {environment} deployment build: {build_id}"
                )
                if environment.lower() == "production":
                    logger.info("🔑 Approving deployment...")
                    run_command(
                        [
                            "gcloud",
                            "alpha",
                            "builds",
                            "approve",
                            build_id,
                            f"--project={project_id}",
                            f"--comment=Automated approval for {environment} deployment from E2E test",
                            f"--location={region}",
                            "--quiet",
                        ]
                    )
                    logger.info(f"✅ Approved build {build_id}")

                    logger.info(f"⏳ Monitoring approved {environment} deployment...")
                    logger.info(f"✅ {environment} deployment completed")

            if not active_builds:
                logger.info("⏳ No relevant builds found, waiting...")
                time.sleep(30)

        if not build_found:
            raise Exception(
                f"No {environment} deployment builds found after waiting {max_wait_minutes} minutes"
            )

    def monitor_github_actions_deployment(
        self,
        repo_owner: str,
        repo_name: str,
        environment: str,
        max_wait_minutes: int = 10,
        project_dir: Path | None = None,
        retry_with_recommit: bool = True,
    ) -> None:
        """Monitor GitHub Actions workflow runs for deployment."""
        logger.info(f"\n🔍 Monitoring GitHub Actions {environment} deployment...")

        overall_start_time = time.time()
        deployment_found = False
        recommit_triggered = False
        recommit_threshold_seconds = 120

        while (time.time() - overall_start_time) < (max_wait_minutes * 60):
            try:
                result = run_command(
                    [
                        "gh",
                        "run",
                        "list",
                        "--repo",
                        f"{repo_owner}/{repo_name}",
                        "--limit",
                        "10",
                        "--json",
                        "databaseId,status,conclusion,workflowName,event,createdAt",
                    ],
                    capture_output=True,
                    check=True,
                )

                if not result.stdout.strip():
                    logger.info("⏳ No workflow runs found yet, waiting...")
                    time.sleep(30)
                    continue

                try:
                    runs = json.loads(result.stdout)
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse workflow runs JSON: {e}")
                    logger.error(f"Raw output: {result.stdout}")
                    time.sleep(30)
                    continue

                deployment_workflows = ["Deploy", "Staging", "Production"]
                if environment.lower() == "staging":
                    deployment_workflows.extend(["Staging"])
                elif environment.lower() == "production":
                    deployment_workflows.extend(["Production"])

                active_runs = []

                for run in runs:
                    workflow_name = run.get("workflowName", "")
                    run_status = run.get("status", "")
                    event = run.get("event", "")

                    if event == "pull_request":
                        continue

                    is_deployment_workflow = any(
                        keyword.lower() in workflow_name.lower()
                        for keyword in deployment_workflows
                    )

                    if is_deployment_workflow and run_status in [
                        "in_progress",
                        "queued",
                    ]:
                        active_runs.append(run)
                        deployment_found = True

                        run_id = run["databaseId"]
                        logger.info(
                            f"\n🔎 Found active {environment} workflow: {workflow_name} (ID: {run_id})"
                        )

                        self.monitor_github_workflow_run(
                            repo_owner, repo_name, run_id, environment
                        )
                        return

                if not active_runs:
                    completed_runs = [
                        r
                        for r in runs
                        if r.get("status") == "completed"
                        and r.get("event") != "pull_request"
                    ]
                    if completed_runs:
                        latest_run = completed_runs[0]
                        conclusion = latest_run.get("conclusion")
                        workflow_name = latest_run.get("workflowName", "")

                        if any(
                            keyword.lower() in workflow_name.lower()
                            for keyword in deployment_workflows
                        ):
                            deployment_found = True
                            if conclusion == "success":
                                logger.info(
                                    f"✅ {environment} deployment already completed successfully"
                                )
                                return
                            else:
                                logger.error(
                                    f"❌ {environment} deployment failed with conclusion: {conclusion}"
                                )
                                raise Exception(
                                    f"GitHub Actions deployment failed: {conclusion}"
                                )

                    elapsed_seconds = time.time() - overall_start_time
                    if (
                        retry_with_recommit
                        and not recommit_triggered
                        and project_dir is not None
                        and elapsed_seconds > recommit_threshold_seconds
                    ):
                        logger.info(
                            f"⚠️ No deployment workflow found after {int(elapsed_seconds)}s, "
                            "attempting to re-trigger with file change commit..."
                        )
                        self.trigger_recommit(project_dir)
                        recommit_triggered = True
                        continue

                    logger.info("⏳ No active deployment workflows found, waiting...")
                    time.sleep(30)

            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to get workflow runs: {e}")
                time.sleep(30)

        if not deployment_found:
            raise Exception(
                f"No GitHub Actions {environment} deployment workflows found after waiting {max_wait_minutes} minutes"
                + (" (recommit was attempted)" if recommit_triggered else "")
            )

    def trigger_recommit(self, project_dir: Path) -> None:
        """Create a commit with file change to re-trigger GitHub Actions workflows."""
        logger.info("\n🔄 Creating commit with file change to re-trigger workflows...")

        try:
            trigger_file = project_dir / "app" / "_ci_trigger.py"
            with open(trigger_file, "w", encoding="utf-8") as f:
                f.write(f'"""CI trigger file - created at {time.time()}."""\n')

            run_command(["git", "add", "."], cwd=project_dir)
            run_command(
                ["git", "commit", "-m", "chore: trigger CI workflows"],
                cwd=project_dir,
            )
            run_command(
                ["git", "push", "origin", "main"],
                cwd=project_dir,
            )
            logger.info("✅ Commit pushed to re-trigger workflows")
            time.sleep(10)
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to create recommit: {e}")

    def monitor_github_workflow_run(
        self, repo_owner: str, repo_name: str, run_id: str, environment: str
    ) -> None:
        """Monitor a specific GitHub workflow run until completion"""
        logger.info(f"⏳ Monitoring GitHub Actions workflow run {run_id}...")

        while True:
            try:
                result = run_command(
                    [
                        "gh",
                        "run",
                        "view",
                        str(run_id),
                        "--repo",
                        f"{repo_owner}/{repo_name}",
                        "--json",
                        "status,conclusion",
                    ],
                    capture_output=True,
                    check=True,
                )

                run_info = json.loads(result.stdout)
                status = run_info.get("status")
                conclusion = run_info.get("conclusion")

                if status == "completed":
                    if conclusion == "success":
                        logger.info(f"✅ {environment} deployment completed successfully")
                        return
                    else:
                        logger.error(f"❌ {environment} deployment failed: {conclusion}")
                        run_command(
                            [
                                "gh",
                                "run",
                                "view",
                                str(run_id),
                                "--repo",
                                f"{repo_owner}/{repo_name}",
                                "--log-failed",
                            ],
                            check=False,
                        )
                        raise Exception(f"GitHub Actions workflow failed: {conclusion}")

                logger.debug(f"Workflow status: {status}")
                time.sleep(10)

            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to get workflow run status: {e}")
                time.sleep(10)

    def validate_completions_view(
        self,
        project: str,
        project_name: str,
    ) -> None:
        """Assert the BigQuery completions_view is healthy after deployment."""
        dataset = f"{project_name.replace('-', '_').lower()}_telemetry"
        view = f"{project}.{dataset}.completions_view"
        logger.info(f"\n🔍 Validating completions_view at {view}...")

        stats = self._query_completions_view(project, view)
        logger.info(f"✅ completions_view stats: {stats}")

        assert stats["row_count"] > 0, (
            f"completions_view at {view} returned no rows "
            "— telemetry never landed in BigQuery"
        )
        assert stats["null_conv_count"] == 0, (
            f"conversation_id should always be populated, "
            f"found {stats['null_conv_count']} NULL rows"
        )
        assert stats["input_count"] > 0 and stats["output_count"] > 0, (
            f"expected both input and output rows, got "
            f"input={stats['input_count']}, output={stats['output_count']}"
        )
        assert stats["echo_count"] == 0, (
            f"assistant messages echoed back as input should be filtered, "
            f"found {stats['echo_count']} rows"
        )
        assert stats["multi_hop_trace_count"] >= 1, (
            "expected at least one trace with ≥2 distinct assistant span_ids "
            "(tool call + final response). Either the weather query did not "
            "trigger a tool call, or the completions_view SQL is collapsing "
            "multi-hop traces (b/505507184)."
        )

    @backoff.on_exception(backoff.expo, Exception, max_tries=10, max_time=300)
    def _query_completions_view(self, project: str, view: str) -> dict:
        """Query completions_view with exponential backoff until rows appear."""
        from google.cloud import bigquery

        client = bigquery.Client(project=project)
        result = client.query(f"""
        SELECT
          COUNT(*) AS row_count,
          COUNTIF(conversation_id IS NULL) AS null_conv_count,
          COUNTIF(message_type = 'input') AS input_count,
          COUNTIF(message_type = 'output') AS output_count,
          COUNTIF(message_type = 'input' AND role = 'assistant') AS echo_count,
          (
            SELECT COUNT(*) FROM (
              SELECT trace
              FROM `{view}`
              WHERE role = 'assistant' AND message_type = 'output'
              GROUP BY trace
              HAVING COUNT(DISTINCT span_id) >= 2
            )
          ) AS multi_hop_trace_count
        FROM `{view}`
        """).result()
        row = next(iter(result))
        stats = {k: row[k] for k in row.keys()}
        if stats["row_count"] == 0:
            raise RuntimeError("completions_view returned 0 rows")
        if stats["multi_hop_trace_count"] == 0:
            raise RuntimeError(
                f"multi_hop_trace_count is 0 (telemetry may still be propagating, "
                f"current stats: {stats})"
            )
        return stats

    def cleanup_resources(
        self,
        new_project_dir: Path,
        project_name: str,
        cicd_project: str,
        region: str,
        deployment_target: str = "cloud_run",
        cicd_runner: str = "google_cloud_build",
    ) -> None:
        """Clean up all resources created during the test"""
        logger.info("\n🧹 Cleaning up resources...")

        try:
            for env_project in [
                os.environ.get("E2E_DEV_PROJECT"),
                os.environ.get("E2E_STAGING_PROJECT"),
                os.environ.get("E2E_PROD_PROJECT"),
            ]:
                if not env_project:
                    continue

                if deployment_target == "cloud_run":
                    logger.info(
                        f"Checking for Cloud Run service {project_name} in project {env_project}..."
                    )
                    try:
                        logger.info(f"Deleting Cloud Run service: {project_name}")
                        run_command(
                            [
                                "gcloud",
                                "run",
                                "services",
                                "delete",
                                project_name,
                                f"--project={env_project}",
                                f"--region={region}",
                                "--quiet",
                            ],
                            check=False,
                        )
                    except Exception as e:
                        logger.error(
                            f"Error cleaning up Cloud Run service {project_name}: {e}"
                        )
                elif deployment_target == "agent_runtime":
                    logger.info(
                        f"Checking for Agent Runtime service {project_name} in project {env_project}..."
                    )
                    try:
                        vertexai.init(project=env_project, location=region)

                        logger.info(
                            f"Listing Agent Runtime services with name: {project_name}"
                        )
                        engines = agent_engines.AgentEngine.list(
                            filter=f"display_name={project_name}"
                        )

                        for engine in engines:
                            logger.info(f"Deleting Agent Runtime: {engine.resource_name}")
                            agent_engines.delete(resource_name=engine.name)
                            logger.info(
                                f"Successfully deleted Agent Runtime: {engine.resource_name}"
                            )

                    except Exception as e:
                        logger.error(
                            f"Error cleaning up Agent Runtime service {project_name}: {e}"
                        )
                elif deployment_target == "gke":
                    # GKE deployments are managed via Terraform and will be
                    # cleaned up by terraform destroy (steps 5-6 below).
                    pass

            for env_project in [
                os.environ.get("E2E_DEV_PROJECT"),
                os.environ.get("E2E_STAGING_PROJECT"),
                os.environ.get("E2E_PROD_PROJECT"),
            ]:
                if not env_project:
                    continue

                logger.info(
                    f"Cleaning up specific BigQuery datasets in project {env_project}..."
                )
                try:
                    project_name_underscore = project_name.replace("-", "_").lower()
                    datasets_to_delete = [
                        f"{project_name_underscore}_feedback",
                        f"{project_name_underscore}_telemetry",
                    ]

                    for dataset_name in datasets_to_delete:
                        logger.info(f"Deleting BigQuery dataset: {dataset_name}")
                        run_command(
                            [
                                "bq",
                                "rm",
                                "-f",
                                "-r",
                                f"--project_id={env_project}",
                                dataset_name,
                            ],
                            check=False,
                        )
                except Exception as e:
                    logger.error(f"Error cleaning up BigQuery datasets: {e}")

            if cicd_runner == "google_cloud_build":
                logger.info(
                    f"Cleaning up Cloud Build repositories and connection in project {cicd_project}..."
                )
                try:
                    connection_name = f"git-{project_name}"

                    logger.info(f"Listing repositories for connection: {connection_name}")
                    repos_result = run_command(
                        [
                            "gcloud",
                            "builds",
                            "repositories",
                            "list",
                            f"--connection={connection_name}",
                            f"--project={cicd_project}",
                            f"--region={region}",
                            "--format=json",
                        ],
                        capture_output=True,
                        check=False,
                    )

                    if repos_result.returncode == 0 and repos_result.stdout:
                        try:
                            repos = json.loads(repos_result.stdout)
                            for repo in repos:
                                repo_name = repo.get("name", "").split("/")[-1]
                                if repo_name:
                                    logger.info(f"Deleting repository: {repo_name}")
                                    run_command(
                                        [
                                            "gcloud",
                                            "builds",
                                            "repositories",
                                            "delete",
                                            repo_name,
                                            f"--connection={connection_name}",
                                            f"--project={cicd_project}",
                                            f"--region={region}",
                                            "--quiet",
                                        ],
                                        check=False,
                                    )
                        except json.JSONDecodeError:
                            logger.error("Failed to parse repositories JSON output")

                    logger.info(f"Deleting Cloud Build connection: {connection_name}")
                    run_command(
                        [
                            "gcloud",
                            "builds",
                            "connections",
                            "delete",
                            connection_name,
                            f"--project={cicd_project}",
                            f"--region={region}",
                            "--quiet",
                        ],
                        check=False,
                    )
                except Exception as e:
                    logger.error(
                        f"Error cleaning up Cloud Build repositories and connection: {e}"
                    )

            logger.info(f"Deleting GitHub repository: {project_name}")
            try:
                run_command(["gh", "repo", "delete", project_name, "--yes"], check=False)
            except Exception as e:
                logger.error(f"Error deleting GitHub repository: {e}")

            logger.info("Destroying single-project terraform resources...")
            dev_tf_dir = new_project_dir / "deployment" / "terraform" / "single-project"
            if dev_tf_dir.exists():
                try:
                    run_command(
                        [
                            "terraform",
                            "destroy",
                            "-auto-approve",
                            "-var-file=vars/env.tfvars",
                        ],
                        cwd=dev_tf_dir,
                        check=False,
                    )
                except Exception as e:
                    logger.error(
                        f"Error destroying single-project terraform resources: {e}"
                    )

            logger.info("Destroying CI/CD terraform resources...")
            prod_tf_dir = new_project_dir / "deployment" / "terraform" / "cicd"
            if prod_tf_dir.exists():
                try:
                    run_command(
                        [
                            "terraform",
                            "destroy",
                            "-auto-approve",
                            "-var-file=vars/env.tfvars",
                        ],
                        cwd=prod_tf_dir,
                        check=False,
                    )
                except Exception as e:
                    logger.error(f"Error destroying CI/CD terraform resources: {e}")

        except Exception as e:
            logger.error(f"Error during cleanup: {e}")

    def get_project_root(self) -> Path:
        """Get the project root directory"""
        return Path.cwd()

    def detect_cicd_runner(self, extra_params: str, project_dir: Path) -> str:
        """Detect CICD runner type from extra_params and project structure"""
        if "--cicd-runner" in extra_params and "github_actions" in extra_params:
            return "github_actions"

        tf_dir = project_dir / "deployment" / "terraform" / "cicd"
        if (tf_dir / "wif.tf").exists():
            return "github_actions"

        return "google_cloud_build"

    def update_datastore_name(self, project_root: Path, project_name: str) -> None:
        """Update datastore name in dev and prod/staging env.tfvars"""
        dev_vars_path = (
            project_root
            / "deployment"
            / "terraform"
            / "single-project"
            / "vars"
            / "env.tfvars"
        )
        if dev_vars_path.exists():
            with open(dev_vars_path, encoding="utf-8") as f:
                content = f.read()

            modified_content = content.replace("sample-datastore", project_name)
            modified_content = modified_content.replace(
                "sample-search-engine", project_name
            )

            with open(dev_vars_path, "w", encoding="utf-8") as f:
                f.write(modified_content)

            logger.info("✅ Updated datastore name in dev env.tfvars")

        prod_vars_path = (
            project_root / "deployment" / "terraform" / "cicd" / "vars" / "env.tfvars"
        )
        if prod_vars_path.exists():
            with open(prod_vars_path, encoding="utf-8") as f:
                content = f.read()

            modified_content = content.replace("sample-datastore", project_name)
            modified_content = modified_content.replace(
                "sample-search-engine", project_name
            )

            with open(prod_vars_path, "w", encoding="utf-8") as f:
                f.write(modified_content)

            logger.info("✅ Updated datastore name in prod/staging env.tfvars")

    def get_service_url(
        self,
        project_dir: Path,
        project_name: str,
        region: str,
        deployment_target: str,
    ) -> str | None:
        """Resolve the service URL for a deployed agent.

        Returns an HTTP URL suitable for ``agents-cli run --url``,
        or ``None`` if the URL cannot be resolved (e.g. GKE internal
        services that require port-forwarding).
        """
        prod_project = os.environ.get("E2E_PROD_PROJECT", "")

        if deployment_target == "agent_runtime":
            # Query the API directly — the local deployment_metadata.json
            # is never updated by CI/CD (the deploy runs in Cloud Build).
            client = vertexai.Client(project=prod_project, location=region)
            matching = [
                agent
                for agent in client.agent_engines.list()
                if agent.api_resource.display_name == project_name
            ]
            if not matching:
                logger.warning(
                    f"No Agent Runtime found with display_name={project_name} "
                    f"in {prod_project}/{region}, skipping run check"
                )
                return None
            engine_id = matching[0].api_resource.name
            url = f"https://{region}-aiplatform.googleapis.com/v1/{engine_id}"
            logger.info(f"Resolved Agent Runtime URL: {url}")
            return url

        if deployment_target == "cloud_run":
            result = run_command(
                [
                    "gcloud",
                    "run",
                    "services",
                    "describe",
                    project_name,
                    f"--project={prod_project}",
                    f"--region={region}",
                    "--format=value(status.url)",
                ],
                capture_output=True,
                cwd=project_dir,
            )
            url = result.stdout.strip()
            logger.info(f"Resolved Cloud Run URL: {url}")
            return url

        if deployment_target == "gke":
            # GKE services are internal by default and require
            # port-forwarding.  Skip the run --url check for GKE.
            logger.info("GKE services are internal — skipping run --url check")
            return None

        logger.warning(f"Unsupported deployment target for run: {deployment_target}")
        return None

    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize(
        "config",
        get_test_matrix(),
    )
    def test_deployment_pipeline(
        self, config: CICDTestConfig, request: pytest.FixtureRequest
    ) -> None:
        """Test full deployment pipeline using CLI and CICD setup"""
        if (
            request.session.testsfailed
            and request.node.get_closest_marker("flaky") is None
        ):
            pytest.skip("Skipping test: Previous test failed in the session")

        if config.agent == "agentic_rag":
            region = "europe-west4"
        else:
            region = DEFAULT_REGION
        github_pat = os.environ.get("GITHUB_PAT")
        github_app_installation_id = os.environ.get("GITHUB_APP_INSTALLATION_ID")

        if not github_pat or not github_app_installation_id:
            pytest.skip(
                "Skipping test: GITHUB_PAT and GITHUB_APP_INSTALLATION_ID environment variables are required"
            )

        # Unique suffix generated by the workflow; fall back to random for
        # local runs.
        run_suffix = os.environ.get("E2E_RUN_SUFFIX") or os.urandom(4).hex()
        combo_str = f"{config.agent}-{config.deployment_target}-{config.extra_params}"
        combo_hash = hashlib.sha1(combo_str.encode("utf-8")).hexdigest()[:8]
        unique_id = f"{combo_hash}-{run_suffix}"
        logger.info(
            f"\n🚀 Starting E2E deployment test for {config.agent} + {config.deployment_target} with ID: {unique_id}"
        )

        dev_project = None
        staging_project = None
        prod_project = None
        cicd_project = None
        test_succeeded = False
        actual_cicd_runner = None

        try:
            dev_project, staging_project, prod_project, cicd_project = (
                self.setup_projects(config)
            )

            project_root = self.get_project_root()

            logger.info("\n🏗️ Creating project using CLI...")
            project_name = f"test-{unique_id}"
            new_project_dir = project_root / "target" / project_name

            # Remove stale project directory from a previous retry so
            # agents-cli create can recreate it from scratch.
            if new_project_dir.exists():
                logger.info(
                    f"🗑️ Removing stale project directory from previous attempt: {new_project_dir}"
                )
                shutil.rmtree(new_project_dir)

            if config.use_enhance:
                # Create as prototype, then enhance with deployment target
                run_command(
                    [
                        "agents-cli",
                        "create",
                        project_name,
                        "--prototype",
                        "--output-dir",
                        "target",
                        "--auto-approve",
                        "--skip-checks",
                    ],
                    cwd=project_root,
                )

                enhance_cmd = [
                    "agents-cli",
                    "scaffold",
                    "enhance",
                    ".",
                    "--base-template",
                    config.agent,
                    "--deployment-target",
                    config.deployment_target,
                    "--region",
                    region,
                    "--auto-approve",
                    "--skip-checks",
                ]

                if hasattr(config, "extra_params") and config.extra_params:
                    enhance_cmd.extend(config.extra_params.split(","))

                if "--cicd-runner" not in config.extra_params:
                    enhance_cmd.extend(["--cicd-runner", "google_cloud_build"])

                if config.deployment_target in ("cloud_run", "gke"):
                    has_session_type = (
                        hasattr(config, "extra_params")
                        and config.extra_params
                        and "--session-type" in config.extra_params
                    )
                    if not has_session_type:
                        enhance_cmd.extend(["--session-type", "in_memory"])

                run_command(enhance_cmd, cwd=new_project_dir)

                run_command(["agents-cli", "install"], cwd=new_project_dir)
            else:
                cmd = [
                    "agents-cli",
                    "create",
                    project_name,
                    "--agent",
                    config.agent,
                    "--deployment-target",
                    config.deployment_target,
                    "--output-dir",
                    "target",
                    "--auto-approve",
                    "--region",
                    region,
                    "--skip-checks",
                ]

                if hasattr(config, "extra_params") and config.extra_params:
                    extra_params = config.extra_params.split(",")
                    cmd.extend(extra_params)

                if "--cicd-runner" not in config.extra_params:
                    cmd.extend(["--cicd-runner", "google_cloud_build"])

                if config.deployment_target in ("cloud_run", "gke"):
                    has_session_type = False
                    if hasattr(config, "extra_params") and config.extra_params:
                        has_session_type = "--session-type" in config.extra_params

                    if not has_session_type:
                        cmd.extend(["--session-type", "in_memory"])

                run_command(
                    cmd,
                    cwd=project_root,
                )
            self.update_datastore_name(new_project_dir, unique_id)

            actual_cicd_runner = self.detect_cicd_runner(
                config.extra_params, new_project_dir
            )
            logger.info(f"Detected CICD runner: {actual_cicd_runner}")

            logger.info("\n🔧 Setting up CICD...")
            try:
                result = run_command(
                    ["gh", "api", "user", "--jq", ".login"],
                    capture_output=True,
                    check=True,
                    cwd=new_project_dir,
                )
                github_username = result.stdout.strip()
                logger.info(f"Using GitHub username: {github_username}")
            except subprocess.CalledProcessError:
                logger.error("Failed to fetch GitHub username. Using empty string.")
                github_username = ""
            try:
                # Pre-delete any leftover GitHub repo from a previous
                # attempt so we always start `agents-cli infra cicd`
                # with a consistent `--create=true` and never trigger
                # terraform's `create_repository: true → false` flip
                # (which destroys the repo mid-run, causing the later
                # `git push` to fail with "Repository not found").
                gh_repo_check = run_command(
                    [
                        "gh",
                        "repo",
                        "view",
                        f"{github_username}/{project_name}",
                    ],
                    capture_output=True,
                    check=False,
                )
                if gh_repo_check.returncode == 0:
                    logger.info(
                        f"🗑️ Deleting leftover GitHub repo "
                        f"{github_username}/{project_name} from previous attempt"
                    )
                    run_command(
                        [
                            "gh",
                            "repo",
                            "delete",
                            f"{github_username}/{project_name}",
                            "--yes",
                        ],
                        capture_output=True,
                        check=False,
                    )

                setup_cmd = [
                    "agents-cli",
                    "infra",
                    "cicd",
                    "--apply",
                    "--staging-project",
                    staging_project,
                    "--prod-project",
                    prod_project,
                    "--cicd-project",
                    cicd_project,
                    "--region",
                    region,
                    "--repository-name",
                    project_name,
                    "--repository-owner",
                    github_username,
                    "--create",
                ]

                if actual_cicd_runner == "google_cloud_build":
                    setup_cmd.extend(
                        [
                            "--host-connection-name",
                            f"git-{project_name}",
                            "--github-pat",
                            github_pat,
                            "--github-app-installation-id",
                            github_app_installation_id,
                        ]
                    )

                if os.environ.get("E2E_INCLUDE_DEV_INFRA") and dev_project:
                    setup_cmd.extend(["--dev-project", dev_project])

                run_command(
                    setup_cmd,
                    capture_output=False,
                    cwd=new_project_dir,
                )
            except subprocess.CalledProcessError as e:
                logger.error("\n❌ CICD setup failed!")
                logger.error(f"Exit code: {e.returncode}")
                logger.error(f"Error output:\n{e.stderr}")
                logger.error(f"Standard output:\n{e.output}")
                raise

            if actual_cicd_runner == "google_cloud_build":
                _wait_for_cb_repo_visibility(
                    project=cicd_project,
                    region=region,
                    connection_name=f"git-{project_name}",
                    repo_name=project_name,
                )

            logger.info(
                "⏳ Waiting 60s for GitHub App permissions to propagate on "
                "GitHub's backend..."
            )
            time.sleep(60)

            logger.info("\n🔄 Setting up git remote with authentication...")
            github_repo_url = f"https://{github_username}:{github_pat}@github.com/{github_username}/{project_name}.git"

            if not (new_project_dir / ".git").exists():
                run_command(["git", "init"], cwd=new_project_dir)

            try:
                run_command(
                    ["git", "remote", "remove", "origin"],
                    cwd=new_project_dir,
                    check=False,
                )
            except subprocess.CalledProcessError:
                pass

            run_command(
                ["git", "remote", "add", "origin", github_repo_url], cwd=new_project_dir
            )

            logger.info(
                f"Remote set to: https://{github_username}@github.com/{github_username}/{project_name}.git"
            )

            logger.info("\n📝 Creating example commits to showcase CI/CD...")

            run_command(
                ["git", "config", "user.email", "test@example.com"], cwd=new_project_dir
            )
            run_command(["git", "config", "user.name", "Test User"], cwd=new_project_dir)

            # Reset git state for idempotent retries: ensure we're on main
            # and the feature branch doesn't exist from a previous attempt.
            run_command(
                ["git", "checkout", "-B", "main"], cwd=new_project_dir, check=False
            )
            run_command(
                ["git", "branch", "-D", "feature/example-change"],
                cwd=new_project_dir,
                check=False,
            )

            app_dir = new_project_dir / "app"
            app_dir.mkdir(exist_ok=True)
            dummy_file = app_dir / "dummy.py"
            with open(dummy_file, "w", encoding="utf-8") as f:
                f.write(
                    '"""Example file to demonstrate CI/CD workflows."""\n\ndef dummy_function():\n    """Just a dummy function."""\n    return True'
                )

            run_command(["git", "add", "."], cwd=new_project_dir)
            run_command(
                ["git", "commit", "-m", "Initial commit", "--allow-empty"],
                cwd=new_project_dir,
            )
            run_command(
                ["git", "push", "-u", "origin", "main", "--force"], cwd=new_project_dir
            )

            if actual_cicd_runner == "github_actions":
                logger.info(
                    "\n🔄 Making second commit to main to trigger staging deployment..."
                )
                with open(dummy_file, "a", encoding="utf-8") as f:
                    f.write("\n\n# Change to trigger staging workflow")

                run_command(["git", "add", "."], cwd=new_project_dir)
                run_command(
                    ["git", "commit", "-m", "feat: trigger staging deployment"],
                    cwd=new_project_dir,
                )
                run_command(["git", "push", "origin", "main"], cwd=new_project_dir)

            logger.info("\n🔄 Creating feature branch for PR workflow...")
            run_command(
                ["git", "checkout", "-b", "feature/example-change"], cwd=new_project_dir
            )

            with open(dummy_file, "a", encoding="utf-8") as f:
                f.write("\n\n# Small change for PR")

            run_command(["git", "add", "."], cwd=new_project_dir)
            run_command(
                ["git", "commit", "-m", "feat: add dummy file"], cwd=new_project_dir
            )
            run_command(
                ["git", "push", "origin", "feature/example-change"], cwd=new_project_dir
            )

            time.sleep(5)

            pr_output = run_command(
                [
                    "gh",
                    "pr",
                    "create",
                    "--title",
                    "feat: Add dummy file",
                    "--body",
                    "Example PR to demonstrate CI workflow",
                    "--head",
                    "feature/example-change",
                ],
                cwd=new_project_dir,
                capture_output=True,
            )

            logger.info(f"\n🔍 Created PR: {pr_output.stdout}")

            time.sleep(5)

            if actual_cicd_runner == "google_cloud_build":
                self.monitor_cb_deployment(
                    project_id=cicd_project,
                    region=region,
                    environment="staging",
                    repo_owner=github_username,
                    repo_name=project_name,
                )
                time.sleep(5)
                self.monitor_cb_deployment(
                    project_id=cicd_project,
                    region=region,
                    environment="production",
                    repo_owner=github_username,
                    repo_name=project_name,
                )
            elif actual_cicd_runner == "github_actions":
                self.monitor_github_actions_deployment(
                    repo_owner=github_username,
                    repo_name=project_name,
                    environment="staging",
                    project_dir=new_project_dir,
                )
                time.sleep(5)
                self.monitor_github_actions_deployment(
                    repo_owner=github_username,
                    repo_name=project_name,
                    environment="production",
                    retry_with_recommit=False,
                )

            # Verify the deployed agent responds via the CLI run command.
            logger.info("\n🧪 Running deployed agent via CLI run...")
            service_url = self.get_service_url(
                new_project_dir,
                project_name,
                region,
                config.deployment_target,
            )
            if not service_url:
                pytest.skip("No reachable service URL for run --url verification")

            # Pick the right --mode: A2A agents use "a2a",
            # non-A2A agents use "adk". Agent Runtime URL
            # detection is handled automatically within each mode.
            run_mode = "a2a" if config.agent == "adk_a2a" else "adk"
            base_args = ["--url", service_url, "--mode", run_mode]

            # 1) Basic query (retry with backoff for cold-start resilience)
            result = _run_query_with_retry(
                new_project_dir,
                "What can you help me with?",
                extra_args=base_args,
            )
            assert result.returncode == 0, (
                f"Remote run failed (rc={result.returncode}):\n{result.stderr}"
            )

            # 2) Session continuity — extract session ID, then
            #    send a follow-up in the same session.
            session_match = re.search(r"Session:\s+(\S+)", result.stdout)
            if session_match:
                sid = session_match.group(1)
                logger.info(f"Session ID: {sid}")
                result2 = _run_query_with_retry(
                    new_project_dir,
                    "What did I just ask you?",
                    extra_args=[*base_args, "--session-id", sid],
                )
                assert result2.returncode == 0, (
                    f"Session query failed (rc={result2.returncode}):\n{result2.stderr}"
                )
            else:
                logger.warning(
                    "No session ID in output — skipping session continuity check"
                )

            # 3) Multimodal — attach a small text file.
            with tempfile.NamedTemporaryFile(
                suffix=".txt", delete=False, mode="w", encoding="utf-8"
            ) as f:
                f.write("The secret word is: pineapple")
                tmp_path = f.name
            try:
                result3 = _run_query_with_retry(
                    new_project_dir,
                    "What is the secret word in the attached file?",
                    extra_args=[*base_args, "--file", tmp_path],
                )
                assert result3.returncode == 0, (
                    f"Multimodal query failed (rc={result3.returncode}):\n"
                    f"{result3.stderr}"
                )
            finally:
                os.unlink(tmp_path)

            # 4) Validate the BigQuery completions_view end-to-end on
            # adk + cloud_run / agent_runtime combos. Send a query that
            # reliably triggers a tool call (multi-hop trace), then assert
            # the view exposes both hops (b/505507184).
            if config.agent == "adk" and config.deployment_target in (
                "cloud_run",
                "agent_runtime",
            ):
                tool_call_result = _run_query_with_retry(
                    new_project_dir,
                    "What is the weather in San Francisco?",
                    extra_args=base_args,
                )
                assert tool_call_result.returncode == 0, (
                    f"Tool-triggering query failed (rc={tool_call_result.returncode}):\n"
                    f"{tool_call_result.stderr}"
                )
                self.validate_completions_view(
                    project=os.environ["E2E_PROD_PROJECT"],
                    project_name=project_name,
                )

            test_succeeded = True
            logger.info("\n✅ E2E deployment test completed successfully!")
        except Exception as e:
            logger.error(f"\n❌ Test failed with error: {e}")
            logger.error("See above logs for detailed error information")
            pytest.fail(f"E2E deployment test failed {e}")

        finally:
            logger.info(f"Project Directory: {new_project_dir}")
            logger.info(f"GitHub Repository: {project_name}")

            # Only cleanup on the last retry attempt or on success —
            # retries reuse resources (SHA-based project names are idempotent).
            execution_count = getattr(request.node, "execution_count", 1)
            reruns = request.node.get_closest_marker("flaky")
            max_reruns = reruns.kwargs.get("reruns", 0) if reruns else 0
            is_last_attempt = test_succeeded or execution_count > max_reruns

            if is_last_attempt:
                try:
                    self.cleanup_resources(
                        new_project_dir,
                        project_name,
                        str(cicd_project),
                        region,
                        config.deployment_target,
                        actual_cicd_runner,
                    )
                except Exception as e:
                    logger.error(f"Error during cleanup: {e}")
            else:
                logger.info(
                    f"Skipping cleanup (attempt {execution_count}/{max_reruns + 1}) "
                    "— retries will reuse existing resources"
                )
