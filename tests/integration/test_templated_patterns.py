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

import os
import pathlib
import shutil
import uuid

import pytest
from rich.console import Console

from tests.integration.utils import run_command
from tests.utils.get_agents import get_test_combinations_to_run

console = Console()
TARGET_DIR = "target"

# Language runtime requirements for each agent type
AGENT_RUNTIME_REQUIREMENTS: dict[str, tuple[str, str]] = {
    # agent_suffix: (command_to_check, display_name)
    "_go": ("go", "Go"),
    "_java": ("mvn", "Maven"),
    "_ts": ("node", "Node.js"),
}


def check_runtime_available(agent: str) -> tuple[bool, str]:
    """Check if the required runtime for an agent is available.

    Returns:
        Tuple of (is_available, skip_reason)
    """
    for suffix, (command, display_name) in AGENT_RUNTIME_REQUIREMENTS.items():
        if agent.endswith(suffix):
            if shutil.which(command) is None:
                return False, f"{display_name} ({command}) not installed"
    return True, ""


def _get_essential_files(
    project_path: pathlib.Path, extra_params: list[str] | None
) -> list[str]:
    """Determine essential files that should exist based on the generated project language.

    Args:
        project_path: Path to the templated project
        extra_params: Any extra CLI parameters used during templating

    Returns:
        List of relative file paths that are essential to the project
    """
    # Determine agent directory from extra_params for TS and Python
    agent_directory = "app"  # default
    if extra_params:
        for i, param in enumerate(extra_params):
            if param in ["-dir", "--agent-directory"] and i + 1 < len(extra_params):
                agent_directory = extra_params[i + 1]
                break

    if (project_path / "go.mod").exists():
        # Go
        return ["go.mod", "main.go", "agent/agent.go"]
    elif (project_path / "pom.xml").exists():
        # Java
        java_src = project_path / "src" / "main" / "java"
        java_packages = list(java_src.iterdir()) if java_src.exists() else []
        if java_packages:
            package_dir = java_packages[0].name
            return [
                "pom.xml",
                f"src/main/java/{package_dir}/Main.java",
                f"src/main/java/{package_dir}/Agent.java",
            ]
        return ["pom.xml"]
    elif (project_path / "package.json").exists() and not (
        project_path / "pyproject.toml"
    ).exists():
        # TypeScript
        return [
            "package.json",
            "tsconfig.json",
            f"{agent_directory}/agent.ts",
        ]
    else:
        # Python
        return [
            "pyproject.toml",
            f"{agent_directory}/agent.py",
        ]


def _run_agent_test(
    agent: str, deployment_target: str, extra_params: list[str] | None = None
) -> None:
    """Common test logic for both deployment targets"""
    # Generate a shorter project name to avoid exceeding character limits
    unique_id = uuid.uuid4().hex[:8]
    project_name = f"{agent[:8]}-{deployment_target[:5]}-{unique_id}".replace("_", "-")
    project_path = pathlib.Path(TARGET_DIR) / project_name
    region = "europe-west4"
    try:
        # Create target directory if it doesn't exist
        os.makedirs(TARGET_DIR, exist_ok=True)

        # Template the project
        cmd = [
            "python",
            "-m",
            "google.agents.cli.main",
            "create",
            project_name,
            "--agent",
            agent,
            "--deployment-target",
            deployment_target,
            "--region",
            region,
            "--auto-approve",
            "--skip-checks",
        ]

        # Add any extra parameters
        if extra_params:
            cmd.extend(extra_params)

        run_command(
            cmd,
            pathlib.Path(TARGET_DIR),
            "Templating project",
        )

        # Verify essential files are present
        essential_files = _get_essential_files(project_path, extra_params)

        for file in essential_files:
            assert (project_path / file).exists(), f"Missing file: {file}"

        # Set environment variable for integration tests
        env = os.environ.copy()
        env["INTEGRATION_TEST"] = "TRUE"

        # Install dependencies and run tests via CLI. --locked fails fast if the
        # generated uv.lock drifts from the generated pyproject.toml, so template
        # lockfile mismatches surface here instead of only in the e2e tests.
        run_command(
            ["python", "-m", "google.agents.cli.main", "install", "--locked"],
            project_path,
            "Installing dependencies",
            stream_output=False,
        )

        # Check if Google Cloud credentials are available before running integration tests
        has_credentials = False
        try:
            import google.auth

            _, project_id = google.auth.default()
            has_credentials = project_id is not None
        except Exception:
            pass

        test_dirs = ["tests/unit"]
        if has_credentials:
            test_dirs.append("tests/integration")
        else:
            console.print(
                "[bold yellow]Warning:[/] No GCP credentials found. Skipping generated integration tests."
            )

        run_command(
            ["uv", "run", "pytest", *test_dirs],
            project_path,
            "Running tests",
            env=env,
        )

    except Exception as e:
        console.print(f"[bold red]Error:[/] {e!s}")
        raise


@pytest.mark.parametrize(
    "agent,deployment_target,extra_params",
    get_test_combinations_to_run(),
    # Edit here to manually force a specific combination e.g [("custom_a2a", "agent_runtime", None)]
)
def test_agent_deployment(
    agent: str, deployment_target: str, extra_params: list[str] | None
) -> None:
    """Test agent templates with different deployment targets"""
    # Check if required runtime is available
    runtime_available, skip_reason = check_runtime_available(agent)
    if not runtime_available:
        pytest.skip(skip_reason)

    console.print(f"[bold cyan]Testing combination:[/] {agent}, {deployment_target}")
    _run_agent_test(agent, deployment_target, extra_params)
