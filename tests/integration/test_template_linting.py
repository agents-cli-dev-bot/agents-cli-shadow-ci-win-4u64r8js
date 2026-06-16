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
import sys
import uuid

# Ensure project root is on sys.path so `tests.*` imports work when run directly
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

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
                return (
                    False,
                    f"{display_name} not installed, skipping {agent}",
                )
    return True, ""


CICD_RUNNERS = ["github_actions", "google_cloud_build"]


def _run_terraform_validate(project_path: pathlib.Path, deployment_target: str) -> None:
    """Run terraform validate on scaffolded terraform configurations.

    Enhances the project with each supported cicd-runner and validates the
    resulting terraform layouts. The single-project layout doesn't depend on
    the runner, so it's only validated once. Only runs in CI.
    """
    if not os.environ.get("CI"):
        console.print("\n[bold yellow]Skipping:[/] terraform validate (CI only)")
        return

    if deployment_target == "none":
        console.print(
            "\n[bold yellow]Skipping:[/] terraform validate (deployment_target=none)"
        )
        return

    terraform_base = project_path / "deployment" / "terraform"
    single_project_validated = False

    for cicd_runner in CICD_RUNNERS:
        # Remove stale terraform files from a previous runner iteration so
        # runner-specific files (e.g. wif.tf, github.tf, build_triggers.tf)
        # don't leak across runners and break validation.
        cicd_dir = terraform_base / "cicd"
        if cicd_dir.exists():
            shutil.rmtree(cicd_dir)

        run_command(
            [
                "python",
                "-m",
                "google.agents.cli.main",
                "scaffold",
                "enhance",
                "--cicd-runner",
                cicd_runner,
                "--auto-approve",
                "--skip-checks",
            ],
            project_path,
            f"Enhancing with {cicd_runner}",
        )

        # single-project terraform doesn't depend on the runner — validate once.
        layouts = ["cicd"] if single_project_validated else ["single-project", "cicd"]
        for layout in layouts:
            terraform_dir = terraform_base / layout
            if not terraform_dir.exists():
                continue

            run_command(
                ["terraform", "init", "-backend=false"],
                terraform_dir,
                f"Terraform init ({layout}, {cicd_runner})",
            )
            run_command(
                ["terraform", "validate"],
                terraform_dir,
                f"Terraform validate ({layout}, {cicd_runner})",
            )
            if layout == "single-project":
                single_project_validated = True


def _run_template_linting(
    agent: str, deployment_target: str, extra_params: list[str] | None = None
) -> None:
    """Run linting for a specific agent template"""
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
            f"Templating {agent} project with {deployment_target}",
        )

        # Install dependencies and run linting via CLI
        run_command(
            [
                "python",
                "-m",
                "google.agents.cli.main",
                "lint",
                "--skip-codespell",
                "--skip-ty",
            ],
            project_path,
            "Running lint",
        )

        # Run terraform validate on both terraform layouts
        _run_terraform_validate(project_path, deployment_target)

    except Exception as e:
        console.print(f"[bold red]Error:[/] {e!s}")
        raise


def test_all_templates() -> None:
    """Test linting for all template combinations"""
    combinations = get_test_combinations_to_run()

    for agent, deployment_target, extra_params in combinations:
        # Check if required runtime is available
        runtime_available, skip_reason = check_runtime_available(agent)
        if not runtime_available:
            console.print(f"\n[bold yellow]Skipping:[/] {skip_reason}")
            continue

        console.print(f"\n[bold cyan]Testing {agent} with {deployment_target}[/]")
        _run_template_linting(agent, deployment_target, extra_params)


if __name__ == "__main__":
    test_all_templates()
