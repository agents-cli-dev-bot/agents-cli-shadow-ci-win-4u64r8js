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
import sys
from unittest.mock import patch

import click
import pytest
from pyfakefs.fake_filesystem_unittest import Patcher

from google.agents.cli.main import main

# isort: split
# Eagerly import all lazy-loaded CLI commands and project modules.
# Because conftest.py disables pyfakefs dynamic patching (use_dynamic_patch=False)
# to keep mocks stable, any module lazy-loaded during a test will bypass the fake
# filesystem. Importing them here ensures they are in sys.modules and successfully
# patched before any test runs.
import google.agents.cli._project  # noqa: F401
import google.agents.cli.auth  # noqa: F401
import google.agents.cli.data.cmd_data_ingestion  # noqa: F401
import google.agents.cli.deploy.cmd_deploy  # noqa: F401
import google.agents.cli.dev.cmd_install  # noqa: F401
import google.agents.cli.dev.cmd_lint  # noqa: F401
import google.agents.cli.dev.cmd_playground  # noqa: F401
import google.agents.cli.eval.cmd_analyze  # noqa: F401
import google.agents.cli.eval.cmd_compare  # noqa: F401
import google.agents.cli.eval.cmd_dataset  # noqa: F401
import google.agents.cli.eval.cmd_eval_group  # noqa: F401
import google.agents.cli.eval.cmd_grade  # noqa: F401
import google.agents.cli.eval.cmd_metric  # noqa: F401
import google.agents.cli.eval.cmd_optimize  # noqa: F401
import google.agents.cli.eval.cmd_submit  # noqa: F401
import google.agents.cli.info.cmd_info  # noqa: F401
import google.agents.cli.infra.cmd_datastore  # noqa: F401
import google.agents.cli.infra.cmd_infra  # noqa: F401
import google.agents.cli.infra.cmd_infra_single_project  # noqa: F401
import google.agents.cli.publish.cmd_publish  # noqa: F401
import google.agents.cli.run.cmd_run  # noqa: F401
import google.agents.cli.setup.cmd_setup  # noqa: F401
import google.agents.cli.setup.cmd_update  # noqa: F401


@pytest.fixture(autouse=True)
def configure_pyfakefs(request):
    """Configure pyfakefs to allow access to site-packages.

    Why this is needed:
    When a unit test uses pyfakefs (via the 'fs' fixture), all filesystem access
    is intercepted and redirected to an in-memory fake filesystem. However, our
    CLI uses lazy imports extensively (importing packages only when a command is
    run).

    If a test triggers a lazy import of a module that has not been cached in
    sys.modules yet (e.g. rich, yaml, click), Python's import system will attempt
    to read the source files from the virtual environment's site-packages on disk.
    If pyfakefs is active and site-packages is not mapped, these imports will
    fail with ModuleNotFoundError because the fake filesystem is empty.

    This fixture dynamically maps the site-packages directories (and the virtual
    environment directories) into the fake filesystem as read-only, ensuring
    lazy imports continue to work seamlessly during fake-fs tests.
    """
    if "fs" in request.fixturenames:
        fs = request.getfixturevalue("fs")
        # Allow access to all site-packages found in sys.path
        # This is more robust than site.getsitepackages()
        for path in sys.path:
            if "site-packages" in path and os.path.exists(path):
                fs.add_real_directory(path, read_only=True)

        # Also allow access to the .venv directory if we're in one
        import site

        search_paths = site.getsitepackages()
        if site.getusersitepackages():
            search_paths.append(site.getusersitepackages())

        for path in search_paths:
            if os.path.exists(path):
                try:
                    fs.add_real_directory(path, read_only=True)
                except Exception:
                    pass


@pytest.fixture(autouse=True)
def clear_click_commands():
    """Clear Click subcommands cache to prevent state leak across tests.

    Because subcommands are loaded lazily (via LazyGroup), the first test that
    invokes a subcommand (e.g., --help) imports the module and caches the Click
    Command instance in the global main.commands dictionary.

    Subsequent tests that apply patches (e.g., mock.patch) on the command's
    module will re-import the module and patch the new instance in sys.modules.
    However, Click's runner will still reuse the cached Command object which retains a
    strong reference to the old/unmocked module globals dictionary.

    Clearing the main.commands cache at the start of each test forces Click to
    resolve subcommands fresh, ensuring that newly mocked modules are correctly
    looked up and used.
    """
    from google.agents.cli._click import LazyGroup

    def _clear_recursive(group):
        for cmd in list(group.commands.values()):
            if isinstance(cmd, click.Group):
                _clear_recursive(cmd)
        if isinstance(group, LazyGroup):
            group.commands.clear()

    _clear_recursive(main)


@pytest.fixture(autouse=True)
def mock_preflight_checks():
    """Globally mock preflight checks to prevent system interference.

    This is needed because require_tool('uv'), display_update_message(),
    and check_skills_version() are now global preflight checks in main.py.
    """
    with (
        patch(
            "google.agents.cli._tools.require_tool",
            side_effect=lambda name, *args, **kwargs: name,
        ),
        patch("google.agents.cli.scaffold.utils.version.display_update_message"),
        patch("google.agents.cli._skills_check.check_skills_version"),
    ):
        yield


@pytest.fixture(autouse=True)
def block_network():
    """Global fixture to block all network calls during unit tests.

    Allows localhost (127.0.0.1) for tests that use local servers.
    Any attempt to connect elsewhere will raise a RuntimeError.
    """

    def guarded_connect(address):
        host = address[0]
        if host not in ("localhost", "127.0.0.1", "::1"):
            raise RuntimeError(
                f"Real network call to {host} blocked in unit tests. "
                "Please mock the network interaction."
            )
        return None

    with patch("socket.socket.connect", side_effect=guarded_connect):
        yield


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    """Ensure a consistent, platform-independent environment for tests.

    Uses pytest's monkeypatch to set environment variables for the duration of
    each test, ensuring they are automatically reverted afterward.

    Why these variables are set:
    - GOOGLE_CLOUD_PROJECT="test-project": Mask real GCP project to avoid accidental real cloud calls.
    - GOOGLE_CLOUD_LOCATION="us-central1": Mask real GCP location.
    - TERM="dumb" / NO_COLOR="1": Disable Rich colored and styled console output.
      Colored output contains ANSI escape codes (e.g., \x1b[31m) which vary by
      platform and make output text assertions (e.g., checking if an error message
      is printed) highly brittle and prone to cross-platform failures.
    """
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setenv("NO_COLOR", "1")


@pytest.fixture(autouse=True)
def detect_unpatched_lazy_imports(request):
    """Ensure no project modules are lazy-imported during pyfakefs tests.

    Because pyfakefs is configured with use_dynamic_patch=False, any module
    imported during a test (lazy-loaded) will bypass pyfakefs patching and
    access the real filesystem.

    This fixture detects such imports and fails the test with a clear fix.
    """
    if "fs" not in request.fixturenames:
        yield
        return

    initial_modules = set(sys.modules.keys())

    yield

    post_modules = set(sys.modules.keys())
    newly_imported = post_modules - initial_modules

    lazy_project_modules = [
        mod for mod in newly_imported if mod.startswith("google.agents.cli")
    ]

    if lazy_project_modules:
        pytest.fail(
            f"\n❌ [CRITICAL] Pyfakefs Isolation Leak Detected!\n"
            f"The following project modules were lazy-imported during the test '{request.node.name}':\n"
            f"  {', '.join(sorted(lazy_project_modules))}\n\n"
            f"Because conftest.py disables dynamic patching (use_dynamic_patch=False), "
            f"these modules were NOT patched and accessed the REAL filesystem instead of the fake one.\n\n"
            f"👉 FIX: Eagerly import these modules at the top of '{request.module.__file__}' "
            f"so they are patched before the test starts."
        )


@pytest.fixture
def fs():
    """Override pyfakefs's `fs` fixture with dynamic patching disabled globally.

    Dynamic patching hot-reloads modules that touch the filesystem mid-test,
    which silently rebinds module-level attributes and breaks `mock.patch`
    targets set up by enclosing fixtures. Disabling it keeps mocks stable
    for the duration of the test.
    """
    patcher = Patcher(use_dynamic_patch=False)
    patcher.setUp()
    yield patcher.fs
    patcher.tearDown()
