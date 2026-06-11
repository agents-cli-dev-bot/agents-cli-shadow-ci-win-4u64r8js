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

from unittest.mock import patch

import click
import pytest
from pyfakefs.fake_filesystem_unittest import Patcher

from google.agents.cli.main import main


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
def setup_env(monkeypatch):
    """Ensure a consistent, platform-independent environment for tests.

    Uses pytest's monkeypatch to set environment variables for the duration of
    each test, ensuring they are automatically reverted afterward.

    Why these variables are set:
    - TERM="dumb" / NO_COLOR="1": Disable Rich colored and styled console output.
      Colored output contains ANSI escape codes (e.g., \x1b[31m) which vary by
      platform and make output text assertions (e.g., checking if an error message
      is printed) highly brittle and prone to cross-platform failures.
    """
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setenv("NO_COLOR", "1")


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
