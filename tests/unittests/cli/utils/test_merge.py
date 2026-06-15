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

"""Tests for run_create_command in scaffold/utils/merge.py.

Covers how the upgrade old-template snapshot is generated: a real prior version
is fetched via uvx, while no-version / current-version / un-fetchable cases fall
back to the bundled create command.
"""

import logging
import pathlib
import subprocess
from unittest.mock import patch

from google.agents.cli.scaffold.utils import merge

_PINNED = "google.agents.cli.scaffold.utils.merge._run_pinned_create"
_VENDORED = "google.agents.cli.scaffold.utils.merge._run_vendored_create"
_CURRENT_VERSION = "google.agents.cli.scaffold.utils.version.get_current_version"
_RUN_RESOLVED = "google.agents.cli._runner.run_resolved"


def _completed(returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stderr=stderr)


class TestRunCreateCommandRouting:
    """Which code path run_create_command dispatches to, given a version."""

    @patch(_CURRENT_VERSION, return_value="0.31.0")
    @patch(_VENDORED)
    @patch(_PINNED, return_value=True)
    def test_real_prior_version_uses_uvx(
        self, mock_pinned, mock_vendored, _cur, tmp_path: pathlib.Path
    ) -> None:
        ok = merge.run_create_command([], tmp_path, "proj", version="0.30.0")
        assert ok is True
        mock_pinned.assert_called_once()
        mock_vendored.assert_not_called()

    @patch(_CURRENT_VERSION, return_value="0.31.0")
    @patch(_VENDORED, return_value=True)
    @patch(_PINNED)
    def test_no_version_uses_vendored(
        self, mock_pinned, mock_vendored, _cur, tmp_path: pathlib.Path
    ) -> None:
        ok = merge.run_create_command([], tmp_path, "proj", version=None)
        assert ok is True
        mock_vendored.assert_called_once()
        mock_pinned.assert_not_called()

    @patch(_CURRENT_VERSION, return_value="0.31.0")
    @patch(_VENDORED, return_value=True)
    @patch(_PINNED)
    def test_current_version_uses_vendored(
        self, mock_pinned, mock_vendored, _cur, tmp_path: pathlib.Path
    ) -> None:
        ok = merge.run_create_command([], tmp_path, "proj", version="0.31.0")
        assert ok is True
        mock_vendored.assert_called_once()
        mock_pinned.assert_not_called()

    @patch(_CURRENT_VERSION, return_value="0.31.0")
    @patch(_VENDORED, return_value=True)
    @patch(_PINNED)
    def test_unknown_version_degrades_to_vendored_with_warning(
        self, mock_pinned, mock_vendored, _cur, tmp_path: pathlib.Path, caplog
    ) -> None:
        with caplog.at_level(logging.WARNING):
            ok = merge.run_create_command([], tmp_path, "proj", version="0.0.0")
        assert ok is True
        mock_vendored.assert_called_once()
        mock_pinned.assert_not_called()
        assert "0.0.0" in caplog.text


class TestPinnedCreateViaUvx:
    """Behaviour of the uvx path, exercised through the public entry point."""

    @patch(_CURRENT_VERSION, return_value="0.31.0")
    @patch(_RUN_RESOLVED)
    def test_builds_uvx_command_and_succeeds(
        self, mock_run, _cur, tmp_path: pathlib.Path
    ) -> None:
        def fake_run(cmd, **_kwargs):
            (tmp_path / "proj").mkdir(parents=True, exist_ok=True)
            return _completed(0)

        mock_run.side_effect = fake_run

        ok = merge.run_create_command(
            ["--agent", "adk", "--deployment-target", "agent_runtime"],
            tmp_path,
            "proj",
            version="0.30.0",
        )

        assert ok is True
        argv = mock_run.call_args[0][0]
        assert argv[:5] == [
            "uvx",
            "google-agents-cli@0.30.0",
            "scaffold",
            "create",
            "proj",
        ]
        assert argv[5:7] == ["--output-dir", str(tmp_path)]
        for flag in ("--auto-approve", "--skip-deps", "--skip-checks"):
            assert flag in argv
        # Caller-supplied template args are appended verbatim, last.
        assert argv[-4:] == ["--agent", "adk", "--deployment-target", "agent_runtime"]

    @patch(_CURRENT_VERSION, return_value="0.31.0")
    @patch(_VENDORED, return_value=True)
    @patch(_RUN_RESOLVED, return_value=_completed(returncode=1, stderr="boom"))
    def test_uvx_nonzero_exit_falls_back_to_vendored(
        self, _mock_run, mock_vendored, _cur, tmp_path: pathlib.Path, caplog
    ) -> None:
        with caplog.at_level(logging.WARNING):
            ok = merge.run_create_command([], tmp_path, "proj", version="0.30.0")
        assert ok is True
        mock_vendored.assert_called_once()
        assert "0.30.0" in caplog.text

    @patch(_CURRENT_VERSION, return_value="0.31.0")
    @patch(_VENDORED, return_value=True)
    @patch(_RUN_RESOLVED, return_value=_completed(returncode=0))
    def test_uvx_success_but_missing_output_falls_back_to_vendored(
        self, _mock_run, mock_vendored, _cur, tmp_path: pathlib.Path, caplog
    ) -> None:
        # uvx reports success but never created the project dir → treated as a
        # failure, so we degrade to the bundled templates.
        with caplog.at_level(logging.WARNING):
            ok = merge.run_create_command([], tmp_path, "proj", version="0.30.0")
        assert ok is True
        mock_vendored.assert_called_once()
