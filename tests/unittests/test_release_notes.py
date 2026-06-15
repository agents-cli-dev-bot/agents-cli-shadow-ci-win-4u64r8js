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

"""Guards that RELEASE_NOTES.md entries are cleaned before a release lands."""

import re
from pathlib import Path

_RELEASE_NOTES = Path(__file__).resolve().parents[2] / "RELEASE_NOTES.md"

# A bullet pasted straight from `git log`: a lowercase conventional-commit type
# (optionally scoped) followed by a colon, e.g. "- fix: ...", "- feat(deploy): ...".
# Hand-written notes capitalize the first word, so this only catches raw dumps.
_RAW_COMMIT_BULLET = re.compile(
    r"^-\s+(feat|fix|chore|docs|refactor|test|perf|build|ci|style|revert)"
    r"(\([^)]*\))?:\s"
)


def test_release_notes_have_no_raw_commit_prefixes() -> None:
    """Release bullets must be rewritten as user-facing notes, not raw commits."""
    offenders = [
        line
        for line in _RELEASE_NOTES.read_text(encoding="utf-8").splitlines()
        if _RAW_COMMIT_BULLET.match(line.strip())
    ]
    assert not offenders, (
        "RELEASE_NOTES.md has uncleaned entries (raw commit prefixes). "
        "Rewrite them as user-facing notes:\n" + "\n".join(offenders)
    )
