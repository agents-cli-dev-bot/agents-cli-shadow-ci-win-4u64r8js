# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

from google.agents.cli._runner import run


def get_github_user():
    """Fetch the current GitHub username via 'gh api'."""
    try:
        result = run(["gh", "api", "user", "--jq", ".login"], capture=True)
        return result.stdout.strip()
    except Exception:
        return os.environ.get("GITHUB_ACTOR") or "agents-cli-dev-bot"


def get_current_branch():
    """Get the name of the current git branch."""
    result = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture=True)
    return result.stdout.strip()
