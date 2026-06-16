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

import pytest

from {{cookiecutter.agent_directory}}.agent import root_agent


def _reset_agent_model(agent):
    if hasattr(agent, "model") and agent.model:
        model = agent.model
        # Gemini model from google-adk has api_client as cached_property
        if "api_client" in model.__dict__:
            del model.api_client
        if "_live_api_client" in model.__dict__:
            del model._live_api_client
    if hasattr(agent, "sub_agents") and agent.sub_agents:
        for sub in agent.sub_agents:
            _reset_agent_model(sub)


@pytest.fixture(autouse=True)
def reset_api_clients():
    _reset_agent_model(root_agent)
    yield
    _reset_agent_model(root_agent)
