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

"""Custom site initialization to inject GCP authentication credentials on Windows shadow CI."""

import os

try:
    import google.auth

    # Automatically authenticate using GCP_ACCESS_TOKEN if provided in the environment
    if os.environ.get("GCP_ACCESS_TOKEN"):
        from google.oauth2.credentials import Credentials

        # Override the default credentials loading to return our access token
        def mock_default(*args, **kwargs):
            project_id = os.environ.get(
                "GOOGLE_CLOUD_PROJECT", "agents-cli-test-cicd-u75kiv"
            )
            creds = Credentials(os.environ["GCP_ACCESS_TOKEN"])
            return creds, project_id

        google.auth.default = mock_default
except Exception:
    pass
