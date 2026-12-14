# SPDX-FileCopyrightText: Copyright (c) 2026 Backblaze, Inc.
# SPDX-License-Identifier: Apache-2.0
import pytest

from aistore_b2_curation import storage
from aistore_b2_curation.config import Config


@pytest.mark.parametrize("client_factory", [storage.b2_client, storage.ais_s3_client])
def test_s3_client_uses_sample_user_agent(client_factory, b2_env):
    client = client_factory(Config.from_env(b2_env))

    assert client.meta.config.user_agent_extra == "b2ai-aistore-b2-cosmos-video-curation"
