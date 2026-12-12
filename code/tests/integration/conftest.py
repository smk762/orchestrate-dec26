from __future__ import annotations

import os
from pathlib import Path

import pytest

from campaign_agent.paths import dataset_dir


@pytest.fixture(scope="session")
def dataset() -> Path:
    """The dataset directory; a missing one is a failure in CI but a skip on a bare checkout."""
    path = dataset_dir()
    if not path.is_dir():
        message = f"dataset directory not found: {path}"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    return path
