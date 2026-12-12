"""Shared fixture: tests that run ffmpeg fail in CI when it is absent and skip locally."""

from __future__ import annotations

import os
import shutil

import pytest


@pytest.fixture(scope="session")
def ffmpeg_required() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if not missing:
        return
    message = f"{', '.join(missing)} not installed"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)
