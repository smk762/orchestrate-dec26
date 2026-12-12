from __future__ import annotations

import base64
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from campaign_agent import creative
from campaign_agent.creative import format_ms, frame_timestamps, inspect_creative, parse_timestamp
from campaign_agent.paths import dataset_dir
from tests.media_tools import ffmpeg_required  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.property

DAY_MS = 24 * 3600 * 1000


@st.composite
def windows(draw: st.DrawFn) -> tuple[int, int, int, int]:
    duration = draw(st.integers(min_value=1, max_value=10 * 60 * 1000))
    start = draw(st.integers(min_value=0, max_value=duration - 1))
    end = draw(st.integers(min_value=start + 1, max_value=duration))
    n = draw(st.integers(min_value=1, max_value=12))
    return duration, start, end, n


@given(windows())
def test_frame_timestamps_properties(args: tuple[int, int, int, int]) -> None:
    duration, start, end, n = args
    stamps = frame_timestamps(duration, start, end, n)
    assert len(stamps) == n
    assert stamps == sorted(stamps)
    assert all(start <= t < end <= duration for t in stamps)
    if end - start >= n:
        assert len(set(stamps)) == n
    if n >= 2:
        assert stamps[0] == start
        assert stamps[-1] == end - 1


@given(st.integers(min_value=0, max_value=DAY_MS))
def test_timestamp_round_trip(ms: int) -> None:
    assert parse_timestamp(format_ms(ms)) == ms


@given(st.integers(min_value=0, max_value=DAY_MS))
def test_whole_second_form_round_trip(ms: int) -> None:
    whole = ms - ms % 1000
    text = format_ms(whole)[:-4]  # MM:SS
    assert parse_timestamp(text) == whole


SAMPLE_ADS = ["ad_28", "ad_52", "ad_104", "ad_121"]


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(creative.CACHE_ENV_VAR, str(tmp_path / "cache"))


@pytest.mark.usefixtures("ffmpeg_required")
@settings(max_examples=8, deadline=None)
@given(
    ad_id=st.sampled_from(SAMPLE_ADS),
    max_frames=st.integers(min_value=1, max_value=12),
    max_side=st.sampled_from([128, 384, 768]),
)
def test_image_blocks_are_jpeg(ad_id: str, max_frames: int, max_side: int) -> None:
    if not (dataset_dir() / "ads.sqlite").is_file():
        pytest.skip("dataset not available")
    blocks = inspect_creative(ad_id, max_frames=max_frames, max_side=max_side)
    images = [b for b in blocks if b["type"] == "image"]
    assert images
    for block in images:
        assert block["source"]["media_type"] == "image/jpeg"
        assert base64.b64decode(block["source"]["data"], validate=True)[:3] == b"\xff\xd8\xff"
