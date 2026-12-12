"""The creative tool against the real dataset: media exists, probes, and fits the segment data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from campaign_agent.creative import probe_media
from tests.media_tools import ffmpeg_required  # noqa: F401  (pytest fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("ffmpeg_required")]

TOLERANCE_MS = 250

# Segment rows whose end lies beyond the probed video duration plus TOLERANCE_MS.
# Measured on the December dataset: none, so the allow-list is empty. Add a
# segment_report_id here (with a comment saying by how much) rather than loosening the check.
SEGMENT_OVERRUN_ALLOW_LIST: frozenset[str] = frozenset()


def _connect(dataset: Path, name: str) -> sqlite3.Connection:
    return sqlite3.connect(f"{(dataset / name).as_uri()}?mode=ro", uri=True)


def _media_paths(dataset: Path) -> dict[str, list[str]]:
    with _connect(dataset, "ads.sqlite") as conn:
        rows = conn.execute("SELECT ad_id, media_path FROM ads").fetchall()
    return {ad_id: [p for p in (path or "").splitlines() if p.strip()] for ad_id, path in rows}


def test_every_media_path_exists_and_probes(dataset: Path) -> None:
    paths = sorted({p for ps in _media_paths(dataset).values() for p in ps})
    assert paths
    for rel in paths:
        info = probe_media(rel)
        assert info.width > 0
        assert info.height > 0
        assert info.size_bytes > 0
        assert (info.kind == "video") == (info.duration_ms is not None), rel


def test_segment_ends_within_video_duration(dataset: Path) -> None:
    media = _media_paths(dataset)
    with _connect(dataset, "delivery_report.sqlite") as conn:
        ad_of = dict(conn.execute("SELECT delivery_id, ad_id FROM delivery_report").fetchall())
    with _connect(dataset, "video_segment_metrics.sqlite") as conn:
        segments = conn.execute(
            "SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms "
            "FROM video_segment_metrics"
        ).fetchall()
    assert segments
    offenders: list[tuple[str, str, int, int]] = []
    for report_id, delivery_id, start, end in segments:
        ad_id = ad_of[delivery_id]
        paths = media[ad_id]
        assert len(paths) == 1, f"{ad_id} has video segments but {len(paths)} media files"
        duration = probe_media(paths[0]).duration_ms
        assert duration is not None, f"{ad_id} has segments but is not a video"
        assert 0 <= start < end, report_id
        if end > duration + TOLERANCE_MS and report_id not in SEGMENT_OVERRUN_ALLOW_LIST:
            offenders.append((report_id, ad_id, end, duration))
    assert not offenders, f"segments end past the video (id, ad, end_ms, duration_ms): {offenders}"
