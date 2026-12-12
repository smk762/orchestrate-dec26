from __future__ import annotations

import base64
import sqlite3
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from campaign_agent import creative
from campaign_agent.creative import (
    CREATIVE_TOOL_SCHEMA,
    FfmpegMissingError,
    InvalidWindowError,
    MediaMissingError,
    MediaPathError,
    UnknownAdError,
    format_ms,
    frame_timestamps,
    get_ad,
    inspect_creative,
    list_campaign_ads,
    parse_timestamp,
    probe_media,
)
from campaign_agent.paths import DATASET_ENV_VAR, dataset_dir
from tests.media_tools import ffmpeg_required  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(creative.CACHE_ENV_VAR, str(tmp_path / "cache"))
    return tmp_path / "cache"


@pytest.fixture
def real_dataset() -> Path:
    path = dataset_dir()
    if not (path / "ads.sqlite").is_file():
        pytest.skip("dataset not available")
    return path


@pytest.fixture
def fake_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ds"
    root.mkdir()
    with sqlite3.connect(root / "ads.sqlite") as c:
        c.execute(
            "CREATE TABLE ads(ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, "
            "media_path TEXT, ad_source TEXT, brand TEXT)"
        )
        c.executemany(
            "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
            [
                ("ad_a", "c1", "copy a", "Buy", "", "campaign", "Acme"),
                ("ad_b", "c1", "copy b", "Go", "media/missing.jpg", "campaign", "Acme"),
                ("ad_c", "c1", "peer copy", "Go", "../outside.jpg", "peer", "Rival"),
            ],
        )
    monkeypatch.setenv(DATASET_ENV_VAR, str(root))
    return root


def test_lookup_and_unknown(real_dataset: Path) -> None:
    ad = get_ad("ad_28")
    assert ad.brand == "AT&T"
    assert ad.ad_source == "campaign"
    assert ad.media_paths == ("media/att/bring-your-phone-still-1448495016928983.jpg",)
    with pytest.raises(UnknownAdError, match="ad_nope"):
        get_ad("ad_nope")


def test_list_campaign_ads_labels_sources(real_dataset: Path) -> None:
    result = list_campaign_ads("campaign_06")
    assert result.client
    assert all(a.ad_source == "campaign" for a in result.client)
    assert all(a.ad_source == "peer" for a in result.peer)
    assert list_campaign_ads("nope").client == ()


def test_list_campaign_ads_splits_fake(fake_dataset: Path) -> None:
    result = list_campaign_ads("c1")
    assert [a.ad_id for a in result.client] == ["ad_a", "ad_b"]
    assert [a.ad_id for a in result.peer] == ["ad_c"]


def test_no_media_ad_returns_only_text(fake_dataset: Path) -> None:
    blocks = inspect_creative("ad_a")
    assert len(blocks) == 1
    text = blocks[0]["text"]
    assert blocks[0]["type"] == "text"
    assert "no image or video" in text
    assert "copy a" in text
    assert "Buy" in text


def test_missing_media_file_error(fake_dataset: Path) -> None:
    with pytest.raises(MediaMissingError, match="not found"):
        inspect_creative("ad_b")


def test_path_escape_rejected(fake_dataset: Path) -> None:
    (fake_dataset.parent / "outside.jpg").write_bytes(b"x")
    with pytest.raises(MediaPathError, match="outside"):
        inspect_creative("ad_c")
    with pytest.raises(MediaPathError):
        probe_media("/etc/passwd")
    with pytest.raises(MediaPathError):
        probe_media("../ds/../outside.jpg")


def test_symlink_escape_rejected(fake_dataset: Path) -> None:
    target = fake_dataset.parent / "secret.jpg"
    target.write_bytes(b"x")
    (fake_dataset / "link.jpg").symlink_to(target)
    with pytest.raises(MediaPathError):
        probe_media("link.jpg")


@pytest.mark.usefixtures("ffmpeg_required")
def test_image_blocks(real_dataset: Path) -> None:
    blocks = inspect_creative("ad_28", max_side=300)
    assert [b["type"] for b in blocks] == ["text", "image"]
    text = blocks[0]["text"]
    for needle in ("ad_28", "AT&T", "campaign", "Shop Now", get_ad("ad_28").ad_copy, "image"):
        assert needle in text
    source = blocks[1]["source"]
    assert source["type"] == "base64"
    assert source["media_type"] == "image/jpeg"
    assert base64.b64decode(source["data"])[:3] == b"\xff\xd8\xff"


@pytest.mark.usefixtures("ffmpeg_required")
def test_image_downscaled_not_enlarged(real_dataset: Path) -> None:
    info = probe_media("media/att/bring-your-phone-still-1448495016928983.jpg")
    assert info.kind == "image"
    assert info.duration_ms is None
    assert len(info.sha256) == 64
    big = creative._image_jpeg(info, 200)
    huge = creative._image_jpeg(info, 2000)
    assert len(big) < len(huge)


@pytest.mark.usefixtures("ffmpeg_required")
def test_carousel_has_block_per_card(real_dataset: Path) -> None:
    blocks = inspect_creative("ad_104")
    assert sum(b["type"] == "image" for b in blocks) == 3
    assert "Card 2 of 3" in "".join(b.get("text", "") for b in blocks)


@pytest.mark.usefixtures("ffmpeg_required")
def test_video_blocks(real_dataset: Path) -> None:
    blocks = inspect_creative("ad_52", max_frames=4)
    types = [b["type"] for b in blocks]
    assert types == ["text"] + ["text", "image"] * 4
    assert "video" in blocks[0]["text"]
    assert "15019 ms" in blocks[0]["text"]
    assert blocks[1]["text"].startswith("Frame at 0 ms (00:00.000)")
    last = blocks[-2]["text"]
    assert "ms (00:" in last
    ms = int(last.split()[2])
    assert ms > 14000
    assert last.endswith(f"({format_ms(ms)}):")


@pytest.mark.usefixtures("ffmpeg_required")
def test_video_window(real_dataset: Path) -> None:
    blocks = inspect_creative("ad_52", start_ms=3000, end_ms=4000, max_frames=3)
    stamps = [int(b["text"].split()[2]) for b in blocks if b.get("text", "").startswith("Frame")]
    assert stamps == [3000, 3500, 3999]
    assert "00:03.000-00:04.000" in blocks[0]["text"]


@pytest.mark.usefixtures("ffmpeg_required")
def test_max_frames_clamped(real_dataset: Path) -> None:
    assert sum(b["type"] == "image" for b in inspect_creative("ad_52", max_frames=99)) == 12
    assert sum(b["type"] == "image" for b in inspect_creative("ad_52", max_frames=0)) == 1


@pytest.mark.usefixtures("ffmpeg_required")
@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 1000), (5000, 5000), (6000, 5000), (0, 10**9), (20000, None)],
)
def test_window_validation(real_dataset: Path, start: int, end: int | None) -> None:
    with pytest.raises(InvalidWindowError, match="start_ms"):
        inspect_creative("ad_52", start_ms=start, end_ms=end)


@pytest.mark.usefixtures("ffmpeg_required")
def test_image_ignores_window(real_dataset: Path) -> None:
    blocks = inspect_creative("ad_28", start_ms=0, end_ms=5)
    assert "ignored" in blocks[0]["text"]


class _Counter:
    def __init__(self) -> None:
        self.calls = 0
        self.lock = threading.Lock()


@pytest.fixture
def counter(monkeypatch: pytest.MonkeyPatch) -> _Counter:
    counter = _Counter()
    real = subprocess.run

    def counting(*args: Any, **kwargs: Any) -> Any:
        with counter.lock:
            counter.calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(creative.subprocess, "run", counting)
    return counter


@pytest.mark.usefixtures("ffmpeg_required")
def test_second_call_hits_cache(real_dataset: Path, counter: _Counter) -> None:
    first = inspect_creative("ad_52")
    assert counter.calls > 0
    counter.calls = 0
    assert inspect_creative("ad_52") == first
    assert counter.calls == 0


@pytest.mark.usefixtures("ffmpeg_required")
def test_threads_share_cache(real_dataset: Path, counter: _Counter) -> None:
    results: list[Any] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            results.append(inspect_creative("ad_52", max_frames=3))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert all(r == results[0] for r in results)
    # probe + 3 frames (+ a possible back-off retry), once, not once per thread
    assert counter.calls <= 6


def test_missing_ffmpeg(real_dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(creative.shutil, "which", lambda _name: None)
    with pytest.raises(FfmpegMissingError, match="install"):
        inspect_creative("ad_28")


@pytest.mark.usefixtures("ffmpeg_required")
def test_timeout_is_reported(real_dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired("ffprobe", 1)

    monkeypatch.setattr(creative.subprocess, "run", boom)
    with pytest.raises(creative.MediaProcessingError, match="timed out"):
        inspect_creative("ad_28")


@pytest.mark.usefixtures("ffmpeg_required")
def test_no_shell_and_arg_lists(real_dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Any, dict[str, Any]]] = []
    real = subprocess.run

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append((args[0], kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(creative.subprocess, "run", spy)
    inspect_creative("ad_28")
    assert seen
    for argv, kwargs in seen:
        assert isinstance(argv, list)
        assert not kwargs.get("shell")
        assert kwargs["timeout"] > 0


def test_frame_timestamps_examples() -> None:
    assert frame_timestamps(10_000, 0, 10_000, 3) == [0, 5000, 9999]
    assert frame_timestamps(10_000, 2000, 3000, 1) == [2499]
    with pytest.raises(InvalidWindowError):
        frame_timestamps(10_000, 0, 10_001, 3)
    with pytest.raises(ValueError, match="at least 1"):
        frame_timestamps(10_000, 0, 10, 0)


def test_timestamp_formats() -> None:
    assert format_ms(3500) == "00:03.500"
    assert parse_timestamp("00:03") == 3000
    assert parse_timestamp("00:03.5") == 3500
    assert parse_timestamp("01:02.003") == 62_003
    assert parse_timestamp(" 75:00 ") == 4_500_000
    for bad in ("3", "00:60", "00:03.1234", "a:b", ""):
        with pytest.raises(ValueError, match="cannot parse"):
            parse_timestamp(bad)
    with pytest.raises(ValueError, match="non-negative"):
        format_ms(-1)


def test_tool_schema_shape() -> None:
    schema = CREATIVE_TOOL_SCHEMA["input_schema"]
    assert schema["required"] == ["ad_id"]
    assert set(schema["properties"]) == {"ad_id", "start_ms", "end_ms", "max_frames"}
    assert "start of the original video" in CREATIVE_TOOL_SCHEMA["description"]
    assert CREATIVE_TOOL_SCHEMA["name"] == "inspect_creative"
