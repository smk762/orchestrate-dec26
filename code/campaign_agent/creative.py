"""Look up ads and show their creatives (images, video frames) to a vision model.

``inspect_creative`` is the tool an LLM agent calls when a creative detail (a line
of copy, an image detail, a video moment) could change what to fund or test. It
returns Anthropic Messages content blocks: text blocks that identify the ad and
label every frame, and base64 JPEG image blocks.

Frame extraction and downscaling shell out to ``ffmpeg``/``ffprobe`` with argument
lists (never a shell string), a timeout, and media paths that are resolved and
checked to lie inside the dataset directory. Results are cached on disk, keyed by
the media file's SHA-256 plus the parameters, so repeated calls cost nothing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from campaign_agent.paths import code_dir, dataset_dir

CACHE_ENV_VAR = "ORCH_CACHE_DIR"
SUBPROCESS_TIMEOUT_S = 60.0
DEFAULT_MAX_FRAMES = 6
MIN_FRAMES = 1
MAX_FRAMES_LIMIT = 12
DEFAULT_MAX_SIDE = 768
MIN_MAX_SIDE = 64
MAX_MAX_SIDE = 2048
# When a seek lands past the last decodable frame ffmpeg writes nothing; step back this far.
_SEEK_BACKOFF_MS = 100
_SEEK_RETRIES = 5

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".webm", ".mkv"})

MediaKind = Literal["image", "video"]
AdSource = Literal["campaign", "peer"]


class CreativeError(Exception):
    """Base class: the message is written so an agent can act on it."""


class UnknownAdError(CreativeError):
    """The ad id is not in ads.sqlite."""


class MediaPathError(CreativeError):
    """A media path points outside the dataset directory or is not usable."""


class MediaMissingError(CreativeError):
    """The ad references a media file that is not on disk."""


class FfmpegMissingError(CreativeError):
    """ffmpeg or ffprobe is not installed."""


class MediaProcessingError(CreativeError):
    """ffmpeg or ffprobe failed, timed out, or produced nothing."""


class InvalidWindowError(CreativeError, ValueError):
    """The requested start/end window does not fit the video."""


@dataclass(frozen=True)
class AdRecord:
    ad_id: str
    campaign_id: str
    ad_copy: str
    cta: str
    media_paths: tuple[str, ...]
    ad_source: AdSource
    brand: str

    @property
    def has_media(self) -> bool:
        return bool(self.media_paths)


@dataclass(frozen=True)
class CampaignAds:
    """Ads of one campaign, kept apart: ``client`` ads are the client's, ``peer`` are benchmarks."""

    campaign_id: str
    client: tuple[AdRecord, ...]
    peer: tuple[AdRecord, ...]


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    kind: MediaKind
    width: int
    height: int
    duration_ms: int | None
    size_bytes: int
    sha256: str


# --------------------------------------------------------------------------- ads lookup

_AD_COLUMNS = "ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand"


def _connect_ads() -> sqlite3.Connection:
    db = dataset_dir() / "ads.sqlite"
    if not db.is_file():
        raise CreativeError(f"ads database not found: {db}")
    return sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)


def _record(row: Sequence[Any]) -> AdRecord:
    ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand = row
    # A carousel stores one path per card, separated by newlines; "" means no media.
    paths = tuple(p.strip() for p in (media_path or "").splitlines() if p.strip())
    if ad_source not in ("campaign", "peer"):
        raise CreativeError(f"ad {ad_id} has unexpected ad_source {ad_source!r}")
    return AdRecord(
        ad_id=ad_id,
        campaign_id=campaign_id,
        ad_copy=ad_copy or "",
        cta=cta or "",
        media_paths=paths,
        ad_source=ad_source,
        brand=brand or "",
    )


def get_ad(ad_id: str) -> AdRecord:
    """Return one ad; raise ``UnknownAdError`` if the id does not exist."""
    with _connect_ads() as conn:
        row = conn.execute(f"SELECT {_AD_COLUMNS} FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
    if row is None:
        raise UnknownAdError(f"unknown ad_id {ad_id!r}; ad ids look like 'ad_28'")
    return _record(row)


def list_campaign_ads(campaign_id: str) -> CampaignAds:
    """Return the ads of a campaign, with client ads and peer ads separately labelled."""
    with _connect_ads() as conn:
        rows = conn.execute(
            f"SELECT {_AD_COLUMNS} FROM ads WHERE campaign_id = ? ORDER BY ad_id", (campaign_id,)
        ).fetchall()
    ads = [_record(r) for r in rows]
    return CampaignAds(
        campaign_id=campaign_id,
        client=tuple(a for a in ads if a.ad_source == "campaign"),
        peer=tuple(a for a in ads if a.ad_source == "peer"),
    )


# --------------------------------------------------------------------------- timestamps


def format_ms(ms: int) -> str:
    """Format milliseconds as ``MM:SS.mmm`` (minutes may exceed 59)."""
    if ms < 0:
        raise ValueError(f"timestamp must be non-negative, got {ms}")
    minutes, rest = divmod(int(ms), 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


_TIMESTAMP_RE = re.compile(r"^\s*(\d+):([0-5]\d)(?:\.(\d{1,3}))?\s*$")


def parse_timestamp(text: str) -> int:
    """Parse ``MM:SS`` or ``MM:SS.mmm`` into milliseconds."""
    match = _TIMESTAMP_RE.match(text)
    if match is None:
        raise ValueError(f"cannot parse timestamp {text!r}; use MM:SS or MM:SS.mmm")
    minutes, seconds, frac = match.groups()
    millis = int(frac.ljust(3, "0")) if frac else 0
    return (int(minutes) * 60 + int(seconds)) * 1000 + millis


def frame_timestamps(duration_ms: int, start_ms: int, end_ms: int, n: int) -> list[int]:
    """Spread ``n`` timestamps evenly over ``[start_ms, end_ms - 1]`` (inclusive).

    The first is at the window start and the last one millisecond before its end,
    so a full-clip call includes a frame near the start and one near the end. A
    single frame sits at the window midpoint. Values are strictly increasing
    whenever the window has at least ``n`` milliseconds. Every value lies inside
    both the window and the clip.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0 <= start_ms < end_ms <= duration_ms:
        raise InvalidWindowError(
            f"window must satisfy 0 <= start < end <= duration; got start={start_ms}, "
            f"end={end_ms}, duration={duration_ms} ms"
        )
    last = end_ms - 1
    if n == 1:
        return [(start_ms + last) // 2]
    span = last - start_ms
    return [start_ms + round(i * span / (n - 1)) for i in range(n)]


# --------------------------------------------------------------------------- paths, hashing

_sha_cache: dict[tuple[str, int, int], str] = {}
_sha_lock = threading.Lock()


def resolve_media_path(path: str | Path) -> Path:
    """Resolve ``path`` (relative to the dataset dir) and require it to lie inside the dataset."""
    root = dataset_dir().resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise MediaPathError(f"media path {str(path)!r} is outside the dataset directory")
    if not resolved.is_file():
        raise MediaMissingError(
            f"media file not found: {resolved.relative_to(root)}; "
            "the ad record references media that is not in the dataset"
        )
    return resolved


def _sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _sha_lock:
        cached = _sha_cache.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _sha_lock:
        _sha_cache[key] = value
    return value


# --------------------------------------------------------------------------- cache


def cache_dir() -> Path:
    base = os.environ.get(CACHE_ENV_VAR)
    root = Path(base).expanduser() if base else code_dir() / ".cache"
    path = root / "creative"
    path.mkdir(parents=True, exist_ok=True)
    return path


_key_locks: dict[str, threading.Lock] = {}
_key_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _key_locks_guard:
        return _key_locks.setdefault(key, threading.Lock())


def _cached_bytes(name: str, produce: Any) -> bytes:
    """Return the cached bytes for ``name``, producing and storing them once (thread-safe)."""
    target = cache_dir() / name
    with _lock_for(str(target)):
        if target.is_file():
            return target.read_bytes()
        data: bytes = produce()
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return data


# --------------------------------------------------------------------------- ffmpeg


def _executable(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise FfmpegMissingError(
            f"{name} is not installed or not on PATH. Install ffmpeg (for example "
            "'apt-get install ffmpeg' or 'brew install ffmpeg'); until then the creative "
            "cannot be viewed and only ad copy and metrics are available."
        )
    return found


def _run(args: list[str]) -> bytes:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            timeout=SUBPROCESS_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError(
            f"{Path(args[0]).name} timed out after {SUBPROCESS_TIMEOUT_S:.0f}s"
        ) from exc
    except OSError as exc:
        raise MediaProcessingError(f"could not run {args[0]}: {exc}") from exc
    if result.returncode != 0:
        tail = result.stderr.decode("utf-8", "replace").strip()[-300:]
        raise MediaProcessingError(f"{Path(args[0]).name} failed ({result.returncode}): {tail}")
    return result.stdout


def _scale_filter(max_side: int) -> str:
    # Shrink so the longer side is at most max_side (never enlarge); -2 keeps even dimensions.
    return (
        f"scale=w='if(gte(iw,ih),min(iw,{max_side}),-2)':h='if(gte(iw,ih),-2,min(ih,{max_side}))'"
    )


def _jpeg_args(source: Path, max_side: int, seek_ms: int | None) -> list[str]:
    args = [_executable("ffmpeg"), "-nostdin", "-v", "error"]
    if seek_ms is not None:
        args += ["-ss", f"{seek_ms / 1000:.3f}"]
    args += [
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-vf",
        _scale_filter(max_side),
        "-pix_fmt",
        "yuvj420p",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-c:v",
        "mjpeg",
        "pipe:1",
    ]
    return args


def probe_media(path: str | Path) -> MediaInfo:
    """Describe an image or video: kind, size, duration (video), byte size and SHA-256."""
    resolved = resolve_media_path(path)
    suffix = resolved.suffix.lower()
    kind: MediaKind
    if suffix in IMAGE_SUFFIXES:
        kind = "image"
    elif suffix in VIDEO_SUFFIXES:
        kind = "video"
    else:
        raise MediaPathError(f"unsupported media type {suffix!r} for {resolved.name}")
    sha = _sha256(resolved)

    def produce() -> bytes:
        out = _run(
            [
                _executable("ffprobe"),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height:format=duration",
                "-of",
                "json",
                str(resolved),
            ]
        )
        return out

    raw = _cached_bytes(f"probe_{sha}.json", produce)
    try:
        data = json.loads(raw)
        stream = data["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        duration_ms = None
        if kind == "video":
            duration_ms = round(float(data["format"]["duration"]) * 1000)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise MediaProcessingError(
            f"ffprobe returned no usable video stream for {resolved.name}"
        ) from exc
    return MediaInfo(
        path=resolved,
        kind=kind,
        width=width,
        height=height,
        duration_ms=duration_ms,
        size_bytes=resolved.stat().st_size,
        sha256=sha,
    )


def _image_jpeg(info: MediaInfo, max_side: int) -> bytes:
    return _cached_bytes(
        f"img_{info.sha256}_{max_side}.jpg",
        lambda: _run(_jpeg_args(info.path, max_side, None)),
    )


def _frame_jpeg(info: MediaInfo, ts_ms: int, max_side: int) -> tuple[int, bytes]:
    """Return ``(actual_ts_ms, jpeg)``; steps back a little if the seek passes the last frame."""

    def produce() -> bytes:
        ts = ts_ms
        for _ in range(_SEEK_RETRIES):
            data = _run(_jpeg_args(info.path, max_side, ts))
            if data:
                # The cached entry carries the timestamp actually decoded, as an 8-byte prefix.
                return ts.to_bytes(8, "big") + data
            ts = max(0, ts - _SEEK_BACKOFF_MS)
        raise MediaProcessingError(f"no frame could be decoded near {format_ms(ts_ms)}")

    entry = _cached_bytes(f"frame_{info.sha256}_{ts_ms}_{max_side}.bin", produce)
    return int.from_bytes(entry[:8], "big"), entry[8:]


# --------------------------------------------------------------------------- tool


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _image_block(jpeg: bytes) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(jpeg).decode("ascii"),
        },
    }


def _header(ad: AdRecord, media_line: str) -> str:
    return (
        f"Ad {ad.ad_id} | brand: {ad.brand} | source: {ad.ad_source} "
        f"({'client ad' if ad.ad_source == 'campaign' else 'peer ad, benchmark only'}) "
        f"| campaign: {ad.campaign_id}\n"
        f"CTA label: {ad.cta}\n"
        f"Ad copy: {ad.ad_copy}\n"
        f"Media: {media_line}"
    )


def inspect_creative(
    ad_id: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_side: int = DEFAULT_MAX_SIDE,
) -> list[dict[str, Any]]:
    """Return Anthropic Messages content blocks showing an ad's copy, CTA and creative.

    Images give one JPEG block (a carousel gives one per card). Videos give
    ``max_frames`` (clamped to 1..12) frames, each preceded by a text block with
    its timestamp from the start of the original video, spread over the whole
    clip or over ``[start_ms, end_ms]`` when a window is given.
    """
    ad = get_ad(ad_id)
    max_frames = min(max(int(max_frames), MIN_FRAMES), MAX_FRAMES_LIMIT)
    max_side = min(max(int(max_side), MIN_MAX_SIDE), MAX_MAX_SIDE)

    if not ad.media_paths:
        return [
            _text(_header(ad, "none - this ad has no image or video, only the copy and CTA above."))
        ]

    infos = [probe_media(p) for p in ad.media_paths]
    if any(i.kind == "video" for i in infos):
        if len(infos) != 1:
            raise CreativeError(f"ad {ad.ad_id} mixes several media files including video")
        return _inspect_video(ad, infos[0], start_ms, end_ms, max_frames, max_side)

    cards = len(infos)
    first = infos[0]
    note = ""
    if start_ms is not None or end_ms is not None:
        note = " (start_ms/end_ms ignored: this is an image)"
    kind_line = (
        f"image, {first.width}x{first.height}px{note}"
        if cards == 1
        else f"carousel of {cards} images (first is {first.width}x{first.height}px){note}"
    )
    blocks = [_text(_header(ad, kind_line))]
    for index, info in enumerate(infos, start=1):
        if cards > 1:
            blocks.append(_text(f"Card {index} of {cards} ({info.width}x{info.height}px):"))
        blocks.append(_image_block(_image_jpeg(info, max_side)))
    return blocks


def _inspect_video(
    ad: AdRecord,
    info: MediaInfo,
    start_ms: int | None,
    end_ms: int | None,
    max_frames: int,
    max_side: int,
) -> list[dict[str, Any]]:
    duration = info.duration_ms or 0
    start = 0 if start_ms is None else start_ms
    end = duration if end_ms is None else end_ms
    if not 0 <= start < end <= duration:
        raise InvalidWindowError(
            f"invalid window for ad {ad.ad_id}: need 0 <= start_ms < end_ms <= {duration} "
            f"({format_ms(duration)}), got start_ms={start}, end_ms={end}. "
            "Timestamps are milliseconds from the start of the original video."
        )
    count = min(max_frames, end - start)
    stamps = frame_timestamps(duration, start, end, count)
    windowed = start_ms is not None or end_ms is not None
    scope = (
        f"window {format_ms(start)}-{format_ms(end)} ({start}-{end} ms)"
        if windowed
        else "whole clip"
    )
    line = (
        f"video, {info.width}x{info.height}px, duration {format_ms(duration)} ({duration} ms). "
        f"Showing {count} frame(s) over the {scope}; timestamps are from the start of the "
        "original video."
    )
    blocks = [_text(_header(ad, line))]
    for requested in stamps:
        actual, jpeg = _frame_jpeg(info, requested, max_side)
        blocks.append(_text(f"Frame at {actual} ms ({format_ms(actual)}):"))
        blocks.append(_image_block(jpeg))
    return blocks


CREATIVE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "inspect_creative",
    "description": (
        "Show the actual creative of one ad: its full copy, CTA label, and the image or video "
        "frames viewers saw. Call it when wording, an image detail or a video moment could "
        "change what to fund or test (for example whether the product demo comes late in a "
        "video, or what the first seconds show), before citing a creative detail in a plan. "
        "Not needed when the decision rests on metrics alone. For an image you get the image "
        "(a carousel gives each card). For a video you get up to max_frames frames, each "
        "labelled with its timestamp; by default frames are spread over the whole clip, so "
        "call again with start_ms and end_ms to zoom in on a segment. All timestamps are "
        "milliseconds from the start of the original video, the same clock as the video "
        "segment metrics. Works for client ads and peer ads alike."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "ad_id": {"type": "string", "description": "Ad id such as 'ad_28'."},
            "start_ms": {
                "type": "integer",
                "minimum": 0,
                "description": "Window start in ms from the start of the video (video only).",
            },
            "end_ms": {
                "type": "integer",
                "minimum": 1,
                "description": "Window end in ms from the start of the video; must not exceed "
                "the video duration (video only).",
            },
            "max_frames": {
                "type": "integer",
                "minimum": MIN_FRAMES,
                "maximum": MAX_FRAMES_LIMIT,
                "description": f"Frames to return for a video (default {DEFAULT_MAX_FRAMES}).",
            },
        },
        "required": ["ad_id"],
        "additionalProperties": False,
    },
}
