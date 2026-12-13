"""Per-case JSONL traces: what the agent was asked, called, was told and decided.

Events carry only data the pipeline produced. Request headers and the API key are never passed in,
and a scrub pass over every line is a second line of defence.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

RESULT_LIMIT: Final[int] = 4000
_SECRET_PATTERN: Final = re.compile(r"sk-ant-[A-Za-z0-9_\-]{6,}")
_SECRET_KEYS: Final = frozenset({"api_key", "x-api-key", "authorization", "headers"})
_REDACTED: Final[str] = "[REDACTED]"


def _scrub_value(value: Any) -> Any:
    if isinstance(value, str):
        value = _SECRET_PATTERN.sub(_REDACTED, value)
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if len(key) >= 8:
            value = value.replace(key, _REDACTED)
        return value
    if isinstance(value, Mapping):
        return {
            k: (_REDACTED if str(k).lower() in _SECRET_KEYS else _scrub_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [_scrub_value(v) for v in value]
    return value


def _image_placeholder(block: Mapping[str, Any]) -> dict[str, Any]:
    source = block.get("source") or {}
    media_type = source.get("media_type", "unknown")
    data = source.get("data")
    size = 0
    if isinstance(data, str):
        try:
            size = len(base64.b64decode(data, validate=False))
        except ValueError:
            size = len(data)
    elif isinstance(data, bytes | bytearray):
        size = len(data)
    return {"type": "image", "media_type": media_type, "bytes": size}


def _strip_images(value: Any) -> Any:
    if isinstance(value, Mapping):
        if value.get("type") == "image":
            return _image_placeholder(value)
        return {k: _strip_images(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_strip_images(v) for v in value]
    return value


def summarize_result(content: Any) -> dict[str, Any]:
    """Summarise a tool result: full text under the limit, else a prefix plus length and SHA-256."""
    cleaned = _scrub_value(_strip_images(content))
    text = (
        cleaned
        if isinstance(cleaned, str)
        else json.dumps(cleaned, ensure_ascii=False, default=str)
    )
    summary: dict[str, Any] = {"result": text[:RESULT_LIMIT], "result_chars": len(text)}
    if len(text) > RESULT_LIMIT:
        summary["truncated"] = True
        summary["result_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return summary


class TraceWriter:
    """Appends JSON lines for one case to ``<trace_dir>/<case_id>.jsonl``."""

    def __init__(self, trace_dir: Path, case_id: str) -> None:
        if not case_id or re.search(r"[\\/\x00]", case_id) or case_id in {".", ".."}:
            raise ValueError(f"unsafe case_id for a trace file name: {case_id!r}")
        self.case_id = case_id
        self.path = Path(trace_dir) / f"{case_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # Count lines rather than parse them: a line cut short by a killed run must not stop the
        # case from being rerun.
        self._seq = 0
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8", errors="replace")
            self._seq = sum(1 for line in text.splitlines() if line.strip())
            if text and not text.endswith("\n"):
                # Close the cut line so the next event starts on a line of its own.
                with self.path.open("a", encoding="utf-8", newline="") as handle:
                    handle.write("\n")

    def _emit(self, event: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            record = {
                "seq": self._seq,
                "ts": datetime.now(UTC).isoformat(timespec="microseconds"),
                "event": event,
                "case_id": self.case_id,
                **fields,
            }
            line = json.dumps(_scrub_value(record), ensure_ascii=False, default=str)
            with self.path.open("a", encoding="utf-8", newline="") as handle:
                handle.write(line + "\n")
        return record

    def request(self, **case_fields: Any) -> None:
        self._emit("request", fields=case_fields)

    def model_call(
        self,
        *,
        turn: int,
        model: str,
        stop_reason: str,
        usage: Mapping[str, int],
        response_id: str | None,
    ) -> None:
        self._emit(
            "model_call",
            turn=turn,
            model=model,
            stop_reason=stop_reason,
            usage=dict(usage),
            response_id=response_id,
        )

    def tool_call(self, *, name: str, arguments: Any, is_error: bool, result: Any) -> None:
        self._emit(
            "tool_call",
            name=name,
            arguments=arguments,
            is_error=is_error,
            **summarize_result(result),
        )

    def checker(self, violations: Sequence[str]) -> None:
        self._emit("checker", violations=list(violations))

    def final(
        self,
        *,
        plan: Mapping[str, Any] | None = None,
        reason: str | None = None,
        **extra: Any,
    ) -> None:
        self._emit("final", plan=plan, reason=reason, **extra)

    def outcome(self, **fields: Any) -> None:
        """What the case produced after the loop: accepted plan or disclosed fallback."""
        self._emit("outcome", **fields)


def read_trace(path: Path) -> list[dict[str, Any]]:
    """Events of a trace file, in order."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
