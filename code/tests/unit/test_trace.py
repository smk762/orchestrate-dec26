from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from campaign_agent.trace import RESULT_LIMIT, TraceWriter, read_trace

pytestmark = pytest.mark.unit


def test_events_sequence_timestamp_and_shape(tmp_path: Path) -> None:
    t = TraceWriter(tmp_path / "traces", "C-1")
    t.request(brand="b", budget=10)
    t.model_call(
        turn=1, model="m", stop_reason="tool_use", usage={"input_tokens": 3}, response_id="r1"
    )
    t.tool_call(name="x", arguments={"a": 1}, is_error=False, result={"ok": True})
    t.checker(["too big"])
    t.final(plan={"p": 1})
    events = read_trace(tmp_path / "traces" / "C-1.jsonl")
    assert [e["event"] for e in events] == [
        "request",
        "model_call",
        "tool_call",
        "checker",
        "final",
    ]
    assert [e["seq"] for e in events] == [1, 2, 3, 4, 5]
    assert all(e["ts"].endswith("+00:00") for e in events)
    assert events[0]["fields"] == {"brand": "b", "budget": 10}
    assert events[1]["response_id"] == "r1"
    assert events[2]["result"] == '{"ok": true}'
    assert events[3]["violations"] == ["too big"]
    assert events[4]["plan"] == {"p": 1}


def test_sequence_continues_when_file_exists(tmp_path: Path) -> None:
    TraceWriter(tmp_path, "C").checker([])
    TraceWriter(tmp_path, "C").checker([])
    assert [e["seq"] for e in read_trace(tmp_path / "C.jsonl")] == [1, 2]


def test_cut_last_line_neither_blocks_nor_swallows_the_next_event(tmp_path: Path) -> None:
    path = tmp_path / "C.jsonl"
    path.write_text('{"seq": 1, "event": "request"}\n{"seq": 2, "event": "tool_c', encoding="utf-8")
    TraceWriter(tmp_path, "C").checker([])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[2])["seq"] == 3


def test_long_result_truncated_with_length_and_hash(tmp_path: Path) -> None:
    text = "x" * (RESULT_LIMIT + 500)
    t = TraceWriter(tmp_path, "C")
    t.tool_call(name="n", arguments={}, is_error=False, result=text)
    t.tool_call(name="n", arguments={}, is_error=False, result="y" * RESULT_LIMIT)
    long, exact = read_trace(tmp_path / "C.jsonl")
    assert long["result"] == text[:RESULT_LIMIT]
    assert long["result_chars"] == len(text)
    assert long["truncated"] is True
    assert long["result_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert "truncated" not in exact


def test_images_replaced_by_placeholder(tmp_path: Path) -> None:
    raw = b"\x89PNG" + b"0" * 96
    blocks = [
        {"type": "text", "text": "chart"},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": base64.b64encode(raw).decode(),
            },
        },
    ]
    t = TraceWriter(tmp_path, "C")
    t.tool_call(name="n", arguments={}, is_error=False, result=blocks)
    (event,) = read_trace(tmp_path / "C.jsonl")
    assert '"media_type": "image/png"' in event["result"]
    assert '"bytes": 100' in event["result"]
    assert "UE5H" not in event["result"] and base64.b64encode(raw).decode() not in event["result"]


def test_secrets_never_reach_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "super-secret-key-value")
    t = TraceWriter(tmp_path, "C")
    t.request(note="key sk-ant-api03-ABCDEFGH leaked", headers={"x-api-key": "abc"}, api_key="abc")
    t.tool_call(
        name="n", arguments={"k": "super-secret-key-value"}, is_error=True, result="sk-ant-zzzzzzzz"
    )
    raw = (tmp_path / "C.jsonl").read_text()
    for needle in ("sk-ant-api03", "super-secret-key-value", "sk-ant-zzzz", '"abc"'):
        assert needle not in raw
    assert "[REDACTED]" in raw


@pytest.mark.parametrize("bad", ["", "a/b", "..", "a\\b"])
def test_unsafe_case_id_rejected(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        TraceWriter(tmp_path, bad)
