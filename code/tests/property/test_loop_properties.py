from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from campaign_agent.config import Settings
from campaign_agent.llm import (
    LLMResponse,
    RecordedRequest,
    ScriptedLLM,
    refusal_response,
    text_response,
    tool_use_response,
)
from campaign_agent.loop import Tool, ToolRegistry, run_agent_loop
from campaign_agent.trace import TraceWriter, read_trace
from campaign_agent.usage import UsageLedger

pytestmark = pytest.mark.property

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"total": {"type": "number"}},
    "required": ["total"],
    "additionalProperties": False,
}


def _boom(_: dict[str, Any]) -> Any:
    raise RuntimeError("x")


REGISTRY = ToolRegistry(
    [
        Tool(
            "ok",
            "ok",
            {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
            lambda a: {"n": a["n"]},
        ),
        Tool("boom", "boom", {"type": "object"}, _boom),
        Tool(
            "img",
            "img",
            {"type": "object"},
            lambda _a: [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                }
            ],
        ),
    ]
)

CALL = st.one_of(
    st.just(("ok", {"n": 1})),  # valid
    st.just(("ok", {"n": "bad"})),  # invalid arguments
    st.just(("boom", {})),  # handler raises
    st.just(("img", {})),
    st.just(("ghost", {})),  # unknown
    st.just(("submit", {"total": 1})),  # accepted
    st.just(("submit", {"total": 999})),  # violations
    st.just(("submit", {"total": "x"})),  # schema-invalid submission
)
TURN = st.one_of(
    st.lists(CALL, min_size=1, max_size=4).map(lambda calls: ("tools", calls)),
    st.just(("end", None)),
    st.just(("refusal", None)),
    st.just(("max_tokens", None)),
    st.just(("thinking_tools", None)),
)


def build_response(kind: str, payload: Any, call_index: int) -> LLMResponse:
    if kind == "tools":
        calls = [
            (f"t{call_index}_{i}", "submit_plan" if name == "submit" else name, args)
            for i, (name, args) in enumerate(payload)
        ]
        return tool_use_response(calls, text=f"turn {call_index}" if call_index % 2 else None)
    if kind == "thinking_tools":
        return LLMResponse(
            content=[
                {"type": "thinking", "thinking": "", "signature": f"sig{call_index}"},
                {"type": "tool_use", "id": f"t{call_index}_0", "name": "ok", "input": {"n": 2}},
            ],
            stop_reason="tool_use",
        )
    if kind == "refusal":
        return refusal_response()
    if kind == "max_tokens":
        return text_response("cut", stop_reason="max_tokens")
    return text_response("done?")


@given(
    script=st.lists(TURN, min_size=0, max_size=14),
    max_turns=st.integers(1, 10),
    repairs=st.integers(0, 3),
)
@settings(
    max_examples=250, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_loop_invariants(script: list[tuple[str, Any]], max_turns: int, repairs: int) -> None:
    def respond(req: RecordedRequest) -> LLMResponse:
        kind, payload = script[req.call_index] if req.call_index < len(script) else ("end", None)
        return build_response(kind, payload, req.call_index)

    ledger = UsageLedger()
    llm = ScriptedLLM(respond, ledger=ledger)
    with tempfile.TemporaryDirectory() as tmp:
        trace = TraceWriter(Path(tmp), "P")
        result = run_agent_loop(
            client=llm,
            settings=Settings(max_turns=max_turns, max_repair_rounds=repairs),
            system=[{"type": "text", "text": "s"}],
            first_user_message="go",
            registry=REGISTRY,
            terminal_tool_name="submit_plan",
            terminal_tool_schema=SCHEMA,
            check=lambda sub: ["too big"] if sub["total"] > 100 else [],
            trace=trace,
            case_id="P",
        )
        events = read_trace(trace.path)

    # terminates within max_turns model calls; one ledger record per model call
    calls = len(llm.requests)
    assert 1 <= calls <= max_turns
    assert result.turns == calls == len(ledger.records)
    assert result.repair_rounds <= repairs

    msgs = result.messages
    assert msgs[0]["role"] == "user"
    # strict alternation
    assert all(msgs[i]["role"] != msgs[i + 1]["role"] for i in range(len(msgs) - 1))

    # assistant content is appended back byte-identical, in order
    assistants = [m for m in msgs if m["role"] == "assistant"]
    for appended, original in zip(assistants, llm.responses, strict=False):
        if original.content:
            assert json.dumps(appended["content"]) == json.dumps(original.content)

    # every tool_use gets exactly one tool_result in the next user message, same order
    for i, m in enumerate(msgs):
        uses = [
            b["id"] for b in m["content"] if m["role"] == "assistant" and b["type"] == "tool_use"
        ]
        if not uses:
            continue
        nxt = msgs[i + 1]
        assert nxt["role"] == "user"
        assert [b["tool_use_id"] for b in nxt["content"] if b["type"] == "tool_result"] == uses
        assert len(nxt["content"]) == len(uses)

    # gapless trace sequence
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["event"] == "final"
    assert sum(e["event"] == "model_call" for e in events) == calls
    assert result.accepted == (result.submission is not None)
