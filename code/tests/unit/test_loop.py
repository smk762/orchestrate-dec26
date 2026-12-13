from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from campaign_agent.config import Settings
from campaign_agent.llm import (
    LLMResponse,
    ScriptedLLM,
    refusal_response,
    text_response,
    tool_use_response,
)
from campaign_agent.loop import (
    AgentRunResult,
    StopCause,
    Tool,
    ToolRegistry,
    run_agent_loop,
    validate_arguments,
)
from campaign_agent.trace import TraceWriter, read_trace
from campaign_agent.usage import UsageLedger

pytestmark = pytest.mark.unit

SUBMIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"total": {"type": "number"}},
    "required": ["total"],
    "additionalProperties": False,
}


def _boom(_: dict[str, Any]) -> Any:
    raise RuntimeError("database on fire")


def registry() -> ToolRegistry:
    return ToolRegistry(
        [
            Tool(
                "lookup",
                "look",
                {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
                lambda a: {"found": a["q"]},
            ),
            Tool("boom", "fails", {"type": "object"}, _boom),
            Tool(
                "chart",
                "image",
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


def check(sub: dict[str, Any]) -> list[str]:
    return [f"total {sub['total']} exceeds 100"] if sub["total"] > 100 else []


def use(i: str, name: str, args: dict[str, Any] | None = None) -> tuple[str, str, dict[str, Any]]:
    return (i, name, args or {})


def run(
    script: list[LLMResponse], tmp_path: Path, **settings: Any
) -> tuple[AgentRunResult, ScriptedLLM, UsageLedger, list[dict[str, Any]]]:
    ledger = UsageLedger()
    llm = ScriptedLLM(script, ledger=ledger)
    trace = TraceWriter(tmp_path, "C1")
    result = run_agent_loop(
        client=llm,
        settings=Settings(**settings),
        system=[{"type": "text", "text": "sys"}],
        first_user_message="plan it",
        registry=registry(),
        terminal_tool_name="submit_plan",
        terminal_tool_schema=SUBMIT_SCHEMA,
        check=check,
        trace=trace,
        case_id="C1",
    )
    return result, llm, ledger, read_trace(trace.path)


def submit(i: str, total: float) -> LLMResponse:
    return tool_use_response([use(i, "submit_plan", {"total": total})])


def results_of(message: dict[str, Any]) -> list[dict[str, Any]]:
    assert message["role"] == "user"
    return message["content"]  # type: ignore[no-any-return]


def test_happy_path(tmp_path: Path) -> None:
    res, llm, ledger, events = run(
        [tool_use_response([use("a", "lookup", {"q": "x"})]), submit("b", 50)], tmp_path
    )
    assert res.stop_cause is StopCause.SUBMITTED and res.accepted
    assert res.submission == {"total": 50} and res.violations == []
    assert (res.turns, res.repair_rounds) == (2, 0)
    assert res.tools_called == ["lookup", "submit_plan"]
    assert results_of(res.messages[2])[0] == {
        "type": "tool_result",
        "tool_use_id": "a",
        "content": '{"found": "x"}',
    }
    assert len(ledger.records) == 2 and all(
        r.case_id == "C1" and r.category == "agent" for r in ledger.records
    )
    assert [e["event"] for e in events] == [
        "model_call",
        "tool_call",
        "model_call",
        "checker",
        "tool_call",
        "final",
    ]
    assert events[-1]["plan"] == {"total": 50}
    first = llm.requests[0]
    assert (
        first.model == "claude-sonnet-5-5"
        and first.effort == "medium"
        and first.max_tokens == 16000
    )
    tools = {t["name"]: t for t in first.tools}
    assert [t["name"] for t in first.tools] == sorted(tools)
    assert "strict" not in tools["submit_plan"] and "strict" not in tools["lookup"]


def test_parallel_calls_answered_in_one_message_in_order(tmp_path: Path) -> None:
    script = [
        tool_use_response(
            [use("p1", "lookup", {"q": "1"}), use("p2", "lookup", {"q": "2"}), use("p3", "chart")]
        ),
        submit("s", 1),
    ]
    res, _, _, _ = run(script, tmp_path)
    blocks = results_of(res.messages[2])
    assert [b["tool_use_id"] for b in blocks] == ["p1", "p2", "p3"]
    assert blocks[2]["content"][0]["type"] == "image"  # block lists pass through
    assert len(res.messages) == 5


def test_tool_exception_becomes_error_result(tmp_path: Path) -> None:
    res, _, _, events = run([tool_use_response([use("a", "boom")]), submit("b", 1)], tmp_path)
    block = results_of(res.messages[2])[0]
    assert (
        block["is_error"] is True
        and "RuntimeError" in block["content"]
        and "on fire" in block["content"]
    )
    assert res.accepted
    assert events[1]["is_error"] is True


def test_unknown_tool(tmp_path: Path) -> None:
    res, _, _, _ = run([tool_use_response([use("a", "nope")]), submit("b", 1)], tmp_path)
    block = results_of(res.messages[2])[0]
    assert block["is_error"] and "Unknown tool" in block["content"]
    assert res.tools_called == ["nope", "submit_plan"]


def test_invalid_arguments(tmp_path: Path) -> None:
    res, _, _, _ = run(
        [tool_use_response([use("a", "lookup", {"q": 5}), use("b", "lookup")]), submit("c", 1)],
        tmp_path,
    )
    first, second = results_of(res.messages[2])
    assert first["is_error"] and "$.q" in first["content"]
    assert second["is_error"] and "missing required" in second["content"]


def test_invalid_terminal_arguments_do_not_use_a_repair_round(tmp_path: Path) -> None:
    res, _, _, _ = run(
        [tool_use_response([use("a", "submit_plan", {"total": "lots"})]), submit("b", 1)], tmp_path
    )
    assert results_of(res.messages[2])[0]["is_error"] is True
    assert res.accepted and res.repair_rounds == 0


def test_reminder_then_submit(tmp_path: Path) -> None:
    res, llm, _, _ = run([text_response("I think 5"), submit("a", 5)], tmp_path)
    assert res.accepted and res.turns == 2
    reminder = llm.requests[1].messages[-1]
    assert reminder["role"] == "user" and "submit_plan" in reminder["content"][0]["text"]
    assert [m["role"] for m in res.messages] == ["user", "assistant", "user", "assistant", "user"]


def test_second_premature_end_fails(tmp_path: Path) -> None:
    res, _, _, events = run([text_response("a"), text_response("b")], tmp_path)
    assert res.stop_cause is StopCause.NO_SUBMISSION and res.submission is None
    assert events[-1]["reason"] == "no_submission"


def test_repair_then_accept(tmp_path: Path) -> None:
    res, llm, _, events = run([submit("a", 500), submit("b", 90)], tmp_path)
    assert res.accepted and res.repair_rounds == 1 and res.submission == {"total": 90}
    msg = results_of(llm.requests[1].messages[-1])[0]
    assert (
        msg["is_error"] is True
        and "total 500 exceeds 100" in msg["content"]
        and "submit_plan" in msg["content"]
    )
    assert [e["violations"] for e in events if e["event"] == "checker"] == [
        ["total 500 exceeds 100"],
        [],
    ]


def test_repairs_exhausted_returns_last_submission(tmp_path: Path) -> None:
    res, _, _, events = run(
        [submit("a", 500), submit("b", 400), submit("c", 300)], tmp_path, max_repair_rounds=2
    )
    assert res.stop_cause is StopCause.REPAIRS_EXHAUSTED and not res.accepted
    assert res.submission is None and res.last_submission == {"total": 300}
    assert res.violations == ["total 300 exceeds 100"] and res.repair_rounds == 2 and res.turns == 3
    assert events[-1]["reason"] == "repairs_exhausted" and events[-1]["last_submission"] == {
        "total": 300
    }


def test_zero_repair_rounds(tmp_path: Path) -> None:
    res, _, _, _ = run([submit("a", 500)], tmp_path, max_repair_rounds=0)
    assert res.stop_cause is StopCause.REPAIRS_EXHAUSTED and res.turns == 1


def test_max_turns(tmp_path: Path) -> None:
    script = [tool_use_response([use(f"t{i}", "lookup", {"q": "x"})]) for i in range(10)]
    res, llm, ledger, _ = run(script, tmp_path, max_turns=3)
    assert res.stop_cause is StopCause.MAX_TURNS and res.turns == 3 == len(llm.requests) == len(
        ledger.records
    )
    assert res.submission is None


def test_submission_on_last_turn_is_still_accepted(tmp_path: Path) -> None:
    res, _, _, _ = run(
        [tool_use_response([use("a", "lookup", {"q": "x"})]), submit("b", 1)], tmp_path, max_turns=2
    )
    assert res.accepted


def test_refusal(tmp_path: Path) -> None:
    res, _, ledger, events = run([refusal_response("cyber")], tmp_path)
    assert res.stop_cause is StopCause.REFUSAL and res.turns == 1 and len(ledger.records) == 1
    assert events[-1]["reason"] == "refusal"


def test_truncated_and_unexpected_stop(tmp_path: Path) -> None:
    res, _, _, _ = run([text_response("cut", stop_reason="max_tokens")], tmp_path)
    assert res.stop_cause is StopCause.TRUNCATED
    res, _, _, _ = run([text_response("hm", stop_reason="pause_turn")], tmp_path)
    assert res.stop_cause is StopCause.UNEXPECTED_STOP


def test_second_terminal_call_in_one_turn_ignored(tmp_path: Path) -> None:
    res, _, _, _ = run(
        [
            tool_use_response(
                [use("a", "submit_plan", {"total": 1}), use("b", "submit_plan", {"total": 2})]
            )
        ],
        tmp_path,
    )
    assert res.submission == {"total": 1}
    assert results_of(res.messages[2])[1]["is_error"] is True


def test_assistant_content_appended_unchanged(tmp_path: Path) -> None:
    thinking = LLMResponse(
        content=[
            {"type": "thinking", "thinking": "", "signature": "S=="},
            {"type": "tool_use", "id": "a", "name": "lookup", "input": {"q": "x"}},
        ],
        stop_reason="tool_use",
    )
    res, llm, _, _ = run([thinking, submit("b", 1)], tmp_path)
    assert res.messages[1]["content"] == llm.responses[0].content


def test_empty_end_turn_gets_placeholder(tmp_path: Path) -> None:
    res, _, _, _ = run([LLMResponse(content=[], stop_reason="end_turn"), submit("a", 1)], tmp_path)
    assert res.messages[1]["content"]
    assert res.accepted


def test_setup_errors(tmp_path: Path) -> None:
    kwargs: dict[str, Any] = {
        "client": ScriptedLLM([]),
        "settings": Settings(),
        "system": [],
        "first_user_message": "x",
        "registry": registry(),
        "check": check,
        "trace": TraceWriter(tmp_path, "C1"),
        "case_id": "C1",
    }
    with pytest.raises(ValueError, match="collides"):
        run_agent_loop(**kwargs, terminal_tool_name="lookup", terminal_tool_schema=SUBMIT_SCHEMA)
    with pytest.raises(ValueError, match="additionalProperties"):
        run_agent_loop(**kwargs, terminal_tool_name="s", terminal_tool_schema={"type": "object"})


def test_registry() -> None:
    reg = registry()
    assert reg.names == ["boom", "chart", "lookup"] and "lookup" in reg and len(reg) == 3
    assert reg.get("zzz") is None
    with pytest.raises(ValueError, match="already registered"):
        reg.register(reg.tools()[0])


@pytest.mark.parametrize(
    ("schema", "value", "fragment"),
    [
        ({"type": "integer"}, True, "expected integer"),
        ({"type": ["string", "null"]}, None, None),
        ({"type": "number", "minimum": 1}, 0, "below minimum"),
        ({"type": "number", "maximum": 1}, 2, "above maximum"),
        ({"enum": ["a"]}, "b", "one of"),
        ({"const": 1}, 2, "must equal"),
        ({"type": "string", "minLength": 2}, "a", "shorter"),
        ({"type": "string", "maxLength": 1}, "ab", "longer"),
        ({"type": "string", "pattern": "^a"}, "b", "pattern"),
        ({"type": "array", "minItems": 1}, [], "at least"),
        ({"type": "array", "maxItems": 1}, [1, 2], "at most"),
        ({"type": "array", "items": {"type": "integer"}}, [1, "x"], "$[1]"),
        ({"type": "object", "additionalProperties": {"type": "integer"}}, {"a": "x"}, "$.a"),
        ({"type": "object", "additionalProperties": False}, {"a": 1}, "unexpected"),
        ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, 1.5, "anyOf"),
        ({"oneOf": [{"type": "number"}, {"type": "integer"}]}, 1, "oneOf"),
        ({"allOf": [{"type": "integer"}, {"minimum": 3}]}, 1, "minimum"),
        ({"$ref": "#/$defs/n", "$defs": {"n": {"type": "integer"}}}, "x", "expected integer"),
    ],
)
def test_validator(schema: dict[str, Any], value: Any, fragment: str | None) -> None:
    errors = validate_arguments(schema, value)
    if fragment is None:
        assert errors == []
    else:
        assert any(fragment in e for e in errors), errors


def test_terminal_tool_is_strict_only_when_enabled(tmp_path: Path) -> None:
    _, llm, _, _ = run([submit("s1", 1)], tmp_path, strict_submit=True)
    tools = {t["name"]: t for t in llm.requests[0].tools}
    assert tools["submit_plan"]["strict"] is True
