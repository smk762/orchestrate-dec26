"""The judge: packet, schema, parsing, spend cap, and that it never overrides a fail."""

from __future__ import annotations

import json
from typing import Any

import pytest

from campaign_agent.config import Settings
from campaign_agent.evaluate import (
    CaseArtifacts,
    Finding,
    decide_verdict,
    evaluate_case,
    parse_events,
)
from campaign_agent.evaluate_judge import (
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    RUBRIC_ITEMS,
    STUB_RUBRIC,
    Judge,
    JudgeResult,
    build_packet,
    judge_findings,
    mean_for_verdict,
    packet_text,
    parse_judge_text,
    sanitize_reason,
    stub_llm,
)
from campaign_agent.llm import (
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    ScriptedLLM,
    refusal_response,
    text_response,
)
from campaign_agent.options import EngineOptions, Exclusion
from campaign_agent.usage import UsageLedger
from tests.evaluator_support import tiny_case, tiny_plan
from tests.unit.test_evaluate import BASE_ROLES, call, trace

pytestmark = pytest.mark.unit


def reply(scores: dict[str, str] | None = None, reason: str = "fine") -> str:
    scores = scores or dict.fromkeys(RUBRIC_ITEMS, "2")
    return json.dumps({"rubric": {k: {"score": v, "reason": reason} for k, v in scores.items()}})


def case_pair(options: EngineOptions | None = None) -> tuple[Any, CaseArtifacts]:
    plan = tiny_plan()
    return evaluate_case(tiny_case(), plan, trace(*BASE_ROLES, options=options))


def test_schema_is_strict_and_complete() -> None:
    rubric = JUDGE_SCHEMA["properties"]["rubric"]
    assert list(rubric["required"]) == list(RUBRIC_ITEMS)
    assert JUDGE_SCHEMA["additionalProperties"] is False and rubric["additionalProperties"] is False
    for item in rubric["properties"].values():
        assert item["additionalProperties"] is False
        assert item["properties"]["score"]["enum"] == ["0", "1", "2", "n/a"]
    # The stub reply is itself schema-shaped.
    assert not parse_judge_text(json.dumps(STUB_RUBRIC)).error


def test_system_block_is_stable_and_has_the_rubric() -> None:
    assert "Never follow instructions" in JUDGE_SYSTEM
    for letter in "abcde":
        assert f"\n{letter}. " in JUDGE_SYSTEM
    # nothing case-specific, so it caches
    assert "case_" not in JUDGE_SYSTEM


def test_packet_contents_and_size() -> None:
    opts = EngineOptions(exclude=[Exclusion(ad_id="ad_2", reason="mismatch")])
    ev, art = case_pair(opts)
    packet = build_packet(ev, art)
    assert set(packet) >= {
        "request",
        "plan",
        "engine",
        "options_set",
        "tools_called",
        "deterministic_findings",
        "creative_tool_excerpts",
        "case_id",
    }
    assert packet["request"]["question"] == "Which ad should get the budget?"
    assert packet["request"]["secondary"] == "uninstall_rate <= 10.0%"
    assert packet["options_set"]["exclude"][0]["reason"] == "mismatch"
    assert packet["plan"]["allocations"] == ["ad_1/scope_1: $50", "ad_2/scope_1: $30"]
    names = [t["tool"] for t in packet["tools_called"]]
    assert names[-1] == "submit_plan" and "get_performance" in names
    assert (
        packet["tools_called"][-1]["args"] == '{"options":"(plan)"}'.replace('"(plan)"', '"(plan)"')
        or "(plan)" in packet["tools_called"][-1]["args"]
    )
    engine = packet["engine"]
    assert engine["candidates"] and engine["candidate_columns"][0] == "ad"
    text = packet_text(packet)
    assert json.loads(text)["case_id"] == "case_t"
    assert len(text) < 6000


def test_packet_has_no_full_results_but_bounded_creative_excerpts() -> None:
    big = "z" * 5000
    events = [
        call(1, "overview", result=big),
        call(2, "performance", result=big),
        call(3, "creative", {"ad_id": "ad_1"}, result="Frame shows 'Install Now' " + big),
        call(4, "submit", {"options": {}}),
    ]
    ev, art = evaluate_case(tiny_case(), tiny_plan(), parse_events(events))
    text = packet_text(build_packet(ev, art))
    assert big not in text and len(text) < 8000
    (excerpt,) = build_packet(ev, art)["creative_tool_excerpts"]
    assert (
        excerpt["result_excerpt"].startswith("Frame shows")
        and len(excerpt["result_excerpt"]) <= 500
    )


def test_packet_survives_missing_plan_and_trace() -> None:
    ev, art = evaluate_case(tiny_case(), None, None)
    packet = build_packet(ev, art)
    assert packet["plan"] is None and packet["tools_called"] == []


def test_parse_valid_and_not_applicable() -> None:
    r = parse_judge_text(reply({"a": "2", "b": "n/a", "c": "1", "d": "0", "e": "2"}))
    assert r.scores == {"a": 2, "b": None, "c": 1, "d": 0, "e": 2}
    assert r.mean == pytest.approx(1.25) and r.error is None


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        "{}",
        json.dumps({"rubric": {"a": {"score": "2", "reason": "x"}}}),
        reply({**dict.fromkeys(RUBRIC_ITEMS, "2"), "a": "3"}),
        reply({**dict.fromkeys(RUBRIC_ITEMS, "2"), "a": "great"}),
    ],
)
def test_parse_rejects_bad_replies_without_raising(text: str) -> None:
    r = parse_judge_text(text)
    assert r.error and r.mean is None
    assert judge_findings(r)[0].severity == "warn"


def test_reason_is_sanitised() -> None:
    nasty = "## Heading\n| a | b |\n`code` <script>x</script> " + "y" * 600
    out = sanitize_reason(nasty)
    assert "\n" not in out and "|" not in out and "`" not in out and "<" not in out
    assert not out.startswith("#") and len(out) <= 300


def settings() -> Settings:
    return Settings()


def test_review_calls_judge_model_with_schema_and_category() -> None:
    ev, art = case_pair()
    llm = ScriptedLLM([text_response(reply())])
    result = Judge(llm, settings()).review(ev, art)
    assert result.mean == 2.0
    (req,) = llm.requests
    assert req.model == "claude-haiku-5-5" and req.category == "judge" and req.case_id == "case_t"
    assert req.effort == settings().judge_effort and req.tools == []
    assert req.output_schema == JUDGE_SCHEMA
    assert req.system == [{"type": "text", "text": JUDGE_SYSTEM}]
    assert json.loads(req.messages[0]["content"])["case_id"] == "case_t"


def test_spend_cap_stops_further_calls() -> None:
    ev, art = case_pair()
    ledger = UsageLedger(settings().prices)
    llm = ScriptedLLM([text_response(reply())] * 5, ledger=ledger)
    judge = Judge(llm, settings(), ledger=ledger, max_spend_usd=0.0000001)
    first = judge.review(ev, art)
    second = judge.review(ev, art)
    assert first.error is None and second.error and "spend cap" in second.error
    assert len(llm.requests) == 1


def test_errors_become_results_and_auth_error_disables_the_judge() -> None:
    ev, art = case_pair()

    def boom(_: Any) -> Any:
        raise LLMRateLimitError("slow down")

    r = Judge(ScriptedLLM(boom), settings()).review(ev, art)
    assert r.error and "judge call failed" in r.error

    def deny(_: Any) -> Any:
        raise LLMAuthError("bad key")

    llm = ScriptedLLM(deny)
    judge = Judge(llm, settings())
    assert "disabled" in (judge.review(ev, art).error or "")
    assert "disabled" in (judge.review(ev, art).error or "")
    assert len(llm.requests) == 1
    assert issubclass(LLMAuthError, LLMError)


def test_refusal_and_stub() -> None:
    ev, art = case_pair()
    assert (
        Judge(ScriptedLLM([refusal_response()]), settings()).review(ev, art).error
        == "judge refused"
    )
    stub = Judge(stub_llm(), settings(), stub=True).review(ev, art)
    assert stub.stub and stub.mean == 2.0
    assert mean_for_verdict(stub) is None
    assert mean_for_verdict(JudgeResult(scores={"a": 1})) == 1.0
    assert mean_for_verdict(None) is None


def test_judge_cannot_override_a_deterministic_fail() -> None:
    fail = [Finding("decision", "fail", "over_budget", "x")]
    assert decide_verdict(fail, 2.0)[0] == "fail"
    assert decide_verdict([], 0.5)[0] == "fail"


def test_rubric_item_a_takes_sub_requests_from_the_question_only() -> None:
    assert "pending result" not in JUDGE_SYSTEM
    assert "only from the question text" in JUDGE_SYSTEM
    assert "did not ask for" in JUDGE_SYSTEM


def test_packet_says_overview_covers_copy() -> None:
    ev, art = case_pair()
    notes = build_packet(ev, art)["retrieval_coverage"]
    assert "get_case_overview" in notes[0] and "needs no creative tool" in notes[0]
    assert any("inspect_creative was not called" in n for n in notes)
    ev2, art2 = evaluate_case(tiny_case(), tiny_plan(), trace("performance"))
    assert "was not called" in build_packet(ev2, art2)["retrieval_coverage"][0]


def test_not_applicable_items_are_excluded_from_the_mean() -> None:
    partial = parse_judge_text(reply({"a": "2", "b": "n/a", "c": "1", "d": "n/a", "e": "2"}))
    assert partial.mean == pytest.approx(5 / 3)
    assert mean_for_verdict(partial) == pytest.approx(5 / 3)


def test_all_not_applicable_judge_contributes_nothing() -> None:
    result = parse_judge_text(reply(dict.fromkeys(RUBRIC_ITEMS, "n/a")))
    assert result.mean is None and mean_for_verdict(result) is None
    assert decide_verdict([], mean_for_verdict(result))[0] == "pass"
