"""Evaluator invariants: never raises, a deterministic fail always wins, usage totals add up."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from campaign_agent.config import DEFAULT_PRICES
from campaign_agent.contract import Plan
from campaign_agent.evaluate import (
    TOOL_NAMES,
    Finding,
    decide_verdict,
    evaluate_case,
    judge_mean,
    parse_events,
)
from campaign_agent.evaluate_judge import parse_judge_text
from campaign_agent.evaluate_report import build_usage, render_usage_md, totals_are_consistent
from campaign_agent.usage import ModelPrice, UsageRecord
from tests.evaluator_support import TINY_ID, tiny_case, tiny_plan
from tests.property.strategies import plans

pytestmark = pytest.mark.property

_json = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=12),
    lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=6), c, max_size=3),
    max_leaves=8,
)
_names = st.sampled_from([*TOOL_NAMES.values(), "other_tool", "", "get_performance "])
_event = st.one_of(
    st.fixed_dictionaries(
        {
            "event": st.just("tool_call"),
            "seq": st.none() | st.integers(-5, 50) | st.text(max_size=3),
            "name": _names | st.integers(),
            "arguments": _json,
            "is_error": st.booleans() | st.none(),
            "result": st.text(max_size=40) | st.none(),
        }
    ),
    st.fixed_dictionaries(
        {
            "event": st.just("checker"),
            "violations": st.lists(st.text(max_size=5), max_size=2) | _json,
        }
    ),
    st.fixed_dictionaries(
        {
            "event": st.just("final"),
            "plan": _json,
            "reason": _json,
            "fallback": st.booleans() | _json,
            "options": _json,
        }
    ),
    st.fixed_dictionaries({"event": st.just("model_call"), "model": _json}),
    st.fixed_dictionaries({"event": _json, "case_id": st.sampled_from([TINY_ID, "case_zz"])}),
    _json,
)
_events = st.lists(_event, max_size=12)


@settings(max_examples=150, deadline=None)
@given(events=_events)
def test_never_raises_on_arbitrary_trace_events(events: list[Any]) -> None:
    info = parse_events(events)
    ev, _ = evaluate_case(tiny_case(), tiny_plan(), info)
    assert ev.verdict in ("pass", "pass_with_warnings", "fail")
    assert all(f.code != "check_crashed" for f in ev.findings)


@settings(max_examples=100, deadline=None)
@given(plan=plans(case_id=TINY_ID), events=_events)
def test_never_raises_on_arbitrary_schema_valid_plans(plan: Plan, events: list[Any]) -> None:
    ev, _ = evaluate_case(tiny_case(), plan, parse_events(events))
    assert all(f.code != "check_crashed" for f in ev.findings)
    decide_verdict(ev.findings, None)


_severity = st.sampled_from(["fail", "warn", "info"])
_findings = st.lists(
    st.builds(
        Finding, st.just("decision"), _severity, st.sampled_from(["a", "b", "c"]), st.just("m")
    ),
    max_size=6,
)
_means = st.none() | st.floats(min_value=0, max_value=2, allow_nan=False)


@given(findings=_findings, mean=_means)
def test_a_deterministic_fail_always_gives_fail(
    findings: list[Finding], mean: float | None
) -> None:
    verdict, reason = decide_verdict(findings, mean)
    if any(f.severity == "fail" for f in findings) or (mean is not None and mean < 1.0):
        assert verdict == "fail"
    elif any(f.severity == "warn" for f in findings) or (mean is not None and mean < 1.5):
        assert verdict == "pass_with_warnings"
    else:
        assert verdict == "pass"
    assert reason


_scores = st.dictionaries(
    st.sampled_from(list("abcde")), st.none() | st.integers(0, 2), min_size=1, max_size=5
)


@given(scores=_scores)
def test_judge_mean_is_bounded(scores: dict[str, int | None]) -> None:
    mean = judge_mean(scores)
    assert mean is None or 0 <= mean <= 2


@given(text=st.text(max_size=200))
def test_judge_parser_never_raises(text: str) -> None:
    result = parse_judge_text(text)
    assert result.error is not None or result.mean is None or 0 <= result.mean <= 2


_records = st.lists(
    st.builds(
        UsageRecord,
        model=st.sampled_from(["claude-sonnet-5-5", "claude-haiku-5-5", "other"]),
        category=st.sampled_from(["agent", "creative_vision", "judge"]),
        input_tokens=st.integers(0, 5_000_000),
        output_tokens=st.integers(0, 5_000_000),
        cache_read_tokens=st.integers(0, 5_000_000),
        cache_write_tokens=st.integers(0, 5_000_000),
        case_id=st.none() | st.just("c1"),
        cost_usd=st.none() | st.floats(0, 100, allow_nan=False),
    ),
    max_size=30,
)


@settings(max_examples=100, deadline=None)
@given(records=_records, n=st.integers(0, 600))
def test_usage_totals_equal_the_sum_of_their_breakdown(records: list[UsageRecord], n: int) -> None:
    prices = {**DEFAULT_PRICES, "other": ModelPrice(1.0, 2.0)} if n % 2 else dict(DEFAULT_PRICES)
    usage = build_usage(records, prices, n)
    assert totals_are_consistent(usage)
    grand = sum(
        r.input_tokens + r.output_tokens + r.cache_read_tokens + r.cache_write_tokens
        for r in records
    )
    assert usage["overall"]["total_tokens"] == grand
    assert usage["overall"]["calls"] == len(records)
    assert render_usage_md(usage) == render_usage_md(build_usage(list(records), prices, n))
