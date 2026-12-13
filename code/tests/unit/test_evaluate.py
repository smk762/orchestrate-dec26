"""Deterministic evaluator checks on a tiny hand-made case and synthetic traces."""

# ruff: noqa: RUF001  (en dashes are the timestamp format)

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from campaign_agent.comparisons import analyze_comparison
from campaign_agent.contract import Plan
from campaign_agent.cutoff import visible_at
from campaign_agent.evaluate import (
    TOOL_NAMES,
    CaseEvaluation,
    Finding,
    TraceInfo,
    decide_verdict,
    evaluate_case,
    extract_numbers,
    judge_mean,
    load_trace,
    parse_events,
    read_plans,
    unmatched_numbers,
)
from campaign_agent.options import EngineOptions, Exclusion, SecondaryOverride
from campaign_agent.submission import DEFAULT_OPTIONS
from tests.evaluator_support import TINY_ID, tiny_case, tiny_plan

pytestmark = pytest.mark.unit


def call(seq: int, role_or_name: str, args: Any = None, *, error: bool = False, result: str = "ok"):
    name = TOOL_NAMES.get(role_or_name, role_or_name)
    return {
        "seq": seq,
        "event": "tool_call",
        "case_id": TINY_ID,
        "name": name,
        "arguments": {} if args is None else args,
        "is_error": error,
        "result": result,
    }


def trace(*roles: str, options: EngineOptions | None = None, final: dict[str, Any] | None = None):
    events: list[dict[str, Any]] = [{"seq": 1, "event": "request", "case_id": TINY_ID}]
    for i, role in enumerate(roles, start=2):
        events.append(call(i, role))
    opts = (options or EngineOptions()).model_dump(mode="json")
    events.append(call(len(events) + 1, "submit", {"options": opts}))
    events.append({"seq": len(events) + 1, "event": "final", "plan": {}, **(final or {})})
    return parse_events(events)


BASE_ROLES = ("overview", "performance", "solve")


def evaluate(plan: Plan | None = None, info: TraceInfo | None = None, **kw: Any) -> CaseEvaluation:
    ev, _ = evaluate_case(
        tiny_case(),
        tiny_plan() if plan is None else plan,
        info if info is not None else trace(*BASE_ROLES),
        **kw,
    )
    return ev


def codes(ev: CaseEvaluation, severity: str | None = None) -> set[str]:
    return {f.code for f in ev.findings if severity in (None, f.severity)}


def test_clean_case_has_no_findings() -> None:
    ev = evaluate()
    assert ev.findings == []
    assert ev.allocation_matches_solver is True
    assert ev.has_plan and ev.fallback is False


# -- evidence ---------------------------------------------------------------------------------


def test_missing_trace_is_a_fail_not_a_crash(tmp_path: Path) -> None:
    info = load_trace(tmp_path / "nope.jsonl")
    ev = evaluate(info=info)
    assert "trace_missing" in codes(ev, "fail")


def test_empty_and_malformed_trace(tmp_path: Path) -> None:
    empty = tmp_path / "a.jsonl"
    empty.write_text("", encoding="utf-8")
    assert "trace_empty" in codes(evaluate(info=load_trace(empty)), "fail")
    bad = tmp_path / "b.jsonl"
    good_line = json.dumps({"event": "request", "case_id": TINY_ID})
    bad.write_text("not json\n[1]\n" + good_line + "\n")
    ev = evaluate(info=load_trace(bad))
    assert "trace_malformed" in codes(ev, "warn")


def test_trace_for_another_case() -> None:
    info = trace(*BASE_ROLES)
    info.events[1]["case_id"] = "case_other"
    assert "trace_wrong_case" in codes(evaluate(info=info), "fail")


@pytest.mark.parametrize(
    ("role", "code"),
    [("overview", "overview_not_retrieved"), ("performance", "performance_not_retrieved")],
)
def test_required_retrieval(role: str, code: str) -> None:
    roles = tuple(r for r in BASE_ROLES if r != role)
    assert code in codes(evaluate(info=trace(*roles)), "fail")


def test_retrieval_must_precede_submit() -> None:
    events = [call(1, "submit", {}), call(2, "overview"), call(3, "performance")]
    ev = evaluate(info=parse_events(events))
    assert {"overview_not_retrieved", "performance_not_retrieved"} <= codes(ev, "fail")


def test_errored_retrieval_does_not_count() -> None:
    events = [call(1, "overview", error=True), call(2, "performance"), call(3, "submit", {})]
    assert "overview_not_retrieved" in codes(evaluate(info=parse_events(events)), "fail")


def test_unknown_tool_is_info_and_counted() -> None:
    events = [
        call(1, "overview"),
        call(2, "performance"),
        call(3, "mystery_tool"),
        call(4, "submit"),
    ]
    ev = evaluate(info=parse_events(events))
    assert "unknown_tool" in codes(ev, "info")
    assert not codes(ev, "fail")


def test_tool_errors_and_repair_rounds_counted() -> None:
    events = [
        call(1, "overview"),
        call(2, "performance"),
        call(3, "submit", {}, error=True),
        {"seq": 4, "event": "checker", "violations": ["x"]},
        call(5, "submit", {}, error=True),
        {"seq": 6, "event": "checker", "violations": ["y"]},
        call(7, "submit", {}, error=True),
        {"seq": 8, "event": "checker", "violations": ["z"]},
        call(9, "submit", {}),
    ]
    ev = evaluate(info=parse_events(events))
    assert ev.tool_errors == 3 and ev.repair_rounds == 3
    assert "repair_rounds" in codes(ev, "warn")
    assert "tool_errors" in codes(ev, "info")


def analyzed(cid: str = "comparison_1", finding: str = "arm_a cost $4 and arm_b $6") -> dict:
    return {
        "status": "analyzed",
        "comparison_id": cid,
        "arms": ["arm_a", "arm_b"],
        "varied": ["headline"],
        "held_fixed": ["audience"],
        "finding": finding,
    }


def test_analyzed_comparison_needs_retrieval() -> None:
    plan = tiny_plan(comparisons=[analyzed()])
    assert "comparison_not_retrieved" in codes(evaluate(plan), "fail")
    ok = evaluate(plan, trace(*BASE_ROLES, "comparisons"))
    assert "comparison_not_retrieved" not in codes(ok)


def test_creative_claim_needs_segments_or_inspection() -> None:
    plan = tiny_plan(
        creative_recommendations=[
            {
                "ad_variant_id": "ad_1",
                "element": "opening",
                "proposed_change": "Cut to the phone",
                "reference": "00:03–00:04",
                "source_id": "segment_1",
            }
        ]
    )
    assert "creative_not_retrieved" in codes(evaluate(plan), "warn")
    assert "creative_not_retrieved" not in codes(evaluate(plan, trace(*BASE_ROLES, "segments")))
    assert "creative_not_retrieved" not in codes(evaluate(plan, trace(*BASE_ROLES, "creative")))


def test_peer_reliance_needs_benchmarks() -> None:
    plan = tiny_plan(rationale="ad_p, the peer ad, converts worse so we skip it.")
    assert "peers_not_retrieved" in codes(evaluate(plan), "warn")
    assert "peers_not_retrieved" not in codes(evaluate(plan, trace(*BASE_ROLES, "peers")))


def with_ref(source_id: str) -> Plan:
    plan = tiny_plan()
    data = plan.model_dump(mode="json", exclude_unset=True)
    data["evidence_refs"].append({"source_id": source_id, "detail": "cited"})
    return Plan.model_validate(data)


def test_after_cutoff_unknown_and_announced_sources() -> None:
    assert "after_cutoff_source" in codes(evaluate(with_ref("outcome_late")), "fail")
    ev = evaluate(with_ref("outcome_zzz"))
    assert "unknown_source" in codes(ev, "fail")
    assert sum(1 for f in ev.findings if f.code == "unknown_source") == 1  # not doubled by checker
    assert "limit_not_in_force" in codes(evaluate(with_ref("limit_future")), "warn")
    late = tiny_plan(comparisons=[analyzed("comparison_late")])
    assert "after_cutoff_source" in codes(evaluate(late, trace(*BASE_ROLES, "comparisons")), "fail")


def test_trace_refs_carry_seq_and_source() -> None:
    f = next(
        f for f in evaluate(with_ref("outcome_late")).findings if f.code == "after_cutoff_source"
    )
    assert f.sources == ("outcome_late",) and f.seq


# -- reasoning --------------------------------------------------------------------------------


def test_metric_rows_follow_declared_options() -> None:
    plan = tiny_plan()
    data = plan.model_dump(mode="json", exclude_unset=True)
    data["decision_metrics"][0]["primary"]["value"] = 99
    assert "metric_mismatch" in codes(evaluate(Plan.model_validate(data)), "fail")
    # Excluding the only outcome report changes the engine rows, so the default plan now mismatches.
    opts = EngineOptions(exclude_report_ids=["outcome_1"])
    ev = evaluate(info=trace(*BASE_ROLES, options=opts))
    assert "metric_mismatch" in codes(ev, "fail")


def test_comparison_numbers_checked_against_engine() -> None:
    view = visible_at(tiny_case())
    analysis = analyze_comparison(view, "comparison_1")
    assert unmatched_numbers("arm_a cost $4 and arm_b $6 with 10 and 5 outcomes", analysis) == []
    assert unmatched_numbers("arm_a cost $4.00 over 10 outcomes", analysis) == []
    assert unmatched_numbers("arm_a cost $9.99", analysis) == ["$9.99"]
    plan = tiny_plan(comparisons=[analyzed(finding="arm_a cost $9.99 and 77%")])
    ev = evaluate(plan, trace(*BASE_ROLES, "comparisons"))
    f = next(f for f in ev.findings if f.code == "comparison_number_unmatched")
    assert f.severity == "warn" and "$9.99" in f.message


def test_extract_numbers_skips_ids_dates_and_clock_times() -> None:
    nums = [
        n.text
        for n in extract_numbers("ad_12 on Jan 5, 2026 at 00:03 spent $1,200.50 for 7 (3.5%)")
    ]
    assert nums == ["$1,200.50", "7", "3.5%"]


def test_wrong_comparison_and_arm_ids() -> None:
    plan = tiny_plan(comparisons=[analyzed("comparison_nope")])
    assert "unknown_comparison" in codes(evaluate(plan, trace(*BASE_ROLES, "comparisons")), "fail")
    bad_arm = analyzed()
    bad_arm["arms"] = ["arm_a", "arm_z"]
    ev = evaluate(tiny_plan(comparisons=[bad_arm]), trace(*BASE_ROLES, "comparisons"))
    assert "unknown_arm" in codes(ev, "fail")


def proposed(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": ["current", "new headline"],
        "varied": ["headline"],
        "held_fixed": ["audience"],
        "decision_rule": "Switch if cost per signup falls and the uninstall rate stays within 10%.",
    }
    return base | kw


def test_good_proposed_test_is_clean() -> None:
    assert codes(evaluate(tiny_plan(comparisons=[proposed()]))) == set()


@pytest.mark.parametrize(
    ("change", "code", "severity"),
    [
        ({"arms": ["only one"]}, "comparison_incomplete", "fail"),
        ({"varied": []}, "comparison_incomplete", "fail"),
        ({"varied": ["headline", "cta"]}, "test_varied_many", "warn"),
        ({"held_fixed": []}, "comparison_incomplete", "fail"),
        ({"decision_rule": None}, "comparison_incomplete", "fail"),
        ({"decision_rule": "Switch if cost per signup falls."}, "test_rule_secondary", "warn"),
        ({"decision_rule": "Switch if the uninstall rate is fine."}, "test_rule_primary", "warn"),
        ({"estimated_cost_usd": 30}, "test_cost_fields_partial", "warn"),
    ],
)
def test_proposed_test_design(change: dict[str, Any], code: str, severity: str) -> None:
    ev = evaluate(tiny_plan(comparisons=[proposed(**change)]))
    assert code in codes(ev, severity)


def test_test_cost_fields_arithmetic() -> None:
    ok = proposed(estimated_cost_usd=15, available_for_test_usd=20, fits_budget=True)
    assert not codes(evaluate(tiny_plan(comparisons=[ok])), "fail")
    bad_fit = proposed(estimated_cost_usd=25, available_for_test_usd=20, fits_budget=True)
    assert "test_fits_budget_mismatch" in codes(evaluate(tiny_plan(comparisons=[bad_fit])), "fail")
    bad_avail = proposed(estimated_cost_usd=5, available_for_test_usd=70, fits_budget=True)
    assert "test_available_mismatch" in codes(evaluate(tiny_plan(comparisons=[bad_avail])), "fail")


def test_test_cost_checked_against_estimate_test_call() -> None:
    args = {"budget_usd": 100, "rollout_allocated_usd": 80, "arms": 2, "media_per_arm_usd": 5}
    events = [
        call(1, "overview"),
        call(2, "performance"),
        call(3, "estimate_test", args),
        call(4, "estimate_test", {"junk": 1}),
        call(5, "submit", {}),
    ]
    wrong = proposed(estimated_cost_usd=17, available_for_test_usd=20, fits_budget=True)
    ev = evaluate(tiny_plan(comparisons=[wrong]), parse_events(events))
    assert "test_cost_mismatch" in codes(ev, "fail")
    right = proposed(estimated_cost_usd=10, available_for_test_usd=20, fits_budget=True)
    assert not codes(evaluate(tiny_plan(comparisons=[right]), parse_events(events)), "fail")


def rec(**kw: Any) -> dict[str, Any]:
    return {"ad_variant_id": "ad_1", "element": "cta", "proposed_change": "Keep it.", **kw}


def test_misquoted_cta_fails_and_exact_quote_passes() -> None:
    bad = tiny_plan(
        creative_recommendations=[rec(reason='The ad says "Install Today" in its button.')]
    )
    ev = evaluate(bad, trace(*BASE_ROLES, "creative"))
    assert "quote_contradicted" in codes(ev, "fail")
    good = tiny_plan(
        creative_recommendations=[rec(reason='The ad says "Install Now" in its button.')]
    )
    assert not codes(evaluate(good, trace(*BASE_ROLES, "creative")), "fail")
    unverified = tiny_plan(creative_recommendations=[rec(reason='It shows "Zebra parade".')])
    assert "quote_unverified" in codes(evaluate(unverified, trace(*BASE_ROLES, "creative")), "warn")


def test_timestamp_disagreeing_with_segment() -> None:
    plan = tiny_plan(creative_recommendations=[rec(reference="00:30–00:35", source_id="segment_1")])
    assert "timestamp_invalid" in codes(evaluate(plan, trace(*BASE_ROLES, "segments")), "fail")


# -- decision ---------------------------------------------------------------------------------


def alloc_plan(allocations: list[dict[str, Any]], unallocated: float | None = None) -> Plan:
    total = sum(a["allocation_usd"] for a in allocations)
    return tiny_plan(
        allocations=allocations,
        unallocated_budget_usd=100 - total if unallocated is None else unallocated,
    )


def line(ad: str, scope: str, usd: float) -> dict[str, Any]:
    return {"ad_variant_id": ad, "scope": {"scope_id": scope}, "allocation_usd": usd}


@pytest.mark.parametrize(
    ("allocations", "unallocated", "code"),
    [
        ([line("ad_1", "scope_2", 20)], None, "ineligible_scope"),
        ([line("ad_1", "scope_1", 60), line("ad_2", "scope_1", 30)], None, "over_ad_limit"),
        ([line("ad_1", "scope_1", 50), line("ad_2", "scope_1", 40)], None, "over_scope_cap"),
        ([line("ad_1", "scope_1", 50)], 10, "unallocated_mismatch"),
        ([line("ad_1", "scope_1", 50), line("ad_2", "scope_1", 30)], 40, "unallocated_mismatch"),
        ([line("ad_p", "scope_p", 10)], None, "peer_ad"),
    ],
)
def test_decision_hard_failures(
    allocations: list[dict[str, Any]], unallocated: float | None, code: str
) -> None:
    assert code in codes(evaluate(alloc_plan(allocations, unallocated)), "fail")


def test_over_budget() -> None:
    plan = alloc_plan([line("ad_1", "scope_1", 50), line("ad_2", "scope_1", 30)])
    case = tiny_case()
    ev, _ = evaluate_case(case, plan, trace(*BASE_ROLES))
    assert not codes(ev, "fail")


def test_differs_from_solver_is_a_warn() -> None:
    ev = evaluate(alloc_plan([line("ad_1", "scope_1", 40)]))
    assert "differs_from_solver" in codes(ev, "warn")
    assert ev.allocation_matches_solver is False


def secondary_pending_case() -> Any:
    case = tiny_case()
    import dataclasses

    reports = tuple(
        dataclasses.replace(r, numerator=None) if r.report_id == "secondary_1" else r
        for r in case.secondary_reports
    )
    return dataclasses.replace(case, secondary_reports=reports)


def test_no_money_on_pending_secondary_unless_option_covers() -> None:
    case = secondary_pending_case()
    plan = tiny_plan()  # still funds ad_1
    ev, _ = evaluate_case(case, plan, trace(*BASE_ROLES))
    assert "secondary_not_met_but_funded" in codes(ev, "fail")
    assert sum(1 for f in ev.findings if f.code == "unfundable") == 0
    opts = EngineOptions(
        secondary_override=[
            SecondaryOverride(
                ad_id="ad_1", scope_id="scope_1", numerator=2, denominator=100, reason="bound"
            )
        ]
    )
    ev2, _ = evaluate_case(case, plan, trace(*BASE_ROLES, options=opts))
    found = [f for f in ev2.findings if f.code == "secondary_not_met_but_funded"]
    assert found and found[0].severity == "info"
    assert "options_declared" in codes(ev2, "info")


def test_declared_options_listed_and_validated() -> None:
    opts = EngineOptions(exclude=[Exclusion(ad_id="ad_2", reason="creative mismatch")])
    plan = alloc_plan([line("ad_1", "scope_1", 50)])
    ev = evaluate(plan, trace(*BASE_ROLES, options=opts))
    assert set(ev.options_set) == {"exclude"}
    assert "differs_from_solver" not in codes(ev)
    assert ev.allocation_matches_solver is True
    info = trace(*BASE_ROLES)
    info.submit.arguments["options"] = {"mode": "nonsense"}  # type: ignore[union-attr]
    assert "options_invalid" in codes(evaluate(info=info), "warn")


def test_coded_fallback_soft_and_hard_causes() -> None:
    soft = trace(*BASE_ROLES, final={"fallback": True, "reason": "agent chose to defer"})
    ev = evaluate(info=soft)
    assert ev.fallback and "coded_fallback" in codes(ev, "warn")
    hard = trace(*BASE_ROLES, final={"fallback": True, "reason": "max_turns exhausted"})
    assert "coded_fallback" in codes(evaluate(info=hard), "fail")


def test_fallback_is_read_from_the_agent_outcome_event() -> None:
    """The agent states a fallback in ``outcome``; its ``final`` event has no such field."""
    events = [
        {"seq": 1, "event": "request", "case_id": TINY_ID},
        call(2, "overview"),
        call(3, "performance"),
        call(4, "submit", {"options": {"mode": "single_block"}}, error=True),
        {"seq": 5, "event": "final", "case_id": TINY_ID, "plan": None, "reason": "max_turns"},
        {
            "seq": 6,
            "event": "outcome",
            "case_id": TINY_ID,
            "fallback": True,
            "cause": "max_turns",
            "options": dict(DEFAULT_OPTIONS),
        },
    ]
    ev = evaluate(info=parse_events(events))
    assert ev.fallback and "coded_fallback" in codes(ev, "fail")
    assert ev.options_set == {}  # the fallback's own options, not the rejected submission's
    raised = [e for e in events if e["event"] != "final"]  # the loop raised: no final event
    assert "coded_fallback" in codes(evaluate(info=parse_events(raised)))


def test_only_the_last_attempt_of_a_rerun_trace_is_scored() -> None:
    discarded = [
        {"seq": 1, "event": "request", "case_id": TINY_ID},
        call(2, "overview", error=True),
        {"seq": 3, "event": "checker", "violations": ["[hard] x"]},
        {"seq": 4, "event": "outcome", "case_id": TINY_ID, "fallback": True, "cause": "refusal"},
    ]
    rerun = parse_events(discarded + trace(*BASE_ROLES).events)
    assert not rerun.fallback and rerun.tool_errors == 0 and rerun.repair_rounds == 0
    assert [s.role for s in rerun.steps] == [*BASE_ROLES, "submit"]
    assert evaluate(info=rerun).findings == []


def test_test_cost_checked_against_the_inputs_the_agent_sends() -> None:
    """``estimate_test`` and ``submit_plan`` carry test inputs in the wire shape."""
    test = {
        "arms": 2,
        "media_per_arm_usd": 5,
        "one_time_fees_usd": 0,
        "total_price_usd": [],
        "timing": [],
    }
    estimated = [
        call(1, "overview"),
        call(2, "performance"),
        call(3, "estimate_test", {"options": dict(DEFAULT_OPTIONS), "test": test}),
        call(4, "submit", {}),
    ]
    submitted = [
        call(1, "overview"),
        call(2, "performance"),
        call(3, "submit", {"comparisons": [{"status": "proposed", "test": [test]}]}),
    ]
    wrong = proposed(estimated_cost_usd=17, available_for_test_usd=20, fits_budget=True)
    right = proposed(estimated_cost_usd=10, available_for_test_usd=20, fits_budget=True)
    for events in (estimated, submitted):
        ev = evaluate(tiny_plan(comparisons=[wrong]), parse_events(events))
        assert "test_cost_mismatch" in codes(ev, "fail")
        assert not codes(evaluate(tiny_plan(comparisons=[right]), parse_events(events)), "fail")


def test_missing_and_unparseable_plan() -> None:
    ev, _ = evaluate_case(tiny_case(), None, trace(*BASE_ROLES))
    assert "plan_missing" in codes(ev, "fail") and not ev.has_plan
    ev2, _ = evaluate_case(tiny_case(), None, None, plan_error="row does not parse")
    assert {"plan_unparseable", "trace_missing"} <= codes(ev2, "fail")


def test_plan_for_another_case() -> None:
    plan = tiny_plan()
    data = plan.model_dump(mode="json", exclude_unset=True) | {"case_id": "case_other"}
    ev = evaluate(Plan.model_validate(data))
    assert "wrong_case" in codes(ev, "fail")


def test_check_crash_becomes_a_finding(monkeypatch: pytest.MonkeyPatch) -> None:
    import campaign_agent.evaluate as mod

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "check_plan", boom)
    ev = evaluate()
    assert "check_crashed" in codes(ev, "fail")


# -- parsing and verdicts ---------------------------------------------------------------------


def test_parse_events_tolerates_garbage() -> None:
    info = parse_events([1, "x", None, {"event": "tool_call"}, {"event": "final", "seq": "a"}])
    assert info.steps[0].name == "?" and info.final is not None
    assert info.submit is None and info.fallback is False


def test_read_plans_reports_bad_rows(tmp_path: Path) -> None:
    from campaign_agent.contract import CSV_HEADER

    path = tmp_path / "o.csv"
    path.write_text(CSV_HEADER + "\ncase_x,not json,1,[],[],[],[],r\n", encoding="utf-8")
    plans, errors = read_plans(path)
    assert not plans and "case_x" in errors
    with pytest.raises(FileNotFoundError):
        read_plans(tmp_path / "missing.csv")


def f(severity: str) -> Finding:
    return Finding("decision", severity, "c_" + severity, "m")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("findings", "mean", "verdict"),
    [
        ([], None, "pass"),
        ([], 2.0, "pass"),
        ([], 1.5, "pass"),
        ([f("info")], 1.9, "pass"),
        ([], 1.49, "pass_with_warnings"),
        ([], 1.0, "pass_with_warnings"),
        ([f("warn")], 2.0, "pass_with_warnings"),
        ([f("warn")], None, "pass_with_warnings"),
        ([], 0.99, "fail"),
        ([f("fail")], 2.0, "fail"),
        ([f("fail"), f("warn")], None, "fail"),
    ],
)
def test_verdict_rule(findings: list[Finding], mean: float | None, verdict: str) -> None:
    got, reason = decide_verdict(findings, mean)
    assert got == verdict and reason


def test_judge_mean_ignores_not_applicable() -> None:
    assert judge_mean({"a": 2, "b": None, "c": 1}) == 1.5
    assert judge_mean({"a": None}) is None


def test_quotes_in_evidence_details_do_not_demand_creative_retrieval() -> None:
    data = tiny_plan().model_dump(mode="json", exclude_unset=True)
    data["evidence_refs"][0]["detail"] = 'The limit says "Max $50" at 00:03–00:04.'
    ev = evaluate(Plan.model_validate(data))
    assert "creative_not_retrieved" not in codes(ev)


def test_copy_quotes_are_covered_by_the_overview() -> None:
    plan = tiny_plan(rationale='The headline "Save big today" and CTA "Install now" win.')
    assert "creative_not_retrieved" not in codes(evaluate(plan))
    assert "creative_not_retrieved" not in codes(evaluate(plan, trace(*BASE_ROLES)))


def test_image_detail_needs_inspection_but_segments_do_not_cover_it() -> None:
    plan = tiny_plan(rationale="The opening frame shows a dark background with a logo.")
    assert "creative_not_retrieved" in codes(evaluate(plan), "warn")
    assert "creative_not_retrieved" in codes(evaluate(plan, trace(*BASE_ROLES, "segments")))
    assert "creative_not_retrieved" not in codes(evaluate(plan, trace(*BASE_ROLES, "creative")))


def test_analyzed_comparison_needs_varied_and_held_fixed() -> None:
    for field_name in ("varied", "held_fixed"):
        comp = analyzed() | {field_name: []}
        ev = evaluate(tiny_plan(comparisons=[comp]), trace(*BASE_ROLES, "comparisons"))
        assert "comparison_incomplete" in codes(ev, "fail")
    ok = evaluate(tiny_plan(comparisons=[analyzed()]), trace(*BASE_ROLES, "comparisons"))
    assert "comparison_incomplete" not in codes(ok)
