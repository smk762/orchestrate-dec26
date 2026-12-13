"""Unit tests on small hand-built cases (no dataset needed)."""

from __future__ import annotations

import dataclasses
from datetime import date
from typing import Any

import pytest

from campaign_agent.allocation import solve, usd_json
from campaign_agent.checker import Violation, check_plan, hard_violations
from campaign_agent.comparisons import EN_DASH, analyze_comparison, format_window, segment_stats
from campaign_agent.contract import Plan
from campaign_agent.cutoff import visible_at
from campaign_agent.evidence import build_plan, place, short_date
from campaign_agent.metrics import compute_metrics, decision_metric_dict, passes, round2
from campaign_agent.options import EngineOptions, Exclusion, Target
from campaign_agent.repository import (
    AbTestRow,
    AdLimit,
    AdRecord,
    CaseData,
    DeliveryRecord,
    OutcomeReport,
    Request,
    ScopeRecord,
    SecondaryReport,
    VideoSegment,
)
from campaign_agent.testplan import TestInputs, estimate_test

pytestmark = pytest.mark.unit


def scope(sid: str, eligible: bool = True, cap: float | None = 100.0) -> ScopeRecord:
    return ScopeRecord(
        sid, "case_t", "US", "Northeast", "aud", "p", "c", None, None, None, None, eligible, cap
    )


def make_case(**overrides: Any) -> CaseData:
    """Two eligible scopes, ads A (cheap) and B, one ineligible decoy and a peer scope."""
    request = Request(
        "case_t",
        "campaign_t",
        "q",
        "2026-01-10",
        "2026-01-12",
        150.0,
        "cost_per_outcome",
        "win",
        None,
        None,
        "bad_rate",
        "<=",
        10.0,
    )
    deliveries = (
        DeliveryRecord("d1", "s1", "2026-01-01", 100, 5, None, None, 50.0, "ad_a"),
        DeliveryRecord("d2", "s1", "2026-01-01", 100, 5, None, None, 60.0, "ad_b"),
        DeliveryRecord("d3", "s2", "2026-01-01", 100, 5, None, None, 40.0, "ad_b"),
        DeliveryRecord("d4", "s3", "2026-01-01", 100, 5, None, None, 10.0, "ad_a"),
        DeliveryRecord("d5", "peer", "2026-01-01", 100, 5, None, None, 10.0, "ad_p"),
    )

    def out(rid: str, did: str, count: int | None, on: str = "2026-01-05") -> OutcomeReport:
        return OutcomeReport(rid, did, "win", "outcome", count, on, None, None)

    def sec(
        rid: str, did: str, num: int | None, den: int, on: str = "2026-01-06"
    ) -> SecondaryReport:
        return SecondaryReport(rid, did, "bad_rate", num, den, 3, on, None)

    case = CaseData(
        request=request,
        brief="brief",
        scopes=(scope("s1"), scope("s2", cap=None), scope("s3", eligible=False, cap=None)),
        peer_scopes=(
            ScopeRecord(
                "peer", None, "US", None, "a", "p", "c", None, None, None, None, None, None
            ),
        ),
        ads=(
            AdRecord("ad_a", "campaign_t", "copy", "Go", "", "campaign", "T"),
            AdRecord("ad_b", "campaign_t", "copy", "Go", "", "campaign", "T"),
            AdRecord("ad_p", "campaign_t", "copy", "Go", "", "peer", "P"),
        ),
        deliveries=deliveries,
        outcome_reports=(
            out("o1", "d1", 10),  # ad_a s1: $5 / outcome
            out("o2", "d2", 10),  # ad_b s1: $6
            out("o3", "d3", 5),  # ad_b s2: $8
            out("o4", "d4", 100),
            out("o9", "d1", 1, on="2026-01-11"),  # after the cutoff: ignored
        ),
        secondary_reports=(
            sec("r1", "d1", 1, 20),
            sec("r2", "d2", 1, 20),
            sec("r3", "d3", 1, 20),
        ),
        limits=(
            AdLimit("l1", "s1", "ad_a", 30.0, None, "2026-01-09", "2026-01-09", "stock"),
            AdLimit("l2", "s1", "ad_a", 5.0, None, "2026-01-12", "2026-01-10", "next window"),
        ),
        ab_tests=(
            AbTestRow("ab-1", "arm_01", "d1", "random", "copy", "audience", "2026-01-08"),
            AbTestRow("ab-1", "arm_02", "d2", "random", "copy", "audience", "2026-01-08"),
            AbTestRow("ab-late", "arm_01", "d3", "random", "copy", "audience", "2026-01-11"),
        ),
        segments=(VideoSegment("seg-1", "d1", 3000, 4000, 200, 150, 10, "2026-01-08"),),
    )
    return dataclasses.replace(case, **overrides)


def plan_for(case: CaseData, options: EngineOptions | None = None, **edits: Any) -> Plan:
    view = visible_at(case)
    data = build_plan(view, solve(view, options), rationale="r").model_dump(exclude_unset=True)
    data |= edits
    return Plan.model_validate(data)


def codes(violations: list[Violation], severity: str = "hard") -> set[str]:
    return {v.code for v in violations if v.severity == severity}


# -- cutoff, metrics, solver ----------------------------------------------------------------------


def test_cutoff_and_hidden_counts() -> None:
    view = visible_at(make_case())
    assert view.hidden_counts["outcome_reports"] == 1
    assert view.hidden_counts["limits_not_yet_effective"] == 1
    assert [lim.limit_id for lim in view.announced_limits] == ["l2"]
    assert view.current_limit("s1", "ad_a").limit_id == "l1"  # type: ignore[union-attr]
    assert view.current_limit("s2", "ad_a") is None
    assert view.scope("nope") is None and view.ad("nope") is None and view.delivery("x") is None
    assert "ab-late" not in view.source_ids() and "ab-1" in view.source_ids()


def test_greedy_fills_ad_limit_then_backup_ad_then_next_scope() -> None:
    result = solve(visible_at(make_case()))
    assert result.allocations_json() == [
        {"ad_variant_id": "ad_a", "scope": {"scope_id": "s1"}, "allocation_usd": 30},
        {"ad_variant_id": "ad_b", "scope": {"scope_id": "s1"}, "allocation_usd": 70},
        {"ad_variant_id": "ad_b", "scope": {"scope_id": "s2"}, "allocation_usd": 50},
    ]
    assert [c.binding for c in result.candidates[:3]] == ["ad_limit", "scope_cap", "budget"]
    bindings = {(c.ad_id, c.scope_id): c.binding for c in result.candidates}
    assert bindings[("ad_a", "s3")] == "not_eligible"
    assert bindings[("ad_p", "peer")] == "peer_scope"
    assert result.unallocated_json() == 0


def test_rows_only_for_eligible_scopes_and_row_shape() -> None:
    rows = compute_metrics(visible_at(make_case()))
    assert {r.key for r in rows} == {("ad_a", "s1"), ("ad_b", "s1"), ("ad_b", "s2")}
    entry = decision_metric_dict(rows[0], include_counts=True)
    assert list(entry) == [
        "ad_variant_id",
        "scope",
        "spend_usd",
        "qualifying_outcomes",
        "primary",
        "secondary",
    ]
    assert list(entry["secondary"]) == [
        "name",
        "unit",
        "value",
        "numerator",
        "denominator",
        "status",
        "limit",
        "operator",
        "meets_limit",
    ]


def test_secondary_statuses() -> None:
    case = make_case()
    pending = dataclasses.replace(
        case,
        secondary_reports=(
            SecondaryReport("r1", "d1", "bad_rate", None, 20, 3, "2026-01-06", "2026-01-12"),
            SecondaryReport("r2", "d2", "bad_rate", 0, 0, 3, "2026-01-06", None),
        ),
    )
    rows = {r.key: r for r in compute_metrics(visible_at(pending))}
    assert rows[("ad_a", "s1")].secondary_status == "pending"
    assert rows[("ad_b", "s1")].secondary_status == "unavailable"  # zero denominator
    assert rows[("ad_b", "s2")].secondary_status == "unavailable"  # no report
    assert all(r.meets_limit is None for r in rows.values())
    assert solve(visible_at(pending)).lines == ()


def test_primary_statuses_and_objectives() -> None:
    case = make_case()
    outs = (
        OutcomeReport("o1", "d1", "win", "outcome", None, "2026-01-05", "2026-01-12", None),
        OutcomeReport("o2", "d2", "win", "outcome", 0, "2026-01-05", None, None),
    )
    rows = {
        r.key: r
        for r in compute_metrics(visible_at(dataclasses.replace(case, outcome_reports=outs)))
    }
    assert rows[("ad_a", "s1")].primary_status == "pending"
    assert rows[("ad_b", "s1")].primary_status == "unavailable"
    assert rows[("ad_b", "s2")].primary_status == "unavailable"

    net = dataclasses.replace(
        case,
        request=dataclasses.replace(
            case.request, objective="net_value", outcome_value_usd=10.0, incentive_cost_usd=1.0
        ),
    )
    rows = {r.key: r for r in compute_metrics(visible_at(net))}
    assert rows[("ad_a", "s1")].primary_value == 40.0  # 10 * (10 - 1) - 50
    best = solve(visible_at(net)).lines[0]
    assert (best.ad_id, best.scope_id) == ("ad_a", "s1")

    count = dataclasses.replace(
        case, request=dataclasses.replace(case.request, objective="max_confirmed_outcomes")
    )
    row = compute_metrics(visible_at(count))[0]
    assert row.primary_unit == "count"
    assert decision_metric_dict(row)["primary"]["value"] == 10


def test_ge_operator_and_per_scope_limit() -> None:
    case = make_case()
    ge = dataclasses.replace(
        case,
        request=dataclasses.replace(case.request, secondary_operator=">=", secondary_limit_pct=5),
    )
    assert {r.meets_limit for r in compute_metrics(visible_at(ge))} == {True}
    result = solve(visible_at(case), EngineOptions(per_scope_secondary_limit={"s1": 1.0}))
    assert {line.scope_id for line in result.lines} == {"s2"}


def test_options_exclude_force_only_shared_cap() -> None:
    view = visible_at(make_case())
    excluded = solve(view, EngineOptions(exclude=[Exclusion(ad_id="ad_a", reason="art")]))
    assert {line.ad_id for line in excluded.lines} == {"ad_b"}
    assert "art" in next(c.detail for c in excluded.candidates if c.binding == "excluded")
    only = solve(view, EngineOptions(force_only=[Target(ad_id="ad_b", scope_id="s2")]))
    assert [(line.ad_id, line.scope_id) for line in only.lines] == [("ad_b", "s2")]
    shared = solve(view, EngineOptions(shared_cap_usd=40))
    assert shared.allocated_cents == 4000


def test_single_block_without_a_price() -> None:
    view = visible_at(make_case())
    result = solve(view, EngineOptions(mode="single_block"))
    assert [(line.ad_id, line.amount_usd) for line in result.lines] == [("ad_a", 30.0)]
    reasons = {c.binding for c in result.candidates}
    assert "no_block_price" in reasons and "not_selected" not in reasons


def test_operator_helpers_and_formatting() -> None:
    assert passes(5, "<", 6) and passes(7, ">", 6) and not passes(7, "<=", 6)
    with pytest.raises(ValueError, match="operator"):
        passes(1, "==", 1)
    assert round2(5.125) == 5.12
    assert usd_json(5500) == 55 and usd_json(5550) == 55.5
    assert format_window(3000, 4000) == f"00:03{EN_DASH}00:04"
    assert format_window(4000, 7800) == f"00:04{EN_DASH}00:07.8"
    assert format_window(60_000, 125_500) == f"01:00{EN_DASH}02:05.5"
    assert short_date("2026-01-05") == "Jan 5"
    assert place("Northeast", "US") == "the Northeast" and place(None, "US") == "US"


def test_comparisons_and_segments() -> None:
    view = visible_at(make_case())
    analysis = analyze_comparison(view, "ab-1")
    assert analysis.arm_ids == ("arm_01", "arm_02")
    assert not analysis.arms[0].pooled
    assert analysis.arms[0].metric.primary_value == 5.0
    with pytest.raises(KeyError):
        analyze_comparison(view, "ab-late")
    (seg,) = segment_stats(view, ad_id="ad_a")
    assert seg.cta_per_100_playbacks == 5.0 and seg.retention_pct == 75.0
    assert seg.reference == f"00:03{EN_DASH}00:04"
    assert segment_stats(view, delivery_id="d2") == []
    assert segment_stats(view, ad_id="ad_b") == []


# -- test feasibility -----------------------------------------------------------------------------


def test_estimate_test_budget_and_deadline() -> None:
    est = estimate_test(
        TestInputs(
            budget_usd=166,
            rollout_allocated_usd=115,
            media_per_arm_usd=22,
            one_time_fees_usd=6,
            start_date=date(2026, 1, 28),
            needed_per_arm=15,
            assignable_per_arm_per_day=18,
            available_per_arm=34,
            review_days=2,
            result_due=date(2026, 1, 31),
        )
    )
    assert (est.estimated_cost_usd, est.available_for_test_usd, est.fits_budget) == (50, 51, True)
    assert est.result_date == date(2026, 1, 31) and est.fits_deadline is True
    short = estimate_test(
        TestInputs(
            budget_usd=150,
            rollout_allocated_usd=120,
            total_price_usd=22,
            start_date=date(2026, 2, 22),
            needed_per_arm=16,
            assignable_per_arm_per_day=16,
            available_per_arm=13,
            review_days=2,
            result_due=date(2026, 2, 25),
        )
    )
    assert short.audience_sufficient is False and short.fits_deadline is False
    plain = estimate_test(
        TestInputs(budget_usd=150, rollout_allocated_usd=120, media_per_arm_usd=25)
    )
    assert plain.fits_budget is False and plain.fits_deadline is None and plain.result_date is None


# -- checker --------------------------------------------------------------------------------------


def test_engine_plan_is_clean() -> None:
    case = make_case()
    assert check_plan(visible_at(case), plan_for(case)) == []


def test_checker_wrong_case() -> None:
    case = make_case()
    plan = plan_for(case, case_id="case_other")
    assert codes(check_plan(visible_at(case), plan)) == {"wrong_case"}


def _alloc(ad: str, sid: str, usd: float) -> dict[str, Any]:
    return {"ad_variant_id": ad, "scope": {"scope_id": sid}, "allocation_usd": usd}


@pytest.mark.parametrize(
    ("allocations", "unallocated", "expected"),
    [
        ([_alloc("ad_x", "s1", 10)], 140, {"unknown_ad"}),
        ([_alloc("ad_a", "zz", 10)], 140, {"unknown_scope"}),
        ([_alloc("ad_a", "s3", 10)], 140, {"ineligible_scope"}),
        ([_alloc("ad_p", "peer", 10)], 140, {"peer_ad", "ineligible_scope"}),
        ([_alloc("ad_a", "s1", 0)], 150, {"non_positive_amount"}),
        ([_alloc("ad_a", "s1", 10), _alloc("ad_a", "s1", 10)], 130, {"duplicate_allocation"}),
        ([_alloc("ad_a", "s1", 31)], 119, {"over_ad_limit"}),
        ([_alloc("ad_b", "s1", 101)], 49, {"over_scope_cap"}),
        ([_alloc("ad_b", "s2", 160)], 0, {"over_budget", "unallocated_mismatch"}),
        ([_alloc("ad_b", "s2", 10)], 100, {"unallocated_mismatch"}),
        ([_alloc("ad_a", "s2", 10)], 140, {"no_evidence"}),
    ],
)
def test_checker_allocation_rules(
    allocations: list[dict[str, Any]], unallocated: float, expected: set[str]
) -> None:
    case = make_case()
    plan = plan_for(case, allocations=allocations, unallocated_budget_usd=unallocated)
    assert codes(check_plan(visible_at(case), plan)) == expected


def test_checker_unfundable_and_shared_cap() -> None:
    case = dataclasses.replace(
        make_case(),
        secondary_reports=(SecondaryReport("r1", "d1", "bad_rate", 9, 20, 3, "2026-01-06", None),),
    )
    plan = plan_for(case, allocations=[_alloc("ad_a", "s1", 10)], unallocated_budget_usd=140)
    assert "unfundable" in codes(check_plan(visible_at(case), plan))
    base = make_case()
    opts = EngineOptions(shared_cap_usd=20)
    plan = plan_for(base, allocations=[_alloc("ad_a", "s1", 30)], unallocated_budget_usd=120)
    assert "over_shared_cap" in codes(check_plan(visible_at(base), plan, opts))


def test_checker_metric_rows() -> None:
    case = make_case()
    plan = plan_for(case)
    rows = plan.model_dump(exclude_unset=True)["decision_metrics"]
    rows[0]["primary"]["value"] = 99.0
    rows[0]["spend_usd"] = 1.0
    rows[0]["qualifying_outcomes"] = 3
    rows[1]["secondary"]["meets_limit"] = False
    ghost = dict(rows[0], ad_variant_id="ad_ghost")
    edited = plan_for(case, decision_metrics=[*rows[:2], ghost])
    violations = check_plan(visible_at(case), edited)
    assert codes(violations) == {"metric_mismatch", "unknown_metric_row"}
    assert codes(violations, "soft") == {"missing_metric_row"}
    assert sum(v.code == "metric_mismatch" for v in violations) == 4


def test_checker_comparisons_evidence_and_tests() -> None:
    case = make_case()
    comparisons = [
        {
            "status": "analyzed",
            "comparison_id": "ab-late",
            "arms": ["arm_01"],
            "varied": [],
            "held_fixed": [],
        },
        {
            "status": "analyzed",
            "comparison_id": "ab-1",
            "arms": ["arm_09"],
            "varied": [],
            "held_fixed": [],
        },
        {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["a", "b"],
            "varied": ["x"],
            "held_fixed": ["y"],
            "estimated_cost_usd": 10,
            "available_for_test_usd": 5,
            "fits_budget": True,
            "fits_deadline": True,
        },
    ]
    refs = [{"source_id": "o9", "detail": "after cutoff"}, {"source_id": "case_t", "detail": "ok"}]
    creative = [
        {"ad_variant_id": "ad_a", "element": "e", "proposed_change": "c", "source_id": "zz"}
    ]
    plan = plan_for(
        case, comparisons=comparisons, evidence_refs=refs, creative_recommendations=creative
    )
    tests = [TestInputs(budget_usd=150, rollout_allocated_usd=150, media_per_arm_usd=6)]
    found = codes(check_plan(visible_at(case), plan, test_inputs=tests))
    assert found == {
        "unknown_comparison",
        "unknown_arm",
        "test_available_mismatch",
        "test_fits_budget_mismatch",
        "test_cost_mismatch",
        "unknown_source",
    }
    deadline_case = [
        TestInputs(
            budget_usd=150,
            rollout_allocated_usd=150,
            media_per_arm_usd=5,
            start_date=date(2026, 1, 1),
            needed_per_arm=10,
            assignable_per_arm_per_day=1,
            result_due=date(2026, 1, 2),
        )
    ]
    found = codes(check_plan(visible_at(case), plan, test_inputs=deadline_case))
    assert "test_deadline_mismatch" in found


def test_used_up_shared_cap_is_not_room_left_unfunded() -> None:
    case = make_case()
    options = EngineOptions(shared_cap_usd=30)
    plan = plan_for(case, options)
    assert plan.unallocated_budget_usd == 120  # ad_a takes the whole cap; ad_b passes but gets 0
    assert check_plan(visible_at(case), plan, options) == []


def test_checker_soft_rules() -> None:
    case = make_case()
    plan = plan_for(case, allocations=[_alloc("ad_b", "s2", 10)], unallocated_budget_usd=140)
    soft = codes(check_plan(visible_at(case), plan), "soft")
    assert soft == {"differs_from_solver", "fundable_left_unfunded"}

    tie = dataclasses.replace(
        case,
        outcome_reports=(
            OutcomeReport("o1", "d1", "win", "outcome", 10, "2026-01-05", None, None),
            OutcomeReport("o2", "d2", "win", "outcome", 12, "2026-01-05", None, None),
        ),
        limits=(),
        scopes=(scope("s1", cap=50.0),),
    )
    view = visible_at(tie)
    assert solve(view).ties == ((("ad_a", "s1"), ("ad_b", "s1")),)
    plan = plan_for(tie)
    assert "unresolved_tie" in codes(check_plan(view, plan), "soft")
    resolved = plan_for(
        tie,
        creative_recommendations=[
            {
                "ad_variant_id": "ad_a",
                "element": "image",
                "proposed_change": "keep",
                "reference": "x",
            }
        ],
    )
    assert "unresolved_tie" not in codes(check_plan(view, resolved), "soft")
    assert hard_violations(check_plan(view, resolved)) == []
