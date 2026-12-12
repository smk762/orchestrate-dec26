"""Scored-set behaviour that has no worked sample.

Every assertion here is an INFERRED expectation (see docs/decision-rules.md,
section 9): the organisers publish no answers for scored cases. They pin the
engine's behaviour for each option and edge case so that a change is a
deliberate decision, not drift.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from campaign_agent.allocation import AllocationResult, solve
from campaign_agent.checker import check_plan, hard_violations
from campaign_agent.comparisons import EN_DASH, analyze_comparison, list_comparisons, segment_stats
from campaign_agent.cutoff import CaseView, visible_at
from campaign_agent.evidence import build_plan
from campaign_agent.metrics import compute_metrics
from campaign_agent.options import (
    EngineOptions,
    Exclusion,
    FixedLine,
    FixedOption,
    SecondaryOverride,
    Target,
)
from campaign_agent.repository import Repository

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def repo(dataset: Path) -> Repository:
    return Repository(dataset)


def view_of(repo: Repository, case_id: str) -> CaseView:
    return visible_at(repo.load_case(case_id))


def run(repo: Repository, case_id: str, **options: Any) -> AllocationResult:
    view = view_of(repo, case_id)
    opts = EngineOptions(**options)
    result = solve(view, opts)
    plan = build_plan(view, result, rationale="inferred")
    assert hard_violations(check_plan(view, plan, opts)) == []
    return result


def funded(result: AllocationResult) -> dict[tuple[str, str], float]:
    return {(line.ad_id, line.scope_id): line.amount_usd for line in result.lines}


# -- cutoff and metric edge cases ---------------------------------------------------------------


def test_limit_effective_after_cutoff_is_ignored_and_zero_limit_blocks(repo: Repository) -> None:
    view = view_of(repo, "case_62")
    assert [lim.limit_id for lim in view.announced_limits] == ["ad-limit_139"]
    assert view.current_limit("scope_674", "ad_135").max_spend_usd == 0  # type: ignore[union-attr]
    result = run(repo, "case_62")
    assert funded(result) == {("ad_136", "scope_675"): 62.0}
    blocked = next(c for c in result.candidates if c.ad_id == "ad_135")
    assert blocked.binding == "ad_limit" and blocked.amount_usd == 0


def test_null_scope_cap_means_uncapped(repo: Repository) -> None:
    assert funded(run(repo, "case_38")) == {("ad_67", "scope_329"): 145.0}


def test_rate_equal_to_limit_passes(repo: Repository) -> None:
    row = next(r for r in compute_metrics(view_of(repo, "case_38")) if r.ad_id == "ad_67")
    assert row.secondary_value == 8.0 and row.meets_limit is True


def test_latest_pending_secondary_beats_earlier_settled_one(repo: Repository) -> None:
    rows = {r.ad_id: r for r in compute_metrics(view_of(repo, "case_189"))}
    assert rows["ad_140"].secondary_status == "pending"
    assert funded(run(repo, "case_189")) == {("ad_139", "scope_415"): 130.0}


def test_zero_qualifying_outcomes_is_unavailable(repo: Repository) -> None:
    rows = {r.ad_id: r for r in compute_metrics(view_of(repo, "case_55"))}
    assert rows["ad_46"].primary_status == "unavailable"
    assert rows["ad_46"].primary_value is None and rows["ad_46"].qualifying_outcomes == 0


def test_pending_reconciliation_blocks_the_unproven_ad(repo: Repository) -> None:
    # Twin pair: settled on the cutoff day -> fund it; still pending -> only the limited backup.
    assert funded(run(repo, "case_43", min_confirmed_outcomes=9)) == {("ad_41", "scope_333"): 160}
    result = run(repo, "case_139", min_confirmed_outcomes=9)
    assert funded(result) == {("ad_42", "scope_386"): 80.0}
    assert result.unallocated_usd == 80


def test_min_confirmed_outcomes_gate(repo: Repository) -> None:
    result = run(repo, "case_43", min_confirmed_outcomes=15)
    assert funded(result) == {("ad_41", "scope_333"): 160.0}
    assert {c.ad_id: c.binding for c in result.candidates}["ad_42"] == "below_min_outcomes"


def test_operational_dashboard_rows_can_be_excluded(repo: Repository) -> None:
    view = view_of(repo, "case_164")
    default = {r.ad_id: r for r in compute_metrics(view)}
    assert default["ad_01"].qualifying_outcomes == 27  # latest row is the dashboard export
    opts = EngineOptions(exclude_definition_prefixes=["Operational dashboard export"])
    signed = {r.ad_id: r for r in compute_metrics(view, opts)}
    assert signed["ad_01"].qualifying_outcomes == 23
    assert signed["ad_01"].outcome_report_ids == ("outcome-report_1879",)
    by_id = EngineOptions(exclude_report_ids=["outcome-report_5212"])
    assert {r.ad_id: r for r in compute_metrics(view, by_id)}["ad_01"].qualifying_outcomes == 23


def test_pooled_arm_deliveries(repo: Repository) -> None:
    rows = {r.ad_id: r for r in compute_metrics(view_of(repo, "case_107"))}
    assert rows["ad_156"].delivery_ids == ("delivery_574", "delivery_575")
    assert rows["ad_156"].qualifying_outcomes == 168
    assert rows["ad_156"].spend_usd == 582.48
    assert (rows["ad_156"].numerator, rows["ad_156"].denominator) == (80, 936)


# -- options ------------------------------------------------------------------------------------


def test_shared_cap(repo: Repository) -> None:
    result = run(repo, "case_82", shared_cap_usd=110, shared_cap_ad_ids=["ad_135", "ad_136"])
    assert funded(result) == {("ad_135", "scope_1381"): 72.0, ("ad_136", "scope_1382"): 38.0}
    assert result.unallocated_usd == 15
    assert [c.binding for c in result.candidates[:2]] == ["ad_limit", "shared_cap"]


@pytest.mark.parametrize(
    ("case_id", "values", "winner"),
    [
        ("case_36", {"ad_09": 22, "ad_11": 25}, "ad_09"),
        ("case_532", {"ad_09": 18, "ad_11": 25}, "ad_11"),
    ],
)
def test_per_ad_value(
    repo: Repository, case_id: str, values: dict[str, float], winner: str
) -> None:
    result = run(repo, case_id, per_ad_value_usd=values)
    assert [line.ad_id for line in result.lines] == [winner]
    assert result.unallocated_usd == 0


def test_net_value_without_any_value_is_unavailable(repo: Repository) -> None:
    rows = compute_metrics(view_of(repo, "case_36"))
    assert {r.primary_status for r in rows} == {"unavailable"}


def test_single_block(repo: Repository) -> None:
    result = run(repo, "case_54", mode="single_block")
    assert funded(result) == {("ad_41", "scope_336"): 150.0}
    assert result.unallocated_usd == 10
    assert {p.ad_id: p.projected_outcomes for p in result.projections} == {"ad_41": 11, "ad_42": 7}


def test_full_budget_alternative(repo: Repository) -> None:
    result = run(
        repo,
        "case_59",
        mode="full_budget_alternative",
        per_ad_value_usd={"ad_101": 9.20, "ad_102": 6.30},
    )
    assert funded(result) == {("ad_101", "scope_340"): 135.0}
    nets = {p.ad_id: p.projected_net_value_usd for p in result.projections}
    assert nets == {"ad_101": 46.65, "ad_102": 26.0}


def test_full_budget_alternative_with_no_positive_net_funds_nothing(repo: Repository) -> None:
    result = run(
        repo,
        "case_470",
        mode="full_budget_alternative",
        per_ad_value_usd={"ad_101": 5.85, "ad_102": 7.10},
    )
    assert result.lines == () and result.unallocated_usd == 135
    assert {c.binding for c in result.candidates if c.scope_id == "scope_564"} == {
        "non_positive_net"
    }


@pytest.mark.parametrize(
    ("case_id", "scope_id", "numerator", "winner"),
    [("case_642", "scope_1462", 2, "ad_191"), ("case_643", "scope_1464", 3, "ad_107")],
)
def test_secondary_override_worst_case(
    repo: Repository, case_id: str, scope_id: str, numerator: int, winner: str
) -> None:
    assert [line.ad_id for line in run(repo, case_id).lines] == ["ad_107"]
    override = SecondaryOverride(
        ad_id="ad_191",
        scope_id=scope_id,
        numerator=numerator,
        denominator=100,
        reason="worst case: adjudicated misroutes plus every unresolved checkout",
    )
    result = run(repo, case_id, secondary_override=[override])
    assert [line.ad_id for line in result.lines] == [winner]


def _starbucks_options(seattle: str, boston: str) -> list[FixedOption]:
    def line(ad: str, scope: str, usd: float, out: float, num: float, den: float) -> FixedLine:
        return FixedLine(
            ad_id=ad,
            scope_id=scope,
            amount_usd=usd,
            projected_outcomes=out,
            projected_secondary_numerator=num,
            projected_secondary_denominator=den,
        )

    sea = line("ad_13", seattle, 60, 12, 3, 20)
    bos = line("ad_12", boston, 60, 8, 1, 20)
    return [
        FixedOption(name="seattle", lines=[sea]),
        FixedOption(name="boston", lines=[bos]),
        FixedOption(name="seattle+boston", lines=[sea, bos]),
        FixedOption(
            name="bundle",
            lines=[line("ad_13", seattle, 42, 10, 1, 12), line("ad_12", boston, 58, 7, 1, 18)],
        ),
    ]


def test_fixed_options_account_wide_limit(repo: Repository) -> None:
    result = run(repo, "case_293", fixed_options=_starbucks_options("scope_291", "scope_292"))
    assert funded(result) == {("ad_13", "scope_291"): 60.0, ("ad_12", "scope_292"): 60.0}
    assert [o.name for o in result.fixed_options if o.selected] == ["seattle+boston"]


def test_fixed_options_with_per_market_limit(repo: Repository) -> None:
    result = run(
        repo,
        "case_442",
        fixed_options=_starbucks_options("scope_293", "scope_294"),
        per_scope_secondary_limit={"scope_293": 12, "scope_294": 12},
    )
    assert funded(result) == {("ad_13", "scope_293"): 42.0, ("ad_12", "scope_294"): 58.0}
    assert result.unallocated_usd == 20


def test_fixed_option_over_an_ad_limit_is_infeasible(repo: Repository) -> None:
    too_big = FixedOption(
        name="too big", lines=[FixedLine(ad_id="ad_13", scope_id="scope_291", amount_usd=70)]
    )
    result = run(repo, "case_293", fixed_options=[too_big])
    assert result.lines == ()
    assert result.fixed_options[0].problems


def test_creative_exclusion_flips_the_cheaper_ad(repo: Repository) -> None:
    # case_71: the signed handoff needs forward-facing running footage with the training caption;
    # ad_201 plays the 31.7-35.8 s side profile of the same video (checked by extracting frames).
    assert [line.ad_id for line in run(repo, "case_71").lines] == ["ad_201"]
    exclusion = Exclusion(ad_id="ad_201", reason="side-profile footage fails ad-limit_820")
    assert [line.ad_id for line in run(repo, "case_71", exclude=[exclusion]).lines] == ["ad_200"]


def test_exact_tie_is_reported(repo: Repository) -> None:
    result = run(repo, "case_61")
    assert result.ties == ((("ad_63", "scope_1087"), ("ad_64", "scope_1087")),)
    chosen = run(repo, "case_61", force_only=[Target(ad_id="ad_64")])
    assert funded(chosen) == {("ad_64", "scope_1087"): 140.0}


def test_comparison_and_segments(repo: Repository) -> None:
    view = view_of(repo, "case_71")
    assert list_comparisons(view) == ["ab-test_71"]
    analysis = analyze_comparison(view, "ab-test_71")
    assert analysis.arm_ids == ("arm_01", "arm_02")
    assert analysis.arms[1].metric.qualifying_outcomes == 69
    segs = segment_stats(view, ad_id="ad_201")
    assert segs[0].reference == f"00:31.7{EN_DASH}00:33.011"
