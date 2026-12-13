"""Evaluator rules that once warned on correct plans (issue 26), on synthetic fixtures."""

# ruff: noqa: RUF001  (en dashes appear in age bands)

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from campaign_agent.comparisons import analyze_comparison
from campaign_agent.contract import Plan
from campaign_agent.cutoff import CaseView, visible_at
from campaign_agent.evaluate import _describes_image, unmatched_numbers
from campaign_agent.repository import AbTestRow, AdLimit, CaseData, OutcomeReport, SecondaryReport
from tests.evaluator_support import tiny_case, tiny_plan
from tests.unit.test_evaluate import BASE_ROLES, analyzed, codes, evaluate, trace

pytestmark = pytest.mark.unit

QUESTION = (
    "Compare the arms. The audit covers a fixed 100-checkout cohort: 98 have been adjudicated "
    "and two are unresolved. Keep the 10% limit."
)


def rich_view() -> CaseView:
    """comparison_1 where arm_a also holds delivery_3 (ineligible scope) and older reports."""
    base = tiny_case()
    case = replace(
        base,
        request=replace(base.request, question=QUESTION),
        ab_tests=(
            *base.ab_tests,
            AbTestRow(
                "comparison_1",
                "arm_a",
                "delivery_3",
                "random",
                "headline",
                "audience",
                "2026-01-08",
            ),
        ),
        outcome_reports=(
            *base.outcome_reports,
            OutcomeReport(
                "outcome_old", "delivery_1", "signup", "outcome", 7, "2026-01-06", None, None
            ),
        ),
        secondary_reports=(
            *base.secondary_reports,
            SecondaryReport(
                "secondary_old", "delivery_1", "uninstall_rate", 3, 90, 7, "2026-01-06", None
            ),
        ),
    )
    return visible_at(case)


def unmatched(finding: str) -> list[str]:
    view = rich_view()
    return unmatched_numbers(finding, analyze_comparison(view, "comparison_1"), view)


# -- comparison_number_unmatched ------------------------------------------------------------


def test_pooled_values_still_match_and_unknown_values_still_warn() -> None:
    assert unmatched("arm_a pooled $60 for 20 outcomes, 1.5% (3/200)") == []
    assert unmatched("arm_a cost $9.99") == ["$9.99"]


def test_per_delivery_values_of_an_arm_including_ineligible_scope_match() -> None:
    # delivery_3 is in the ineligible scope_2 but belongs to arm_a.
    assert unmatched("delivery_3 alone: $20, 10 outcomes, $2.00 each, 1.00% (1/100)") == []
    assert unmatched("delivery_1 alone: $40, 10 outcomes, $4.00 each, 2% (2/100)") == []


def test_superseded_report_counts_match() -> None:
    assert unmatched("Earlier reports of 7 and 90 are superseded; the 3/90 was replaced.") == []


def test_request_values_match() -> None:
    assert unmatched("Both meet the 10% limit within the $100 budget.") == []
    assert unmatched("Both meet the 11% limit") == ["11%"]


def test_ids_dates_ranges_and_durations_are_not_measurements() -> None:
    text = (
        "Control ad_1 in delivery_3 and deliveries 698 and 699 pooled; reports 5232, 5233 "
        "and 4391. On 2026-07-17 for iOS 25-34, 18–24 and 18+ at 00:04, a 3.9s cut "
        "and an 11.968 s file, in ab-test_52."
    )
    assert unmatched(text) == []
    assert unmatched("ad_1 on 2026-07-17 spent $9.99") == ["$9.99"]


def test_a_range_digit_is_not_hidden_when_it_is_a_stated_measurement() -> None:
    assert unmatched("only 77 outcomes in 25-34") == ["77"]


def test_explicit_arithmetic_with_matched_operands_does_not_warn() -> None:
    # 1/100 is matched through delivery_3; 0 among 98 and the 100 come from the question.
    assert unmatched("misrouting 1/100 = 1% and 0 among 98 adjudicated, denominator 100") == []
    # 1/98 = 1.02% is arithmetic on stated operands, shown explicitly.
    assert unmatched("1/98 = 1.02%") == []
    # A bound that is not shown as arithmetic on matched operands still warns.
    assert unmatched("worst case 3.5%") == ["3.5%"]
    assert unmatched("1/97 = 1.03%") == ["97", "1.03%"]


def test_unmatched_numbers_without_a_view_keeps_pooled_behaviour() -> None:
    analysis = analyze_comparison(visible_at(tiny_case()), "comparison_1")
    assert unmatched_numbers("arm_a cost $9.99 in delivery_1", analysis) == ["$9.99"]


def test_the_warning_survives_in_a_case_evaluation() -> None:
    finding = "arm_a cost $9.99 and 10% limit on delivery_3 for 2026-07-17"
    plan = tiny_plan(comparisons=[analyzed(finding=finding)])
    ev = evaluate(plan, trace(*BASE_ROLES, "comparisons"))
    f = next(f for f in ev.findings if f.code == "comparison_number_unmatched")
    assert "$9.99" in f.message and "10%" not in f.message


# -- creative_not_retrieved -----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Keep the image unchanged.",
        "Same image and CTA as ad_143.",
        "Keep the image, CTA and audience unchanged.",
        "retain the original body copy, image and Install Now CTA unchanged",
        "image",
        "Fund ad_28 (image) in scope_766 with the full $145.",
        "Fund ad_34 (single image) in Mumbai.",
        "The ad_34 image projects 24 orders.",
        "caption-only with no image or video",
        "ad_28 copy and image base",
    ],
)
def test_naming_an_image_to_keep_it_fixed_is_not_a_description(text: str) -> None:
    assert not _describes_image(text)
    plan = tiny_plan(rationale=text)
    assert "creative_not_retrieved" not in codes(evaluate(plan))


@pytest.mark.parametrize(
    "text",
    [
        "The opening frame shows a dark background with a logo.",
        "The image of a family at a kitchen table wins.",
        "Fund ad_123 (open-ear earbuds image) with the full $155.",
        "Fund ad_86 (home-themed image, Shop Now).",
        "The on-screen text reads Save 20%.",
        "The footage shows the phone being unboxed.",
    ],
)
def test_stating_what_an_image_shows_needs_inspection(text: str) -> None:
    assert _describes_image(text)
    plan = tiny_plan(rationale=text)
    assert "creative_not_retrieved" in codes(evaluate(plan), "warn")
    assert "creative_not_retrieved" not in codes(evaluate(plan, trace(*BASE_ROLES, "creative")))


def test_held_fixed_image_in_a_comparison_does_not_warn() -> None:
    comp = {
        "status": "proposed",
        "comparison_id": None,
        "arms": ["control", "treatment"],
        "varied": ["CTA label only"],
        "held_fixed": ["opening line", "image", "audience"],
        "decision_rule": "Switch if cost per signup falls and the uninstall rate stays within 10%.",
    }
    assert "creative_not_retrieved" not in codes(evaluate(tiny_plan(comparisons=[comp])))


def test_a_timestamp_still_needs_segments_or_inspection() -> None:
    plan = tiny_plan(rationale="At 00:03–00:04 the cut lands.")
    assert "creative_not_retrieved" in codes(evaluate(plan), "warn")
    assert "creative_not_retrieved" not in codes(evaluate(plan, trace(*BASE_ROLES, "segments")))


# -- limit_not_in_force ---------------------------------------------------------------------


def plan_citing(detail: str, *, allocation: tuple[str, str, float] | None = None) -> Plan:
    data = tiny_plan().model_dump(mode="json", exclude_unset=True)
    data["evidence_refs"].append({"source_id": "limit_future", "detail": detail})
    if allocation is not None:
        ad, scope, amount = allocation
        data["allocations"].append(
            {"ad_variant_id": ad, "scope": {"scope_id": scope}, "allocation_usd": amount}
        )
    return Plan.model_validate(data)


@pytest.mark.parametrize(
    "detail",
    [
        "$10 limit for ad_2 takes effect 2026-01-20, after the cutoff",
        "$10 limit effective 2026-01-20, after cutoff, not binding today",
        "announced $10 limit for ad_2, not in force at cutoff",
        "announced limit effective 2026-01-20 is after the cutoff and does not constrain today",
        "The $10 limit is NOT YET IN EFFECT",
    ],
)
def test_a_citation_that_says_not_in_force_is_info(detail: str) -> None:
    ev = evaluate(plan_citing(detail))
    assert "limit_not_in_force" not in codes(ev)
    f = next(f for f in ev.findings if f.code == "announced_limit_cited_as_not_in_force")
    assert f.severity == "info" and f.sources == ("limit_future",)


@pytest.mark.parametrize("detail", ["cited", "Next window of $10 for ad_2", "$10 limit for ad_2"])
def test_a_citation_that_does_not_say_so_still_warns(detail: str) -> None:
    ev = evaluate(plan_citing(detail))
    assert "limit_not_in_force" in codes(ev, "warn")
    assert "announced_limit_cited_as_not_in_force" not in codes(ev)


def test_other_citation_kinds_carry_no_detail_and_warn() -> None:
    plan = tiny_plan(
        creative_recommendations=[
            {
                "ad_variant_id": "ad_1",
                "element": "opening",
                "proposed_change": "Shorter",
                "reference": "the copy",
                "source_id": "limit_future",
            }
        ]
    )
    assert "limit_not_in_force" in codes(evaluate(plan), "warn")


def test_allocation_equal_to_the_announced_amount_keeps_the_warning() -> None:
    detail = "$10 limit for ad_2 takes effect 2026-01-20, after the cutoff"
    ev = evaluate(plan_citing(detail, allocation=("ad_2", "scope_1", 10.0)))
    f = next(f for f in ev.findings if f.code == "limit_not_in_force")
    assert f.severity == "warn" and "equals the announced amount" in f.message
    assert "announced_limit_cited_as_not_in_force" not in codes(ev)
    # A different amount, or another scope, is not the announced limit being applied.
    other = evaluate(plan_citing(detail, allocation=("ad_2", "scope_1", 11.0)))
    assert "announced_limit_cited_as_not_in_force" in codes(other)


def test_allocation_equal_to_the_limit_in_force_is_not_funding_the_announced_one() -> None:
    base: CaseData = tiny_case()
    same = AdLimit("limit_now", "scope_1", "ad_2", 10.0, None, "2026-01-01", "2026-01-01", "Now.")
    case = replace(base, limits=(*base.limits, same))
    data: dict[str, Any] = tiny_plan().model_dump(mode="json", exclude_unset=True)
    data["evidence_refs"].append(
        {"source_id": "limit_future", "detail": "takes effect later, after the cutoff"}
    )
    data["allocations"].append(
        {"ad_variant_id": "ad_2", "scope": {"scope_id": "scope_1"}, "allocation_usd": 10.0}
    )
    from campaign_agent.evaluate import evaluate_case

    ev, _ = evaluate_case(case, Plan.model_validate(data), trace(*BASE_ROLES))
    assert "announced_limit_cited_as_not_in_force" in codes(ev, "info")
    assert "limit_not_in_force" not in codes(ev)
