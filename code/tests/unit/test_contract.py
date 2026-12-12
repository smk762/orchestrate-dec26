from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from campaign_agent.contract import (
    COMPARISON_STATUSES,
    CSV_HEADER,
    METRIC_STATUSES,
    Allocation,
    Comparison,
    CreativeRecommendation,
    DecisionMetric,
    EvidenceRef,
    Plan,
    PrimaryMetric,
    SecondaryMetric,
)
from tests.factories import plan_payload

pytestmark = pytest.mark.unit


def _secondary(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "rate",
        "value": 4,
        "unit": "percent",
        "status": "confirmed",
        "operator": "<=",
        "limit": 10,
        "meets_limit": True,
    }
    return base | overrides


def _comparison(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": ["a", "b"],
        "varied": ["opening"],
        "held_fixed": ["audience"],
    }
    return base | overrides


def test_header_constant_is_exact() -> None:
    assert CSV_HEADER == (
        "case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,"
        "creative_recommendations_json,comparisons_json,evidence_refs_json,rationale"
    )


def test_status_vocabularies() -> None:
    assert set(METRIC_STATUSES) == {
        "confirmed",
        "pending",
        "unavailable",
        "partial_window",
        "projected",
    }
    assert set(COMPARISON_STATUSES) == {"analyzed", "proposed"}


def test_valid_plan_parses() -> None:
    plan = Plan.model_validate(plan_payload())
    assert plan.allocations[0].scope.scope_id == "scope_110"
    assert plan.allocations[0].allocation_usd == 55


def test_negative_allocation_rejected() -> None:
    with pytest.raises(ValidationError):
        Allocation.model_validate(
            {"ad_variant_id": "ad_1", "scope": {"scope_id": "s"}, "allocation_usd": -1}
        )


def test_zero_allocation_accepted() -> None:
    assert (
        Allocation.model_validate(
            {"ad_variant_id": "ad_1", "scope": {"scope_id": "s"}, "allocation_usd": 0}
        ).allocation_usd
        == 0
    )


def test_allocation_requires_scope_id() -> None:
    with pytest.raises(ValidationError):
        Allocation.model_validate({"ad_variant_id": "ad_1", "scope": {}, "allocation_usd": 1})


def test_negative_unallocated_rejected() -> None:
    with pytest.raises(ValidationError):
        Plan.model_validate(plan_payload() | {"unallocated_budget_usd": -0.01})


def test_plan_rejects_unknown_top_level_field() -> None:
    with pytest.raises(ValidationError):
        Plan.model_validate(plan_payload() | {"surprise": 1})


@pytest.mark.parametrize("status", ["pending", "unavailable"])
def test_valueless_status_with_value_rejected(status: str) -> None:
    with pytest.raises(ValidationError, match="requires value null"):
        PrimaryMetric.model_validate({"name": "n", "value": 3, "unit": "USD", "status": status})


@pytest.mark.parametrize("status", ["pending", "unavailable"])
def test_valueless_status_with_null_value_accepted(status: str) -> None:
    metric = PrimaryMetric.model_validate(
        {"name": "n", "value": None, "unit": "USD", "status": status}
    )
    assert metric.value is None


@pytest.mark.parametrize("status", ["partial_window", "projected", "confirmed"])
def test_valued_statuses_accept_numbers(status: str) -> None:
    assert (
        PrimaryMetric.model_validate(
            {"name": "n", "value": 3.5, "unit": "USD", "status": status}
        ).value
        == 3.5
    )


def test_unknown_metric_status_rejected() -> None:
    with pytest.raises(ValidationError):
        PrimaryMetric.model_validate({"name": "n", "value": 1, "unit": "u", "status": "settled"})


@pytest.mark.parametrize("verdict", [True, False])
def test_null_value_cannot_carry_a_verdict(verdict: bool) -> None:
    with pytest.raises(ValidationError, match="meets_limit must be null"):
        SecondaryMetric.model_validate(
            _secondary(value=None, status="partial_window", meets_limit=verdict)
        )


def test_null_value_with_null_verdict_accepted() -> None:
    metric = SecondaryMetric.model_validate(
        _secondary(value=None, status="pending", meets_limit=None)
    )
    assert metric.meets_limit is None


def test_value_with_null_verdict_accepted() -> None:
    assert SecondaryMetric.model_validate(_secondary(meets_limit=None)).meets_limit is None


def test_secondary_extra_fields_preserved() -> None:
    metric = SecondaryMetric.model_validate(_secondary(numerator=1, denominator=25))
    assert metric.model_extra == {"numerator": 1, "denominator": 25}


def test_decision_metric_allows_extra_fields() -> None:
    metric = DecisionMetric.model_validate(
        {
            "ad_variant_id": "ad_1",
            "scope": {"scope_id": "s"},
            "primary": {"name": "n", "value": 1, "unit": "USD", "status": "confirmed"},
            "secondary": _secondary(),
            "spend_usd": 12.5,
        }
    )
    assert metric.model_extra == {"spend_usd": 12.5}


def test_analyzed_comparison_needs_id() -> None:
    with pytest.raises(ValidationError, match="needs a comparison_id"):
        Comparison.model_validate(_comparison(status="analyzed", comparison_id=None))


def test_analyzed_comparison_with_id_accepted() -> None:
    assert (
        Comparison.model_validate(
            _comparison(status="analyzed", comparison_id="ab-test_01")
        ).comparison_id
        == "ab-test_01"
    )


def test_proposed_comparison_with_id_rejected() -> None:
    with pytest.raises(ValidationError, match="must have comparison_id null"):
        Comparison.model_validate(_comparison(status="proposed", comparison_id="ab-test_01"))


def test_comparison_lists_must_be_lists_of_strings() -> None:
    with pytest.raises(ValidationError):
        Comparison.model_validate(_comparison(arms="a versus b"))


def test_comparison_cost_fields_accepted() -> None:
    comparison = Comparison.model_validate(
        _comparison(
            estimated_cost_usd=40,
            available_for_test_usd=45,
            fits_budget=True,
            fits_deadline=False,
        )
    )
    assert comparison.fits_budget is True
    assert comparison.fits_deadline is False


def test_negative_test_cost_rejected() -> None:
    with pytest.raises(ValidationError):
        Comparison.model_validate(_comparison(estimated_cost_usd=-1))


def test_creative_recommendation_nullable_ad_and_optionals() -> None:
    rec = CreativeRecommendation.model_validate(
        {"ad_variant_id": None, "element": "new video", "proposed_change": "brief"}
    )
    assert rec.ad_variant_id is None
    assert rec.reference is None


def test_creative_recommendation_requires_element() -> None:
    with pytest.raises(ValidationError):
        CreativeRecommendation.model_validate({"ad_variant_id": "ad_1", "proposed_change": "x"})


def test_evidence_ref_requires_both_fields() -> None:
    with pytest.raises(ValidationError):
        EvidenceRef.model_validate({"source_id": "x"})


def test_rationale_cr_is_folded_to_lf() -> None:
    plan = Plan.model_validate(plan_payload() | {"rationale": "a\r\nb\rc"})
    assert plan.rationale == "a\nb\nc"
