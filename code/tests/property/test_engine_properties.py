"""Invariants of the cutoff gate, metrics, solver and checker on synthetic cases."""

from __future__ import annotations

import dataclasses
import random

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from campaign_agent.allocation import solve
from campaign_agent.checker import check_plan, hard_violations
from campaign_agent.cutoff import CaseView, visible_at
from campaign_agent.evidence import build_plan
from campaign_agent.metrics import compute_metrics
from campaign_agent.repository import CaseData
from tests.property.case_strategies import cases, day, options_for, shuffled

pytestmark = pytest.mark.property

SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _visible_ids(view: CaseView) -> set[str]:
    return (
        {r.report_id for r in view.outcome_reports}
        | {r.report_id for r in view.secondary_reports}
        | {lim.limit_id for lim in view.limits}
        | {lim.limit_id for lim in view.announced_limits}
        | {f"{r.comparison_id}/{r.delivery_id}" for r in view.ab_tests}
        | {s.segment_report_id for s in view.segments}
        | {d.delivery_id for d in view.deliveries}
    )


@SETTINGS
@given(case=cases(), a=st.integers(0, 24), b=st.integers(0, 24))
def test_earlier_cutoff_never_adds_rows(case: CaseData, a: int, b: int) -> None:
    early, late = sorted((a, b))
    early_view = visible_at(case, day(early))
    late_view = visible_at(case, day(late))
    assert {lim.limit_id for lim in early_view.limits} <= {lim.limit_id for lim in late_view.limits}
    assert _visible_ids(early_view) <= _visible_ids(late_view)


@SETTINGS
@given(case=cases())
def test_nothing_visible_after_cutoff(case: CaseData) -> None:
    view = visible_at(case)
    rows = [*view.outcome_reports, *view.secondary_reports, *view.ab_tests, *view.segments]
    assert all(r.reported_on <= view.as_of for r in rows)
    assert all(lim.effective_on <= view.as_of for lim in view.limits)
    assert all(lim.effective_on > view.as_of for lim in view.announced_limits)
    assert all(d.delivery_date <= view.as_of for d in view.deliveries)


def test_case_view_cannot_be_built_directly() -> None:
    fields = {f.name: None for f in dataclasses.fields(CaseView)}
    fields["_gate"] = object()
    with pytest.raises(TypeError):
        CaseView(**fields)  # type: ignore[arg-type]


@SETTINGS
@given(case=cases())
def test_pending_latest_secondary_has_no_value(case: CaseData) -> None:
    view = visible_at(case)
    for row in compute_metrics(view):
        latest = [r for r in view.secondary_reports if r.report_id in row.secondary_report_ids]
        if any(r.numerator is None for r in latest):
            assert row.secondary_status in ("pending", "unavailable")
            assert row.secondary_value is None and row.meets_limit is None
        if row.secondary_status != "confirmed":
            assert row.secondary_value is None
            assert row.meets_limit is None
        if row.primary_status != "confirmed":
            assert row.primary_value is None


@SETTINGS
@given(data=st.data(), case=cases())
def test_solver_output_passes_every_hard_rule(data: st.DataObject, case: CaseData) -> None:
    view = visible_at(case)
    options = data.draw(options_for(case))
    result = solve(view, options)
    plan = build_plan(view, result, rationale="synthetic")
    assert hard_violations(check_plan(view, plan, options)) == []
    assert result.unallocated_cents + result.allocated_cents == result.budget_cents
    assert result.unallocated_cents >= 0


@SETTINGS
@given(case=cases(), extra=st.integers(0, 50_000))
def test_allocation_is_monotone_in_budget(case: CaseData, extra: int) -> None:
    richer = dataclasses.replace(
        case,
        request=dataclasses.replace(case.request, budget_usd=case.request.budget_usd + extra / 100),
    )
    assert solve(visible_at(richer)).allocated_cents >= solve(visible_at(case)).allocated_cents


@SETTINGS
@given(case=cases())
def test_failing_or_pending_secondary_is_never_funded(case: CaseData) -> None:
    result = solve(visible_at(case))
    rows = {r.key: r for r in result.metrics}
    for line in result.lines:
        row = rows[(line.ad_id, line.scope_id)]
        assert row.secondary_status == "confirmed" and row.meets_limit is True
        assert row.primary_status == "confirmed" and row.qualifying_outcomes


@SETTINGS
@given(case=cases())
def test_zero_budget_and_caps_fund_nothing(case: CaseData) -> None:
    zero = dataclasses.replace(
        case,
        request=dataclasses.replace(case.request, budget_usd=0.0),
        scopes=tuple(dataclasses.replace(s, max_spend_usd=0.0) for s in case.scopes),
    )
    result = solve(visible_at(zero))
    assert result.lines == ()
    assert result.unallocated_cents == 0


@SETTINGS
@given(case=cases(), seed=st.integers(0, 10_000))
def test_solver_ignores_row_order(case: CaseData, seed: int) -> None:
    first = solve(visible_at(case))
    again = solve(visible_at(case))
    permuted = solve(visible_at(shuffled(case, random.Random(seed))))
    for other in (again, permuted):
        assert other.lines == first.lines
        assert sorted(other.metrics, key=lambda r: r.key) == sorted(
            first.metrics, key=lambda r: r.key
        )
