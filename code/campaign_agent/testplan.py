"""Feasibility of a proposed A/B test (rule 6).

Verified on case_636/637: cost = arms x media per arm + one-time fees;
available = budget - rollout allocations; fits_budget = cost <= available.
Timing (inferred from the limit texts, e.g. ad-limit_10): the start date is
day zero; add ceil(needed per arm / assignable per arm per day) delivery days,
then the review days; the result must land on or before the due date, and
each arm needs enough available people.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

from pydantic import BaseModel, ConfigDict, Field


class TestInputs(BaseModel):
    """Every input explicit; the caller reads them from the request or a limit's reason text."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    __test__ = False  # not a pytest class

    budget_usd: float = Field(ge=0)
    rollout_allocated_usd: float = Field(ge=0)
    arms: int = Field(default=2, ge=1)
    media_per_arm_usd: float = Field(default=0, ge=0)
    one_time_fees_usd: float = Field(default=0, ge=0)
    total_price_usd: float | None = Field(default=None, ge=0)
    """A quoted all-in price for the slot; replaces arms x media + fees when given."""
    start_date: date | None = None
    needed_per_arm: int | None = Field(default=None, ge=0)
    assignable_per_arm_per_day: int | None = Field(default=None, gt=0)
    available_per_arm: int | None = Field(default=None, ge=0)
    review_days: int = Field(default=0, ge=0)
    result_due: date | None = None


class TestEstimate(BaseModel):
    model_config = ConfigDict(frozen=True)
    __test__ = False

    estimated_cost_usd: float
    available_for_test_usd: float
    fits_budget: bool
    delivery_days: int | None
    result_date: date | None
    audience_sufficient: bool | None
    fits_deadline: bool | None
    """None when no due date was given: then omit ``fits_deadline`` from the comparison."""


def estimate_test(inputs: TestInputs) -> TestEstimate:
    if inputs.total_price_usd is not None:
        cost = inputs.total_price_usd
    else:
        cost = inputs.arms * inputs.media_per_arm_usd + inputs.one_time_fees_usd
    cost_cents = round(cost * 100)
    available_cents = round(inputs.budget_usd * 100) - round(inputs.rollout_allocated_usd * 100)

    delivery_days: int | None = None
    result: date | None = None
    if inputs.needed_per_arm is not None and inputs.assignable_per_arm_per_day:
        delivery_days = math.ceil(inputs.needed_per_arm / inputs.assignable_per_arm_per_day)
        if inputs.start_date is not None:
            result = inputs.start_date + timedelta(days=delivery_days + inputs.review_days)
    sufficient: bool | None = None
    if inputs.needed_per_arm is not None and inputs.available_per_arm is not None:
        sufficient = inputs.available_per_arm >= inputs.needed_per_arm
    fits_deadline: bool | None = None
    if inputs.result_due is not None:
        fits_deadline = (
            result is not None and result <= inputs.result_due and sufficient is not False
        )
    return TestEstimate(
        estimated_cost_usd=cost_cents / 100,
        available_for_test_usd=available_cents / 100,
        fits_budget=cost_cents <= available_cents,
        delivery_days=delivery_days,
        result_date=result,
        audience_sufficient=sufficient,
        fits_deadline=fits_deadline,
    )
