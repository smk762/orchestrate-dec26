"""Typed options the agent passes to the engine.

Design (ADR 0003): code owns every number, the model owns judgement. The model
reads the question and the creatives, decides which special rule applies and
states it here explicitly; the engine never parses question text. Every field
defaults to the sample-verified behaviour, so ``EngineOptions()`` reproduces
the 37 worked answers.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SolveMode = Literal["greedy", "single_block", "full_budget_alternative"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Target(_Strict):
    """An ad, optionally restricted to one scope (``scope_id=None`` means every scope)."""

    ad_id: str
    scope_id: str | None = None

    def matches(self, ad_id: str, scope_id: str) -> bool:
        return self.ad_id == ad_id and (self.scope_id is None or self.scope_id == scope_id)


class Exclusion(Target):
    """Withhold money from an ad (or ad in one scope); ``reason`` cites the creative evidence."""

    reason: str = Field(min_length=1)


class SecondaryOverride(_Strict):
    """A caller-supplied secondary count used for eligibility instead of the report.

    For a pending audit whose bound is stated in the request, e.g. the worst
    case "0 of 98 adjudicated + 2 unresolved, denominator 100" -> 2 / 100.
    The decision-metric row still reports the recorded (pending) status.
    """

    ad_id: str
    scope_id: str
    numerator: int = Field(ge=0)
    denominator: int = Field(gt=0)
    reason: str = Field(min_length=1)


class FixedLine(_Strict):
    ad_id: str
    scope_id: str
    amount_usd: float = Field(gt=0)
    projected_outcomes: float | None = Field(default=None, ge=0)
    projected_secondary_numerator: float | None = Field(default=None, ge=0)
    projected_secondary_denominator: float | None = Field(default=None, gt=0)


class FixedOption(_Strict):
    """One indivisible booking alternative (a bundle of lines bought together or not at all).

    Options are mutually exclusive; to allow two standalone buys together, pass
    their combination as its own option.
    """

    name: str = Field(min_length=1)
    lines: list[FixedLine] = Field(min_length=1)


class EngineOptions(_Strict):
    # Metric inputs.
    exclude_report_ids: list[str] = Field(default_factory=list)
    """Outcome/secondary report ids that must not count (e.g. an operational dashboard export)."""
    exclude_definition_prefixes: list[str] = Field(default_factory=list)
    """Outcome rows whose measurement_definition starts with any prefix do not count."""
    per_ad_value_usd: dict[str, float] = Field(default_factory=dict)
    """Value per qualifying outcome by ad, overriding the request's ``outcome_value_usd``."""

    # Allocation rules.
    mode: SolveMode = "greedy"
    shared_cap_usd: float | None = Field(default=None, ge=0)
    shared_cap_ad_ids: list[str] = Field(default_factory=list)
    """Ads covered by ``shared_cap_usd``; empty means every ad."""
    min_confirmed_outcomes: int | None = Field(default=None, ge=0)
    exclude: list[Exclusion] = Field(default_factory=list)
    force_only: list[Target] = Field(default_factory=list)
    """If non-empty, only these ads/scopes may receive money."""
    fixed_options: list[FixedOption] = Field(default_factory=list)
    """If non-empty, choose among these bundles instead of greedy allocation."""
    secondary_override: list[SecondaryOverride] = Field(default_factory=list)
    per_scope_secondary_limit: dict[str, float] = Field(default_factory=dict)
    """Extra per-scope limit (same operator as the request), applied on top of the request's."""
