"""The published ``output.csv`` contract as typed models.

Models are deliberately tolerant of extra keys: the problem statement invites
forecasts, uncertainty bounds and feasibility fields, and the worked samples
carry fields such as ``spend_usd`` that are not in the field guide. Strictness
is reserved for the rules the evaluator relies on.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CSV_COLUMNS: Final[tuple[str, ...]] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)
CSV_HEADER: Final[str] = ",".join(CSV_COLUMNS)

JSON_COLUMNS: Final[tuple[str, ...]] = tuple(c for c in CSV_COLUMNS if c.endswith("_json"))

METRIC_STATUSES: Final[tuple[str, ...]] = (
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
)
COMPARISON_STATUSES: Final[tuple[str, ...]] = ("analyzed", "proposed")

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
ComparisonStatus = Literal["analyzed", "proposed"]

# Statuses in which the contract says no usable value exists yet.
VALUELESS_STATUSES: Final[frozenset[str]] = frozenset({"pending", "unavailable"})

NonNegativeUsd = Annotated[float, Field(ge=0)]


class _Open(BaseModel):
    """Base for models that accept and preserve unknown keys."""

    model_config = ConfigDict(extra="allow")


class Scope(_Open):
    scope_id: str


class Allocation(_Open):
    ad_variant_id: str
    scope: Scope
    allocation_usd: NonNegativeUsd


class PrimaryMetric(_Open):
    name: str
    value: float | None
    unit: str
    status: MetricStatus

    @model_validator(mode="after")
    def _valueless_status_has_no_value(self) -> Self:
        # A pending or unavailable metric reporting a number would be an invented figure.
        if self.status in VALUELESS_STATUSES and self.value is not None:
            raise ValueError(f"status {self.status!r} requires value null")
        return self


class SecondaryMetric(PrimaryMetric):
    operator: str
    limit: float | None
    meets_limit: bool | None

    @model_validator(mode="after")
    def _limit_verdict_needs_a_value(self) -> Self:
        # A pass/fail verdict with nothing measured would be unsupported.
        if self.value is None and self.meets_limit is not None:
            raise ValueError("meets_limit must be null when value is null")
        return self


class DecisionMetric(_Open):
    ad_variant_id: str | None = None
    scope: Scope | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendation(_Open):
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class Comparison(_Open):
    status: ComparisonStatus
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: NonNegativeUsd | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _id_matches_status(self) -> Self:
        # Only recorded tests have IDs; inventing one for a proposal would fake evidence.
        if self.status == "analyzed" and self.comparison_id is None:
            raise ValueError("an analyzed comparison needs a comparison_id")
        if self.status == "proposed" and self.comparison_id is not None:
            raise ValueError("a proposed comparison must have comparison_id null")
        return self


class EvidenceRef(_Open):
    source_id: str
    detail: str


class Plan(BaseModel):
    """One row of ``output.csv``."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    allocations: list[Allocation]
    unallocated_budget_usd: NonNegativeUsd
    decision_metrics: list[DecisionMetric]
    creative_recommendations: list[CreativeRecommendation]
    comparisons: list[Comparison]
    evidence_refs: list[EvidenceRef]
    rationale: str

    @field_validator("rationale")
    @classmethod
    def _lf_only(cls, value: str) -> str:
        # The file must be LF-only; fold stray CR/CRLF in prose instead of failing the row.
        return value.replace("\r\n", "\n").replace("\r", "\n")
