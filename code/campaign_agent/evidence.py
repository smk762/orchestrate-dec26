"""Code-assembled evidence references and plan skeleton (rule 8).

The worked samples cite, in order: the case, each eligible scope, the
qualifying outcome report and secondary report behind every metric row, the
ad limits in force, and the deliveries behind every funded (ad, scope). The
model appends case-specific references (trap deliveries, ads whose copy it
quotes, comparisons, segments) through ``extra_evidence_refs``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Any

from campaign_agent.allocation import AllocationResult, usd_json
from campaign_agent.contract import Plan
from campaign_agent.cutoff import CaseView
from campaign_agent.metrics import decision_metric_dict

_ARTICLE_REGIONS = ("Northeast", "Midwest", "West Coast", "United States", "Southeast", "Southwest")


def short_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.strftime('%b')} {d.day}"


def place(region: str | None, country: str) -> str:
    name = region or country
    return f"the {name}" if name in _ARTICLE_REGIONS else name


def _money(usd: float | None) -> str:
    return "none recorded" if usd is None else f"${usd_json(round(usd * 100))}"


def _objective_phrase(view: CaseView) -> str:
    req = view.request
    event = req.success_event.replace("_", " ")
    if req.objective == "cost_per_outcome":
        return f"Lower cost per {event}."
    if req.objective == "net_value":
        return f"Maximize net value from {event}."
    return f"Maximize confirmed results for {event}."


def evidence_refs(view: CaseView, result: AllocationResult) -> list[dict[str, str]]:
    req = view.request
    refs: list[dict[str, str]] = [
        {
            "source_id": req.case_id,
            "detail": f"{_objective_phrase(view)} The budget is {_money(req.budget_usd)} "
            f"and the evidence cutoff is {short_date(view.as_of)}.",
        }
    ]
    for scope in view.eligible_scopes:
        refs.append(
            {
                "source_id": scope.scope_id,
                "detail": f"Eligible placement in {place(scope.region, scope.country)}. "
                f"Spend cap {_money(scope.max_spend_usd)}.",
            }
        )
    by_report = {r.report_id: r for r in view.secondary_reports}
    metric_label = req.secondary_metric.replace("_", " ").capitalize()
    for row in result.metrics:
        row_scope = view.scope(row.scope_id)
        where = place(row_scope.region, row_scope.country) if row_scope else row.scope_id
        for report_id in row.outcome_report_ids:
            refs.append(
                {
                    "source_id": report_id,
                    "detail": f"{where[:1].upper()}{where[1:]} qualifying outcome report "
                    f"for {row.ad_id}",
                }
            )
        for report_id in row.secondary_report_ids:
            sec = by_report[report_id]
            if sec.numerator is None:
                expected = f" Expected {short_date(sec.settles_on)}." if sec.settles_on else ""
                detail = f"{metric_label} is pending.{expected}"
            else:
                detail = (
                    f"{metric_label} was {sec.numerator} of {sec.denominator} "
                    f"over {sec.window_days} days."
                )
            refs.append({"source_id": report_id, "detail": detail})
    for scope in view.eligible_scopes:
        for ad_id in sorted({lim.ad_id for lim in view.limits if lim.scope_id == scope.scope_id}):
            limit = view.current_limit(scope.scope_id, ad_id)
            if limit is not None:
                refs.append({"source_id": limit.limit_id, "detail": limit.reason})
    funded = {(line.ad_id, line.scope_id) for line in result.lines}
    for row in result.metrics:
        if row.key not in funded:
            continue
        for delivery_id in row.delivery_ids:
            d = view.delivery(delivery_id)
            funded_scope = view.scope(row.scope_id)
            if d is None or funded_scope is None:
                continue
            where = place(funded_scope.region, funded_scope.country)
            refs.append(
                {
                    "source_id": delivery_id,
                    "detail": f"{d.ad_id} ran in {where} on "
                    f"{short_date(d.delivery_date)} and spent {_money(d.spend_usd)}.",
                }
            )
    return _dedupe(refs)


def _dedupe(refs: Iterable[Mapping[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for ref in refs:
        if ref["source_id"] not in seen:
            seen.add(ref["source_id"])
            out.append(dict(ref))
    return out


def build_plan(
    view: CaseView,
    result: AllocationResult,
    *,
    rationale: str,
    creative_recommendations: Sequence[Mapping[str, Any]] = (),
    comparisons: Sequence[Mapping[str, Any]] = (),
    extra_evidence_refs: Sequence[Mapping[str, str]] = (),
    include_secondary_counts: bool = False,
) -> Plan:
    """Assemble a contract-valid plan; numbers come only from ``result``."""
    return Plan.model_validate(
        {
            "case_id": view.case_id,
            "allocations": result.allocations_json(),
            "unallocated_budget_usd": result.unallocated_json(),
            "decision_metrics": [
                decision_metric_dict(row, include_counts=include_secondary_counts)
                for row in result.metrics
            ],
            "creative_recommendations": [dict(c) for c in creative_recommendations],
            "comparisons": [dict(c) for c in comparisons],
            "evidence_refs": _dedupe([*evidence_refs(view, result), *extra_evidence_refs]),
            "rationale": rationale,
        }
    )
