"""Per (ad, eligible scope) decision metrics (rules 2-4 of ``docs/decision-rules.md``).

Verified on all 37 worked samples (270/270 rows): one row per ad with a
delivery in an eligible client scope, including scopes capped at $0 and ads
that fail or are pending. Ineligible and peer scopes never get a row.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from campaign_agent.contract import DecisionMetric
from campaign_agent.cutoff import CaseView
from campaign_agent.options import EngineOptions
from campaign_agent.repository import DeliveryRecord, OutcomeReport, SecondaryReport

Status = Literal["confirmed", "pending", "unavailable"]

PRIMARY_UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}


@dataclass(frozen=True, slots=True)
class MetricRow:
    ad_id: str
    scope_id: str
    delivery_ids: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: int | None
    primary_name: str
    primary_unit: str
    primary_value: float | None
    primary_status: Status
    outcome_report_ids: tuple[str, ...]
    outcome_value_usd: float | None
    secondary_name: str
    secondary_value: float | None
    secondary_status: Status
    numerator: int | None
    denominator: int | None
    operator: str
    limit: float
    meets_limit: bool | None
    secondary_report_ids: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str]:
        return (self.ad_id, self.scope_id)

    @property
    def fundable(self) -> bool:
        """Default gate (rule 5): confirmed outcomes > 0 and a confirmed, passing secondary."""
        return (
            self.primary_status == "confirmed"
            and bool(self.qualifying_outcomes)
            and self.primary_value is not None
            and self.secondary_status == "confirmed"
            and self.meets_limit is True
        )


def round2(value: float) -> float:
    """Python ``round`` on the float: 82/16 = 5.125 -> 5.12, as in the worked samples."""
    return round(value, 2)


def passes(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    raise ValueError(f"unknown operator {operator!r}")


def _latest_outcome(
    rows: list[OutcomeReport], event: str, options: EngineOptions
) -> OutcomeReport | None:
    usable = [
        r
        for r in rows
        if r.event == event
        and r.report_id not in options.exclude_report_ids
        and not any(
            (r.measurement_definition or "").startswith(p)
            for p in options.exclude_definition_prefixes
        )
    ]
    return max(usable, key=lambda r: (r.reported_on, r.report_id)) if usable else None


def _latest_secondary(
    rows: list[SecondaryReport], metric: str, options: EngineOptions
) -> SecondaryReport | None:
    usable = [
        r for r in rows if r.metric == metric and r.report_id not in options.exclude_report_ids
    ]
    return max(usable, key=lambda r: (r.reported_on, r.report_id)) if usable else None


def pooled_metric(
    view: CaseView,
    scope_id: str,
    ad_id: str,
    deliveries: list[DeliveryRecord],
    opts: EngineOptions,
) -> MetricRow:
    """Metric row for a set of deliveries pooled together (sums of spend, counts and rates)."""
    req = view.request
    outcomes_by: dict[str, list[OutcomeReport]] = defaultdict(list)
    for o in view.outcome_reports:
        outcomes_by[o.delivery_id].append(o)
    secondaries_by: dict[str, list[SecondaryReport]] = defaultdict(list)
    for s in view.secondary_reports:
        secondaries_by[s.delivery_id].append(s)

    spend = round2(sum(d.spend_usd for d in deliveries))
    outs = [
        _latest_outcome(outcomes_by[d.delivery_id], req.success_event, opts) for d in deliveries
    ]
    secs = [
        _latest_secondary(secondaries_by[d.delivery_id], req.secondary_metric, opts)
        for d in deliveries
    ]

    n: int | None
    p_status: Status
    if any(o is None for o in outs):
        p_status, n = "unavailable", None
    elif any(o is not None and o.count is None for o in outs):
        p_status, n = "pending", None
    else:
        p_status, n = "confirmed", sum(o.count or 0 for o in outs if o is not None)

    value_per_outcome = opts.per_ad_value_usd.get(ad_id, req.outcome_value_usd)
    p_value: float | None = None
    if n is not None:
        if req.objective == "cost_per_outcome":
            if n == 0:
                p_status = "unavailable"  # zero denominator: no usable ratio
            else:
                p_value = round2(spend / n)
        elif req.objective == "net_value":
            if value_per_outcome is None:
                p_status = "unavailable"
            else:
                per = value_per_outcome - (req.incentive_cost_usd or 0.0)
                p_value = round2(n * per - spend)
        else:
            p_value = float(n)

    num: int | None
    den: int | None
    s_status: Status
    s_value: float | None = None
    if any(s is None for s in secs):
        s_status, num, den = "unavailable", None, None
    elif any(s is not None and s.numerator is None for s in secs):
        s_status, num = "pending", None
        den = sum(s.denominator or 0 for s in secs if s is not None)
    else:
        num = sum(s.numerator or 0 for s in secs if s is not None)
        den = sum(s.denominator or 0 for s in secs if s is not None)
        if den == 0:
            s_status = "unavailable"
        else:
            s_status, s_value = "confirmed", round2(100 * num / den)
    meets = (
        None
        if s_value is None
        else passes(s_value, req.secondary_operator, req.secondary_limit_pct)
    )

    return MetricRow(
        ad_id=ad_id,
        scope_id=scope_id,
        delivery_ids=tuple(d.delivery_id for d in deliveries),
        spend_usd=spend,
        qualifying_outcomes=n,
        primary_name=req.objective,
        primary_unit=PRIMARY_UNITS.get(req.objective, "USD"),
        primary_value=p_value,
        primary_status=p_status,
        outcome_report_ids=tuple(o.report_id for o in outs if o is not None),
        outcome_value_usd=value_per_outcome if req.objective == "net_value" else None,
        secondary_name=req.secondary_metric,
        secondary_value=s_value,
        secondary_status=s_status,
        numerator=num,
        denominator=den,
        operator=req.secondary_operator,
        limit=req.secondary_limit_pct,
        meets_limit=meets,
        secondary_report_ids=tuple(s.report_id for s in secs if s is not None),
    )


def compute_metrics(view: CaseView, options: EngineOptions | None = None) -> list[MetricRow]:
    """One row per (ad, eligible scope); deliveries of one ad in one scope are pooled."""
    opts = options or EngineOptions()
    rows: list[MetricRow] = []
    for scope in view.eligible_scopes:
        by_ad: dict[str, list[DeliveryRecord]] = defaultdict(list)
        for d in sorted(view.deliveries_in(scope.scope_id), key=lambda d: d.delivery_id):
            by_ad[d.ad_id].append(d)
        for ad_id in sorted(by_ad):
            rows.append(pooled_metric(view, scope.scope_id, ad_id, by_ad[ad_id], opts))
    first_date = {
        r.key: min(d.delivery_date for d in view.deliveries if d.delivery_id in r.delivery_ids)
        for r in rows
    }
    # Sample rows follow delivery dates; the order is cosmetic but kept stable.
    rows.sort(key=lambda r: (first_date[r.key], r.delivery_ids[0]))
    return rows


def decision_metric_dict(row: MetricRow, *, include_counts: bool = False) -> dict[str, Any]:
    """The ``decision_metrics_json`` entry in the worked samples' exact field order."""
    secondary: dict[str, Any] = {
        "name": row.secondary_name,
        "unit": "percent",
        "value": row.secondary_value,
    }
    if include_counts:
        secondary["numerator"] = row.numerator
        secondary["denominator"] = row.denominator
    secondary |= {
        "status": row.secondary_status,
        "limit": row.limit,
        "operator": row.operator,
        "meets_limit": row.meets_limit,
    }
    primary_value: float | int | None = row.primary_value
    if row.primary_unit == "count" and primary_value is not None:
        primary_value = int(primary_value)
    return {
        "ad_variant_id": row.ad_id,
        "scope": {"scope_id": row.scope_id},
        "spend_usd": row.spend_usd,
        "qualifying_outcomes": row.qualifying_outcomes,
        "primary": {
            "name": row.primary_name,
            "unit": row.primary_unit,
            "value": primary_value,
            "status": row.primary_status,
        },
        "secondary": secondary,
    }


def decision_metric_model(row: MetricRow, *, include_counts: bool = False) -> DecisionMetric:
    """The same entry validated against the output contract."""
    return DecisionMetric.model_validate(decision_metric_dict(row, include_counts=include_counts))
