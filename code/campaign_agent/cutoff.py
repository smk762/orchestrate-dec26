"""The single evidence-cutoff gate.

:func:`visible_at` is the only way to build a :class:`CaseView`; every metric,
solver, comparison and checker function takes a ``CaseView``, never raw
:class:`~campaign_agent.repository.CaseData`, so a row published after
``as_of`` cannot reach a number by accident.

Rules (see ``docs/decision-rules.md``):

* 1a. outcome and secondary reports count only when ``reported_on <= as_of``.
* 1c. an ad limit constrains or permits spend only when ``effective_on <= as_of``
  (and it was reported by then). Limits reported by ``as_of`` but taking effect
  later are kept apart in :attr:`CaseView.announced_limits` for their reason text
  (test timing inputs); they must never set an amount.
* 1d. A/B rows and video segments count only when ``reported_on <= as_of``.
* 1e. deliveries dated after ``as_of`` are hidden (never occurs in the data).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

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

_GATE = object()


@dataclass(frozen=True, slots=True)
class CaseView:
    """The evidence visible at ``as_of``. Construct only through :func:`visible_at`."""

    _gate: object = field(repr=False, compare=False)
    as_of: str
    request: Request
    brief: str | None
    scopes: tuple[ScopeRecord, ...]
    peer_scopes: tuple[ScopeRecord, ...]
    ads: tuple[AdRecord, ...]
    deliveries: tuple[DeliveryRecord, ...]
    outcome_reports: tuple[OutcomeReport, ...]
    secondary_reports: tuple[SecondaryReport, ...]
    limits: tuple[AdLimit, ...]
    """Limits in force: reported and effective on or before ``as_of``."""
    announced_limits: tuple[AdLimit, ...]
    """NOT IN FORCE: reported by ``as_of`` but effective later. Reason text only."""
    ab_tests: tuple[AbTestRow, ...]
    segments: tuple[VideoSegment, ...]
    hidden_counts: Mapping[str, int]
    """How many rows per table the gate withheld (counts only, for the trace)."""

    def __post_init__(self) -> None:
        if self._gate is not _GATE:
            raise TypeError("CaseView must be built with cutoff.visible_at()")

    @property
    def case_id(self) -> str:
        return self.request.case_id

    @property
    def eligible_scopes(self) -> tuple[ScopeRecord, ...]:
        return tuple(s for s in self.scopes if s.eligible)

    def scope(self, scope_id: str) -> ScopeRecord | None:
        for s in (*self.scopes, *self.peer_scopes):
            if s.scope_id == scope_id:
                return s
        return None

    def ad(self, ad_id: str) -> AdRecord | None:
        for a in self.ads:
            if a.ad_id == ad_id:
                return a
        return None

    def delivery(self, delivery_id: str) -> DeliveryRecord | None:
        for d in self.deliveries:
            if d.delivery_id == delivery_id:
                return d
        return None

    def deliveries_in(self, scope_id: str) -> tuple[DeliveryRecord, ...]:
        return tuple(d for d in self.deliveries if d.scope_id == scope_id)

    def current_limit(self, scope_id: str, ad_id: str) -> AdLimit | None:
        """The limit in force for (scope, ad): latest ``effective_on`` wins (rule 1c)."""
        candidates = [lim for lim in self.limits if lim.scope_id == scope_id and lim.ad_id == ad_id]
        if not candidates:
            return None
        return max(candidates, key=lambda lim: (lim.effective_on, lim.reported_on, lim.limit_id))

    def source_ids(self) -> frozenset[str]:
        """Every source id a plan may cite at this cutoff."""
        ids: set[str] = {self.case_id, self.request.campaign_id}
        ids |= {s.scope_id for s in (*self.scopes, *self.peer_scopes)}
        ids |= {a.ad_id for a in self.ads}
        ids |= {d.delivery_id for d in self.deliveries}
        ids |= {r.report_id for r in self.outcome_reports}
        ids |= {r.report_id for r in self.secondary_reports}
        ids |= {lim.limit_id for lim in (*self.limits, *self.announced_limits)}
        ids |= {r.comparison_id for r in self.ab_tests}
        ids |= {s.segment_report_id for s in self.segments}
        return frozenset(ids)


def visible_at(case: CaseData, as_of: str | None = None) -> CaseView:
    """Apply the evidence cutoff; ``as_of`` defaults to the request's own cutoff."""
    cutoff = case.request.as_of if as_of is None else as_of
    deliveries = tuple(d for d in case.deliveries if d.delivery_date <= cutoff)
    kept_ids = {d.delivery_id for d in deliveries}
    outcomes = tuple(
        r for r in case.outcome_reports if r.reported_on <= cutoff and r.delivery_id in kept_ids
    )
    secondaries = tuple(
        r for r in case.secondary_reports if r.reported_on <= cutoff and r.delivery_id in kept_ids
    )
    in_force = tuple(
        lim for lim in case.limits if lim.effective_on <= cutoff and lim.reported_on <= cutoff
    )
    announced = tuple(
        lim for lim in case.limits if lim.reported_on <= cutoff and lim.effective_on > cutoff
    )
    ab_tests = tuple(
        r for r in case.ab_tests if r.reported_on <= cutoff and r.delivery_id in kept_ids
    )
    segments = tuple(
        r for r in case.segments if r.reported_on <= cutoff and r.delivery_id in kept_ids
    )
    hidden = {
        "deliveries": len(case.deliveries) - len(deliveries),
        "outcome_reports": len(case.outcome_reports) - len(outcomes),
        "secondary_reports": len(case.secondary_reports) - len(secondaries),
        "limits_reported_after_cutoff": sum(1 for lim in case.limits if lim.reported_on > cutoff),
        "limits_not_yet_effective": len(announced),
        "ab_tests": len(case.ab_tests) - len(ab_tests),
        "segments": len(case.segments) - len(segments),
    }
    return CaseView(
        _gate=_GATE,
        as_of=cutoff,
        request=case.request,
        brief=case.brief,
        scopes=case.scopes,
        peer_scopes=case.peer_scopes,
        ads=case.ads,
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        limits=in_force,
        announced_limits=announced,
        ab_tests=ab_tests,
        segments=segments,
        hidden_counts=MappingProxyType(hidden),
    )
