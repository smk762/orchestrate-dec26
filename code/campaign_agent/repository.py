"""Read-only, typed access to the challenge dataset.

Every SQLite file is opened with ``mode=ro`` and loaded once into immutable
records; nothing in this module filters by date. The cutoff is applied in one
place only, :func:`campaign_agent.cutoff.visible_at`, so raw :class:`CaseData`
must never reach a metric, solver or checker directly.
"""

from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from campaign_agent.paths import dataset_dir

RequestSet = Literal["scored", "sample"]

REQUEST_FILES: dict[RequestSet, str] = {
    "scored": "marketing_requests.csv",
    "sample": "sample_marketing_requests.csv",
}


@dataclass(frozen=True, slots=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass(frozen=True, slots=True)
class ScopeRecord:
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: float | None

    @property
    def is_peer(self) -> bool:
        return self.case_id is None


@dataclass(frozen=True, slots=True)
class AdRecord:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: str
    brand: str

    @property
    def is_peer(self) -> bool:
        return self.ad_source == "peer"


@dataclass(frozen=True, slots=True)
class DeliveryRecord:
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    ad_id: str


@dataclass(frozen=True, slots=True)
class OutcomeReport:
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None
    reported_on: str
    settles_on: str | None
    measurement_definition: str | None


@dataclass(frozen=True, slots=True)
class SecondaryReport:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: str
    settles_on: str | None


@dataclass(frozen=True, slots=True)
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str
    reported_on: str
    reason: str


@dataclass(frozen=True, slots=True)
class AbTestRow:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass(frozen=True, slots=True)
class VideoSegment:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: str


@dataclass(frozen=True, slots=True)
class CaseData:
    """Everything recorded for one request, before the evidence cutoff is applied."""

    request: Request
    brief: str | None
    scopes: tuple[ScopeRecord, ...]
    peer_scopes: tuple[ScopeRecord, ...]
    ads: tuple[AdRecord, ...]
    deliveries: tuple[DeliveryRecord, ...]
    outcome_reports: tuple[OutcomeReport, ...]
    secondary_reports: tuple[SecondaryReport, ...]
    limits: tuple[AdLimit, ...]
    ab_tests: tuple[AbTestRow, ...]
    segments: tuple[VideoSegment, ...]


def _float_or_none(value: str) -> float | None:
    value = value.strip()
    return float(value) if value else None


def _request_from_row(row: dict[str, str]) -> Request:
    return Request(
        case_id=row["case_id"],
        campaign_id=row["campaign_id"],
        question=row["question"],
        as_of=row["as_of"],
        decision_deadline=row["decision_deadline"],
        budget_usd=float(row["budget_usd"]),
        objective=row["objective"],
        success_event=row["success_event"],
        outcome_value_usd=_float_or_none(row["outcome_value_usd"]),
        incentive_cost_usd=_float_or_none(row["incentive_cost_usd"]),
        secondary_metric=row["secondary_metric"],
        secondary_operator=row["secondary_operator"],
        secondary_limit_pct=float(row["secondary_limit_pct"]),
    )


def _rows(path: Path, table: str) -> list[dict[str, Any]]:
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        # Table names are fixed module constants, never user input.
        return [dict(row) for row in connection.execute(f"SELECT * FROM {table}")]
    finally:
        connection.close()


class Repository:
    """Lazy, cached, read-only view of ``dataset/``."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root if root is not None else dataset_dir()

    def _table(self, name: str) -> list[dict[str, Any]]:
        return _rows(self.root / f"{name}.sqlite", name)

    @cached_property
    def requests(self) -> dict[str, Request]:
        out: dict[str, Request] = {}
        for filename in REQUEST_FILES.values():
            with (self.root / filename).open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    out[row["case_id"]] = _request_from_row(row)
        return out

    def request_ids(self, which: RequestSet) -> list[str]:
        with (self.root / REQUEST_FILES[which]).open(encoding="utf-8", newline="") as handle:
            return [row["case_id"] for row in csv.DictReader(handle)]

    @cached_property
    def _scopes(self) -> list[ScopeRecord]:
        return [
            ScopeRecord(
                **{**row, "eligible": None if row["eligible"] is None else bool(row["eligible"])}
            )
            for row in self._table("case_scopes")
        ]

    @cached_property
    def _ads(self) -> dict[str, AdRecord]:
        return {row["ad_id"]: AdRecord(**row) for row in self._table("ads")}

    @cached_property
    def _deliveries_by_scope(self) -> dict[str, list[DeliveryRecord]]:
        out: dict[str, list[DeliveryRecord]] = defaultdict(list)
        for row in self._table("delivery_report"):
            out[row["scope_id"]].append(DeliveryRecord(**row))
        return out

    @cached_property
    def _outcomes_by_delivery(self) -> dict[str, list[OutcomeReport]]:
        out: dict[str, list[OutcomeReport]] = defaultdict(list)
        for row in self._table("outcome_reports"):
            out[row["delivery_id"]].append(OutcomeReport(**row))
        return out

    @cached_property
    def _secondaries_by_delivery(self) -> dict[str, list[SecondaryReport]]:
        out: dict[str, list[SecondaryReport]] = defaultdict(list)
        for row in self._table("secondary_reports"):
            out[row["delivery_id"]].append(SecondaryReport(**row))
        return out

    @cached_property
    def _limits_by_scope(self) -> dict[str, list[AdLimit]]:
        out: dict[str, list[AdLimit]] = defaultdict(list)
        for row in self._table("ad_limits"):
            out[row["scope_id"]].append(AdLimit(**row))
        return out

    @cached_property
    def _ab_by_delivery(self) -> dict[str, list[AbTestRow]]:
        out: dict[str, list[AbTestRow]] = defaultdict(list)
        for row in self._table("ab_tests"):
            out[row["delivery_id"]].append(AbTestRow(**row))
        return out

    @cached_property
    def _segments_by_delivery(self) -> dict[str, list[VideoSegment]]:
        out: dict[str, list[VideoSegment]] = defaultdict(list)
        for row in self._table("video_segment_metrics"):
            out[row["delivery_id"]].append(VideoSegment(**row))
        return out

    @cached_property
    def _briefs(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for path in sorted((self.root / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if "Campaign ID" in line and "`" in line:
                    out[line.split("`")[1]] = text
                    break
        return out

    def load_request(self, case_id: str) -> Request:
        try:
            return self.requests[case_id]
        except KeyError:
            raise KeyError(f"unknown case_id {case_id!r}") from None

    def brief(self, campaign_id: str) -> str | None:
        return self._briefs.get(campaign_id)

    def load_case(self, case_id: str) -> CaseData:
        request = self.load_request(case_id)
        scopes = tuple(
            sorted(
                (s for s in self._scopes if s.case_id == case_id),
                key=lambda s: s.scope_id,
            )
        )
        campaign_ads = {
            ad.ad_id for ad in self._ads.values() if ad.campaign_id == request.campaign_id
        }
        peer_ad_ids = {a for a in campaign_ads if self._ads[a].is_peer}
        peer_scopes = tuple(
            s
            for s in sorted(self._scopes, key=lambda s: s.scope_id)
            if s.is_peer
            and any(d.ad_id in peer_ad_ids for d in self._deliveries_by_scope.get(s.scope_id, []))
        )
        deliveries = tuple(
            d
            for s in (*scopes, *peer_scopes)
            for d in self._deliveries_by_scope.get(s.scope_id, [])
        )
        ad_ids = campaign_ads | {d.ad_id for d in deliveries}
        delivery_ids = [d.delivery_id for d in deliveries]
        return CaseData(
            request=request,
            brief=self.brief(request.campaign_id),
            scopes=scopes,
            peer_scopes=peer_scopes,
            ads=tuple(self._ads[a] for a in sorted(ad_ids)),
            deliveries=deliveries,
            outcome_reports=tuple(
                r for d in delivery_ids for r in self._outcomes_by_delivery.get(d, [])
            ),
            secondary_reports=tuple(
                r for d in delivery_ids for r in self._secondaries_by_delivery.get(d, [])
            ),
            limits=tuple(lim for s in scopes for lim in self._limits_by_scope.get(s.scope_id, [])),
            ab_tests=tuple(r for d in delivery_ids for r in self._ab_by_delivery.get(d, [])),
            segments=tuple(r for d in delivery_ids for r in self._segments_by_delivery.get(d, [])),
        )
