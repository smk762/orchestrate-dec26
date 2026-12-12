"""Completed A/B comparisons and video-segment evidence (rules 6 and 7).

Arms are read from ``ab_tests`` rows visible at the cutoff; an arm that spans
several deliveries is pooled (sums of spend, outcomes, numerators and
denominators). Whether pooling is justified is a judgement for the caller:
:attr:`ArmResult.assignment_notes` carries the recorded assignment text.
"""

from __future__ import annotations

from dataclasses import dataclass

from campaign_agent.cutoff import CaseView
from campaign_agent.metrics import MetricRow, pooled_metric
from campaign_agent.options import EngineOptions


@dataclass(frozen=True, slots=True)
class ArmResult:
    arm_id: str
    delivery_ids: tuple[str, ...]
    ad_ids: tuple[str, ...]
    scope_ids: tuple[str, ...]
    metric: MetricRow
    changed_element: tuple[str, ...]
    held_fixed: tuple[str, ...]
    assignment_notes: tuple[str, ...]

    @property
    def pooled(self) -> bool:
        return len(self.delivery_ids) > 1


@dataclass(frozen=True, slots=True)
class ComparisonAnalysis:
    comparison_id: str
    reported_on: str
    arms: tuple[ArmResult, ...]

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(a.arm_id for a in self.arms)


def _unique(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def list_comparisons(view: CaseView) -> list[str]:
    """Comparison ids visible at the cutoff."""
    return sorted({r.comparison_id for r in view.ab_tests})


def analyze_comparison(
    view: CaseView, comparison_id: str, options: EngineOptions | None = None
) -> ComparisonAnalysis:
    rows = [r for r in view.ab_tests if r.comparison_id == comparison_id]
    if not rows:
        raise KeyError(f"{comparison_id} is not visible at {view.as_of} for {view.case_id}")
    opts = options or EngineOptions()
    arms: list[ArmResult] = []
    for arm_id in sorted({r.arm_id for r in rows}):
        arm_rows = sorted((r for r in rows if r.arm_id == arm_id), key=lambda r: r.delivery_id)
        deliveries = [d for r in arm_rows if (d := view.delivery(r.delivery_id)) is not None]
        ad_ids = _unique([d.ad_id for d in deliveries])
        scope_ids = _unique([d.scope_id for d in deliveries])
        metric = pooled_metric(view, "+".join(scope_ids), "+".join(ad_ids), deliveries, opts)
        arms.append(
            ArmResult(
                arm_id=arm_id,
                delivery_ids=tuple(d.delivery_id for d in deliveries),
                ad_ids=ad_ids,
                scope_ids=scope_ids,
                metric=metric,
                changed_element=_unique([r.changed_element for r in arm_rows]),
                held_fixed=_unique([r.held_fixed for r in arm_rows]),
                assignment_notes=_unique([r.assignment_method for r in arm_rows]),
            )
        )
    return ComparisonAnalysis(comparison_id, max(r.reported_on for r in rows), tuple(arms))


EN_DASH = "\u2013"


def _format_ms(ms: int) -> str:
    """``mm:ss`` with decimals only when needed: 4000 -> 00:04, 7800 -> 00:07.8."""
    minutes, rest = divmod(ms, 60_000)
    seconds = rest / 1000
    text = f"{seconds:06.3f}".rstrip("0").rstrip(".")
    return f"{minutes:02d}:{text}"


def format_window(start_ms: int, end_ms: int) -> str:
    """Segment reference as in the worked samples: ``00:03\u201300:04`` (en dash)."""
    return f"{_format_ms(start_ms)}{EN_DASH}{_format_ms(end_ms)}"


@dataclass(frozen=True, slots=True)
class SegmentStat:
    segment_report_id: str
    delivery_id: str
    ad_id: str
    start_ms: int
    end_ms: int
    reference: str
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    cta_per_100_playbacks: float | None
    retention_pct: float | None


def segment_stats(
    view: CaseView, *, delivery_id: str | None = None, ad_id: str | None = None
) -> list[SegmentStat]:
    """Visible segments, timed from the start of the linked original video."""
    out: list[SegmentStat] = []
    for seg in sorted(view.segments, key=lambda s: (s.delivery_id, s.segment_start_ms)):
        delivery = view.delivery(seg.delivery_id)
        if delivery is None or (delivery_id and seg.delivery_id != delivery_id):
            continue
        if ad_id and delivery.ad_id != ad_id:
            continue
        start = seg.playbacks_at_start
        out.append(
            SegmentStat(
                segment_report_id=seg.segment_report_id,
                delivery_id=seg.delivery_id,
                ad_id=delivery.ad_id,
                start_ms=seg.segment_start_ms,
                end_ms=seg.segment_end_ms,
                reference=format_window(seg.segment_start_ms, seg.segment_end_ms),
                playbacks_at_start=start,
                playbacks_at_end=seg.playbacks_at_end,
                cta_clicks=seg.cta_clicks,
                cta_per_100_playbacks=(
                    round(100 * seg.cta_clicks / start, 2)
                    if seg.cta_clicks is not None and start
                    else None
                ),
                retention_pct=round(100 * seg.playbacks_at_end / start, 2) if start else None,
            )
        )
    return out
