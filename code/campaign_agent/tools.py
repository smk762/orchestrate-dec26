"""The agent's tools for one case, all reading one ``CaseView`` (the cutoff gate).

Every handler returns compact JSON (or image blocks for ``inspect_creative``). Results are
re-read on every later turn, so they carry what the model needs to judge and nothing else.
The terminal ``submit_plan`` tool is not registered here: :meth:`CaseSession.check` is the
loop's checker, which assembles the plan in code and runs the plan checker and the claim
verifier over it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Final

from campaign_agent.allocation import AllocationResult, solve
from campaign_agent.checker import Violation, check_plan
from campaign_agent.claims import ClaimFinding, SourceText, plan_text_fields, verify_plan_text
from campaign_agent.comparisons import analyze_comparison, list_comparisons, segment_stats
from campaign_agent.contract import Plan
from campaign_agent.creative import (
    CREATIVE_TOOL_SCHEMA,
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    CreativeError,
    inspect_creative,
    probe_media,
)
from campaign_agent.cutoff import CaseView
from campaign_agent.loop import Tool, ToolRegistry
from campaign_agent.metrics import MetricRow, compute_metrics
from campaign_agent.repository import AdRecord, ScopeRecord
from campaign_agent.submission import (
    OPTIONS_SCHEMA_BRIEF,
    TEST_SCHEMA,
    Assembled,
    SubmissionError,
    assemble,
    estimate_json,
    options_from_wire,
    test_inputs_from_wire,
)
from campaign_agent.testplan import estimate_test

Inspector = Callable[..., list[dict[str, Any]]]
DurationLookup = Callable[[str], int | None]

STANDARD_TOOLS: Final[tuple[str, ...]] = (
    "get_case_overview",
    "get_performance",
    "get_comparisons",
)


def dumps(value: Any) -> str:
    """Compact JSON for tool results (every byte is re-read on later turns)."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


def _media(ad: AdRecord) -> dict[str, Any]:
    paths = [p.strip() for p in (ad.media_path or "").splitlines() if p.strip()]
    suffixes = {PurePosixPath(p).suffix.lower() for p in paths}
    if not paths:
        kind = "none"
    elif suffixes & VIDEO_SUFFIXES:
        kind = "video"
    elif suffixes <= IMAGE_SUFFIXES:
        kind = "image" if len(paths) == 1 else "carousel"
    else:
        kind = "other"
    return {"kind": kind, "files": len(paths)}


def _scope_json(scope: ScopeRecord) -> dict[str, Any]:
    out: dict[str, Any] = {"scope_id": scope.scope_id, "country": scope.country}
    for name in ("region", "audience", "platform", "channel", "device", "os", "language"):
        value = getattr(scope, name)
        if value:
            out[name] = value
    if scope.age_band:
        out["age_band"] = scope.age_band
    return out


def _ad_json(ad: AdRecord) -> dict[str, Any]:
    return {"ad_id": ad.ad_id, "copy": ad.ad_copy, "cta": ad.cta, "media": _media(ad)}


def _row_json(view: CaseView, row: MetricRow) -> dict[str, Any]:
    reports = {r.report_id: r for r in view.outcome_reports}
    limit = view.current_limit(row.scope_id, row.ad_id)
    return {
        "ad_id": row.ad_id,
        "scope_id": row.scope_id,
        "delivery_ids": list(row.delivery_ids),
        "spend_usd": row.spend_usd,
        "qualifying_outcomes": row.qualifying_outcomes,
        "primary": {
            "name": row.primary_name,
            "value": row.primary_value,
            "status": row.primary_status,
        },
        "outcome_reports": [
            {
                "report_id": rid,
                "count": reports[rid].count,
                "reported_on": reports[rid].reported_on,
                "settles_on": reports[rid].settles_on,
                "measurement_definition": reports[rid].measurement_definition,
            }
            for rid in row.outcome_report_ids
            if rid in reports
        ],
        "secondary": {
            "name": row.secondary_name,
            "value": row.secondary_value,
            "status": row.secondary_status,
            "numerator": row.numerator,
            "denominator": row.denominator,
            "operator": row.operator,
            "limit": row.limit,
            "meets_limit": row.meets_limit,
            "report_ids": list(row.secondary_report_ids),
        },
        "ad_limit_in_force": None
        if limit is None
        else {
            "limit_id": limit.limit_id,
            "max_spend_usd": limit.max_spend_usd,
            "reason": limit.reason,
        },
    }


def _allocation_json(result: AllocationResult) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mode": result.mode,
        "allocations": [
            {"ad_id": ln.ad_id, "scope_id": ln.scope_id, "usd": ln.amount_cents / 100}
            for ln in result.lines
        ],
        "allocated_usd": result.allocated_cents / 100,
        "unallocated_usd": result.unallocated_usd,
        "candidates": [
            {
                "ad_id": c.ad_id,
                "scope_id": c.scope_id,
                "rank": c.rank,
                "efficiency": c.efficiency,
                "amount_usd": c.amount_usd,
                "binding": c.binding,
                "detail": c.detail,
            }
            for c in result.candidates
        ],
        "ties": [[f"{a}/{s}" for a, s in group] for group in result.ties],
    }
    if result.projections:
        out["projections"] = [
            {
                "ad_id": p.ad_id,
                "scope_id": p.scope_id,
                "price_usd": p.price_usd,
                "projected_outcomes": p.projected_outcomes,
                "projected_net_value_usd": p.projected_net_value_usd,
                "selected": p.selected,
            }
            for p in result.projections
        ]
    if result.fixed_options:
        out["fixed_options"] = [
            {
                "name": f.name,
                "feasible": f.feasible,
                "problems": list(f.problems),
                "total_usd": f.total_usd,
                "projected_outcomes": f.projected_outcomes,
                "combined_secondary_pct": f.combined_secondary_pct,
                "selected": f.selected,
            }
            for f in result.fixed_options
        ]
    if (
        result.options.exclude_report_ids
        or result.options.exclude_definition_prefixes
        or (result.options.per_ad_value_usd)
    ):
        out["metrics_under_options"] = [
            {
                "ad_id": r.ad_id,
                "scope_id": r.scope_id,
                "qualifying_outcomes": r.qualifying_outcomes,
                "primary": r.primary_value,
                "primary_status": r.primary_status,
                "report_ids": list(r.outcome_report_ids),
            }
            for r in result.metrics
        ]
    return out


def _probe_duration(path: str) -> int | None:
    try:
        return probe_media(path).duration_ms
    except (CreativeError, OSError):
        return None


@dataclass
class SubmitState:
    attempts: int = 0
    last: Assembled | None = None
    last_hard: list[str] = field(default_factory=list)
    last_soft: list[str] = field(default_factory=list)
    returned_soft: set[str] = field(default_factory=set)
    accepted_soft: list[str] = field(default_factory=list)
    accepted: bool = False


class CaseSession:
    """Tools and the submission check for one case, all over one ``CaseView``."""

    def __init__(
        self,
        view: CaseView,
        *,
        inspector: Inspector = inspect_creative,
        duration_lookup: DurationLookup = _probe_duration,
    ) -> None:
        self.view = view
        self._inspector = inspector
        self._duration_lookup = duration_lookup
        self.state = SubmitState()
        self._sources = self._claim_sources()

    # -- read tools ----------------------------------------------------------------------------

    def overview(self, _args: Mapping[str, Any]) -> str:
        view = self.view
        req = view.request
        scopes_ok = [
            {
                **_scope_json(s),
                "cap_usd": s.max_spend_usd if s.max_spend_usd is not None else "uncapped",
            }
            for s in view.eligible_scopes
        ]
        scopes_no = [
            {**_scope_json(s), "note": "ineligible: cannot be booked, no money, no metric row"}
            for s in view.scopes
            if not s.eligible
        ]
        return dumps(
            {
                "case_id": view.case_id,
                "as_of": view.as_of,
                "request": {
                    "budget_usd": req.budget_usd,
                    "objective": req.objective,
                    "success_event": req.success_event,
                    "outcome_value_usd": req.outcome_value_usd,
                    "incentive_cost_usd": req.incentive_cost_usd,
                    "secondary": f"{req.secondary_metric} {req.secondary_operator} "
                    f"{req.secondary_limit_pct}%",
                    "decision_deadline": req.decision_deadline,
                },
                "brief": view.brief,
                "eligible_scopes": scopes_ok,
                "not_bookable_scopes": scopes_no,
                "client_ads": [_ad_json(a) for a in view.ads if not a.is_peer],
                "peer_ads": [{**_ad_json(a), "brand": a.brand} for a in view.ads if a.is_peer],
                "hidden_by_cutoff": dict(view.hidden_counts),
            }
        )

    def performance(self, _args: Mapping[str, Any]) -> str:
        view = self.view
        req = view.request
        rows = compute_metrics(view)
        client_scopes = {s.scope_id: s for s in view.scopes}
        eligible = {s.scope_id for s in view.eligible_scopes}
        deliveries = [d for d in view.deliveries if d.scope_id in client_scopes]
        delivery_scope = {d.delivery_id: d.scope_id for d in view.deliveries}
        delivery_ad = {d.delivery_id: d.ad_id for d in view.deliveries}

        by_key: dict[tuple[str, str], list[Any]] = defaultdict(list)
        for r in view.outcome_reports:
            by_key[(r.delivery_id, r.event)].append(r)
        superseded = []
        for (delivery_id, event), reports in sorted(by_key.items()):
            if event != req.success_event or len(reports) < 2:
                continue
            ordered = sorted(reports, key=lambda r: (r.reported_on, r.report_id))
            latest = ordered[-1]
            superseded += [
                {
                    "report_id": r.report_id,
                    "delivery_id": delivery_id,
                    "count": r.count,
                    "reported_on": r.reported_on,
                    "measurement_definition": r.measurement_definition,
                    "superseded_by": latest.report_id,
                }
                for r in ordered[:-1]
            ]
        look_alikes = [
            {
                "report_id": r.report_id,
                "delivery_id": r.delivery_id,
                "ad_id": delivery_ad.get(r.delivery_id),
                "event": r.event,
                "stage": r.stage,
                "count": r.count,
                "measurement_definition": r.measurement_definition,
            }
            for r in view.outcome_reports
            if r.event != req.success_event and delivery_scope.get(r.delivery_id) in client_scopes
        ]
        ineligible_results = [
            {
                "report_id": r.report_id,
                "delivery_id": r.delivery_id,
                "ad_id": delivery_ad.get(r.delivery_id),
                "scope_id": delivery_scope.get(r.delivery_id),
                "count": r.count,
                "note": "ineligible scope: not bookable, not evidence for an eligible placement",
            }
            for r in view.outcome_reports
            if r.event == req.success_event
            and delivery_scope.get(r.delivery_id) in client_scopes
            and delivery_scope.get(r.delivery_id) not in eligible
        ]
        other_secondary = [
            {
                "report_id": r.report_id,
                "delivery_id": r.delivery_id,
                "metric": r.metric,
                "numerator": r.numerator,
                "denominator": r.denominator,
            }
            for r in view.secondary_reports
            if r.metric != req.secondary_metric and delivery_scope.get(r.delivery_id) in eligible
        ]
        current = {
            (s, a): lim
            for s, a in {(lim.scope_id, lim.ad_id) for lim in view.limits}
            if (lim := view.current_limit(s, a)) is not None
        }
        return dumps(
            {
                "rows": [_row_json(view, r) for r in rows],
                "deliveries": [
                    {
                        "delivery_id": d.delivery_id,
                        "ad_id": d.ad_id,
                        "scope_id": d.scope_id,
                        "eligible": d.scope_id in eligible,
                        "date": d.delivery_date,
                        "impressions": d.impressions,
                        "clicks": d.clicks,
                        "spend_usd": d.spend_usd,
                    }
                    for d in deliveries
                ],
                "limits_in_force": [
                    {
                        "limit_id": lim.limit_id,
                        "scope_id": lim.scope_id,
                        "ad_id": lim.ad_id,
                        "max_spend_usd": lim.max_spend_usd,
                        "effective_on": lim.effective_on,
                        "reason": lim.reason,
                        "current": current.get((lim.scope_id, lim.ad_id)) is lim,
                    }
                    for lim in sorted(
                        view.limits, key=lambda x: (x.scope_id, x.ad_id, x.effective_on)
                    )
                ],
                "announced_not_in_force": [
                    {
                        "limit_id": lim.limit_id,
                        "scope_id": lim.scope_id,
                        "ad_id": lim.ad_id,
                        "max_spend_usd": lim.max_spend_usd,
                        "effective_on": lim.effective_on,
                        "reason": lim.reason,
                        "note": "takes effect after the cutoff; does not constrain today",
                    }
                    for lim in view.announced_limits
                ],
                "superseded_reports": superseded,
                "not_the_qualifying_event": look_alikes,
                "ineligible_scope_results": ineligible_results,
                "other_secondary_metrics": other_secondary,
            }
        )

    def comparisons(self, _args: Mapping[str, Any]) -> str:
        view = self.view
        eligible = {s.scope_id for s in view.eligible_scopes}
        out = []
        for cid in list_comparisons(view):
            analysis = analyze_comparison(view, cid)
            out.append(
                {
                    "comparison_id": cid,
                    "reported_on": analysis.reported_on,
                    "arms": [
                        {
                            "arm_id": arm.arm_id,
                            "delivery_ids": list(arm.delivery_ids),
                            "ad_ids": list(arm.ad_ids),
                            "scope_ids": list(arm.scope_ids),
                            "in_eligible_scope": all(s in eligible for s in arm.scope_ids),
                            "pooled_deliveries": arm.pooled,
                            "spend_usd": arm.metric.spend_usd,
                            "qualifying_outcomes": arm.metric.qualifying_outcomes,
                            "primary": arm.metric.primary_value,
                            "primary_status": arm.metric.primary_status,
                            "secondary": arm.metric.secondary_value,
                            "secondary_status": arm.metric.secondary_status,
                            "secondary_counts": [arm.metric.numerator, arm.metric.denominator],
                            "meets_limit": arm.metric.meets_limit,
                            "changed_element": list(arm.changed_element),
                            "held_fixed": list(arm.held_fixed),
                            "assignment": list(arm.assignment_notes),
                        }
                        for arm in analysis.arms
                    ],
                }
            )
        return dumps(
            {
                "comparisons": out,
                "segments_available_for": sorted({s.ad_id for s in segment_stats(view)}),
            }
        )

    def video_segments(self, args: Mapping[str, Any]) -> str:
        ad_id = args.get("ad_id") or None
        delivery_id = args.get("delivery_id") or None
        if ad_id is None and delivery_id is None:
            raise ValueError("give ad_id or delivery_id")
        stats = segment_stats(self.view, ad_id=ad_id, delivery_id=delivery_id)
        return dumps(
            {
                "note": "times are from the start of the linked original video",
                "segments": [
                    {
                        "segment_id": s.segment_report_id,
                        "delivery_id": s.delivery_id,
                        "ad_id": s.ad_id,
                        "start_ms": s.start_ms,
                        "end_ms": s.end_ms,
                        "reference": s.reference,
                        "playbacks_at_start": s.playbacks_at_start,
                        "playbacks_at_end": s.playbacks_at_end,
                        "cta_clicks": s.cta_clicks,
                        "cta_per_100_playbacks": s.cta_per_100_playbacks,
                        "retention_pct": s.retention_pct,
                    }
                    for s in stats
                ],
            }
        )

    def peer_benchmarks(self, _args: Mapping[str, Any]) -> str:
        view = self.view
        peer_scope_ids = {s.scope_id for s in view.peer_scopes}
        peer_deliveries = [d for d in view.deliveries if d.scope_id in peer_scope_ids]
        ids = {d.delivery_id for d in peer_deliveries}
        outcomes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in view.outcome_reports:
            if r.delivery_id in ids:
                outcomes[r.delivery_id].append(
                    {
                        "report_id": r.report_id,
                        "event": r.event,
                        "stage": r.stage,
                        "count": r.count,
                        "measurement_definition": r.measurement_definition,
                    }
                )
        secondaries: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in view.secondary_reports:
            if s.delivery_id in ids:
                secondaries[s.delivery_id].append(
                    {
                        "report_id": s.report_id,
                        "metric": s.metric,
                        "numerator": s.numerator,
                        "denominator": s.denominator,
                        "window_days": s.window_days,
                    }
                )
        return dumps(
            {
                "caveat": "Peer ads are benchmarks and ideas only: never funded. Compare only "
                "when the goal (event definition), audience and measurement window match the "
                "client's.",
                "peer_ads": [{**_ad_json(a), "brand": a.brand} for a in view.ads if a.is_peer],
                "peer_scopes": [_scope_json(s) for s in view.peer_scopes],
                "deliveries": [
                    {
                        "delivery_id": d.delivery_id,
                        "ad_id": d.ad_id,
                        "scope_id": d.scope_id,
                        "date": d.delivery_date,
                        "impressions": d.impressions,
                        "clicks": d.clicks,
                        "spend_usd": d.spend_usd,
                        "outcomes": outcomes.get(d.delivery_id, []),
                        "secondary": secondaries.get(d.delivery_id, []),
                    }
                    for d in peer_deliveries
                ],
            }
        )

    def creative(self, args: Mapping[str, Any]) -> list[dict[str, Any]]:
        ad_id = str(args["ad_id"])
        if self.view.ad(ad_id) is None:
            known = ", ".join(a.ad_id for a in self.view.ads)
            raise ValueError(f"{ad_id} is not an ad of this case; ads: {known}")
        kwargs = {k: args[k] for k in ("start_ms", "end_ms", "max_frames") if k in args}
        return self._inspector(ad_id, **kwargs)

    def solve_allocation(self, args: Mapping[str, Any]) -> str:
        options = options_from_wire(args["options"])
        return dumps(_allocation_json(solve(self.view, options)))

    def estimate(self, args: Mapping[str, Any]) -> str:
        options = options_from_wire(args["options"])
        rollout = solve(self.view, options).allocated_cents / 100
        inputs = test_inputs_from_wire(
            args["test"], budget_usd=self.view.request.budget_usd, rollout_allocated_usd=rollout
        )
        estimate = estimate_test(inputs)
        return dumps(
            {
                **estimate_json(estimate),
                "rollout_allocated_usd": rollout,
                "delivery_days": estimate.delivery_days,
                "result_date": estimate.result_date,
                "audience_sufficient": estimate.audience_sufficient,
            }
        )

    # -- registry ------------------------------------------------------------------------------

    def registry(self) -> ToolRegistry:
        empty: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
        options_only = {
            "type": "object",
            "properties": {"options": OPTIONS_SCHEMA_BRIEF},
            "required": ["options"],
            "additionalProperties": False,
        }
        return ToolRegistry(
            [
                Tool(
                    "get_case_overview",
                    "The campaign brief, the request fields, bookable (eligible) scopes with "
                    "spend caps, scopes that cannot be booked, client and peer ads (copy, CTA, "
                    "media kind) and how many records the cutoff hides. Call first, together "
                    "with get_performance and get_comparisons.",
                    empty,
                    self.overview,
                ),
                Tool(
                    "get_performance",
                    "Metric rows per client ad and eligible scope, computed at the cutoff "
                    "(spend, qualifying outcomes, primary and secondary values and statuses, "
                    "the reports and measurement definitions behind them, the ad limit in "
                    "force). Also the material to reject: superseded reports, funnel events "
                    "that are not the qualifying outcome, results from ineligible scopes, "
                    "limits announced but not yet in force, and every client delivery.",
                    empty,
                    self.performance,
                ),
                Tool(
                    "get_comparisons",
                    "Completed A/B tests visible at the cutoff, with each arm's pooled result, "
                    "what changed, what was held fixed and how people were assigned. Also "
                    "lists ads that have video segment metrics.",
                    empty,
                    self.comparisons,
                ),
                Tool(
                    "get_video_segments",
                    "Engagement by video segment for one ad or delivery: start/end ms from the "
                    "start of the original video, the mm:ss reference to cite, playbacks, CTA "
                    "clicks per 100 playbacks and retention. Call when the request asks about "
                    "a timestamp, an opening or a cut.",
                    {
                        "type": "object",
                        "properties": {
                            "ad_id": {"type": "string", "description": "Ad id, or omit."},
                            "delivery_id": {"type": "string", "description": "Or a delivery."},
                        },
                        "additionalProperties": False,
                    },
                    self.video_segments,
                ),
                Tool(
                    "get_peer_benchmarks",
                    "Peer (competitor) ads, scopes and results for this campaign, with the "
                    "event definitions, audiences and windows needed to judge comparability. "
                    "Call only when the request mentions peers, benchmarks or ideas from "
                    "other brands.",
                    empty,
                    self.peer_benchmarks,
                ),
                Tool(
                    "inspect_creative",
                    str(CREATIVE_TOOL_SCHEMA["description"]),
                    dict(CREATIVE_TOOL_SCHEMA["input_schema"]),
                    self.creative,
                ),
                Tool(
                    "solve_allocation",
                    "Preview the allocation the engine computes under your options: funded "
                    "lines, unallocated budget, every candidate's rank and binding constraint "
                    "(or the gate that excluded it), exact ties, and projections in block "
                    "modes. Call with the default options first, then again after you decide "
                    "an option applies. The final plan uses exactly the options you submit.",
                    options_only,
                    self.solve_allocation,
                ),
                Tool(
                    "estimate_test",
                    "Cost, budget left after the rollout under your options, and deadline fit "
                    "of a proposed test. Pass prices and dates exactly as the request states.",
                    {
                        "type": "object",
                        "properties": {"options": OPTIONS_SCHEMA_BRIEF, "test": TEST_SCHEMA},
                        "required": ["options", "test"],
                        "additionalProperties": False,
                    },
                    self.estimate,
                ),
            ]
        )

    # -- submission check ----------------------------------------------------------------------

    def _claim_sources(self) -> list[SourceText]:
        view = self.view
        sources = [SourceText(view.case_id, "question", view.request.question)]
        if view.brief:
            sources.append(SourceText(view.request.campaign_id, "brief", view.brief))
        for ad in view.ads:
            if ad.ad_copy:
                sources.append(SourceText(ad.ad_id, "ad_copy", ad.ad_copy))
            if ad.cta:
                sources.append(SourceText(ad.ad_id, "cta", ad.cta))
        for row in view.ab_tests:
            note = f"{row.changed_element}. {row.held_fixed}. {row.assignment_method}"
            sources.append(SourceText(row.comparison_id, "ab_test_note", note))
        for lim in (*view.limits, *view.announced_limits):
            sources.append(SourceText(lim.limit_id, "limit_reason", lim.reason))
        for rep in view.outcome_reports:
            if rep.measurement_definition:
                sources.append(
                    SourceText(rep.report_id, "measurement_definition", rep.measurement_definition)
                )
        return sources

    def _durations(self, plan: Plan) -> dict[str, int]:
        out: dict[str, int] = {}
        for rec in plan.creative_recommendations:
            ad = self.view.ad(rec.ad_variant_id) if rec.ad_variant_id else None
            if ad is None or not rec.reference or _media(ad)["kind"] != "video":
                continue
            path = ad.media_path.strip().splitlines()[0]
            duration = self._duration_lookup(path)
            if duration:
                out[ad.ad_id] = duration
        return out

    def findings(self, assembled: Assembled) -> tuple[list[str], list[str]]:
        """(hard, soft) findings as model-facing lines."""
        plan = assembled.plan
        violations: list[Violation] = check_plan(
            self.view, plan, assembled.options, test_inputs=assembled.tests
        )
        claims: list[ClaimFinding] = verify_plan_text(
            plan_text_fields(plan),
            self._sources,
            video_durations_ms=self._durations(plan),
            segments={
                s.segment_report_id: (s.segment_start_ms, s.segment_end_ms)
                for s in self.view.segments
            },
        )
        hard = [f"[hard] {v.code}: {v.message}" for v in violations if v.severity == "hard"]
        soft = [f"[soft] {v.code}: {v.message}" for v in violations if v.severity == "soft"]
        hard += [f"[hard] claim in {c.field}: {c.message}" for c in claims if c.severity == "hard"]
        soft += [f"[soft] claim in {c.field}: {c.message}" for c in claims if c.severity == "soft"]
        if not plan.rationale.strip():
            hard.append("[hard] empty_rationale: write 2 to 4 sentences of rationale.")
        return hard, soft

    def check(self, submission: dict[str, Any]) -> list[str]:
        """The loop's checker: hard findings always return; soft findings return once."""
        state = self.state
        state.attempts += 1
        try:
            assembled = assemble(self.view, submission)
        except SubmissionError as exc:
            state.last = None
            state.last_hard = [f"[hard] invalid_submission: {exc}"]
            state.last_soft = []
            return list(state.last_hard)
        hard, soft = self.findings(assembled)
        state.last, state.last_hard, state.last_soft = assembled, hard, soft
        new_soft = [s for s in soft if s not in state.returned_soft]
        state.returned_soft |= set(soft)
        if hard:
            return hard + soft
        if new_soft:
            return [
                *soft,
                "Fix these, or resubmit unchanged with a rationale that explains them; a "
                "repeated [soft] finding is then accepted and recorded.",
            ]
        state.accepted_soft = soft
        state.accepted = True
        return []

    @property
    def only_soft_left(self) -> bool:
        """The last submission assembled and has no hard findings."""
        return self.state.last is not None and not self.state.last_hard
