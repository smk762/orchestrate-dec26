"""Builders shared by the evaluator tests: synthetic traces, runs and ledgers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaign_agent.allocation import solve
from campaign_agent.config import Settings
from campaign_agent.contract import Plan
from campaign_agent.cutoff import visible_at
from campaign_agent.evaluate import TOOL_NAMES
from campaign_agent.evidence import build_plan
from campaign_agent.options import EngineOptions
from campaign_agent.repository import Repository
from campaign_agent.trace import TraceWriter
from campaign_agent.writer import write_output

RATIONALE = "Fund the cheapest ads that meet the secondary limit; hold back the rest."


def write_trace(
    trace_dir: Path,
    plan: Plan,
    *,
    options: EngineOptions | None = None,
    roles: Sequence[str] = ("overview", "performance", "solve"),
    extra_calls: Sequence[tuple[str, Mapping[str, Any], str]] = (),
    fallback: bool = False,
    reason: str | None = None,
    submit: bool = True,
    checker_rounds: int = 0,
) -> None:
    """Imitate the planned tool sequence for one case with a real TraceWriter."""
    t = TraceWriter(trace_dir, plan.case_id)
    t.request(case_id=plan.case_id)
    t.model_call(
        turn=1, model="claude-sonnet-5-5", stop_reason="tool_use", usage={}, response_id="r"
    )
    for role in roles:
        t.tool_call(
            name=TOOL_NAMES[role], arguments={"case_id": plan.case_id}, is_error=False, result="ok"
        )
    for name, args, result in extra_calls:
        t.tool_call(name=name, arguments=dict(args), is_error=False, result=result)
    opts = (options or EngineOptions()).model_dump(mode="json")
    plan_data = plan.model_dump(mode="json", exclude_unset=True)
    for _ in range(checker_rounds):
        t.tool_call(
            name=TOOL_NAMES["submit"], arguments={"options": opts}, is_error=True, result="x"
        )
        t.checker(["hard: something"])
    if submit:
        t.tool_call(
            name=TOOL_NAMES["submit"], arguments={"options": opts}, is_error=False, result="ok"
        )
        t.checker([])
    t.final(plan=plan_data, reason=reason, **({"fallback": True} if fallback else {}))


def default_plan(repo: Repository, case_id: str, rationale: str = RATIONALE) -> Plan:
    view = visible_at(repo.load_case(case_id))
    return build_plan(view, solve(view), rationale=rationale)


def write_run(
    tmp: Path, repo: Repository, case_ids: Sequence[str], plans: Mapping[str, Plan] | None = None
) -> tuple[Path, Path, Path]:
    """Output CSV, trace dir and usage ledger for a run of default plans (or the given ones)."""
    traces = tmp / "traces"
    chosen = [(plans or {}).get(c) or default_plan(repo, c) for c in case_ids]
    for plan in chosen:
        write_trace(traces, plan)
    output = tmp / "output.csv"
    write_output(chosen, output)
    usage = tmp / "usage.jsonl"
    rows = [
        {
            "model": "claude-sonnet-5-5",
            "category": "agent",
            "input_tokens": 1000,
            "output_tokens": 200,
            "cache_read_tokens": 500,
            "cache_write_tokens": 100,
            "case_id": c,
            "cost_usd": None,
        }
        for c in case_ids
    ]
    usage.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return output, traces, usage


def requests_subset(source: Path, case_ids: Sequence[str], dest: Path) -> Path:
    import csv

    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [r for r in reader if r["case_id"] in set(case_ids)]
        names = reader.fieldnames or []
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dest


def settings() -> Settings:
    return Settings()


# --------------------------------------------------------------------------------------------
# A tiny hand-made case: no dataset needed.

from campaign_agent.repository import (  # noqa: E402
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

TINY_ID = "case_t"


def _scope(
    scope_id: str, case_id: str | None, eligible: bool | None, cap: float | None
) -> ScopeRecord:
    return ScopeRecord(
        scope_id,
        case_id,
        "US",
        "Northeast",
        "all",
        "web",
        "social",
        None,
        None,
        None,
        None,
        eligible,
        cap,
    )


def tiny_case() -> CaseData:
    """Two client ads in one eligible scope, an ineligible scope, a peer, and late rows."""
    request = Request(
        TINY_ID,
        "camp_1",
        "Which ad should get the budget?",
        "2026-01-10",
        "2026-01-15",
        100.0,
        "cost_per_outcome",
        "signup",
        None,
        None,
        "uninstall_rate",
        "<=",
        10.0,
    )
    ads = (
        AdRecord(
            "ad_1", "camp_1", "Install Now and save big", "Install Now", "m/1.mp4", "client", "b"
        ),
        AdRecord("ad_2", "camp_1", "Try it free today", "Try Free", "m/2.png", "client", "b"),
        AdRecord("ad_p", "camp_1", "Peer ad copy", "Buy", "m/p.png", "peer", "other"),
    )
    deliveries = (
        DeliveryRecord("delivery_1", "scope_1", "2026-01-05", 1000, 50, None, None, 40.0, "ad_1"),
        DeliveryRecord("delivery_2", "scope_1", "2026-01-05", 1000, 40, None, None, 30.0, "ad_2"),
        DeliveryRecord("delivery_3", "scope_2", "2026-01-05", 1000, 40, None, None, 20.0, "ad_1"),
        DeliveryRecord("delivery_p", "scope_p", "2026-01-05", 1000, 40, None, None, 20.0, "ad_p"),
    )
    outcomes = (
        OutcomeReport("outcome_1", "delivery_1", "signup", "outcome", 10, "2026-01-08", None, None),
        OutcomeReport("outcome_2", "delivery_2", "signup", "outcome", 5, "2026-01-08", None, None),
        OutcomeReport("outcome_3", "delivery_3", "signup", "outcome", 10, "2026-01-08", None, None),
        OutcomeReport(
            "outcome_late", "delivery_1", "signup", "outcome", 20, "2026-01-20", None, None
        ),
    )
    secondaries = (
        SecondaryReport(
            "secondary_1", "delivery_1", "uninstall_rate", 2, 100, 7, "2026-01-08", None
        ),
        SecondaryReport(
            "secondary_2", "delivery_2", "uninstall_rate", 1, 100, 7, "2026-01-08", None
        ),
        SecondaryReport(
            "secondary_3", "delivery_3", "uninstall_rate", 1, 100, 7, "2026-01-08", None
        ),
    )
    limits = (
        AdLimit("limit_1", "scope_1", "ad_1", 50.0, None, "2026-01-01", "2026-01-01", "Max $50."),
        AdLimit(
            "limit_future",
            "scope_1",
            "ad_2",
            10.0,
            None,
            "2026-01-20",
            "2026-01-09",
            "Next window.",
        ),
    )
    ab = (
        AbTestRow(
            "comparison_1", "arm_a", "delivery_1", "random", "headline", "audience", "2026-01-08"
        ),
        AbTestRow(
            "comparison_1", "arm_b", "delivery_2", "random", "headline", "audience", "2026-01-08"
        ),
        AbTestRow(
            "comparison_late", "arm_a", "delivery_1", "random", "cta", "audience", "2026-01-20"
        ),
    )
    segments = (VideoSegment("segment_1", "delivery_1", 3000, 4000, 500, 400, 20, "2026-01-08"),)
    return CaseData(
        request=request,
        brief="Brief: grow signups.",
        scopes=(_scope("scope_1", TINY_ID, True, 80.0), _scope("scope_2", TINY_ID, False, 50.0)),
        peer_scopes=(_scope("scope_p", None, None, None),),
        ads=ads,
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        limits=limits,
        ab_tests=ab,
        segments=segments,
    )


def tiny_plan(rationale: str = RATIONALE, **overrides: Any) -> Plan:
    view = visible_at(tiny_case())
    plan = build_plan(view, solve(view), rationale=rationale)
    if not overrides:
        return plan
    data = plan.model_dump(mode="json", exclude_unset=True) | overrides
    return Plan.model_validate(data)
