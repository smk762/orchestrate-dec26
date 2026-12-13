"""Run the agent on one case, with a disclosed coded fallback (ADR 0004)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, Final

from campaign_agent.allocation import AllocationResult, solve
from campaign_agent.config import Settings
from campaign_agent.contract import Plan
from campaign_agent.cutoff import CaseView, visible_at
from campaign_agent.evidence import build_plan, place
from campaign_agent.llm import LLMAuthError, LLMClient, LLMError
from campaign_agent.loop import StopCause, run_agent_loop
from campaign_agent.options import EngineOptions
from campaign_agent.repository import CaseData, Repository
from campaign_agent.submission import (
    DEFAULT_OPTIONS,
    SUBMIT_DESCRIPTION,
    SUBMIT_SCHEMA,
    SUBMIT_TOOL_NAME,
    options_to_wire,
)
from campaign_agent.tools import CaseSession, DurationLookup, Inspector
from campaign_agent.trace import TraceWriter
from campaign_agent.usage import UsageLedger

FALLBACK_PREFIX: Final[str] = "Engine default plan"


@cache
def system_prompt() -> str:
    """The cached system block; identical bytes for every case."""
    return resources.files("campaign_agent").joinpath("prompts/system.md").read_text("utf-8")


def first_message(view: CaseView) -> str:
    req = view.request
    lines = [
        f"Case {view.case_id} (campaign {req.campaign_id}). Evidence cutoff (as_of): {view.as_of}. "
        f"Decision deadline: {req.decision_deadline}.",
        f"Budget: ${req.budget_usd:g}. Objective: {req.objective}. "
        f"Qualifying outcome: {req.success_event}.",
        f"Secondary limit: {req.secondary_metric} {req.secondary_operator} "
        f"{req.secondary_limit_pct:g}%.",
    ]
    if req.outcome_value_usd is not None:
        lines.append(
            f"Value per outcome: ${req.outcome_value_usd:g}; incentive cost per outcome: "
            f"${req.incentive_cost_usd or 0:g}."
        )
    lines += ["", "Client request:", req.question]
    return "\n".join(lines)


@dataclass(frozen=True)
class CaseOutcome:
    case_id: str
    plan: Plan
    fallback: bool
    cause: str
    """``submitted``, ``accepted_with_soft_findings`` or the reason for the fallback."""
    turns: int = 0
    repair_rounds: int = 0
    options: dict[str, Any] = field(default_factory=dict)
    soft_findings: list[str] = field(default_factory=list)
    hard_findings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "fallback": self.fallback,
            "cause": self.cause,
            "turns": self.turns,
            "repair_rounds": self.repair_rounds,
            "options": self.options,
            "soft_findings": self.soft_findings,
            "hard_findings": self.hard_findings,
            "plan": self.plan.model_dump(mode="json", exclude_unset=True),
        }


def _usd(value: float) -> str:
    return f"${value:,.2f}".replace(".00", "")


def fallback_rationale(view: CaseView, result: AllocationResult, cause: str) -> str:
    """Plain statement that this is the engine's default plan, with its main facts."""
    if result.lines:
        parts = []
        for ln in result.lines:
            scope = view.scope(ln.scope_id)
            where = place(scope.region, scope.country) if scope else ln.scope_id
            parts.append(f"{ln.ad_id} in {where} {_usd(ln.amount_cents / 100)}")
        body = (
            f"It funds {'; '.join(parts)}: the ads that pass the primary and secondary checks "
            "at the cutoff, in order of efficiency within every cap."
        )
    else:
        body = (
            "No ad passes the primary and secondary checks within the caps at the cutoff, so "
            "nothing is funded."
        )
    return (
        f"{FALLBACK_PREFIX}: the agent did not complete a checked plan ({cause}), so this plan "
        "applies the evidence engine's default rules without question-specific judgement. "
        f"{body} {_usd(result.unallocated_usd)} stays unallocated."
    )


def fallback_plan(view: CaseView, cause: str) -> Plan:
    result = solve(view, EngineOptions())
    return build_plan(view, result, rationale=fallback_rationale(view, result, cause))


def run_case(
    case_id: str,
    *,
    client: LLMClient,
    settings: Settings,
    ledger: UsageLedger | None,
    trace_dir: Path,
    repository: Repository,
    case: CaseData | None = None,
    inspector: Inspector | None = None,
    duration_lookup: DurationLookup | None = None,
) -> CaseOutcome:
    """Drive one case to an accepted plan, or to the disclosed default plan.

    ``ledger`` is recorded by the client itself; it is accepted here so callers pass the whole
    run context in one place. Authentication errors are re-raised: every later case would fail
    the same way, so the run must stop rather than fill the output with fallbacks.
    """
    del ledger  # the client records usage
    data = case if case is not None else repository.load_case(case_id)
    view = visible_at(data)
    trace = TraceWriter(trace_dir, case_id)
    req = view.request
    trace.request(
        case_id=case_id,
        campaign_id=req.campaign_id,
        as_of=view.as_of,
        budget_usd=req.budget_usd,
        objective=req.objective,
        question=req.question,
        agent_model=settings.agent_model,
        hidden_by_cutoff=dict(view.hidden_counts),
    )
    kwargs: dict[str, Any] = {}
    if inspector is not None:
        kwargs["inspector"] = inspector
    if duration_lookup is not None:
        kwargs["duration_lookup"] = duration_lookup
    session = CaseSession(view, **kwargs)

    cause: str
    error_detail = ""
    turns = repairs = 0
    try:
        result = run_agent_loop(
            client=client,
            settings=settings,
            system=[{"type": "text", "text": system_prompt()}],
            first_user_message=first_message(view),
            registry=session.registry(),
            terminal_tool_name=SUBMIT_TOOL_NAME,
            terminal_tool_schema=SUBMIT_SCHEMA,
            terminal_tool_description=SUBMIT_DESCRIPTION,
            check=session.check,
            trace=trace,
            case_id=case_id,
        )
        turns, repairs = result.turns, result.repair_rounds
        stop = result.stop_cause
        if stop is StopCause.SUBMITTED:
            cause = "submitted"
        elif stop is StopCause.REPAIRS_EXHAUSTED and session.only_soft_left:
            cause = "accepted_with_soft_findings"
            session.state.accepted_soft = list(session.state.last_soft)
        else:
            cause = str(stop)
    except LLMAuthError:
        raise
    except LLMError as exc:
        cause = f"api_error: {type(exc).__name__}"
        error_detail = str(exc)[:600]
    except Exception as exc:  # a bug must not lose the case; it is disclosed and traced
        cause = f"internal_error: {type(exc).__name__}: {exc}"[:300]

    last = session.state.last
    if cause in ("submitted", "accepted_with_soft_findings") and last is not None:
        outcome = CaseOutcome(
            case_id=case_id,
            plan=last.plan,
            fallback=False,
            cause=cause,
            turns=turns,
            repair_rounds=repairs,
            options=options_to_wire(last.options),
            soft_findings=list(session.state.accepted_soft),
        )
    else:
        outcome = CaseOutcome(
            case_id=case_id,
            plan=fallback_plan(view, cause),
            fallback=True,
            cause=cause,
            turns=turns,
            repair_rounds=repairs,
            options=dict(DEFAULT_OPTIONS),
            hard_findings=list(session.state.last_hard),
            soft_findings=list(session.state.last_soft),
        )
    trace.outcome(
        fallback=outcome.fallback,
        cause=outcome.cause,
        error_detail=error_detail,
        options=outcome.options,
        soft_findings_accepted=outcome.soft_findings if not outcome.fallback else [],
        hard_findings_left=outcome.hard_findings,
        plan=outcome.plan.model_dump(mode="json", exclude_unset=True),
    )
    return outcome
