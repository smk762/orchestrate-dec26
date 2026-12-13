"""Run the evaluator over a finished run: deterministic checks, then the judge, then verdicts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from campaign_agent.config import Settings
from campaign_agent.evaluate import (
    CaseArtifacts,
    CaseEvaluation,
    Finding,
    decide_verdict,
    evaluate_case,
    load_trace,
    read_plans,
    read_request_ids,
)
from campaign_agent.evaluate_judge import (
    Judge,
    judge_findings,
    mean_for_verdict,
    stub_llm,
)
from campaign_agent.llm import LLMClient
from campaign_agent.repository import Repository
from campaign_agent.usage import UsageLedger

JudgeMode = Literal["live", "offline", "off"]
JUDGE_MODES: Final[tuple[JudgeMode, ...]] = ("live", "offline", "off")


class SpendCapRequiredError(ValueError):
    """Live judging was requested without a spend cap."""


@dataclass(slots=True)
class RunEvaluation:
    requests_file: str
    output_file: str
    cases: list[CaseEvaluation]
    judge_mode: JudgeMode
    judge_model: str | None
    agent_models: list[str]
    generated_on: str
    extra_output_cases: list[str] = field(default_factory=list)
    expected_file: str | None = None
    max_spend_usd: float | None = None
    judge_spent_usd: float = 0.0
    unjudged_cases: int = 0
    total_requests: int | None = None  # requests in the request file; None means all evaluated
    require_all: bool = False

    @property
    def n_requests(self) -> int:
        return len(self.cases)

    @property
    def requests_without_plan(self) -> int:
        """Requests in the request file that were not evaluated for lack of an output row."""
        return 0 if self.total_requests is None else max(0, self.total_requests - len(self.cases))


def _missing_case(case_id: str) -> tuple[CaseEvaluation, None]:
    ev = CaseEvaluation(case_id=case_id, objective="unknown")
    ev.findings.append(
        Finding("evidence", "fail", "unknown_case", f"{case_id} is not in the dataset.")
    )
    ev.verdict, ev.reason = decide_verdict(ev.findings, None)
    return ev, None


def run_evaluation(
    *,
    requests_csv: Path,
    output_csv: Path,
    traces_dir: Path,
    repo: Repository,
    settings: Settings,
    judge_mode: JudgeMode = "off",
    llm: LLMClient | None = None,
    judge_ledger: UsageLedger | None = None,
    max_spend_usd: float | None = None,
    concurrency: int = 1,
    expected_csv: Path | None = None,
    generated_on: str | None = None,
    require_all: bool = False,
) -> RunEvaluation:
    """Evaluate the requests in ``requests_csv`` that have an output row, in order.

    With ``require_all`` every request is evaluated and an absent plan fails its case. Makes no
    API call unless the judge is live.
    """
    if judge_mode not in JUDGE_MODES:
        raise ValueError(f"judge mode must be one of {JUDGE_MODES}, got {judge_mode!r}")
    if judge_mode == "live":
        if max_spend_usd is None:
            raise SpendCapRequiredError(
                "--judge live needs a spend cap: pass --max-spend-usd or set ORCH_MAX_SPEND_USD"
            )
        if llm is None:
            raise ValueError("live judging needs an LLM client")
    all_ids = read_request_ids(requests_csv)
    plans, plan_errors = read_plans(output_csv)
    case_ids = all_ids if require_all else [c for c in all_ids if c in plans or c in plan_errors]
    expected, _ = read_plans(expected_csv) if expected_csv is not None else ({}, {})

    evaluated: list[tuple[CaseEvaluation, CaseArtifacts | None]] = []
    agent_models: dict[str, None] = {}
    for case_id in case_ids:
        try:
            case = repo.load_case(case_id)
        except KeyError:
            evaluated.append(_missing_case(case_id))
            continue
        trace = load_trace(Path(traces_dir) / f"{case_id}.jsonl")
        for model in trace.models:
            agent_models[model] = None
        ev, art = evaluate_case(
            case,
            plans.get(case_id),
            trace,
            plan_error=plan_errors.get(case_id),
            expected=expected.get(case_id),
        )
        evaluated.append((ev, art))

    result = RunEvaluation(
        requests_file=Path(requests_csv).name,
        output_file=Path(output_csv).name,
        cases=[ev for ev, _ in evaluated],
        judge_mode=judge_mode,
        judge_model=settings.judge_model if judge_mode != "off" else None,
        agent_models=list(agent_models),
        generated_on=generated_on or datetime.now(UTC).date().isoformat(),
        expected_file=Path(expected_csv).name if expected_csv is not None else None,
        max_spend_usd=max_spend_usd,
        total_requests=len(all_ids),
        require_all=require_all,
    )
    result.extra_output_cases = sorted((set(plans) | set(plan_errors)) - set(all_ids))

    if judge_mode != "off":
        judge = Judge(
            llm if llm is not None else stub_llm(),
            settings,
            ledger=judge_ledger if judge_mode == "live" else None,
            max_spend_usd=max_spend_usd if judge_mode == "live" else None,
            stub=judge_mode == "offline",
        )
        _judge_all(judge, evaluated, concurrency)
        result.judge_spent_usd = judge.spent_usd()
        result.unjudged_cases = sum(
            1 for ev, _ in evaluated if ev.judge is not None and ev.judge.error is not None
        )
    for ev, _ in evaluated:
        if not ev.reason:
            ev.verdict, ev.reason = decide_verdict(ev.findings, mean_for_verdict(ev.judge))
    return result


def _judge_all(
    judge: Judge,
    evaluated: list[tuple[CaseEvaluation, CaseArtifacts | None]],
    concurrency: int,
) -> None:
    targets = [(ev, art) for ev, art in evaluated if art is not None and ev.has_plan]

    def one(pair: tuple[CaseEvaluation, CaseArtifacts]) -> None:
        ev, art = pair
        ev.judge = judge.review(ev, art)
        ev.findings.extend(judge_findings(ev.judge))

    if concurrency <= 1:
        for pair in targets:
            one(pair)
        return
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, targets))
