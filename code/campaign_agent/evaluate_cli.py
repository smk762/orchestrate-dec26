"""Command line for the evaluator: deterministic checks, optional judge, three reports."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from campaign_agent.config import ConfigError, load_settings
from campaign_agent.evaluate_report import (
    build_usage,
    load_usage_records,
    totals_are_consistent,
    write_reports,
)
from campaign_agent.evaluate_run import JUDGE_MODES, SpendCapRequiredError, run_evaluation
from campaign_agent.llm import AnthropicLLM
from campaign_agent.paths import code_dir, dataset_dir
from campaign_agent.repository import Repository
from campaign_agent.usage import UsageLedger, UsageRecord

SPEND_ENV: str = "ORCH_MAX_SPEND_USD"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evaluation/main.py",
        description="Evaluate a finished run: per-case checks, optional Haiku judge, reports.",
    )
    p.add_argument("--output", type=Path, required=True, help="output.csv of the run")
    p.add_argument("--requests", type=Path, required=True, help="the marketing requests CSV")
    p.add_argument("--traces", type=Path, required=True, help="directory of <case_id>.jsonl traces")
    p.add_argument("--usage", type=Path, required=True, help="usage ledger JSONL of the run")
    p.add_argument("--expected", type=Path, help="worked answers CSV (sample_output.csv)")
    p.add_argument(
        "--require-all",
        action="store_true",
        help="fail every request that has no output row (use for the full run); by default only "
        "cases present in the output are evaluated",
    )
    p.add_argument("--judge", choices=JUDGE_MODES, default="off")
    p.add_argument("--max-spend-usd", type=float, help=f"judge spend cap (or {SPEND_ENV})")
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--report-dir", type=Path, default=code_dir() / "evaluation")
    p.add_argument("--data-dir", type=Path, help="dataset directory (default: beside --requests)")
    return p


def _data_root(args: argparse.Namespace) -> Path:
    if args.data_dir is not None:
        return Path(args.data_dir)
    beside = Path(args.requests).resolve().parent
    return beside if (beside / "ads.sqlite").exists() else dataset_dir()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"evaluator: {exc}", file=sys.stderr)
        return 2
    cap = args.max_spend_usd
    if cap is None and os.environ.get(SPEND_ENV):
        try:
            cap = float(os.environ[SPEND_ENV])
        except ValueError:
            print(f"evaluator: {SPEND_ENV} must be a number", file=sys.stderr)
            return 2
    if args.judge == "live" and (cap is None or cap <= 0):
        print(
            "evaluator: --judge live calls the API and needs a spend cap. Pass "
            f"--max-spend-usd X (X > 0) or set {SPEND_ENV}. No call was made.",
            file=sys.stderr,
        )
        return 2
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    judge_ledger: UsageLedger | None = None
    llm: AnthropicLLM | None = None
    if args.judge == "live":
        ledger_path = report_dir / "judge_usage.jsonl"
        ledger_path.write_text("", encoding="utf-8")
        judge_ledger = UsageLedger(settings.prices, path=ledger_path)
        # Each packet is unique, so caching the user message would only add cache-write cost.
        llm = AnthropicLLM(ledger=judge_ledger, cache_messages=False)
    try:
        result = run_evaluation(
            requests_csv=args.requests,
            output_csv=args.output,
            traces_dir=args.traces,
            repo=Repository(_data_root(args)),
            settings=settings,
            judge_mode=args.judge,
            llm=llm,
            judge_ledger=judge_ledger,
            max_spend_usd=cap,
            concurrency=args.concurrency or settings.concurrency,
            expected_csv=args.expected,
            require_all=args.require_all,
        )
    except (SpendCapRequiredError, FileNotFoundError) as exc:
        print(f"evaluator: {exc}", file=sys.stderr)
        return 2
    records: list[UsageRecord] = []
    note = ""
    try:
        records, bad = load_usage_records(args.usage)
        note = f"{bad} unreadable ledger line(s) skipped." if bad else ""
    except OSError:
        note = f"Ledger {Path(args.usage).name} could not be read; the run's calls are missing."
    if judge_ledger is not None:
        records += judge_ledger.records
    usage = build_usage(records, settings.prices, result.n_requests)
    if not totals_are_consistent(usage):  # pragma: no cover - guarded by a property test
        print("evaluator: usage totals do not add up", file=sys.stderr)
        return 1
    paths = write_reports(result, usage, report_dir, ledger_note=note)
    verdicts = {
        v: sum(1 for c in result.cases if c.verdict == v)
        for v in sorted({c.verdict for c in result.cases})
    }
    print(
        f"evaluator: {result.n_requests} cases {verdicts}"
        + (
            f"; {result.requests_without_plan} request(s) have no plan"
            if result.requests_without_plan
            else ""
        )
        + "; wrote "
        + ", ".join(p.name for p in paths)
    )
    return 0
