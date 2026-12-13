"""Command line for a full or partial run (``python3 code/main.py --help``).

A run directory holds everything needed to resume: ``plans/<case_id>.json`` (one per finished
case, accepted or fallback), ``traces/<case_id>.jsonl``, ``usage.jsonl`` (every model call,
appended as it happens) and ``MODE`` (``live`` or ``offline``; the two never mix).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from typing import Final, TextIO

from campaign_agent.agent import CaseOutcome, run_case
from campaign_agent.config import ConfigError, Settings, load_settings
from campaign_agent.contract import Plan
from campaign_agent.llm import LLMAuthError, LLMClient, build_llm
from campaign_agent.offline import OFFLINE_MODEL, offline_client
from campaign_agent.paths import code_dir, dataset_dir, repo_root
from campaign_agent.repository import Repository
from campaign_agent.usage import UsageLedger, UsageTotals
from campaign_agent.validate_output import validate_output
from campaign_agent.writer import write_output

SPEND_ENV: Final[str] = "ORCH_MAX_SPEND_USD"
EXIT_INVALID: Final[int] = 1
EXIT_CONFIG: Final[int] = 2
EXIT_INCOMPLETE: Final[int] = 3

ClientFactory = Callable[[Settings, UsageLedger], LLMClient]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="main.py", description="Run the campaign agent and write output.csv."
    )
    p.add_argument(
        "--requests",
        type=Path,
        default=None,
        help="requests CSV (default: dataset/marketing_requests.csv)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output CSV (default: <repo>/output.csv only for a live full run over the scored "
        "request file; otherwise <run-dir>/output.csv)",
    )
    p.add_argument("--cases", default=None, help="comma-separated case ids to run")
    p.add_argument("--limit", type=int, default=None, help="run only the first N cases")
    p.add_argument(
        "--name", default=None, help="run name under code/runs/ (default: live or offline)"
    )
    p.add_argument("--run-dir", type=Path, default=None, help="run directory (overrides --name)")
    p.add_argument(
        "--resume",
        action="store_true",
        help="keep finished cases in the run directory and run only the rest",
    )
    p.add_argument(
        "--retry-fallbacks",
        action="store_true",
        help="with --resume, also rerun cases that ended in the coded fallback",
    )
    p.add_argument("--concurrency", type=int, default=None, help="cases in flight at once")
    p.add_argument(
        "--max-spend-usd",
        type=float,
        default=None,
        help=f"stop starting cases once the run directory's priced spend reaches "
        f"this (default: ${SPEND_ENV}); required for a live run",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="scripted policy instead of the model: for CI and demos, no API calls",
    )
    return p.parse_args(argv)


def _selected(requests_csv: Path, cases: str | None, limit: int | None) -> list[str]:
    with requests_csv.open(encoding="utf-8", newline="") as handle:
        ids = [row["case_id"] for row in csv.DictReader(handle)]
    if cases:
        wanted = [c.strip() for c in cases.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in ids]
        if unknown:
            raise ConfigError(f"case ids not in {requests_csv.name}: {', '.join(unknown)}")
        ids = [c for c in ids if c in set(wanted)]
    return ids[:limit] if limit is not None else ids


def _load_plan(path: Path) -> dict[str, object] | None:
    try:
        data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data


def usage_table(ledger: UsageLedger, cases: int) -> str:
    rows = ledger.totals_by_model_category()
    head = (
        f"{'model':<22} {'category':<9} {'calls':>5} {'input':>9} {'output':>8} "
        f"{'cache_rd':>9} {'cache_wr':>9} {'cost_usd':>9}"
    )
    lines = [head, "-" * len(head)]

    def fmt(model: str, cat: str, t: UsageTotals) -> str:
        cost = f"{t.cost_usd:9.4f}" + (" (unpriced calls)" if t.unpriced_calls else "")
        return (
            f"{model:<22} {cat:<9} {t.calls:>5} {t.input_tokens:>9} {t.output_tokens:>8} "
            f"{t.cache_read_tokens:>9} {t.cache_write_tokens:>9} {cost}"
        )

    for (model, cat), t in rows.items():
        lines.append(fmt(model, cat, t))
    total = ledger.total()
    lines.append(fmt("TOTAL", "", total))
    if cases:
        lines.append(
            f"per case ({cases}): {total.total_tokens / cases:,.0f} tokens, "
            f"${total.cost_usd / cases:.4f}"
        )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    client_factory: ClientFactory | None = None,
    out: TextIO | None = None,
) -> int:
    stream = out or sys.stdout
    args = parse_args(argv)

    def say(message: str) -> None:
        print(message, file=stream, flush=True)

    try:
        base = settings or load_settings()
        mode = "offline" if args.offline else "live"
        if args.offline:
            base = replace(base, agent_model=OFFLINE_MODEL)
        if args.concurrency is not None:
            base = replace(base, concurrency=args.concurrency)
        cap = args.max_spend_usd
        if cap is None and os.environ.get(SPEND_ENV):
            try:
                cap = float(os.environ[SPEND_ENV])
            except ValueError as exc:
                raise ConfigError(f"{SPEND_ENV} must be a number") from exc
        if mode == "live" and cap is None:
            raise ConfigError(
                f"refusing a live run without a spend cap: pass --max-spend-usd or set "
                f"{SPEND_ENV} (use --offline for a run without API calls)"
            )
        requests_csv = args.requests or dataset_dir() / "marketing_requests.csv"
        selected = _selected(requests_csv, args.cases, args.limit)
    except (ConfigError, OSError, KeyError) as exc:
        say(f"error: {exc}")
        return EXIT_CONFIG

    partial = bool(args.cases or args.limit is not None)
    run_dir = args.run_dir or code_dir() / "runs" / (args.name or mode)
    plans_dir, trace_dir = run_dir / "plans", run_dir / "traces"
    mode_file = run_dir / "MODE"
    if mode_file.exists() and mode_file.read_text(encoding="utf-8").strip() != mode:
        say(
            f"error: {run_dir} holds a {mode_file.read_text().strip()} run; a {mode} run must "
            "use another --name"
        )
        return EXIT_CONFIG
    existing = sorted(plans_dir.glob("*.json")) if plans_dir.exists() else []
    if existing and not args.resume:
        say(
            f"error: {run_dir} already has {len(existing)} plan(s); pass --resume or use "
            "another --name"
        )
        return EXIT_CONFIG
    plans_dir.mkdir(parents=True, exist_ok=True)
    mode_file.write_text(mode + "\n", encoding="utf-8")
    if mode == "offline":
        say(
            "WARNING: OFFLINE MODE. Plans come from a scripted policy that submits the engine's "
            "default options; no model is called. Do not submit this output."
        )

    usage_path = run_dir / "usage.jsonl"
    prior_cost = (
        UsageLedger.load(usage_path, base.prices).total().cost_usd if usage_path.exists() else 0.0
    )
    ledger = UsageLedger(base.prices, path=usage_path)
    if client_factory is not None:
        client = client_factory(base, ledger)
    elif mode == "offline":
        client = offline_client(ledger)
    else:  # pragma: no cover - needs an API key; exercised by the pilot, not CI
        client = build_llm(base, ledger)

    def done(case_id: str) -> bool:
        stored = _load_plan(plans_dir / f"{case_id}.json")
        if stored is None:
            return False
        return not (args.retry_fallbacks and stored.get("fallback"))

    pending = [c for c in selected if not done(c)]
    say(
        f"{mode} run in {run_dir}: {len(selected)} case(s), {len(selected) - len(pending)} "
        f"already done, cap {'none' if cap is None else f'${cap:.2f}'} "
        f"(spent before: ${prior_cost:.4f})"
    )
    repository = Repository()
    cases = {c: repository.load_case(c) for c in pending}

    def run_one(case_id: str) -> CaseOutcome:
        return run_case(
            case_id,
            client=client,
            settings=base,
            ledger=ledger,
            trace_dir=trace_dir,
            repository=repository,
            case=cases[case_id],
        )

    causes: Counter[str] = Counter()
    errors: dict[str, str] = {}
    stop_reason: str | None = None
    queue = iter(pending)
    exhausted = False
    with ThreadPoolExecutor(max_workers=base.concurrency) as pool:
        futures: dict[Future[CaseOutcome], str] = {}
        while True:
            while not exhausted and stop_reason is None and len(futures) < base.concurrency:
                spent = prior_cost + ledger.total().cost_usd
                if cap is not None and spent >= cap:
                    stop_reason = f"spend cap reached: ${spent:.4f} of ${cap:.2f}"
                    break
                case_id = next(queue, None)
                if case_id is None:
                    exhausted = True
                    break
                futures[pool.submit(run_one, case_id)] = case_id
            if not futures:
                break
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in finished:
                case_id = futures.pop(future)
                try:
                    outcome = future.result()
                except LLMAuthError as exc:
                    stop_reason = f"authentication failed: {exc}"
                    continue
                except Exception as exc:
                    # One broken case must not abort the run and drop the outcomes of the cases
                    # that finished beside it; it stays without a plan and the run is incomplete.
                    errors[case_id] = f"{type(exc).__name__}: {exc}"[:300]
                    say(f"  {case_id}: ERROR {errors[case_id]} (no plan written)")
                    continue
                (plans_dir / f"{case_id}.json").write_text(
                    json.dumps(outcome.to_json(), ensure_ascii=False, indent=1), encoding="utf-8"
                )
                causes[outcome.cause] += 1
                tag = "FALLBACK " if outcome.fallback else ""
                say(
                    f"  {case_id}: {tag}{outcome.cause} ({outcome.turns} turns, "
                    f"{outcome.repair_rounds} repairs)"
                )

    full_usage = UsageLedger.load(usage_path, base.prices) if usage_path.exists() else ledger
    if causes:
        say("outcomes this invocation: " + ", ".join(f"{k}={v}" for k, v in causes.most_common()))
    missing = [c for c in selected if _load_plan(plans_dir / f"{c}.json") is None]
    if stop_reason or missing:
        say(usage_table(full_usage, len(selected) - len(missing)))
        why = stop_reason or (f"{len(errors)} case(s) raised an error" if errors else "cases left")
        say(
            f"INCOMPLETE: {why}; {len(missing)} case(s) without a plan. "
            f"Rerun with --resume (and a higher --max-spend-usd if the cap stopped it)."
        )
        return EXIT_INCOMPLETE

    plans = [
        Plan.model_validate(json.loads((plans_dir / f"{c}.json").read_text("utf-8"))["plan"])
        for c in selected
    ]
    # Invariant: only a live, full run over the scored request file may write the submission
    # file at the repo root. Offline, partial and sample runs stay inside their run directory.
    is_submission_run = (
        mode == "live"
        and not partial
        and requests_csv.resolve() == (dataset_dir() / "marketing_requests.csv").resolve()
    )
    output = args.output or (
        repo_root() / "output.csv" if is_submission_run else run_dir / "output.csv"
    )
    if mode != "live" and output.resolve() == (repo_root() / "output.csv").resolve():
        say("refusing to write the submission output.csv from a non-live run")
        return EXIT_CONFIG
    write_output(plans, output)
    expected = requests_csv
    if partial:
        expected = run_dir / "requests_selected.csv"
        expected.write_text("case_id\n" + "".join(f"{c}\n" for c in selected), encoding="utf-8")
    problems = validate_output(output, expected)
    fallbacks = sum(
        1 for c in selected if (_load_plan(plans_dir / f"{c}.json") or {}).get("fallback")
    )
    say(f"wrote {output} ({len(plans)} rows, {fallbacks} fallback plan(s))")
    say(usage_table(full_usage, len(selected)))
    if problems:
        say(f"output.csv failed validation ({len(problems)} problem(s)):")
        for problem in problems[:20]:
            say(f"  - {problem}")
        return EXIT_INVALID
    say("output.csv is valid")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
