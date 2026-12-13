"""Render the evaluator's reports: ``evaluation.md``, ``evaluation.json``, ``usage_report.md``.

Rendering is pure: the same run and ledger always give the same bytes (the date is a field of the
run, not read from the clock here).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

from campaign_agent.evaluate import (
    GROUPS,
    TOOL_NAMES,
    VERDICT_RULE,
    VERDICTS,
    CaseEvaluation,
    Finding,
)
from campaign_agent.evaluate_judge import RUBRIC_ITEMS
from campaign_agent.evaluate_run import RunEvaluation
from campaign_agent.usage import (
    ModelPrice,
    UsageLedger,
    UsageRecord,
    UsageTotals,
    price_record,
    sum_totals,
)

MAX_FINDINGS_PER_GROUP: Final = 5
# The prices in config.DEFAULT_PRICES (and any ORCH_PRICES override) as set in this repository on
# this date; the ledger itself carries no prices, so the report states which table priced it.
PRICE_TABLE_DATE: Final = "2026-12-13"
EVALUATION_CATEGORIES: Final[frozenset[str]] = frozenset({"judge"})


# --------------------------------------------------------------------------------------------
# Summary


def summarize(run: RunEvaluation) -> dict[str, Any]:
    cases = run.cases
    verdicts = Counter(c.verdict for c in cases)
    by_code: dict[str, dict[str, Any]] = {}
    for c in cases:
        for code, severity in {(f.code, f.severity) for f in c.findings}:
            row = by_code.setdefault(code, {"fail": 0, "warn": 0, "info": 0, "cases": 0})
            row[severity] += 1
        for code in {f.code for f in c.findings}:
            by_code[code]["cases"] += 1
    objectives: dict[str, dict[str, Any]] = {}
    for c in cases:
        o = objectives.setdefault(c.objective, {"cases": 0, **dict.fromkeys(VERDICTS, 0)})
        o["cases"] += 1
        o[c.verdict] += 1
    for o in objectives.values():
        o["pass_rate"] = round(o["pass"] / o["cases"], 4) if o["cases"] else 0.0
        o["no_fail_rate"] = round((o["cases"] - o["fail"]) / o["cases"], 4) if o["cases"] else 0.0
    repairs = Counter(c.repair_rounds for c in cases)
    summary: dict[str, Any] = {
        "cases": len(cases),
        "requests_in_file": run.total_requests if run.total_requests is not None else len(cases),
        "requests_without_plan": run.requests_without_plan,
        "require_all": run.require_all,
        "verdicts": {v: verdicts.get(v, 0) for v in VERDICTS},
        "findings_by_code": dict(sorted(by_code.items())),
        "by_objective": dict(sorted(objectives.items())),
        "fallbacks": sum(1 for c in cases if c.fallback),
        "repair_rounds": {str(k): repairs[k] for k in sorted(repairs)},
        "tool_errors": sum(c.tool_errors for c in cases),
        "options_declared_cases": sum(1 for c in cases if c.options_set),
        "allocation_matches_solver": sum(1 for c in cases if c.allocation_matches_solver),
        "cases_with_plan": sum(1 for c in cases if c.has_plan),
    }
    judged = [c for c in cases if c.judge is not None and c.judge.error is None]
    summary["judged_cases"] = len(judged)
    summary["judge_unavailable_cases"] = run.unjudged_cases
    means = [c.judge.mean for c in judged if c.judge.mean is not None]
    summary["judge_mean"] = round(sum(means) / len(means), 3) if means else None
    scored = [c for c in cases if c.agreement is not None]
    if scored:
        summary["agreement"] = {
            "cases": len(scored),
            "allocations": sum(1 for c in scored if c.agreement and c.agreement.allocations_match),
            "unallocated": sum(1 for c in scored if c.agreement and c.agreement.unallocated_match),
            "metric_rows": sum(c.agreement.metric_rows for c in scored if c.agreement),
            "metric_rows_matched": sum(
                c.agreement.metric_rows_match for c in scored if c.agreement
            ),
        }
    return summary


# --------------------------------------------------------------------------------------------
# evaluation.md


def _line(f: Finding) -> str:
    refs: list[str] = []
    if f.seq:
        refs.append("seq " + ",".join(str(s) for s in f.seq))
    if f.sources:
        refs.append(", ".join(f.sources[:3]))
    where = f" ({'; '.join(refs)})" if refs else ""
    message = " ".join(f.message.split())
    if len(message) > 220:
        message = message[:219] + "…"
    return f"[{f.severity}] `{f.code}`{where}: {message}"


def _group_lines(ev: CaseEvaluation, group: str) -> list[str]:
    items = [f for f in ev.findings if f.group == group]
    shown = sorted(items, key=lambda f: ("fail", "warn", "info").index(f.severity))
    label = group.capitalize()
    if not items:
        return [f"- {label}: ok"]
    lines = [f"- {label}:"]
    lines += [f"  - {_line(f)}" for f in shown[:MAX_FINDINGS_PER_GROUP]]
    if len(shown) > MAX_FINDINGS_PER_GROUP:
        lines.append(f"  - ... and {len(shown) - MAX_FINDINGS_PER_GROUP} more")
    return lines


def _tool_sequence(ev: CaseEvaluation) -> str:
    if not ev.steps:
        return "none recorded"
    inverse = {name: role for role, name in TOOL_NAMES.items()}
    parts = []
    for s in ev.steps:
        label = s.name if s.role is None or s.name not in inverse else s.name.removeprefix("get_")
        parts.append(f"{s.seq} {label}{' (error)' if s.is_error else ''}")
    text = ", ".join(parts)
    return text if len(text) <= 400 else text[:399] + "…"


def _judge_lines(ev: CaseEvaluation, mode: str) -> list[str]:
    j = ev.judge
    if j is None:
        return ["- Judge: off"] if mode == "off" else ["- Judge: not run for this case"]
    if j.error is not None:
        return [f"- Judge: unavailable ({j.error})"]
    cells = " ".join(f"{k}={'n/a' if v is None else v}" for k, v in j.scores.items())
    head = (
        "offline stub, not counted"
        if j.stub
        else f"mean {j.mean:.2f}"
        if j.mean is not None
        else "n/a"
    )
    lines = [f"- Judge: {cells} ({head})"]
    if not j.stub:
        for key, score in j.scores.items():
            if score is not None and score < 2 and j.reasons.get(key):
                lines.append(f"  - {key}={score}: {j.reasons[key]}")
    return lines


def render_case(ev: CaseEvaluation, mode: str) -> str:
    opts = ", ".join(sorted(ev.options_set)) if ev.options_set else "none (defaults)"
    lines = [
        f"### {ev.case_id}: {ev.verdict}",
        f"Reason: {ev.reason} Objective: {ev.objective}.",
        f"- Trace: {_tool_sequence(ev)}; tool errors {ev.tool_errors}; repair rounds "
        f"{ev.repair_rounds}{'; coded fallback' if ev.fallback else ''}.",
        f"- Options set by the agent: {opts}.",
    ]
    if not ev.findings:
        lines.append("- Evidence, reasoning, decision: all ok")
    else:
        for group in GROUPS:
            lines += _group_lines(ev, group)
    lines += _judge_lines(ev, mode)
    return "\n".join(lines)


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _coverage_lines(run: RunEvaluation, s: Mapping[str, Any]) -> list[str]:
    if run.require_all:
        return ["- Coverage: strict (`--require-all`); every request in the file is evaluated."]
    if s["requests_without_plan"]:
        return [
            f"- Coverage: partial run. {s['requests_without_plan']} of {s['requests_in_file']} "
            "requests in the request file have no plan and were not evaluated; the tables below "
            "count only the evaluated cases (`--require-all` fails absent cases instead)."
        ]
    return [f"- Coverage: all {s['requests_in_file']} requests in the file have a plan."]


def render_evaluation_md(run: RunEvaluation) -> str:
    s = summarize(run)
    judge_text = "off (deterministic checks only)"
    if run.judge_mode == "offline":
        judge_text = f"offline stub `{run.judge_model}` (fixed rubric, scores not counted)"
    elif run.judge_mode == "live":
        judge_text = (
            f"live `{run.judge_model}`, spend cap ${run.max_spend_usd or 0:g}, "
            f"spent ${run.judge_spent_usd:.4f}"
        )
    lines = [
        "# Evaluation",
        "",
        f"- Requests: `{run.requests_file}`, {s['cases']} cases evaluated; output "
        f"`{run.output_file}` with {s['cases_with_plan']} parsed plans"
        + (
            f"; {len(run.extra_output_cases)} output rows not in the requests"
            if run.extra_output_cases
            else ""
        )
        + ".",
        *_coverage_lines(run, s),
        f"- Agent models seen in traces: {', '.join(run.agent_models) or 'none'}. "
        f"Judge model: {run.judge_model or 'none'}.",
        f"- Date: {run.generated_on}. Judge: {judge_text}.",
        f"- Verdict rule: {VERDICT_RULE}",
        "",
        "## Summary",
        "",
        *_table(["Verdict", "Cases"], ((v, s["verdicts"][v]) for v in VERDICTS)),
        "",
        f"Coded fallbacks: {s['fallbacks']}. Tool errors: {s['tool_errors']}. Cases where the "
        f"agent set options: {s['options_declared_cases']}. Allocation equal to the solver's "
        f"under the declared options: {s['allocation_matches_solver']} of {s['cases_with_plan']}.",
        "",
        "Pass rate by objective (`pass` only; no-fail also counts `pass_with_warnings`):",
        "",
        *_table(
            [
                "Objective",
                "Cases",
                "pass",
                "pass_with_warnings",
                "fail",
                "Pass rate",
                "No-fail rate",
            ],
            (
                (
                    o,
                    v["cases"],
                    v["pass"],
                    v["pass_with_warnings"],
                    v["fail"],
                    f"{v['pass_rate']:.1%}",
                    f"{v['no_fail_rate']:.1%}",
                )
                for o, v in s["by_objective"].items()
            ),
        ),
        "",
        "Repair rounds per case: "
        + (", ".join(f"{k} round(s): {v} case(s)" for k, v in s["repair_rounds"].items()) or "none")
        + ".",
        "",
        "Findings by code (cases affected; one case counts once per code):",
        "",
        *_table(
            ["Code", "fail", "warn", "info", "Cases"],
            (
                (c, v["fail"], v["warn"], v["info"], v["cases"])
                for c, v in s["findings_by_code"].items()
            ),
        ),
    ]
    if "agreement" in s:
        a = s["agreement"]
        rows_pct = a["metric_rows_matched"] / a["metric_rows"] if a["metric_rows"] else 1.0
        lines += [
            "",
            f"Agreement with the worked answers (`{run.expected_file}`, {a['cases']} cases): "
            f"allocations {a['allocations']}/{a['cases']}, "
            f"unallocated {a['unallocated']}/{a['cases']}, "
            f"metric rows {a['metric_rows_matched']}/{a['metric_rows']} ({rows_pct:.1%}).",
        ]
    if s["judge_mean"] is not None:
        lines += [
            "",
            f"Judge: {s['judged_cases']} cases scored, mean {s['judge_mean']:.2f} "
            f"({'; '.join(f'{k} {v}' for k, v in RUBRIC_ITEMS.items())}).",
        ]
    lines += ["", "## Cases", ""]
    for ev in run.cases:
        lines += [render_case(ev, run.judge_mode), ""]
    return "\n".join(lines).rstrip() + "\n"


def evaluation_json(run: RunEvaluation) -> dict[str, Any]:
    cases = []
    for c in run.cases:
        data = asdict(c)
        data["steps"] = [{k: v for k, v in step.items() if k != "result"} for step in data["steps"]]
        cases.append(data)
    return {
        "run": {
            "requests_file": run.requests_file,
            "output_file": run.output_file,
            "expected_file": run.expected_file,
            "generated_on": run.generated_on,
            "judge_mode": run.judge_mode,
            "judge_model": run.judge_model,
            "agent_models": run.agent_models,
            "max_spend_usd": run.max_spend_usd,
            "judge_spent_usd": run.judge_spent_usd,
            "extra_output_cases": run.extra_output_cases,
            "verdict_rule": VERDICT_RULE,
        },
        "summary": summarize(run),
        "cases": cases,
    }


# --------------------------------------------------------------------------------------------
# usage_report.md


def _provider(model: str) -> str:
    return "Anthropic" if model.startswith("claude") else "unknown"


def _totals_dict(t: UsageTotals) -> dict[str, Any]:
    return {
        "calls": t.calls,
        "input_tokens": t.input_tokens,
        "output_tokens": t.output_tokens,
        "cache_read_tokens": t.cache_read_tokens,
        "cache_write_tokens": t.cache_write_tokens,
        "total_tokens": t.total_tokens,
        "cost_usd": t.cost_usd,
        "unpriced_calls": t.unpriced_calls,
    }


def _ledger(records: Iterable[UsageRecord], prices: Mapping[str, ModelPrice]) -> UsageLedger:
    ledger = UsageLedger(prices)
    for r in records:
        ledger.record(
            r.model,
            r.category,
            r.input_tokens,
            r.output_tokens,
            cache_read_tokens=r.cache_read_tokens,
            cache_write_tokens=r.cache_write_tokens,
            case_id=r.case_id,
            cost_usd=r.cost_usd,
        )
    return ledger


def _section(records: list[UsageRecord], prices: Mapping[str, ModelPrice]) -> dict[str, Any]:
    ledger = _ledger(records, prices)
    by_model = ledger.totals_by_model()
    by_cat = ledger.totals_by_model_category()
    return {
        "by_model": {m: _totals_dict(t) for m, t in by_model.items()},
        "by_model_category": {f"{m} / {c}": _totals_dict(t) for (m, c), t in by_cat.items()},
        "total": _totals_dict(sum_totals(by_model.values())),
    }


def build_usage(
    records: Sequence[UsageRecord],
    prices: Mapping[str, ModelPrice],
    n_requests: int,
) -> dict[str, Any]:
    """Aggregate the ledger: run (generated the CSV) vs evaluation, per model and category."""
    run_records = [r for r in records if r.category not in EVALUATION_CATEGORIES]
    eval_records = [r for r in records if r.category in EVALUATION_CATEGORIES]
    unpriced: Counter[tuple[str, str]] = Counter(
        (r.model, r.category) for r in records if price_record(r, prices) is None
    )
    run_section = _section(run_records, prices)
    eval_section = _section(eval_records, prices)
    overall = sum_totals(
        [
            UsageTotals(**{k: v for k, v in run_section["total"].items() if k != "total_tokens"}),
            UsageTotals(**{k: v for k, v in eval_section["total"].items() if k != "total_tokens"}),
        ]
    )

    def per_request(t: Mapping[str, Any]) -> dict[str, float | None]:
        if n_requests <= 0:
            return {"tokens": None, "cost_usd": None}
        return {"tokens": t["total_tokens"] / n_requests, "cost_usd": t["cost_usd"] / n_requests}

    return {
        "requests": n_requests,
        "run": run_section | {"per_request": per_request(run_section["total"])},
        "evaluation": eval_section | {"per_request": per_request(eval_section["total"])},
        "overall": _totals_dict(overall),
        "providers": sorted({_provider(r.model) for r in records}),
        "models": sorted({r.model for r in records}),
        "prices": {m: asdict(p) for m, p in sorted(prices.items())},
        "price_table_date": PRICE_TABLE_DATE,
        "unpriced": [
            {"model": m, "category": c, "calls": n} for (m, c), n in sorted(unpriced.items())
        ],
    }


def _fmt_row(label: str, t: Mapping[str, Any]) -> list[str]:
    return [
        label,
        f"{t['calls']:,}",
        f"{t['input_tokens']:,}",
        f"{t['output_tokens']:,}",
        f"{t['cache_read_tokens']:,}",
        f"{t['cache_write_tokens']:,}",
        f"{t['total_tokens']:,}",
        f"${t['cost_usd']:.4f}",
    ]


_USAGE_HEADERS: Final = [
    "",
    "Calls",
    "Input",
    "Output",
    "Cache read",
    "Cache write",
    "Total tokens",
    "Est. cost",
]


def _usage_block(title: str, section: Mapping[str, Any]) -> list[str]:
    lines = [f"### {title}", ""]
    if not section["by_model"]:
        return [*lines, "No calls recorded.", ""]
    lines += ["Per model:", ""]
    lines += _table(
        ["Model", *_USAGE_HEADERS[1:]], (_fmt_row(m, t) for m, t in section["by_model"].items())
    )
    lines += ["", "Per model and category:", ""]
    lines += _table(
        ["Model / category", *_USAGE_HEADERS[1:]],
        (_fmt_row(k, t) for k, t in section["by_model_category"].items()),
    )
    lines += ["", *_table(_USAGE_HEADERS, [_fmt_row("Total", section["total"])]), ""]
    return lines


def render_usage_md(usage: Mapping[str, Any], *, ledger_note: str = "") -> str:
    n = usage["requests"]
    run, ev = usage["run"], usage["evaluation"]

    def avg(t: Mapping[str, Any]) -> str:
        pr = t["per_request"]
        if pr["tokens"] is None:
            return "n/a (no requests)"
        return f"{pr['tokens']:,.0f} tokens, ${pr['cost_usd']:.4f}"

    lines = [
        "# Token usage and cost",
        "",
        f"- Requests in the run: {n}.{(' ' + ledger_note) if ledger_note else ''}",
        f"- Providers: {', '.join(usage['providers']) or 'none'}. "
        f"Models: {', '.join(usage['models']) or 'none'}.",
        "- Source: the usage ledger written by the run (one record per model call); "
        "evaluation calls are the `judge` category.",
        "",
        "## Overall",
        "",
        *_table(_USAGE_HEADERS, [_fmt_row("Run + evaluation", usage["overall"])]),
        "",
        f"Average per request, run that generated the CSV: {avg(run)}.",
        f"Average per request, evaluation calls: {avg(ev)}.",
        "",
        "## Run that generated the CSV",
        "",
        *_usage_block("Run (agent and creative calls)", run),
        "## Evaluation calls",
        "",
        *_usage_block("Evaluation (judge)", ev),
        "## Price table",
        "",
        f"USD per million tokens, as set in `campaign_agent/config.py` (plus any `ORCH_PRICES` "
        f"override) on {usage['price_table_date']}. Cost is the ledger's explicit cost when a "
        "record has one, else tokens times these prices.",
        "",
        *_table(
            ["Model", "Input", "Output", "Cache read", "Cache write"],
            (
                (m, p["input"], p["output"], p["cache_read"], p["cache_write"])
                for m, p in usage["prices"].items()
            ),
        ),
        "",
        "## Unpriced calls",
        "",
    ]
    if usage["unpriced"]:
        lines += [
            "These calls have no price-table entry and no explicit cost; they add tokens "
            "but $0 to the totals above.",
            "",
        ]
        lines += _table(
            ["Model", "Category", "Calls"],
            ((u["model"], u["category"], u["calls"]) for u in usage["unpriced"]),
        )
    else:
        lines.append("None: every call is priced.")
    return "\n".join(lines).rstrip() + "\n"


def totals_are_consistent(usage: Mapping[str, Any]) -> bool:
    """The breakdown rows add up to the totals (used by the property test and a runtime check)."""
    for part in ("run", "evaluation"):
        sec = usage[part]
        for rows in (sec["by_model"], sec["by_model_category"]):
            for key in ("calls", "total_tokens"):
                if sum(r[key] for r in rows.values()) != sec["total"][key]:
                    return False
            if not math.isclose(
                math.fsum(r["cost_usd"] for r in rows.values()),
                sec["total"]["cost_usd"],
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                return False
    calls: int = usage["run"]["total"]["calls"] + usage["evaluation"]["total"]["calls"]
    return bool(usage["overall"]["calls"] == calls)


# --------------------------------------------------------------------------------------------
# Files


def load_usage_records(path: Path) -> tuple[list[UsageRecord], int]:
    """Records from a ledger JSONL, tolerant of bad lines (returned as a count)."""
    records: list[UsageRecord] = []
    bad = 0
    names = set(UsageRecord.__dataclass_fields__)
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                records.append(UsageRecord(**{k: v for k, v in data.items() if k in names}))
            except (ValueError, TypeError):
                bad += 1
    return records, bad


def write_reports(
    run: RunEvaluation,
    usage: Mapping[str, Any],
    report_dir: Path,
    *,
    ledger_note: str = "",
) -> list[Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = evaluation_json(run)
    payload["usage"] = dict(usage)
    outputs = {
        "evaluation.md": render_evaluation_md(run),
        "usage_report.md": render_usage_md(usage, ledger_note=ledger_note),
        "evaluation.json": json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
    }
    paths = []
    for name, text in outputs.items():
        path = report_dir / name
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths
