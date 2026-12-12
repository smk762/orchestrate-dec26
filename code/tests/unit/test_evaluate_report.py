"""Report rendering (snapshot), usage aggregation and the CLI, without network."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from campaign_agent.config import DEFAULT_PRICES
from campaign_agent.evaluate import CaseEvaluation, decide_verdict, evaluate_case
from campaign_agent.evaluate_judge import JudgeResult, mean_for_verdict
from campaign_agent.evaluate_report import (
    build_usage,
    evaluation_json,
    load_usage_records,
    render_evaluation_md,
    render_usage_md,
    summarize,
    totals_are_consistent,
    write_reports,
)
from campaign_agent.evaluate_run import RunEvaluation
from campaign_agent.usage import ModelPrice, UsageRecord
from tests.evaluator_support import tiny_case, tiny_plan
from tests.unit.test_evaluate import BASE_ROLES, analyzed, line, trace

pytestmark = pytest.mark.unit

SNAPSHOTS = Path(__file__).parent / "snapshots"


def finish(ev: CaseEvaluation, judge: JudgeResult | None = None) -> CaseEvaluation:
    ev.judge = judge
    ev.verdict, ev.reason = decide_verdict(ev.findings, mean_for_verdict(judge))
    return ev


def three_case_run(mode: str = "live") -> RunEvaluation:
    base, _ = evaluate_case(tiny_case(), tiny_plan(), trace(*BASE_ROLES))
    base.case_id = "case_a"
    warn_plan = tiny_plan(rationale="ad_p, the peer ad, is weaker.")
    warn, _ = evaluate_case(tiny_case(), warn_plan, trace(*BASE_ROLES))
    warn.case_id = "case_b"
    bad_plan = tiny_plan(
        allocations=[line("ad_1", "scope_2", 20)],
        unallocated_budget_usd=70,
        comparisons=[analyzed("comparison_nope")],
    )
    bad, _ = evaluate_case(tiny_case(), bad_plan, trace("overview"))
    bad.case_id = "case_c"
    good_judge = JudgeResult(
        scores={"a": 2, "b": None, "c": 2, "d": 1, "e": 2},
        reasons={"a": "ok", "b": "", "c": "ok", "d": "The test changes two elements.", "e": "ok"},
    )
    cases = [finish(base, good_judge), finish(warn, good_judge), finish(bad, good_judge)]
    return RunEvaluation(
        requests_file="requests.csv",
        output_file="output.csv",
        cases=cases,
        judge_mode=mode,  # type: ignore[arg-type]
        judge_model="claude-haiku-5-5",
        agent_models=["claude-sonnet-5-5"],
        generated_on="2026-12-13",
        max_spend_usd=1.0,
        judge_spent_usd=0.0123,
    )


def check_snapshot(name: str, text: str) -> None:
    path = SNAPSHOTS / name
    if os.environ.get("UPDATE_SNAPSHOTS") or not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    assert text == path.read_text(encoding="utf-8")


def test_evaluation_md_snapshot() -> None:
    check_snapshot("evaluation_three_cases.md", render_evaluation_md(three_case_run()))


def test_each_case_section_is_compact() -> None:
    text = render_evaluation_md(three_case_run())
    sections = text.split("### ")[1:]
    assert len(sections) == 3
    assert all(len(s.splitlines()) <= 25 for s in sections)
    assert text.index("### case_a") < text.index("### case_b") < text.index("### case_c")


def test_summary_counts_and_modes() -> None:
    run = three_case_run()
    s = summarize(run)
    assert s["verdicts"] == {"pass": 1, "pass_with_warnings": 1, "fail": 1}
    assert s["by_objective"]["cost_per_outcome"]["cases"] == 3
    assert s["findings_by_code"]["peers_not_retrieved"]["warn"] == 1
    off = render_evaluation_md(three_case_run("off"))
    assert "Judge: off (deterministic checks only)" in off
    stub = three_case_run("offline")
    assert "offline stub" in render_evaluation_md(stub)


def test_evaluation_json_round_trips() -> None:
    run = three_case_run()
    data = json.loads(json.dumps(evaluation_json(run), default=str))
    assert [c["case_id"] for c in data["cases"]] == ["case_a", "case_b", "case_c"]
    assert data["summary"]["verdicts"]["fail"] == 1
    assert "result" not in data["cases"][0]["steps"][0]


def records() -> list[UsageRecord]:
    return [
        UsageRecord("claude-sonnet-5-5", "agent", 1000, 200, 500, 100, "c1"),
        UsageRecord("claude-sonnet-5-5", "agent", 2000, 300, 0, 0, "c2"),
        UsageRecord("claude-sonnet-5-5", "creative_vision", 500, 50, 0, 0, "c2"),
        UsageRecord("claude-haiku-5-5", "judge", 800, 100, 0, 0, "c1"),
        UsageRecord("mystery-model", "agent", 10, 5, 0, 0, "c1"),
        UsageRecord("mystery-model", "agent", 10, 5, 0, 0, "c2", cost_usd=0.5),
    ]


def test_usage_split_totals_and_unpriced() -> None:
    usage = build_usage(records(), DEFAULT_PRICES, 2)
    assert usage["run"]["total"]["calls"] == 5 and usage["evaluation"]["total"]["calls"] == 1
    judge = usage["evaluation"]["by_model_category"]["claude-haiku-5-5 / judge"]
    assert judge["cost_usd"] == pytest.approx((800 * 0.10 + 100 * 0.50) / 1e6)
    assert usage["unpriced"] == [{"model": "mystery-model", "category": "agent", "calls": 1}]
    assert usage["run"]["per_request"]["tokens"] == usage["run"]["total"]["total_tokens"] / 2
    assert usage["providers"] == ["Anthropic", "unknown"]
    assert totals_are_consistent(usage)
    assert usage["overall"]["calls"] == 6


def test_usage_report_content_and_determinism() -> None:
    usage = build_usage(records(), DEFAULT_PRICES, 2)
    text = render_usage_md(usage)
    assert text == render_usage_md(build_usage(list(reversed(records())), DEFAULT_PRICES, 2))
    for needle in (
        "## Run that generated the CSV",
        "## Evaluation calls",
        "## Price table",
        "## Unpriced calls",
        "mystery-model",
        "Average per request",
        "2026-12-13",
    ):
        assert needle in text
    check_snapshot("usage_report.md", text)


def test_usage_with_no_requests_or_records() -> None:
    usage = build_usage([], {"m": ModelPrice(1, 1)}, 0)
    text = render_usage_md(usage)
    assert "n/a (no requests)" in text and "None: every call is priced." in text
    assert totals_are_consistent(usage)


def test_load_usage_records_skips_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "u.jsonl"
    good = {"model": "m", "category": "agent", "input_tokens": 1, "output_tokens": 2, "extra": 1}
    path.write_text(json.dumps(good) + "\nnot json\n" + '{"model": "m"}\n\n', encoding="utf-8")
    recs, bad = load_usage_records(path)
    assert len(recs) == 1 and bad == 2


def test_write_reports(tmp_path: Path) -> None:
    run = three_case_run()
    usage = build_usage(records(), DEFAULT_PRICES, 3)
    paths = write_reports(run, usage, tmp_path / "out", ledger_note="note")
    assert {p.name for p in paths} == {"evaluation.md", "usage_report.md", "evaluation.json"}
    for p in paths:
        raw = p.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
    assert "note" in (tmp_path / "out" / "usage_report.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "out" / "evaluation.json").read_text())["usage"]["requests"] == 3


def test_no_secrets_in_reports(tmp_path: Path) -> None:
    run = three_case_run()
    usage: dict[str, Any] = build_usage(records(), DEFAULT_PRICES, 3)
    paths = write_reports(run, usage, tmp_path)
    assert all("sk-ant" not in p.read_text(encoding="utf-8") for p in paths)
