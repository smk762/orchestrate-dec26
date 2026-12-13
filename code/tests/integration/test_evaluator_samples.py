"""The evaluator over the 37 worked samples: clean runs pass, one corruption at a time fails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from campaign_agent.config import Settings
from campaign_agent.contract import Plan
from campaign_agent.cutoff import visible_at
from campaign_agent.evaluate import TOOL_NAMES, evaluate_case, load_trace
from campaign_agent.evaluate_cli import main
from campaign_agent.evaluate_judge import build_packet, packet_text
from campaign_agent.evaluate_report import render_evaluation_md, summarize
from campaign_agent.evaluate_run import RunEvaluation, run_evaluation
from campaign_agent.llm import ScriptedLLM, text_response
from campaign_agent.repository import Repository
from tests.evaluator_support import default_plan, requests_subset, write_run, write_trace

pytestmark = pytest.mark.integration

HANDFUL = 8


@pytest.fixture(scope="module")
def repo(dataset: Path) -> Repository:
    return Repository(dataset)


@pytest.fixture(scope="module")
def sample_ids(repo: Repository) -> list[str]:
    return repo.request_ids("sample")


def run_offline(
    tmp: Path, repo: Repository, dataset: Path, ids: list[str], plans: dict[str, Plan] | None = None
) -> RunEvaluation:
    output, traces, _ = write_run(tmp, repo, ids, plans)
    requests = requests_subset(dataset / "sample_marketing_requests.csv", ids, tmp / "requests.csv")
    return run_evaluation(
        requests_csv=requests,
        output_csv=output,
        traces_dir=traces,
        repo=repo,
        settings=Settings(),
        judge_mode="offline",
        expected_csv=dataset / "sample_output.csv",
        generated_on="2026-12-13",
    )


def test_default_plans_pass_and_agree_with_the_worked_answers(
    tmp_path: Path, repo: Repository, dataset: Path, sample_ids: list[str]
) -> None:
    run = run_offline(tmp_path, repo, dataset, sample_ids)
    assert [c.verdict for c in run.cases] == ["pass"] * len(sample_ids), [
        (c.case_id, [f.code for f in c.findings if f.severity != "info"])
        for c in run.cases
        if c.verdict != "pass"
    ]
    for c in run.cases:
        assert c.agreement is not None
        assert c.agreement.allocations_match and c.agreement.unallocated_match, c.case_id
        assert c.agreement.metric_rows_match == c.agreement.metric_rows, c.case_id
        assert c.judge is not None and c.judge.stub


def test_cli_offline_end_to_end(
    tmp_path: Path, repo: Repository, dataset: Path, sample_ids: list[str]
) -> None:
    ids = sample_ids[:HANDFUL]
    output, traces, usage = write_run(tmp_path, repo, ids)
    requests = requests_subset(dataset / "sample_marketing_requests.csv", ids, tmp_path / "r.csv")
    out_dir = tmp_path / "report"
    rc = main(
        [
            "--output", str(output), "--requests", str(requests), "--traces", str(traces),
            "--usage", str(usage), "--expected", str(dataset / "sample_output.csv"),
            "--judge", "offline", "--report-dir", str(out_dir),
        ]
    )  # fmt: skip
    assert rc == 0
    text = (out_dir / "evaluation.md").read_text(encoding="utf-8")
    assert f"allocations {HANDFUL}/{HANDFUL}" in text and "(100.0%)" in text
    assert text.count("### case_") == HANDFUL
    data = json.loads((out_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert data["summary"]["verdicts"]["pass"] == HANDFUL
    usage_md = (out_dir / "usage_report.md").read_text(encoding="utf-8")
    assert f"Requests in the run: {HANDFUL}" in usage_md and "claude-sonnet-5-5" in usage_md


def test_live_judge_through_a_scripted_client(
    tmp_path: Path, repo: Repository, dataset: Path, sample_ids: list[str]
) -> None:
    ids = sample_ids[:3]
    output, traces, _ = write_run(tmp_path, repo, ids)
    requests = requests_subset(dataset / "sample_marketing_requests.csv", ids, tmp_path / "r.csv")
    rubric = {k: {"score": "1", "reason": "thin"} for k in "abcde"}
    llm = ScriptedLLM(lambda _r: text_response(json.dumps({"rubric": rubric})))
    run = run_evaluation(
        requests_csv=requests, output_csv=output, traces_dir=traces, repo=repo,
        settings=Settings(), judge_mode="live", llm=llm, max_spend_usd=5.0, concurrency=2,
    )  # fmt: skip
    assert len(llm.requests) == 3 and all(r.category == "judge" for r in llm.requests)
    # judge mean 1.0 is a warning level, never a pass
    assert [c.verdict for c in run.cases] == ["pass_with_warnings"] * 3


def test_packet_size_for_a_typical_case(repo: Repository, sample_ids: list[str]) -> None:
    sizes = []
    for case_id in sample_ids:
        case = repo.load_case(case_id)
        plan = default_plan(repo, case_id)
        info = _trace_info(case_id, plan)
        ev, art = evaluate_case(case, plan, info)
        sizes.append(len(packet_text(build_packet(ev, art))))
    assert max(sizes) < 20000
    assert sorted(sizes)[len(sizes) // 2] < 10000


def _trace_info(case_id: str, plan: Plan) -> Any:
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        write_trace(Path(d), plan)
        return load_trace(Path(d) / f"{case_id}.jsonl")


# -- corruptions: one at a time, each with its specific fail code -----------------------------


def find_case(repo: Repository, ids: list[str], pick: Any) -> tuple[str, Any] | None:
    for case_id in ids:
        found = pick(repo.load_case(case_id), default_plan(repo, case_id))
        if found is not None:
            return case_id, found
    return None


def corrupt(plan: Plan, **changes: Any) -> Plan:
    return Plan.model_validate(plan.model_dump(mode="json", exclude_unset=True) | changes)


def evaluated_codes(repo: Repository, case_id: str, plan: Plan) -> set[str]:
    ev, _ = evaluate_case(
        repo.load_case(case_id), plan, _trace_info(case_id, default_plan(repo, case_id))
    )
    return {f.code for f in ev.findings if f.severity == "fail"}


def test_corrupt_allocation_to_ineligible_scope(repo: Repository, sample_ids: list[str]) -> None:
    def pick(case: Any, plan: Plan) -> Any:
        bad = [s for s in case.scopes if not s.eligible]
        return bad[0].scope_id if bad and plan.allocations else None

    hit = find_case(repo, sample_ids, pick)
    assert hit is not None, "no sample has an ineligible scope"
    case_id, scope_id = hit
    plan = default_plan(repo, case_id)
    allocs = plan.model_dump(mode="json")["allocations"]
    allocs[0]["scope"] = {"scope_id": scope_id}
    assert "ineligible_scope" in evaluated_codes(repo, case_id, corrupt(plan, allocations=allocs))


def test_corrupt_allocation_over_a_cap(repo: Repository, sample_ids: list[str]) -> None:
    def pick(case: Any, plan: Plan) -> Any:
        caps = {s.scope_id: s.max_spend_usd for s in case.scopes if s.max_spend_usd is not None}
        for a in plan.allocations:
            if a.scope.scope_id in caps:
                return a.scope.scope_id, caps[a.scope.scope_id]
        return None

    hit = find_case(repo, sample_ids, pick)
    assert hit is not None
    case_id, (scope_id, cap) = hit
    plan = default_plan(repo, case_id)
    allocs = plan.model_dump(mode="json")["allocations"]
    first = next(a for a in allocs if a["scope"]["scope_id"] == scope_id)
    first["allocation_usd"] = cap + 1
    codes = evaluated_codes(repo, case_id, corrupt(plan, allocations=allocs))
    assert "over_scope_cap" in codes


def test_corrupt_after_cutoff_source(repo: Repository, sample_ids: list[str]) -> None:
    def pick(case: Any, plan: Plan) -> Any:
        hidden = visible_at(case, "9999-12-31").source_ids() - visible_at(case).source_ids()
        return sorted(hidden)[0] if hidden else None

    hit = find_case(repo, sample_ids, pick)
    assert hit is not None, "no sample has a record reported after its cutoff"
    case_id, source_id = hit
    plan = default_plan(repo, case_id)
    refs = plan.model_dump(mode="json")["evidence_refs"] + [
        {"source_id": source_id, "detail": "reported later"}
    ]
    assert "after_cutoff_source" in evaluated_codes(
        repo, case_id, corrupt(plan, evidence_refs=refs)
    )


def test_corrupt_misquoted_cta(repo: Repository, sample_ids: list[str]) -> None:
    def pick(case: Any, plan: Plan) -> Any:
        funded = {a.ad_variant_id for a in plan.allocations}
        for ad in case.ads:
            if ad.ad_id in funded and ad.cta and len(ad.cta.split()) >= 2:
                return ad.ad_id, ad.cta
        return None

    hit = find_case(repo, sample_ids, pick)
    assert hit is not None
    case_id, (ad_id, cta) = hit
    wrong = cta.split()[0] + " Zorbulon"
    plan = default_plan(repo, case_id)
    rec = {
        "ad_variant_id": ad_id,
        "element": "cta",
        "proposed_change": "Keep it.",
        "reason": f'The button reads "{wrong}" today.',
    }
    codes = evaluated_codes(repo, case_id, corrupt(plan, creative_recommendations=[rec]))
    assert "quote_contradicted" in codes


def test_corrupt_wrong_comparison_id(repo: Repository, sample_ids: list[str]) -> None:
    case_id = sample_ids[0]
    plan = default_plan(repo, case_id)
    comp = {
        "status": "analyzed", "comparison_id": "ab-test_does_not_exist", "arms": ["a", "b"],
        "varied": ["cta"], "held_fixed": ["audience"], "finding": "a beat b",
    }  # fmt: skip
    assert "unknown_comparison" in evaluated_codes(repo, case_id, corrupt(plan, comparisons=[comp]))


def test_corrupt_unallocated_not_reconciling(repo: Repository, sample_ids: list[str]) -> None:
    case_id = sample_ids[0]
    plan = default_plan(repo, case_id)
    codes = evaluated_codes(
        repo, case_id, corrupt(plan, unallocated_budget_usd=plan.unallocated_budget_usd + 7)
    )
    assert "unallocated_mismatch" in codes


def test_missing_trace_and_fallback_on_real_cases(
    tmp_path: Path, repo: Repository, dataset: Path, sample_ids: list[str]
) -> None:
    ids = sample_ids[:2]
    plans = {c: default_plan(repo, c) for c in ids}
    output, traces, _ = write_run(tmp_path, repo, ids)
    (traces / f"{ids[0]}.jsonl").unlink()
    (traces / f"{ids[1]}.jsonl").unlink()
    write_trace(traces, plans[ids[1]], fallback=True, reason="model refused", submit=False)
    requests = requests_subset(dataset / "sample_marketing_requests.csv", ids, tmp_path / "r.csv")
    run = run_evaluation(
        requests_csv=requests, output_csv=output, traces_dir=traces, repo=repo,
        settings=Settings(),
    )  # fmt: skip
    first, second = run.cases
    assert first.verdict == "fail" and any(f.code == "trace_missing" for f in first.findings)
    assert second.fallback and any(
        f.code == "coded_fallback" and f.severity == "fail" for f in second.findings
    )
    assert TOOL_NAMES["submit"] not in [s.name for s in second.steps]


def test_partial_run_evaluates_present_cases_unless_require_all(
    tmp_path: Path, repo: Repository, dataset: Path, sample_ids: list[str]
) -> None:
    present, absent = sample_ids[:2], sample_ids[2:4]
    output, traces, _ = write_run(tmp_path, repo, present)
    requests = requests_subset(
        dataset / "sample_marketing_requests.csv", present + absent, tmp_path / "r.csv"
    )

    def run(require_all: bool) -> RunEvaluation:
        return run_evaluation(
            requests_csv=requests, output_csv=output, traces_dir=traces, repo=repo,
            settings=Settings(), require_all=require_all,
        )  # fmt: skip

    partial = run(False)
    assert [c.case_id for c in partial.cases] == present
    assert partial.requests_without_plan == 2 and partial.total_requests == 4
    text = render_evaluation_md(partial)
    assert "2 of 4 requests" in text and "plan_missing" not in text
    assert summarize(partial)["cases"] == 2

    strict = run(True)
    assert [c.case_id for c in strict.cases] == present + absent
    assert strict.requests_without_plan == 0
    assert all(c.verdict == "fail" for c in strict.cases[2:])
    assert "plan_missing" in summarize(strict)["findings_by_code"]
    assert "--require-all" in render_evaluation_md(strict)
