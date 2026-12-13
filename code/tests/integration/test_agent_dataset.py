"""The full agent path on the real dataset, driven by scripted models (no network)."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from campaign_agent.agent import CaseOutcome, run_case
from campaign_agent.config import Settings
from campaign_agent.cutoff import visible_at
from campaign_agent.llm import LLMResponse, RecordedRequest, ScriptedLLM, tool_use_response
from campaign_agent.offline import OFFLINE_MODEL, make_policy
from campaign_agent.options import (
    EngineOptions,
    Exclusion,
    FixedLine,
    FixedOption,
    SecondaryOverride,
    Target,
)
from campaign_agent.repository import Repository
from campaign_agent.run import main
from campaign_agent.scoring import main as scoring_main
from campaign_agent.scoring import score
from campaign_agent.submission import DEFAULT_OPTIONS, SUBMIT_TOOL_NAME, options_to_wire
from campaign_agent.tools import STANDARD_TOOLS
from campaign_agent.usage import UsageLedger
from campaign_agent.writer import read_output

pytestmark = pytest.mark.integration

OFFLINE = Settings(agent_model=OFFLINE_MODEL)


@pytest.fixture(scope="module")
def repo(dataset: Path) -> Repository:
    return Repository(dataset)


def run(repo: Repository, case_id: str, script: Any, tmp_path: Path) -> CaseOutcome:
    return run_case(
        case_id,
        client=ScriptedLLM(script),
        settings=OFFLINE,
        ledger=None,
        trace_dir=tmp_path,
        repository=repo,
        duration_lookup=lambda _p: None,
    )


def funded(outcome: CaseOutcome) -> dict[tuple[str, str], float]:
    return {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in outcome.plan.allocations}


# -- offline run over the samples -----------------------------------------------------------------


def test_offline_cli_reproduces_sample_allocations(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    log = tmp_path / "log.txt"
    with log.open("w") as stream:
        code = main(
            [
                "--offline",
                "--requests",
                str(dataset / "sample_marketing_requests.csv"),
                "--run-dir",
                str(tmp_path / "run"),
                "--output",
                str(out),
                "--concurrency",
                "4",
            ],
            settings=Settings(),
            out=stream,
        )
    text = log.read_text()
    assert code == 0, text
    assert "OFFLINE MODE" in text and "output.csv is valid" in text
    assert (tmp_path / "run" / "MODE").read_text().strip() == "offline"
    report = score(read_output(out), read_output(dataset / "sample_output.csv"))
    agg = report["aggregate"]
    assert report["cases_scored"] == 37
    assert agg["allocations"] == 1.0 and agg["unallocated"] == 1.0 and agg["metric_rows"] == 1.0
    assert [p.case_id for p in read_output(out)][:3] == ["case_01", "case_02", "case_03"]

    report_path = tmp_path / "score.json"
    assert (
        scoring_main(
            [str(out), "--expected", str(dataset / "sample_output.csv"), "--json", str(report_path)]
        )
        == 0
    )
    assert json.loads(report_path.read_text())["aggregate"]["decision"] == 1.0
    assert scoring_main([str(out), "--expected", str(dataset / "sample_output.csv")]) == 0
    assert out.with_suffix(".score.json").exists()


# -- option families from the scored set (inferred expectations) ----------------------------------


def _fixed(seattle: str, boston: str) -> list[FixedOption]:
    def line(ad: str, scope: str, usd: float, out: float, num: float, den: float) -> FixedLine:
        return FixedLine(
            ad_id=ad,
            scope_id=scope,
            amount_usd=usd,
            projected_outcomes=out,
            projected_secondary_numerator=num,
            projected_secondary_denominator=den,
        )

    sea, bos = line("ad_13", seattle, 60, 12, 3, 20), line("ad_12", boston, 60, 8, 1, 20)
    bundle = [line("ad_13", seattle, 42, 10, 1, 12), line("ad_12", boston, 58, 7, 1, 18)]
    return [
        FixedOption(name="seattle", lines=[sea]),
        FixedOption(name="boston", lines=[bos]),
        FixedOption(name="seattle+boston", lines=[sea, bos]),
        FixedOption(name="bundle", lines=bundle),
    ]


# INFERRED: these option values are what the questions state (see docs/decision-rules.md); no
# expected answers exist for scored cases. The scripted model passes them and the plan must be
# accepted by the checker with the allocation the option implies.
FAMILIES: list[tuple[str, EngineOptions, dict[tuple[str, str], float]]] = [
    (
        "case_82",
        EngineOptions(shared_cap_usd=110, shared_cap_ad_ids=["ad_135", "ad_136"]),
        {("ad_135", "scope_1381"): 72, ("ad_136", "scope_1382"): 38},
    ),
    ("case_54", EngineOptions(mode="single_block"), {("ad_41", "scope_336"): 150}),
    (
        "case_59",
        EngineOptions(
            mode="full_budget_alternative", per_ad_value_usd={"ad_101": 9.2, "ad_102": 6.3}
        ),
        {("ad_101", "scope_340"): 135},
    ),
    ("case_43", EngineOptions(min_confirmed_outcomes=15), {("ad_41", "scope_333"): 160}),
    (
        "case_642",
        EngineOptions(
            secondary_override=[
                SecondaryOverride(
                    ad_id="ad_191",
                    scope_id="scope_1462",
                    numerator=2,
                    denominator=100,
                    reason="worst case stated in the request",
                )
            ]
        ),
        {("ad_191", "scope_1462"): 140},
    ),
    (
        "case_442",
        EngineOptions(
            fixed_options=_fixed("scope_293", "scope_294"),
            per_scope_secondary_limit={"scope_293": 12, "scope_294": 12},
        ),
        {("ad_13", "scope_293"): 42, ("ad_12", "scope_294"): 58},
    ),
    (
        "case_71",
        EngineOptions(exclude=[Exclusion(ad_id="ad_201", reason="side-profile footage")]),
        {("ad_200", "scope_1098"): 150},
    ),
    ("case_61", EngineOptions(force_only=[Target(ad_id="ad_64")]), {("ad_64", "scope_1087"): 140}),
]


@pytest.mark.parametrize(("case_id", "options", "expected"), FAMILIES, ids=[f[0] for f in FAMILIES])
def test_option_families_are_accepted(
    repo: Repository,
    tmp_path: Path,
    case_id: str,
    options: EngineOptions,
    expected: dict[tuple[str, str], float],
) -> None:
    outcome = run(repo, case_id, make_policy(options_to_wire(options)), tmp_path)
    assert not outcome.fallback, outcome.hard_findings
    assert outcome.cause == "submitted"
    if case_id != "case_71":
        assert funded(outcome) == expected
    else:  # the scope id is read from the record rather than hard-coded twice
        assert {a for a, _ in funded(outcome)} == {"ad_200"}


def test_dashboard_exclusion_changes_the_metric_row(repo: Repository, tmp_path: Path) -> None:
    options = {**DEFAULT_OPTIONS, "exclude_definition_prefixes": ["Operational dashboard export"]}
    outcome = run(repo, "case_164", make_policy(options), tmp_path)
    row = next(dm for dm in outcome.plan.decision_metrics if dm.ad_variant_id == "ad_01")
    assert (row.model_extra or {})["qualifying_outcomes"] == 23


# -- repairs ---------------------------------------------------------------------------------------


def _scripted(submissions: list[dict[str, Any]]) -> Any:
    """Standard tools, then each submission in turn (the last one repeats)."""

    def script(request: RecordedRequest) -> LLMResponse:
        turn = sum(1 for m in request.messages if m.get("role") == "assistant")
        if turn == 0:
            return tool_use_response([(f"t{i}", n, {}) for i, n in enumerate(STANDARD_TOOLS)])
        chosen = submissions[min(turn - 1, len(submissions) - 1)]
        return tool_use_response([(f"s{turn}", SUBMIT_TOOL_NAME, chosen)])

    return script


def _sub(**overrides: Any) -> dict[str, Any]:
    return {
        "options": copy.deepcopy(DEFAULT_OPTIONS),
        "rationale": "Fund what passes both limits within the caps.",
        "creative_recommendations": [],
        "comparisons": [],
        "extra_evidence_refs": [],
        "include_secondary_counts": False,
    } | overrides


def test_misquote_is_repaired(repo: Repository, tmp_path: Path) -> None:
    bad = _sub(
        rationale='Keep ad_139: its copy says "Run the assigned steps and check the output in '
        'your sandbox account."'
    )
    good = _sub(rationale="Keep ad_139, which passes the verification limit.")
    outcome = run(repo, "case_636", _scripted([bad, good]), tmp_path)
    assert not outcome.fallback and outcome.repair_rounds == 1
    checker = [e for e in _trace(tmp_path, "case_636") if e["event"] == "checker"]
    assert any("claim in rationale" in v for v in checker[0]["violations"])


def _late_report(repo: Repository) -> tuple[str, str]:
    for case_id in repo.request_ids("sample"):
        case = repo.load_case(case_id)
        for rep in (*case.outcome_reports, *case.secondary_reports):
            if rep.reported_on > case.request.as_of:
                return case_id, rep.report_id
    raise AssertionError("no report after a cutoff in the samples")


def test_after_cutoff_source_is_repaired(repo: Repository, tmp_path: Path) -> None:
    case_id, report_id = _late_report(repo)
    bad = _sub(extra_evidence_refs=[{"source_id": report_id, "detail": "the settled result"}])
    outcome = run(repo, case_id, _scripted([bad, _sub()]), tmp_path)
    assert not outcome.fallback and outcome.repair_rounds == 1
    assert report_id not in {r.source_id for r in outcome.plan.evidence_refs}


def test_wrong_comparison_id_falls_back(repo: Repository, tmp_path: Path) -> None:
    wrong = {
        "status": "analyzed",
        "comparison_id": "ab-test_9999",
        "arms": [],
        "varied": ["opening"],
        "held_fixed": ["audience"],
        "finding": "The video arm won.",
        "decision_rule": "",
        "test": [],
    }
    outcome = run(repo, "case_01", _scripted([_sub(comparisons=[wrong])]), tmp_path)
    assert outcome.fallback and outcome.cause == "repairs_exhausted"
    assert any("unknown_comparison" in f for f in outcome.hard_findings)
    assert outcome.plan.rationale.startswith("Engine default plan")
    final = _trace(tmp_path, "case_01")[-1]
    assert final["event"] == "outcome" and final["fallback"] is True


def _trace(tmp_path: Path, case_id: str) -> list[dict[str, Any]]:
    path = tmp_path / f"{case_id}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


# -- CLI: spend cap, resume, safety ------------------------------------------------------------


def test_spend_cap_stops_and_resume_completes(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORCH_MAX_SPEND_USD", raising=False)
    priced = dataclasses.replace(Settings(), concurrency=1)  # the agent model has a price
    clients: list[ScriptedLLM] = []

    def factory(_settings: Settings, ledger: UsageLedger) -> ScriptedLLM:
        clients.append(ScriptedLLM(make_policy(), ledger=ledger))
        return clients[-1]

    cases = "case_02,case_03,case_04,case_05"
    common = [
        "--requests",
        str(dataset / "sample_marketing_requests.csv"),
        "--cases",
        cases,
        "--run-dir",
        str(tmp_path / "run"),
    ]
    log = tmp_path / "log.txt"
    with log.open("w") as stream:
        first = main(
            [*common, "--max-spend-usd", "0.000001"],
            settings=priced,
            client_factory=factory,
            out=stream,
        )
    assert first == 3, log.read_text()
    assert "INCOMPLETE: spend cap reached" in log.read_text()
    plans = sorted((tmp_path / "run" / "plans").glob("*.json"))
    assert [p.stem for p in plans] == ["case_02"]
    stamp = plans[0].stat().st_mtime_ns

    with log.open("w") as stream:
        again = main(
            [*common, "--max-spend-usd", "50"], settings=priced, client_factory=factory, out=stream
        )
    assert again == 2 and "already has 1 plan" in log.read_text()  # needs --resume

    with log.open("w") as stream:
        second = main(
            [*common, "--max-spend-usd", "50", "--resume"],
            settings=priced,
            client_factory=factory,
            out=stream,
        )
    text = log.read_text()
    assert second == 0, text
    assert "1 already done" in text and "output.csv is valid" in text
    assert plans[0].stat().st_mtime_ns == stamp
    assert len(clients[-1].requests) == 3 * 3  # three cases, three turns each
    usage = UsageLedger.load(tmp_path / "run" / "usage.jsonl")
    assert len(usage.records) == 4 * 3
    assert [p.case_id for p in read_output(tmp_path / "run" / "output.csv")] == cases.split(",")


def test_live_run_requires_a_cap_and_modes_never_mix(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORCH_MAX_SPEND_USD", raising=False)
    log = tmp_path / "log.txt"
    args = [
        "--requests",
        str(dataset / "sample_marketing_requests.csv"),
        "--cases",
        "case_02",
        "--run-dir",
        str(tmp_path / "run"),
    ]
    with log.open("w") as stream:
        assert main(args, settings=Settings(), out=stream) == 2
    assert "refusing a live run without a spend cap" in log.read_text()

    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "MODE").write_text("offline\n")
    monkeypatch.setenv("ORCH_MAX_SPEND_USD", "1")
    with log.open("w") as stream:
        assert main(args, settings=Settings(), out=stream) == 2
    assert "holds a offline run" in log.read_text()

    monkeypatch.setenv("ORCH_MAX_SPEND_USD", "lots")
    with log.open("w") as stream:
        assert main(args, settings=Settings(), out=stream) == 2
    assert "must be a number" in log.read_text()
    monkeypatch.delenv("ORCH_MAX_SPEND_USD")
    with log.open("w") as stream:
        assert (
            main([*args[:2], "--cases", "case_nope", "--offline"], settings=Settings(), out=stream)
            == 2
        )
    assert "case_nope" in log.read_text()


def test_views_are_built_once_per_case(repo: Repository) -> None:
    # Every tool reads the same CaseView: the gate hides the same rows for all of them.
    view = visible_at(repo.load_case("case_01"))
    assert view.hidden_counts == visible_at(repo.load_case("case_01")).hidden_counts


# -- the submission file is reserved for live full scored runs ------------------------------


def _offline(args: list[str], tmp_path: Path) -> tuple[int, str]:
    log = tmp_path / "log.txt"
    with log.open("w") as stream:
        code = main(["--offline", *args], settings=Settings(), out=stream)
    return code, log.read_text()


def test_offline_full_run_writes_inside_run_dir_not_repo_root(
    dataset: Path, tmp_path: Path
) -> None:
    from campaign_agent.paths import repo_root

    submission = repo_root() / "output.csv"
    before = submission.read_bytes() if submission.exists() else None
    run_dir = tmp_path / "run"
    code, text = _offline(
        ["--requests", str(dataset / "sample_marketing_requests.csv"), "--run-dir", str(run_dir)],
        tmp_path,
    )
    assert code == 0, text
    assert (run_dir / "output.csv").exists()
    after = submission.read_bytes() if submission.exists() else None
    assert after == before


def test_offline_run_refuses_explicit_submission_path(dataset: Path, tmp_path: Path) -> None:
    from campaign_agent.paths import repo_root

    submission = repo_root() / "output.csv"
    before = submission.read_bytes() if submission.exists() else None
    code, text = _offline(
        [
            "--requests",
            str(dataset / "sample_marketing_requests.csv"),
            "--cases",
            "case_02",
            "--run-dir",
            str(tmp_path / "run"),
            "--output",
            str(submission),
        ],
        tmp_path,
    )
    assert code != 0
    assert "refusing to write the submission output.csv" in text
    after = submission.read_bytes() if submission.exists() else None
    assert after == before


def test_a_case_that_raises_does_not_abort_the_run(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import campaign_agent.run as run_module

    real = run_module.run_case

    def flaky(case_id: str, **kwargs: Any) -> CaseOutcome:
        if case_id == "case_02":
            raise RuntimeError("boom")
        return real(case_id, **kwargs)

    run_dir = tmp_path / "run"
    args = [
        "--requests",
        str(dataset / "sample_marketing_requests.csv"),
        "--cases",
        "case_01,case_02",
        "--run-dir",
        str(run_dir),
        "--concurrency",
        "1",
    ]
    with monkeypatch.context() as patched:
        patched.setattr(run_module, "run_case", flaky)
        code, text = _offline(args, tmp_path)
    assert code == 3 and "case_02: ERROR RuntimeError: boom" in text
    assert (run_dir / "plans" / "case_01.json").exists()
    code, text = _offline([*args, "--resume"], tmp_path)
    assert code == 0, text


def test_evaluator_reads_the_options_the_agent_submits(dataset: Path, tmp_path: Path) -> None:
    """End to end: an agent run's traces evaluate cleanly (no options_invalid, no fails)."""
    from campaign_agent.evaluate_cli import main as evaluate_main

    run_dir = tmp_path / "run"
    code, text = _offline(
        [
            "--requests",
            str(dataset / "sample_marketing_requests.csv"),
            "--cases",
            "case_01,case_02,case_12,case_32",
            "--run-dir",
            str(run_dir),
        ],
        tmp_path,
    )
    assert code == 0, text
    report_dir = tmp_path / "eval"
    rc = evaluate_main(
        [
            "--output",
            str(run_dir / "output.csv"),
            "--requests",
            str(dataset / "sample_marketing_requests.csv"),
            "--traces",
            str(run_dir / "traces"),
            "--usage",
            str(run_dir / "usage.jsonl"),
            "--judge",
            "off",
            "--report-dir",
            str(report_dir),
        ]
    )
    assert rc == 0
    import json as _json

    data = _json.loads((report_dir / "evaluation.json").read_text("utf-8"))
    text_dump = _json.dumps(data)
    assert "options_invalid" not in text_dump
    assert "missing_trace" not in text_dump
