"""Unit tests for the agent layer on the synthetic case (no dataset, no network)."""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from campaign_agent.agent import FALLBACK_PREFIX, first_message, run_case, system_prompt
from campaign_agent.config import Settings
from campaign_agent.cutoff import visible_at
from campaign_agent.llm import (
    LLMAuthError,
    LLMRateLimitError,
    LLMResponse,
    RecordedRequest,
    ScriptedLLM,
    refusal_response,
    text_response,
    tool_use_response,
)
from campaign_agent.offline import OFFLINE_MODEL, default_rationale, make_policy
from campaign_agent.options import EngineOptions, Exclusion, FixedLine, FixedOption, Target
from campaign_agent.repository import AbTestRow, Repository, VideoSegment
from campaign_agent.scoring import score, score_case, table
from campaign_agent.submission import (
    DEFAULT_OPTIONS,
    OPTIONS_SCHEMA,
    OPTIONS_SCHEMA_BRIEF,
    SUBMIT_SCHEMA,
    SUBMIT_TOOL_NAME,
    SubmissionError,
    assemble,
    options_from_wire,
    options_to_wire,
    strict_schema_problems,
    test_inputs_from_wire,
)
from campaign_agent.tools import CaseSession, dumps
from campaign_agent.trace import read_trace
from tests.unit.test_engine_units import make_case

pytestmark = pytest.mark.unit

SETTINGS = Settings(agent_model=OFFLINE_MODEL, max_turns=6, max_repair_rounds=2)


def submission(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "options": copy.deepcopy(DEFAULT_OPTIONS),
        "rationale": "Fund the cheaper ad first; the rest follows the caps.",
        "creative_recommendations": [],
        "comparisons": [],
        "extra_evidence_refs": [],
        "include_secondary_counts": False,
    }
    return base | overrides


def session(**kwargs: Any) -> CaseSession:
    return CaseSession(visible_at(make_case()), duration_lookup=lambda _p: None, **kwargs)


# -- schemas and wire conversion ------------------------------------------------------------------


def test_submit_schema_fits_strict_mode() -> None:
    assert strict_schema_problems(SUBMIT_SCHEMA) == []
    assert strict_schema_problems(OPTIONS_SCHEMA_BRIEF) == []
    assert "description" not in json.dumps(OPTIONS_SCHEMA_BRIEF["properties"])


def test_strict_lint_catches_problems() -> None:
    bad = {
        "type": "object",
        "properties": {"a": {"type": ["string", "null"]}, "b": {"type": "integer", "minimum": 0}},
        "required": ["a"],
    }
    problems = strict_schema_problems(bad)
    assert any("additionalProperties" in p for p in problems)
    assert any("every property" in p for p in problems)
    assert any("union" in p for p in problems)
    assert any("minimum" in p for p in problems)


def test_wire_covers_every_engine_option() -> None:
    wire_fields = set(OPTIONS_SCHEMA["properties"])
    engine = set(EngineOptions.model_fields)
    mapped = {"shared_cap": {"shared_cap_usd", "shared_cap_ad_ids"}}
    covered = set().union(*(mapped.get(f, {f}) for f in wire_fields))
    assert covered == engine


def test_options_round_trip() -> None:
    opts = EngineOptions(
        mode="single_block",
        shared_cap_usd=110,
        shared_cap_ad_ids=["ad_a"],
        per_ad_value_usd={"ad_a": 9.5},
        min_confirmed_outcomes=3,
        exclude=[Exclusion(ad_id="ad_b", reason="placement note")],
        force_only=[Target(ad_id="ad_a", scope_id="s1")],
        fixed_options=[
            FixedOption(
                name="bundle",
                lines=[FixedLine(ad_id="ad_a", scope_id="s1", amount_usd=40, projected_outcomes=4)],
            )
        ],
        per_scope_secondary_limit={"s1": 4},
        exclude_report_ids=["o1"],
        exclude_definition_prefixes=["Operational"],
    )
    assert options_from_wire(options_to_wire(opts)) == opts
    assert options_from_wire(DEFAULT_OPTIONS) == EngineOptions()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"shared_cap": [{"cap_usd": 1, "ad_ids": []}] * 2}, "zero or one"),
        ({"exclude": [{"ad_id": "ad_a", "scope_id": "", "reason": ""}]}, "options.exclude"),
        ({"mode": "best"}, "options.mode"),
    ],
)
def test_bad_options_name_the_field(edit: dict[str, Any], message: str) -> None:
    with pytest.raises(SubmissionError, match=message):
        options_from_wire({**DEFAULT_OPTIONS, **edit})


def test_test_inputs_from_wire() -> None:
    wire = {
        "arms": 2,
        "media_per_arm_usd": 22,
        "one_time_fees_usd": 6,
        "total_price_usd": [],
        "timing": [
            {
                "start_date": "2026-01-28",
                "needed_per_arm": 15,
                "assignable_per_arm_per_day": 18,
                "review_days": 2,
                "result_due": "2026-01-31",
                "available_per_arm": [],
            }
        ],
    }
    inputs = test_inputs_from_wire(wire, budget_usd=166, rollout_allocated_usd=115)
    assert inputs.budget_usd == 166 and inputs.available_per_arm is None
    bad = copy.deepcopy(wire)
    bad["timing"][0]["start_date"] = "Jan 28"
    with pytest.raises(SubmissionError, match="start_date"):
        test_inputs_from_wire(bad, budget_usd=1, rollout_allocated_usd=0)
    with pytest.raises(SubmissionError, match=r"test\.arms"):
        test_inputs_from_wire({**wire, "arms": 0}, budget_usd=1, rollout_allocated_usd=0)


def test_assemble_fills_numbers_and_arms() -> None:
    view = visible_at(make_case())
    test = {
        "arms": 2,
        "media_per_arm_usd": 5,
        "one_time_fees_usd": 0,
        "total_price_usd": [],
        "timing": [],
    }
    built = assemble(
        view,
        submission(
            comparisons=[
                {
                    "status": "analyzed",
                    "comparison_id": "ab-1",
                    "arms": [],
                    "varied": ["copy"],
                    "held_fixed": ["audience"],
                    "finding": "Arm 1 was cheaper.",
                    "decision_rule": "",
                    "test": [],
                },
                {
                    "status": "proposed",
                    "comparison_id": "",
                    "arms": ["a", "b"],
                    "varied": ["opening"],
                    "held_fixed": ["audience"],
                    "finding": "",
                    "decision_rule": "Switch if cheaper.",
                    "test": [test],
                },
            ],
            creative_recommendations=[
                {
                    "ad_variant_id": "",
                    "element": "new still",
                    "proposed_change": "Make one.",
                    "reference": "",
                    "reason": "",
                    "source_id": "",
                }
            ],
            include_secondary_counts=True,
        ),
    )
    analyzed, proposed = built.plan.comparisons
    assert analyzed.arms == ["arm_01", "arm_02"] and analyzed.finding == "Arm 1 was cheaper."
    assert proposed.comparison_id is None and proposed.estimated_cost_usd == 10
    assert proposed.available_for_test_usd == 0 and proposed.fits_budget is False
    assert "fits_deadline" not in proposed.model_dump(exclude_unset=True)
    assert built.plan.creative_recommendations[0].ad_variant_id is None
    assert built.plan.allocations and len(built.tests) == 1
    extras = built.plan.decision_metrics[0].secondary.model_extra or {}
    assert "numerator" in extras


@pytest.mark.parametrize(
    ("comparison", "message"),
    [
        ({"status": "analyzed", "comparison_id": ""}, "recorded comparison_id"),
        ({"status": "proposed", "comparison_id": "ab-1"}, 'comparison_id ""'),
        ({"status": "analyzed", "comparison_id": "ab-1"}, "fill `varied`"),
        (
            {"status": "analyzed", "comparison_id": "ab-1", "varied": ["x"], "held_fixed": ["y"]},
            "`finding` is empty",
        ),
        ({"status": "proposed", "comparison_id": ""}, "two named arms"),
        (
            {
                "status": "proposed",
                "comparison_id": "",
                "arms": ["a", "b"],
                "varied": ["x"],
                "held_fixed": ["y"],
            },
            "needs a `decision_rule`",
        ),
    ],
)
def test_assemble_rejects_bad_comparison_ids(comparison: dict[str, Any], message: str) -> None:
    entry = {
        "arms": [],
        "varied": [],
        "held_fixed": [],
        "finding": "",
        "decision_rule": "",
        "test": [],
    } | comparison
    with pytest.raises(SubmissionError, match=message):
        assemble(visible_at(make_case()), submission(comparisons=[entry]))


# -- tool handlers --------------------------------------------------------------------------------


def test_overview_lists_scopes_ads_and_hidden_counts() -> None:
    data = json.loads(session().overview({}))
    assert [s["scope_id"] for s in data["eligible_scopes"]] == ["s1", "s2"]
    assert data["eligible_scopes"][1]["cap_usd"] == "uncapped"
    assert data["not_bookable_scopes"][0]["scope_id"] == "s3"
    assert [a["ad_id"] for a in data["client_ads"]] == ["ad_a", "ad_b"]
    assert data["peer_ads"][0]["ad_id"] == "ad_p"
    assert data["client_ads"][0]["media"] == {"kind": "none", "files": 0}
    assert data["hidden_by_cutoff"]["outcome_reports"] == 1


def test_performance_shows_rows_and_traps() -> None:
    case = make_case()
    outs = (
        *case.outcome_reports,
        dataclasses.replace(case.outcome_reports[0], report_id="o0", reported_on="2026-01-02"),
        dataclasses.replace(case.outcome_reports[0], report_id="oc", event="click", count=90),
    )
    s = CaseSession(visible_at(dataclasses.replace(case, outcome_reports=outs)))
    data = json.loads(s.performance({}))
    assert {(r["ad_id"], r["scope_id"]) for r in data["rows"]} == {
        ("ad_a", "s1"),
        ("ad_b", "s1"),
        ("ad_b", "s2"),
    }
    row = next(r for r in data["rows"] if r["ad_id"] == "ad_a")
    assert row["ad_limit_in_force"]["limit_id"] == "l1"
    assert data["announced_not_in_force"][0]["limit_id"] == "l2"
    assert data["superseded_reports"][0]["report_id"] == "o0"
    assert data["not_the_qualifying_event"][0]["event"] == "click"
    assert data["ineligible_scope_results"][0]["scope_id"] == "s3"
    assert [lim["current"] for lim in data["limits_in_force"]] == [True]


def test_comparisons_segments_and_peers() -> None:
    s = session()
    comps = json.loads(s.comparisons({}))
    assert comps["comparisons"][0]["comparison_id"] == "ab-1"
    assert comps["comparisons"][0]["arms"][0]["in_eligible_scope"] is True
    assert comps["segments_available_for"] == ["ad_a"]
    segs = json.loads(s.video_segments({"ad_id": "ad_a"}))
    assert segs["segments"][0]["reference"] == "00:03\u201300:04"
    with pytest.raises(ValueError, match="ad_id or delivery_id"):
        s.video_segments({})
    peers = json.loads(s.peer_benchmarks({}))
    assert peers["deliveries"][0]["ad_id"] == "ad_p" and "caveat" in peers


def test_inspect_creative_is_limited_to_case_ads() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake(ad_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append((ad_id, kwargs))
        return [{"type": "text", "text": ad_id}]

    s = session(inspector=fake)
    assert s.creative({"ad_id": "ad_a", "start_ms": 0, "end_ms": 10}) == [
        {"type": "text", "text": "ad_a"}
    ]
    assert calls == [("ad_a", {"start_ms": 0, "end_ms": 10})]
    with pytest.raises(ValueError, match="not an ad of this case"):
        s.creative({"ad_id": "ad_zz"})


def test_solve_and_estimate_tools() -> None:
    s = session()
    solved = json.loads(s.solve_allocation({"options": DEFAULT_OPTIONS}))
    assert solved["unallocated_usd"] == 0 and len(solved["allocations"]) == 3
    excluded = json.loads(
        s.solve_allocation({"options": {**DEFAULT_OPTIONS, "exclude_report_ids": ["o1"]}})
    )
    assert "metrics_under_options" in excluded
    test = {
        "arms": 2,
        "media_per_arm_usd": 10,
        "one_time_fees_usd": 0,
        "total_price_usd": [],
        "timing": [],
    }
    options = {**DEFAULT_OPTIONS, "shared_cap": [{"cap_usd": 100, "ad_ids": []}]}
    est = json.loads(s.estimate({"options": options, "test": test}))
    assert est == {
        "estimated_cost_usd": 20.0,
        "available_for_test_usd": 50.0,
        "fits_budget": True,
        "rollout_allocated_usd": 100.0,
        "delivery_days": None,
        "result_date": None,
        "audience_sufficient": None,
    }
    block = json.loads(s.solve_allocation({"options": {**DEFAULT_OPTIONS, "mode": "single_block"}}))
    assert block["projections"][0]["selected"] is True


def test_registry_names_and_dumps() -> None:
    names = session().registry().names
    assert {"get_case_overview", "solve_allocation", "inspect_creative", "estimate_test"} <= set(
        names
    )
    assert SUBMIT_TOOL_NAME not in names
    assert dumps({"a": [1, 2]}) == '{"a":[1,2]}'


# -- submit check ---------------------------------------------------------------------------------


def _tie_case() -> Any:
    case = make_case()
    outs = tuple(
        dataclasses.replace(r, count=12) if r.report_id == "o2" else r for r in case.outcome_reports
    )
    return dataclasses.replace(case, outcome_reports=outs, limits=())


def test_check_returns_soft_findings_once() -> None:
    s = CaseSession(visible_at(_tie_case()))
    first = s.check(submission())
    assert first and all(f.startswith("[soft]") for f in first[:-1])
    assert "unresolved_tie" in first[0]
    assert s.check(submission()) == []
    assert s.state.accepted and s.state.accepted_soft == first[:-1]


def test_force_only_settles_a_tie() -> None:
    s = CaseSession(visible_at(_tie_case()))
    forced = {**DEFAULT_OPTIONS, "force_only": [{"ad_id": "ad_a", "scope_id": ""}]}
    assert s.check(submission(options=forced)) == []


def test_check_hard_findings_always_return() -> None:
    s = session()
    bad = submission(
        rationale="",
        extra_evidence_refs=[{"source_id": "o9", "detail": "reported after the cutoff"}],
    )
    for _ in range(2):
        found = s.check(bad)
        assert any("unknown_source" in f for f in found)
        assert any("empty_rationale" in f for f in found)
    assert not s.only_soft_left
    found = s.check(submission(options={**DEFAULT_OPTIONS, "mode": "nope"}))
    assert found[0].startswith("[hard] invalid_submission")
    assert s.state.last is None


def test_check_flags_contradicted_quote_and_bad_timestamp() -> None:
    case = make_case()
    ads = tuple(
        dataclasses.replace(a, media_path="media/x.mp4") if a.ad_id == "ad_a" else a
        for a in case.ads
    )
    s = CaseSession(visible_at(dataclasses.replace(case, ads=ads)), duration_lookup=lambda _p: 5000)
    rec = {
        "ad_variant_id": "ad_a",
        "element": "opening",
        "proposed_change": "Cut to the CTA",
        "reference": "00:09\u201300:12",
        "reason": "",
        "source_id": "",
    }
    found = s.check(submission(creative_recommendations=[rec]))
    assert any("claim in creative_recommendations[0].reference" in f for f in found)


# -- run_case -------------------------------------------------------------------------------------


def _run(script: Any, tmp_path: Path, **kwargs: Any) -> Any:
    client = kwargs.pop("client", None) or ScriptedLLM(script)
    return run_case(
        "case_t",
        client=client,
        settings=kwargs.pop("settings", SETTINGS),
        ledger=None,
        trace_dir=tmp_path,
        repository=Repository(root=tmp_path / "nowhere"),
        case=kwargs.pop("case", make_case()),
        duration_lookup=lambda _p: None,
        **kwargs,
    )


def test_run_case_accepts_offline_policy(tmp_path: Path) -> None:
    outcome = _run(make_policy(), tmp_path)
    assert not outcome.fallback and outcome.cause == "submitted" and outcome.turns == 3
    assert outcome.plan.allocations and outcome.options == DEFAULT_OPTIONS
    events = [e["event"] for e in read_trace(tmp_path / "case_t.jsonl")]
    assert events[0] == "request" and events[-1] == "outcome"
    assert outcome.to_json()["plan"]["case_id"] == "case_t"


def _forever(_req: RecordedRequest) -> LLMResponse:
    return tool_use_response([("x", "get_case_overview", {})])


def _raise(exc: Exception) -> Callable[[RecordedRequest], LLMResponse]:
    def script(_req: RecordedRequest) -> LLMResponse:
        raise exc

    return script


@pytest.mark.parametrize(
    ("script", "cause"),
    [
        (_forever, "max_turns"),
        ([refusal_response()], "refusal"),
        ([text_response("cut", stop_reason="max_tokens")], "truncated"),
        ([text_response("no"), text_response("still no")], "no_submission"),
        (_raise(LLMRateLimitError("slow down")), "api_error: LLMRateLimitError"),
        (_raise(RuntimeError("bug")), "internal_error: RuntimeError: bug"),
    ],
)
def test_run_case_falls_back_with_cause(script: Any, cause: str, tmp_path: Path) -> None:
    outcome = _run(script, tmp_path)
    assert outcome.fallback and outcome.cause == cause
    assert outcome.plan.rationale.startswith(FALLBACK_PREFIX)
    assert cause in outcome.plan.rationale
    final = read_trace(tmp_path / "case_t.jsonl")[-1]
    assert final["event"] == "outcome" and final["fallback"] is True
    # The API's own message is kept in the trace (not in the client-facing rationale).
    assert ("slow down" in final["error_detail"]) == cause.startswith("api_error")


def test_run_case_falls_back_when_hard_findings_remain(tmp_path: Path) -> None:
    bad = submission(extra_evidence_refs=[{"source_id": "ghost", "detail": "x"}])
    outcome = _run(make_policy(submission=lambda _r: bad), tmp_path)
    assert outcome.fallback and outcome.cause == "repairs_exhausted"
    assert any("unknown_source" in f for f in outcome.hard_findings)


def test_run_case_accepts_soft_only_when_repairs_run_out(tmp_path: Path) -> None:
    settings = dataclasses.replace(SETTINGS, max_repair_rounds=0)
    outcome = _run(make_policy(), tmp_path, settings=settings, case=_tie_case())
    assert not outcome.fallback and outcome.cause == "accepted_with_soft_findings"
    assert any("unresolved_tie" in f for f in outcome.soft_findings)


def test_run_case_reraises_auth_errors(tmp_path: Path) -> None:
    with pytest.raises(LLMAuthError):
        _run(_raise(LLMAuthError("bad key")), tmp_path)


def test_fallback_rationale_when_nothing_is_funded(tmp_path: Path) -> None:
    empty = dataclasses.replace(make_case(), secondary_reports=())
    outcome = _run([refusal_response()], tmp_path, case=empty)
    assert "nothing is funded" in outcome.plan.rationale


def test_prompt_and_first_message() -> None:
    prompt = system_prompt()
    assert "submit_plan" in prompt
    # No case-specific knowledge: no record ids, no dates.
    assert not re.search(r"\b(case|ad|scope|campaign|delivery)_\d+|\b20\d\d-\d\d", prompt)
    view = visible_at(make_case())
    message = first_message(view)
    assert "case_t" in message and "2026-01-10" in message and message.endswith("q")
    net = dataclasses.replace(
        make_case(),
        request=dataclasses.replace(make_case().request, outcome_value_usd=10.0),
    )
    assert "Value per outcome: $10" in first_message(visible_at(net))


def test_default_rationale_handles_missing_preview() -> None:
    assert "unavailable" in default_rationale(None)
    assert "nothing" in default_rationale({"allocations": [], "unallocated_usd": 5})


# -- scoring --------------------------------------------------------------------------------------


def test_scoring_detects_differences() -> None:
    view = visible_at(make_case())
    plan = assemble(view, submission()).plan
    same = score_case(plan, plan)
    assert same.decision and same.comparisons and same.creative
    assert same.evidence_recall == 1.0 == same.evidence_precision
    other = assemble(
        view,
        submission(
            options={**DEFAULT_OPTIONS, "shared_cap": [{"cap_usd": 10, "ad_ids": []}]},
            comparisons=[
                {
                    "status": "analyzed",
                    "comparison_id": "ab-1",
                    "arms": [],
                    "varied": ["image"],
                    "held_fixed": ["copy"],
                    "finding": "Arm one cost less.",
                    "decision_rule": "",
                    "test": [],
                }
            ],
        ),
    ).plan
    diff = score_case(other, plan)
    assert not diff.allocations and not diff.unallocated and not diff.comparisons
    report = score([other], [plan, plan.model_copy(update={"case_id": "case_x"})])
    assert report["cases_missing"] == ["case_x"]
    assert "ALL" in table(report)
    assert isinstance(AbTestRow, type) and isinstance(VideoSegment, type)
