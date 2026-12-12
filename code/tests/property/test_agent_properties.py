"""Whatever options a model submits, the agent's output is contract-valid and checker-clean."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from campaign_agent.agent import CaseOutcome, run_case
from campaign_agent.allocation import solve
from campaign_agent.checker import check_plan, hard_violations
from campaign_agent.config import Settings
from campaign_agent.cutoff import visible_at
from campaign_agent.llm import ScriptedLLM, refusal_response
from campaign_agent.offline import OFFLINE_MODEL, make_policy
from campaign_agent.repository import CaseData, Repository
from campaign_agent.submission import options_from_wire, options_to_wire
from campaign_agent.validate_output import validate_output
from campaign_agent.writer import write_output
from tests.property.case_strategies import cases, options_for

pytestmark = pytest.mark.property

SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
RUN = Settings(agent_model=OFFLINE_MODEL, max_turns=6)


def _run(case: CaseData, script: object, root: Path) -> CaseOutcome:
    return run_case(
        case.request.case_id,
        client=ScriptedLLM(script),  # type: ignore[arg-type]
        settings=RUN,
        ledger=None,
        trace_dir=root / "traces",
        repository=Repository(root=root / "no-dataset"),
        case=case,
        inspector=lambda *_a, **_k: [],
        duration_lookup=lambda _p: None,
    )


def _valid_csv(outcome: CaseOutcome, root: Path) -> list[str]:
    requests = root / "requests.csv"
    requests.write_text(f"case_id\n{outcome.case_id}\n", encoding="utf-8")
    output = root / "output.csv"
    write_output([outcome.plan], output)
    return validate_output(output, requests)


@st.composite
def case_and_options(draw: st.DrawFn) -> tuple[CaseData, list[dict[str, object]]]:
    case = draw(cases())
    sequence = draw(st.lists(options_for(case), min_size=1, max_size=3))
    return case, [options_to_wire(o) for o in sequence]


@SETTINGS
@given(case_and_options())
def test_any_submitted_options_give_a_valid_clean_plan(
    data: tuple[CaseData, list[dict[str, object]]],
) -> None:
    case, sequence = data
    view = visible_at(case)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for wire in sequence:
            outcome = _run(case, make_policy(wire), root)
            event(outcome.cause)
            assert _valid_csv(outcome, root) == []
            options = options_from_wire(outcome.options)
            assert hard_violations(check_plan(view, outcome.plan, options)) == []
            if not outcome.fallback:
                expected = solve(view, options).allocations_json()
                got = [a.model_dump(exclude_unset=True) for a in outcome.plan.allocations]
                assert got == expected


@SETTINGS
@given(cases())
def test_fallback_plan_is_valid_and_clean(case: CaseData) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        outcome = _run(case, [refusal_response()], root)
        assert outcome.fallback and outcome.cause == "refusal"
        assert _valid_csv(outcome, root) == []
        assert hard_violations(check_plan(visible_at(case), outcome.plan)) == []


@SETTINGS
@given(case_and_options())
def test_wire_round_trip_preserves_the_solver_result(
    data: tuple[CaseData, list[dict[str, object]]],
) -> None:
    case, sequence = data
    view = visible_at(case)
    for wire in sequence:
        once = options_from_wire(wire)
        twice = options_from_wire(options_to_wire(once))
        assert solve(view, once).allocations_json() == solve(view, twice).allocations_json()
