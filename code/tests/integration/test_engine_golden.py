"""Golden tests: default engine output against the 37 worked samples, and a clean run on 500."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from campaign_agent.allocation import solve
from campaign_agent.checker import check_plan, hard_violations
from campaign_agent.cutoff import visible_at
from campaign_agent.evidence import build_plan
from campaign_agent.metrics import decision_metric_dict
from campaign_agent.repository import Repository
from campaign_agent.writer import row_to_plan

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def repo(dataset: Path) -> Repository:
    return Repository(dataset)


@pytest.fixture(scope="module")
def worked(dataset: Path) -> dict[str, dict[str, str]]:
    with (dataset / "sample_output.csv").open(encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _sample_ids() -> Iterator[str]:
    from campaign_agent.paths import dataset_dir

    path = dataset_dir() / "sample_marketing_requests.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            yield from (row["case_id"] for row in csv.DictReader(handle))


SAMPLE_IDS = list(_sample_ids())


def _key(entry: dict[str, Any]) -> tuple[str, str]:
    return (entry["ad_variant_id"], entry["scope"]["scope_id"])


@pytest.mark.parametrize("case_id", SAMPLE_IDS)
def test_default_engine_reproduces_worked_answer(
    case_id: str, repo: Repository, worked: dict[str, dict[str, str]]
) -> None:
    expected = worked[case_id]
    result = solve(visible_at(repo.load_case(case_id)))

    want_alloc = json.loads(expected["allocations_json"])
    got_alloc = result.allocations_json()
    assert sorted(map(json.dumps, got_alloc)) == sorted(map(json.dumps, want_alloc))
    assert result.unallocated_usd == float(expected["unallocated_budget_usd"])

    want_rows = {_key(m): m for m in json.loads(expected["decision_metrics_json"])}
    got_rows = {_key(m): m for m in map(decision_metric_dict, result.metrics)}
    assert set(got_rows) == set(want_rows)
    for key, want in want_rows.items():
        got = got_rows[key]
        for part in ("primary", "secondary"):
            for field in ("value", "status"):
                assert got[part][field] == want[part][field], (key, part, field)
        assert got["secondary"]["meets_limit"] == want["secondary"]["meets_limit"], key
        assert got["secondary"]["operator"] == want["secondary"]["operator"], key
        assert float(got["secondary"]["limit"]) == float(want["secondary"]["limit"]), key
        for field in ("spend_usd", "qualifying_outcomes"):
            if field in want:
                assert got[field] == want[field], (key, field)
        for field in ("numerator", "denominator"):
            if field in want["secondary"]:
                got_counts = decision_metric_dict(
                    next(r for r in result.metrics if r.key == key), include_counts=True
                )
                assert got_counts["secondary"][field] == want["secondary"][field], (key, field)


def test_greedy_order_matches_worked_listing_except_case_01(
    repo: Repository, worked: dict[str, dict[str, str]]
) -> None:
    mismatched = [
        cid
        for cid in SAMPLE_IDS
        if solve(visible_at(repo.load_case(cid))).allocations_json()
        != json.loads(worked[cid]["allocations_json"])
    ]
    # case_01 is the hand-written Starbucks example; same amounts, listed in another order.
    assert mismatched == ["case_01"]


@pytest.mark.parametrize("case_id", SAMPLE_IDS)
def test_worked_plans_pass_the_checker(
    case_id: str, repo: Repository, worked: dict[str, dict[str, str]]
) -> None:
    view = visible_at(repo.load_case(case_id))
    violations = check_plan(view, row_to_plan(worked[case_id]))
    assert violations == []


def test_engine_runs_on_every_scored_case_and_passes_the_checker(repo: Repository) -> None:
    soft_codes: set[str] = set()
    for case_id in repo.request_ids("scored"):
        view = visible_at(repo.load_case(case_id))
        result = solve(view)
        assert result.unallocated_cents + result.allocated_cents == result.budget_cents
        plan = build_plan(view, result, rationale="default engine plan")
        violations = check_plan(view, plan)
        assert hard_violations(violations) == [], case_id
        soft_codes |= {v.code for v in violations}
    # Only ties (creative must decide) remain as warnings on the default plans.
    assert soft_codes <= {"unresolved_tie"}
