from __future__ import annotations

from pathlib import Path

import pytest

from campaign_agent.contract import CSV_HEADER, Plan
from campaign_agent.writer import compact_json, read_output, write_output
from tests.factories import make_plan, plan_payload, read_cells

pytestmark = pytest.mark.unit


def test_header_and_line_endings(tmp_path: Path) -> None:
    out = tmp_path / "output.csv"
    write_output([make_plan("case_01"), make_plan("case_02")], out)
    raw = out.read_bytes()
    assert raw.decode("utf-8").splitlines()[0] == CSV_HEADER
    assert b"\r" not in raw
    assert raw.endswith(b"\n")


def test_empty_plan_list_writes_header_only(tmp_path: Path) -> None:
    out = tmp_path / "output.csv"
    write_output([], out)
    assert out.read_text(encoding="utf-8") == CSV_HEADER + "\n"
    assert read_output(out) == []


def test_empty_arrays_written_as_brackets(tmp_path: Path) -> None:
    payload = plan_payload() | {
        "allocations": [],
        "decision_metrics": [],
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [],
        "unallocated_budget_usd": 100,
    }
    out = tmp_path / "output.csv"
    write_output([Plan.model_validate(payload)], out)
    row = read_cells(out)[0]
    assert [row[c] for c in row if c.endswith("_json")] == ["[]"] * 5
    assert row["unallocated_budget_usd"] == "100"


def test_json_cells_are_compact_and_unicode_preserved(tmp_path: Path) -> None:
    out = tmp_path / "output.csv"
    write_output([make_plan()], out)
    row = read_cells(out)[0]
    assert row["allocations_json"] == (
        '[{"ad_variant_id":"ad_12","scope":{"scope_id":"scope_110"},"allocation_usd":55}]'
    )
    # The en dash must be written as a character, not as a \u2013 escape.
    assert "\u2013" in row["creative_recommendations_json"]
    assert "\\u2013" not in row["creative_recommendations_json"]


def test_null_values_written_as_json_null(tmp_path: Path) -> None:
    payload = plan_payload()
    payload["decision_metrics"][0]["primary"] |= {"value": None, "status": "unavailable"}
    out = tmp_path / "output.csv"
    write_output([Plan.model_validate(payload)], out)
    assert '"value":null' in read_cells(out)[0]["decision_metrics_json"]


def test_round_trip_preserves_plan(tmp_path: Path) -> None:
    plans = [make_plan("case_01"), make_plan("case_02")]
    out = tmp_path / "output.csv"
    write_output(plans, out)
    assert read_output(out) == plans


def test_multiline_rationale_round_trips(tmp_path: Path) -> None:
    plan = Plan.model_validate(plan_payload() | {"rationale": 'line one\nline "two", with comma'})
    out = tmp_path / "output.csv"
    write_output([plan], out)
    assert read_output(out) == [plan]


def test_fractional_numbers_survive(tmp_path: Path) -> None:
    plan = Plan.model_validate(plan_payload() | {"unallocated_budget_usd": 12.34})
    out = tmp_path / "output.csv"
    write_output([plan], out)
    assert read_output(out)[0].unallocated_budget_usd == 12.34


@pytest.mark.parametrize(
    ("value", "expected"),
    [(5.0, "5"), (5.5, "5.5"), (True, "true"), (None, "null"), ({"a": [1.0]}, '{"a":[1]}')],
)
def test_compact_json(value: object, expected: str) -> None:
    assert compact_json(value) == expected


def test_compact_json_rejects_nan() -> None:
    with pytest.raises(ValueError, match="not JSON compliant"):
        compact_json(float("nan"))
