from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from campaign_agent.contract import CSV_COLUMNS, JSON_COLUMNS, Plan
from campaign_agent.usage import ModelPrice, UsageLedger, sum_totals
from campaign_agent.validate_output import validate_output
from campaign_agent.writer import read_output, write_output
from tests.factories import write_requests
from tests.property.strategies import plan_lists

pytestmark = pytest.mark.property

_MODELS = st.sampled_from(["model-a", "model-b", "model-c"])
_CATEGORIES = st.sampled_from(["agent", "judge", "creative_vision"])
_TOKENS = st.integers(min_value=0, max_value=10_000_000)
_records = st.lists(
    st.tuples(_MODELS, _CATEGORIES, _TOKENS, _TOKENS, _TOKENS, _TOKENS),
    max_size=40,
)


def _write(plans: list[Plan], directory: Path) -> Path:
    path = directory / "output.csv"
    write_output(plans, path)
    return path


@settings(max_examples=100, deadline=None)
@given(plans=plan_lists())
def test_write_then_read_is_identity(plans: list[Plan]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        assert read_output(_write(plans, Path(tmp))) == plans


@settings(max_examples=100, deadline=None)
@given(plans=plan_lists())
def test_no_cr_and_json_cells_are_single_line_compact(plans: list[Plan]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(plans, Path(tmp))
        assert b"\r" not in path.read_bytes()
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    assert len(rows) == len(plans)
    for row in rows:
        for column in JSON_COLUMNS:
            cell = row[column]
            assert "\n" not in cell
            parsed = json.loads(cell)
            assert isinstance(parsed, list)
            assert cell == json.dumps(parsed, separators=(",", ":"), ensure_ascii=False), (
                f"{column} is not in compact form"
            )


@settings(max_examples=100, deadline=None)
@given(plans=plan_lists())
def test_header_is_always_the_contract_header(plans: list[Plan]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        first_line = _write(plans, Path(tmp)).read_text(encoding="utf-8").split("\n")[0]
    assert first_line == ",".join(CSV_COLUMNS)


@settings(max_examples=100, deadline=None)
@given(records=_records)
def test_ledger_totals_equal_breakdown_sums(
    records: list[tuple[str, str, int, int, int, int]],
) -> None:
    prices = {m: ModelPrice(1.5, 7.5, 0.15, 1.9) for m in ("model-a", "model-b")}
    ledger = UsageLedger(prices)
    for model, category, i, o, cr, cw in records:
        ledger.record(model, category, i, o, cache_read_tokens=cr, cache_write_tokens=cw)

    total = ledger.total()
    by_cat = sum_totals(ledger.totals_by_model_category().values())
    by_model = sum_totals(ledger.totals_by_model().values())
    for breakdown in (by_cat, by_model):
        assert breakdown.calls == total.calls == len(records)
        assert breakdown.input_tokens == total.input_tokens
        assert breakdown.output_tokens == total.output_tokens
        assert breakdown.cache_read_tokens == total.cache_read_tokens
        assert breakdown.cache_write_tokens == total.cache_write_tokens
        assert breakdown.unpriced_calls == total.unpriced_calls
        assert breakdown.cost_usd == pytest.approx(total.cost_usd, rel=1e-9, abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(plans=plan_lists(min_size=1), data=st.data())
def test_validator_accepts_writer_output_and_rejects_drop_or_duplicate(
    plans: list[Plan], data: st.DataObject
) -> None:
    ids = [p.case_id for p in plans]
    victim = data.draw(st.integers(min_value=0, max_value=len(plans) - 1))
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        requests = directory / "requests.csv"
        write_requests(requests, ids)

        assert validate_output(_write(plans, directory), requests) == []

        dropped = plans[:victim] + plans[victim + 1 :]
        problems = validate_output(_write(dropped, directory), requests)
        assert f"missing case_id: {ids[victim]}" in problems

        duplicated = [*plans, plans[victim]]
        problems = validate_output(_write(duplicated, directory), requests)
        assert any(p.startswith(f"duplicate case_id: {ids[victim]}") for p in problems)
