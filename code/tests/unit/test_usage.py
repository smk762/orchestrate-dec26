from __future__ import annotations

import threading
from pathlib import Path

import pytest

from campaign_agent.usage import ModelPrice, UsageLedger, UsageRecord, price_record

pytestmark = pytest.mark.unit

PRICES = {
    "m-small": ModelPrice(input=1.0, output=5.0, cache_read=0.1, cache_write=1.25),
    "m-large": ModelPrice(input=3.0, output=15.0),
}


def test_empty_ledger_totals_are_zero() -> None:
    total = UsageLedger().total()
    assert total.calls == 0
    assert total.total_tokens == 0
    assert total.cost_usd == 0.0


def test_cost_computed_from_price_table_per_million() -> None:
    record = UsageRecord("m-small", "agent", 1_000_000, 200_000, 500_000, 100_000)
    assert price_record(record, PRICES) == pytest.approx(1.0 + 1.0 + 0.05 + 0.125)


def test_explicit_cost_wins_over_table() -> None:
    record = UsageRecord("m-small", "agent", 1_000_000, 0, cost_usd=0.5)
    assert price_record(record, PRICES) == 0.5


def test_unknown_model_is_unpriced_not_zero_cost() -> None:
    ledger = UsageLedger(PRICES)
    ledger.record("mystery", "agent", 10, 10)
    ledger.record("m-large", "agent", 1_000_000, 0)
    total = ledger.total()
    assert total.unpriced_calls == 1
    assert total.cost_usd == pytest.approx(3.0)


def test_aggregation_by_model_and_category() -> None:
    ledger = UsageLedger(PRICES)
    ledger.record("m-small", "agent", 100, 10, case_id="case_01")
    ledger.record("m-small", "agent", 50, 5, cache_read_tokens=20, case_id="case_02")
    ledger.record("m-small", "judge", 7, 3)
    ledger.record("m-large", "creative_vision", 1000, 100, cache_write_tokens=4)

    by_model = ledger.totals_by_model()
    assert list(by_model) == ["m-large", "m-small"]
    assert by_model["m-small"].calls == 3
    assert by_model["m-small"].input_tokens == 157
    assert by_model["m-small"].cache_read_tokens == 20

    by_cat = ledger.totals_by_model_category()
    assert by_cat[("m-small", "agent")].calls == 2
    assert by_cat[("m-small", "agent")].output_tokens == 15
    assert by_cat[("m-large", "creative_vision")].cache_write_tokens == 4
    assert ledger.total().total_tokens == 157 + 18 + 20 + 1000 + 100 + 4


def test_persistence_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    ledger = UsageLedger(PRICES, path=path)
    ledger.record("m-small", "agent", 100, 10, case_id="case_01", cost_usd=0.01)
    ledger.record("m-large", "judge", 5, 6, cache_read_tokens=7)
    loaded = UsageLedger.load(path, PRICES)
    assert loaded.records == ledger.records
    assert loaded.total() == ledger.total()


def test_persistence_is_append_only(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    UsageLedger(path=path).record("m", "agent", 1, 1)
    UsageLedger(path=path).record("m", "agent", 2, 2)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    assert UsageLedger.load(path).total().input_tokens == 3


def test_load_ignores_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    UsageLedger(path=path).record("m", "agent", 1, 1)
    path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert UsageLedger.load(path).total().calls == 1


def test_thread_safety_with_file_backing(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    ledger = UsageLedger(path=path)
    threads_n, per_thread = 8, 250

    def work() -> None:
        for _ in range(per_thread):
            ledger.record("m", "agent", 1, 2)

    threads = [threading.Thread(target=work) for _ in range(threads_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total = ledger.total()
    assert total.calls == threads_n * per_thread
    assert total.input_tokens == threads_n * per_thread
    assert total.output_tokens == 2 * threads_n * per_thread
    # Every line must be intact JSON: interleaved writes would corrupt the reload.
    assert UsageLedger.load(path).total() == total
