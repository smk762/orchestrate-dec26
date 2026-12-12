"""Token and cost ledger for every model call, feeding ``evaluation/usage_report.md``.

The ledger holds no model names or prices of its own: callers pass a price
table, so the numbers in the report always come from the configuration of the
run that produced them.
"""

from __future__ import annotations

import json
import math
import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

_PER_MILLION = 1_000_000


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float = 0.0
    cache_write: float = 0.0


@dataclass(frozen=True, slots=True)
class UsageRecord:
    model: str
    category: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    case_id: str | None = None
    cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class UsageTotals:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    unpriced_calls: int = 0  # calls with neither an explicit cost nor a price-table entry

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


def price_record(record: UsageRecord, prices: Mapping[str, ModelPrice]) -> float | None:
    """Cost of one record: its explicit cost, else computed from the price table, else None."""
    if record.cost_usd is not None:
        return record.cost_usd
    price = prices.get(record.model)
    if price is None:
        return None
    return (
        record.input_tokens * price.input
        + record.output_tokens * price.output
        + record.cache_read_tokens * price.cache_read
        + record.cache_write_tokens * price.cache_write
    ) / _PER_MILLION


def sum_totals(totals: Iterable[UsageTotals]) -> UsageTotals:
    """Add several totals together."""
    items = list(totals)
    return UsageTotals(
        calls=sum(t.calls for t in items),
        input_tokens=sum(t.input_tokens for t in items),
        output_tokens=sum(t.output_tokens for t in items),
        cache_read_tokens=sum(t.cache_read_tokens for t in items),
        cache_write_tokens=sum(t.cache_write_tokens for t in items),
        cost_usd=math.fsum(t.cost_usd for t in items),
        unpriced_calls=sum(t.unpriced_calls for t in items),
    )


def _aggregate(records: Iterable[UsageRecord], prices: Mapping[str, ModelPrice]) -> UsageTotals:
    items = list(records)
    costs = [price_record(r, prices) for r in items]
    return UsageTotals(
        calls=len(items),
        input_tokens=sum(r.input_tokens for r in items),
        output_tokens=sum(r.output_tokens for r in items),
        cache_read_tokens=sum(r.cache_read_tokens for r in items),
        cache_write_tokens=sum(r.cache_write_tokens for r in items),
        cost_usd=math.fsum(c for c in costs if c is not None),
        unpriced_calls=sum(1 for c in costs if c is None),
    )


class UsageLedger:
    """Thread-safe, optionally file-backed record of model calls.

    When ``path`` is given every record is appended to it as one JSON line the
    moment it is recorded, so a crashed run still leaves an accurate trail.
    """

    def __init__(
        self,
        prices: Mapping[str, ModelPrice] | None = None,
        path: Path | None = None,
    ) -> None:
        self._prices: dict[str, ModelPrice] = dict(prices or {})
        self._path = path
        self._records: list[UsageRecord] = []
        self._lock = threading.Lock()

    def record(
        self,
        model: str,
        category: str,
        input_tokens: int,
        output_tokens: int,
        *,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        case_id: str | None = None,
        cost_usd: float | None = None,
    ) -> UsageRecord:
        entry = UsageRecord(
            model=model,
            category=category,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            case_id=case_id,
            cost_usd=cost_usd,
        )
        with self._lock:
            self._records.append(entry)
            if self._path is not None:
                with self._path.open("a", encoding="utf-8", newline="") as handle:
                    handle.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return entry

    @classmethod
    def load(
        cls,
        path: Path,
        prices: Mapping[str, ModelPrice] | None = None,
    ) -> UsageLedger:
        """Rebuild a ledger from a JSONL file; later records are not auto-persisted."""
        ledger = cls(prices)
        with path.open("r", encoding="utf-8") as handle:
            ledger._records = [UsageRecord(**json.loads(line)) for line in handle if line.strip()]
        return ledger

    @property
    def records(self) -> list[UsageRecord]:
        with self._lock:
            return list(self._records)

    def total(self) -> UsageTotals:
        return _aggregate(self.records, self._prices)

    def totals_by_model(self) -> dict[str, UsageTotals]:
        groups: dict[str, list[UsageRecord]] = defaultdict(list)
        for r in self.records:
            groups[r.model].append(r)
        return {k: _aggregate(v, self._prices) for k, v in sorted(groups.items())}

    def totals_by_model_category(self) -> dict[tuple[str, str], UsageTotals]:
        groups: dict[tuple[str, str], list[UsageRecord]] = defaultdict(list)
        for r in self.records:
            groups[(r.model, r.category)].append(r)
        return {k: _aggregate(v, self._prices) for k, v in sorted(groups.items())}
