"""Write and read ``output.csv``.

Both directions live together so the format has one definition: the evaluator
and the tests read with exactly the rules the agent writes with.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from campaign_agent.contract import CSV_COLUMNS, JSON_COLUMNS, Plan

# CSV column -> Plan field holding that column's array.
JSON_FIELD_BY_COLUMN: dict[str, str] = {
    column: column.removesuffix("_json") for column in JSON_COLUMNS
}


def _normalize(value: Any) -> Any:
    """Render integral floats as ints so ``55.0`` is written ``55`` (round-trips equal)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() and abs(value) < 1e15 else value
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def compact_json(value: Any) -> str:
    """Serialise to single-line JSON with no padding and real Unicode characters."""
    return json.dumps(_normalize(value), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def plan_to_row(plan: Plan) -> list[str]:
    """Return the CSV cells for one plan, in header order."""
    # exclude_unset keeps optional keys absent rather than inventing nulls the agent never stated.
    data = plan.model_dump(mode="python", exclude_unset=True)
    cells: dict[str, str] = {
        "case_id": plan.case_id,
        "unallocated_budget_usd": compact_json(plan.unallocated_budget_usd),
        "rationale": plan.rationale,
    }
    for column, field in JSON_FIELD_BY_COLUMN.items():
        cells[column] = compact_json(data.get(field, []))
    return [cells[column] for column in CSV_COLUMNS]


def write_output(plans: Iterable[Plan], path: Path) -> None:
    """Write plans as UTF-8, LF-terminated CSV with the contract header."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for plan in plans:
            writer.writerow(plan_to_row(plan))


def row_to_plan(row: dict[str, str]) -> Plan:
    """Parse one CSV row (keyed by header) into a validated plan."""
    payload: dict[str, Any] = {
        "case_id": row["case_id"],
        "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
        "rationale": row["rationale"],
    }
    for column, field in JSON_FIELD_BY_COLUMN.items():
        payload[field] = json.loads(row[column])
    return Plan.model_validate(payload)


def read_output(path: Path) -> list[Plan]:
    """Read an ``output.csv`` back into plans; raises on malformed content."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [row_to_plan(row) for row in csv.DictReader(handle)]
