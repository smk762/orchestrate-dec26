"""Check an ``output.csv`` against the published contract and the request list.

Usage: ``python -m campaign_agent.validate_output <output.csv> <requests.csv>``
Exits 0 when clean, 1 when problems are found, 2 for usage errors.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from campaign_agent.contract import (
    CSV_COLUMNS,
    Allocation,
    Comparison,
    CreativeRecommendation,
    DecisionMetric,
    EvidenceRef,
)

_ARRAY_MODELS: dict[str, TypeAdapter[Any]] = {
    "allocations_json": TypeAdapter(list[Allocation]),
    "decision_metrics_json": TypeAdapter(list[DecisionMetric]),
    "creative_recommendations_json": TypeAdapter(list[CreativeRecommendation]),
    "comparisons_json": TypeAdapter(list[Comparison]),
    "evidence_refs_json": TypeAdapter(list[EvidenceRef]),
}


def _request_case_ids(requests_csv: Path) -> list[str]:
    with requests_csv.open("r", encoding="utf-8", newline="") as handle:
        return [row["case_id"] for row in csv.DictReader(handle)]


def _check_encoding(raw: bytes) -> tuple[str | None, list[str]]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, [f"file is not valid UTF-8: {exc}"]
    problems = []
    if text.startswith("﻿"):
        problems.append("file starts with a UTF-8 BOM")
    if "\r" in text:
        problems.append("file contains CR characters; line endings must be LF only")
    return text, problems


def _check_cell(case_id: str, column: str, cell: str) -> list[str]:
    where = f"{case_id}.{column}"
    try:
        parsed = json.loads(cell)
    except json.JSONDecodeError as exc:
        return [f"{where}: not valid JSON ({exc.msg})"]
    if not isinstance(parsed, list):
        return [f"{where}: must be an array, got {type(parsed).__name__}"]
    if not all(isinstance(item, dict) for item in parsed):
        return [f"{where}: every array item must be an object"]
    try:
        _ARRAY_MODELS[column].validate_python(parsed)
    except ValidationError as exc:
        return [
            f"{where}: {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        ]
    return []


def _check_amount(case_id: str, cell: str) -> list[str]:
    try:
        amount = float(cell)
    except ValueError:
        return [f"{case_id}.unallocated_budget_usd: not a number ({cell!r})"]
    if not amount >= 0:  # also rejects NaN
        return [f"{case_id}.unallocated_budget_usd: must be a non-negative number ({cell})"]
    return []


def validate_output(output_csv: Path, requests_csv: Path) -> list[str]:
    """Return a list of human-readable problems; empty means the file is valid."""
    text, problems = _check_encoding(output_csv.read_bytes())
    if text is None:
        return problems

    reader = csv.reader(io.StringIO(text, newline=""))
    rows = list(reader)
    header = rows[0] if rows else []
    if header != list(CSV_COLUMNS):
        problems.append(
            f"header mismatch: expected {','.join(CSV_COLUMNS)!r}, got {','.join(header)!r}"
        )
        return problems

    expected = _request_case_ids(requests_csv)
    seen: Counter[str] = Counter()
    for number, cells in enumerate(rows[1:], start=2):
        if len(cells) != len(CSV_COLUMNS):
            problems.append(f"line {number}: expected {len(CSV_COLUMNS)} columns, got {len(cells)}")
            continue
        row = dict(zip(CSV_COLUMNS, cells, strict=True))
        case_id = row["case_id"]
        seen[case_id] += 1
        problems.extend(_check_amount(case_id, row["unallocated_budget_usd"]))
        for column in _ARRAY_MODELS:
            problems.extend(_check_cell(case_id, column, row[column]))

    expected_set = set(expected)
    problems.extend(f"missing case_id: {c}" for c in expected if c not in seen)
    problems.extend(f"unexpected case_id: {c}" for c in sorted(seen) if c not in expected_set)
    problems.extend(f"duplicate case_id: {c} ({n} rows)" for c, n in sorted(seen.items()) if n > 1)
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print(
            "usage: python -m campaign_agent.validate_output <output.csv> <requests.csv>",
            file=sys.stderr,
        )
        return 2
    problems = validate_output(Path(args[0]), Path(args[1]))
    if problems:
        print(f"{len(problems)} problem(s) found:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("output.csv is valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
