from __future__ import annotations

import csv
from pathlib import Path

import pytest

from campaign_agent.contract import CSV_COLUMNS
from campaign_agent.validate_output import main, validate_output
from campaign_agent.writer import plan_to_row, write_output
from tests.factories import make_plan, write_requests

pytestmark = pytest.mark.unit


def _good_row(case_id: str = "case_01") -> dict[str, str]:
    return dict(zip(CSV_COLUMNS, plan_to_row(make_plan(case_id)), strict=True))


def _write_rows(path: Path, rows: list[dict[str, str]], header: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header or list(CSV_COLUMNS))
        for row in rows:
            writer.writerow([row[c] for c in CSV_COLUMNS])


@pytest.fixture
def requests_csv(tmp_path: Path) -> Path:
    path = tmp_path / "requests.csv"
    write_requests(path, ["case_01", "case_02"])
    return path


@pytest.fixture
def good_output(tmp_path: Path) -> Path:
    path = tmp_path / "output.csv"
    write_output([make_plan("case_01"), make_plan("case_02")], path)
    return path


def test_valid_file_has_no_problems(good_output: Path, requests_csv: Path) -> None:
    assert validate_output(good_output, requests_csv) == []


def test_wrong_header(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    _write_rows(out, [], header=list(reversed(CSV_COLUMNS)))
    problems = validate_output(out, requests_csv)
    assert len(problems) == 1
    assert "header mismatch" in problems[0]


def test_missing_case(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    write_output([make_plan("case_01")], out)
    assert validate_output(out, requests_csv) == ["missing case_id: case_02"]


def test_extra_case(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    write_output([make_plan(c) for c in ("case_01", "case_02", "case_99")], out)
    assert validate_output(out, requests_csv) == ["unexpected case_id: case_99"]


def test_duplicate_case(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    write_output([make_plan(c) for c in ("case_01", "case_02", "case_02")], out)
    assert validate_output(out, requests_csv) == ["duplicate case_id: case_02 (2 rows)"]


def test_invalid_json_cell(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    row = _good_row("case_01") | {"allocations_json": "[{oops"}
    _write_rows(out, [row, _good_row("case_02")])
    problems = validate_output(out, requests_csv)
    assert len(problems) == 1
    assert problems[0].startswith("case_01.allocations_json: not valid JSON")


def test_cell_must_be_array(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    row = _good_row("case_01") | {"evidence_refs_json": '{"source_id":"x"}'}
    _write_rows(out, [row, _good_row("case_02")])
    assert validate_output(out, requests_csv) == [
        "case_01.evidence_refs_json: must be an array, got dict"
    ]


def test_array_items_must_be_objects(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    row = _good_row("case_01") | {"comparisons_json": '["a"]'}
    _write_rows(out, [row, _good_row("case_02")])
    assert validate_output(out, requests_csv) == [
        "case_01.comparisons_json: every array item must be an object"
    ]


def test_model_violation_reported_with_location(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    bad = '[{"ad_variant_id":"ad_1","scope":{"scope_id":"s"},"allocation_usd":-5}]'
    _write_rows(out, [_good_row("case_01") | {"allocations_json": bad}, _good_row("case_02")])
    problems = validate_output(out, requests_csv)
    assert len(problems) == 1
    assert problems[0].startswith("case_01.allocations_json: 0.allocation_usd")


def test_negative_unallocated(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    _write_rows(
        out, [_good_row("case_01") | {"unallocated_budget_usd": "-3"}, _good_row("case_02")]
    )
    assert validate_output(out, requests_csv) == [
        "case_01.unallocated_budget_usd: must be a non-negative number (-3)"
    ]


def test_non_numeric_unallocated(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    _write_rows(
        out, [_good_row("case_01") | {"unallocated_budget_usd": "lots"}, _good_row("case_02")]
    )
    assert "not a number" in validate_output(out, requests_csv)[0]


def test_crlf_rejected(tmp_path: Path, good_output: Path, requests_csv: Path) -> None:
    crlf = tmp_path / "crlf.csv"
    crlf.write_bytes(good_output.read_bytes().replace(b"\n", b"\r\n"))
    assert any("CR characters" in p for p in validate_output(crlf, requests_csv))


def test_non_utf8_rejected(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "latin.csv"
    out.write_bytes(b"case_id\n\xe9\n")
    problems = validate_output(out, requests_csv)
    assert len(problems) == 1
    assert "not valid UTF-8" in problems[0]


def test_bom_rejected(tmp_path: Path, good_output: Path, requests_csv: Path) -> None:
    bom = tmp_path / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbf" + good_output.read_bytes())
    assert any("BOM" in p for p in validate_output(bom, requests_csv))


def test_wrong_column_count(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    out.write_text(",".join(CSV_COLUMNS) + "\ncase_01,[]\n", encoding="utf-8", newline="")
    problems = validate_output(out, requests_csv)
    assert "line 2: expected 8 columns, got 2" in problems


def test_plan_payload_rule_violation_surfaces(tmp_path: Path, requests_csv: Path) -> None:
    out = tmp_path / "o.csv"
    bad = '[{"status":"analyzed","comparison_id":null,"arms":[],"varied":[],"held_fixed":[]}]'
    _write_rows(out, [_good_row("case_01") | {"comparisons_json": bad}, _good_row("case_02")])
    assert "needs a comparison_id" in validate_output(out, requests_csv)[0]


def test_cli_success(
    good_output: Path, requests_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(good_output), str(requests_csv)]) == 0
    assert "valid" in capsys.readouterr().out


def test_cli_failure_lists_problems(
    tmp_path: Path, requests_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "o.csv"
    write_output([make_plan("case_01")], out)
    assert main([str(out), str(requests_csv)]) == 1
    err = capsys.readouterr().err
    assert "1 problem(s) found" in err
    assert "missing case_id: case_02" in err


def test_cli_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["only-one-arg"]) == 2
    assert "usage:" in capsys.readouterr().err
