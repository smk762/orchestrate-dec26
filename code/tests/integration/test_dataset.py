from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from campaign_agent.contract import CSV_HEADER
from campaign_agent.paths import dataset_dir
from campaign_agent.validate_output import validate_output
from campaign_agent.writer import read_output
from tests.integration.make_dataset_manifest import (
    MANIFEST_PATH,
    build_manifest,
    sha256_of,
)

pytestmark = pytest.mark.integration

# Each SQLite file holds one table named after the file.
SQLITE_TABLES = {
    "ab_tests.sqlite": "ab_tests",
    "ad_limits.sqlite": "ad_limits",
    "ads.sqlite": "ads",
    "case_scopes.sqlite": "case_scopes",
    "delivery_report.sqlite": "delivery_report",
    "outcome_reports.sqlite": "outcome_reports",
    "secondary_reports.sqlite": "secondary_reports",
    "video_segment_metrics.sqlite": "video_segment_metrics",
}


def test_sample_output_passes_validator(dataset: Path) -> None:
    problems = validate_output(
        dataset / "sample_output.csv", dataset / "sample_marketing_requests.csv"
    )
    assert problems == []


def test_sample_output_loads_into_plans(dataset: Path) -> None:
    plans = read_output(dataset / "sample_output.csv")
    assert len(plans) == 37
    assert all(plan.rationale for plan in plans)


def test_blank_output_header_matches_contract(dataset: Path) -> None:
    first_line = (dataset / "output.csv").read_text(encoding="utf-8").splitlines()[0]
    assert first_line == CSV_HEADER


def test_dataset_files_match_committed_manifest(dataset: Path) -> None:
    expected = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual = build_manifest(dataset)
    assert sorted(actual) == sorted(expected), "files added or removed under dataset/"
    changed = [name for name, digest in actual.items() if digest != expected[name]]
    assert changed == [], (
        f"dataset inputs were modified: {changed}. If the update is intentional, run "
        "`uv run python -m tests.integration.make_dataset_manifest` and commit the result."
    )


def test_sha256_helper_matches_known_digest(tmp_path: Path) -> None:
    sample = tmp_path / "x.txt"
    sample.write_bytes(b"abc")
    assert sha256_of(sample) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize(("filename", "table"), sorted(SQLITE_TABLES.items()))
def test_sqlite_opens_read_only_with_expected_table(
    dataset: Path, filename: str, table: str
) -> None:
    uri = f"file:{dataset / filename}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        tables = {
            r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert table in tables
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute(f"CREATE TABLE should_fail_{table} (x)")
    finally:
        connection.close()


def test_every_sqlite_file_is_covered(dataset: Path) -> None:
    on_disk = {p.name for p in dataset_dir().glob("*.sqlite")}
    assert on_disk == set(SQLITE_TABLES)
