"""Small builders shared by the unit and property tests."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from campaign_agent.contract import Plan


def plan_payload(case_id: str = "case_01") -> dict[str, Any]:
    """A valid plan as plain data, covering every column with one realistic entry."""
    return {
        "case_id": case_id,
        "allocations": [
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
        ],
        "unallocated_budget_usd": 45,
        "decision_metrics": [
            {
                "ad_variant_id": "ad_12",
                "scope": {"scope_id": "scope_110"},
                "primary": {
                    "name": "cost_per_outcome",
                    "value": 9,
                    "unit": "USD",
                    "status": "confirmed",
                },
                "secondary": {
                    "name": "seven_day_uninstall_rate",
                    "value": 4,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10,
                    "meets_limit": True,
                },
            }
        ],
        "creative_recommendations": [
            {
                "ad_variant_id": "ad_13",
                "element": "video opening",
                "proposed_change": "Open with the phone shot.",
                "reference": "00:03\u201300:04",
            }
        ],
        "comparisons": [
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current opening", "phone shot first"],
                "varied": ["opening scene"],
                "held_fixed": ["audience", "copy"],
                "decision_rule": "Switch if cost falls and uninstalls stay within the limit.",
            }
        ],
        "evidence_refs": [{"source_id": "secondary-report_02", "detail": "One uninstall in 25."}],
        "rationale": "Funds the cheaper ad within the uninstall limit.",
    }


def make_plan(case_id: str = "case_01") -> Plan:
    return Plan.model_validate(plan_payload(case_id))


def write_requests(path: Path, case_ids: Iterable[str]) -> None:
    """Write a minimal requests CSV; only ``case_id`` matters to the validator."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["case_id", "campaign_id"])
        for case_id in case_ids:
            writer.writerow([case_id, "campaign_01"])


def read_cells(path: Path) -> list[dict[str, str]]:
    """Raw CSV cells keyed by header, bypassing the models under test."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
