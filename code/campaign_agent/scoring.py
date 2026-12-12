"""Compare a run's output.csv with worked answers (the pilot's accuracy measure).

``python -m campaign_agent.scoring <output.csv> --expected dataset/sample_output.csv``

Only cases present in both files are scored. Free text (rationale, findings, wording) is not
scored here; the evaluator's judge reviews it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from campaign_agent.contract import Comparison, Plan
from campaign_agent.writer import read_output

_FEASIBILITY = ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline")


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    allocations: bool
    unallocated: bool
    metric_rows: bool
    metric_rows_matched: int
    metric_rows_expected: int
    comparisons: bool
    creative: bool
    evidence_recall: float
    evidence_precision: float

    @property
    def decision(self) -> bool:
        return self.allocations and self.unallocated and self.metric_rows


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return bool(a == b)
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(float(a) - float(b)) < 0.005
    return bool(a == b)


def _allocs(plan: Plan) -> set[tuple[str, str, int]]:
    return {
        (a.ad_variant_id, a.scope.scope_id, round(a.allocation_usd * 100)) for a in plan.allocations
    }


def _metric_key(dm: Any) -> tuple[str, str]:
    return (dm.ad_variant_id or "", dm.scope.scope_id if dm.scope else "")


def _metric_same(got: Any, want: Any) -> bool:
    pairs = [
        (got.primary.value, want.primary.value),
        (got.primary.status, want.primary.status),
        (got.secondary.value, want.secondary.value),
        (got.secondary.status, want.secondary.status),
        (got.secondary.meets_limit, want.secondary.meets_limit),
    ]
    return all(_close(a, b) for a, b in pairs)


def _comparisons_ok(got: list[Comparison], want: list[Comparison]) -> bool:
    if {c.status for c in got} != {c.status for c in want}:
        return False
    if {c.comparison_id for c in got if c.status == "analyzed"} != {
        c.comparison_id for c in want if c.status == "analyzed"
    }:
        return False
    got_p = [c for c in got if c.status == "proposed"]
    want_p = [c for c in want if c.status == "proposed"]
    if len(got_p) != len(want_p):
        return False
    for g, w in zip(got_p, want_p, strict=True):
        for name in _FEASIBILITY:
            expected = getattr(w, name)
            if expected is not None and not _close(getattr(g, name), expected):
                return False
    return True


def _creative_ok(got: Plan, want: Plan) -> bool:
    g, w = got.creative_recommendations, want.creative_recommendations
    if bool(g) != bool(w):
        return False
    if {r.ad_variant_id for r in g} != {r.ad_variant_id for r in w}:
        return False
    wanted_refs = {r.reference for r in w if r.reference}
    return wanted_refs <= {r.reference for r in g if r.reference}


def score_case(got: Plan, want: Plan) -> CaseScore:
    got_rows = {_metric_key(dm): dm for dm in got.decision_metrics}
    want_rows = {_metric_key(dm): dm for dm in want.decision_metrics}
    matched = sum(1 for k, w in want_rows.items() if k in got_rows and _metric_same(got_rows[k], w))
    got_ids = {r.source_id for r in got.evidence_refs}
    want_ids = {r.source_id for r in want.evidence_refs}
    overlap = len(got_ids & want_ids)
    return CaseScore(
        case_id=want.case_id,
        allocations=_allocs(got) == _allocs(want),
        unallocated=_close(got.unallocated_budget_usd, want.unallocated_budget_usd),
        metric_rows=set(got_rows) == set(want_rows) and matched == len(want_rows),
        metric_rows_matched=matched,
        metric_rows_expected=len(want_rows),
        comparisons=_comparisons_ok(list(got.comparisons), list(want.comparisons)),
        creative=_creative_ok(got, want),
        evidence_recall=overlap / len(want_ids) if want_ids else 1.0,
        evidence_precision=overlap / len(got_ids) if got_ids else (1.0 if not want_ids else 0.0),
    )


def score(got: Sequence[Plan], want: Sequence[Plan]) -> dict[str, Any]:
    by_case = {p.case_id: p for p in got}
    scores = [score_case(by_case[w.case_id], w) for w in want if w.case_id in by_case]
    n = len(scores)

    def rate(name: str) -> float:
        return sum(1 for s in scores if getattr(s, name)) / n if n else 0.0

    return {
        "cases_scored": n,
        "cases_missing": [w.case_id for w in want if w.case_id not in by_case],
        "aggregate": {
            "decision": rate("decision"),
            "allocations": rate("allocations"),
            "unallocated": rate("unallocated"),
            "metric_rows": rate("metric_rows"),
            "metric_rows_matched": sum(s.metric_rows_matched for s in scores),
            "metric_rows_expected": sum(s.metric_rows_expected for s in scores),
            "comparisons": rate("comparisons"),
            "creative": rate("creative"),
            "evidence_recall": sum(s.evidence_recall for s in scores) / n if n else 0.0,
            "evidence_precision": sum(s.evidence_precision for s in scores) / n if n else 0.0,
        },
        "cases": [asdict(s) for s in scores],
    }


def table(report: dict[str, Any]) -> str:
    mark = {True: "ok", False: "--"}
    head = f"{'case':<10} alloc unall rows  comp  crea  ev_rec ev_prec"
    lines = [head]
    for c in report["cases"]:
        lines.append(
            f"{c['case_id']:<10} {mark[c['allocations']]:<5} {mark[c['unallocated']]:<5} "
            f"{mark[c['metric_rows']]:<5} {mark[c['comparisons']]:<5} {mark[c['creative']]:<5} "
            f"{c['evidence_recall']:6.2f} {c['evidence_precision']:7.2f}"
        )
    a = report["aggregate"]
    lines.append(
        f"{'ALL':<10} {a['allocations']:.0%}  {a['unallocated']:.0%}  {a['metric_rows']:.0%}  "
        f"{a['comparisons']:.0%}  {a['creative']:.0%}  {a['evidence_recall']:6.2f} "
        f"{a['evidence_precision']:7.2f}"
    )
    lines.append(
        f"scored {report['cases_scored']} case(s); decision (alloc+unallocated+rows) "
        f"{a['decision']:.0%}; metric rows {a['metric_rows_matched']}/{a['metric_rows_expected']}"
    )
    if report["cases_missing"]:
        lines.append(f"missing from output: {len(report['cases_missing'])}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m campaign_agent.scoring")
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="where to write the JSON report (default: <output>.score.json)",
    )
    args = parser.parse_args(argv)
    report = score(read_output(args.output), read_output(args.expected))
    print(table(report))
    target = args.json or args.output.with_suffix(".score.json")
    target.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"JSON report: {target}")
    return 0 if report["cases_scored"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
