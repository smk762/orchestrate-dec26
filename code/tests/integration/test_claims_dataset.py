"""The 37 worked answers are ground truth: the claim verifier must raise no hard finding on them."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

from campaign_agent.claims import (
    ClaimFinding,
    SourceText,
    extract_quotes,
    plan_text_fields,
    verify_plan_text,
    verify_quote,
)
from campaign_agent.contract import Plan
from campaign_agent.writer import read_output

pytestmark = pytest.mark.integration


@contextmanager
def _db(dataset: Path, name: str) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(f"file:{dataset / name}?mode=ro", uri=True)) as conn:
        yield conn


def _briefs(dataset: Path) -> dict[str, str]:
    briefs: dict[str, str] = {}
    for path in sorted((dataset / "campaign_briefs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = re.search(r"Campaign ID\*\*\s*`(campaign_\d+)`", text)
        if match:
            briefs[match.group(1)] = text
    return briefs


def case_sources(dataset: Path, request: dict[str, str]) -> list[SourceText]:
    case_id, campaign_id = request["case_id"], request["campaign_id"]
    sources = [SourceText(case_id, "question", request["question"])]
    brief = _briefs(dataset).get(campaign_id)
    if brief:
        sources.append(SourceText(campaign_id, "brief", brief))
    with _db(dataset, "ads.sqlite") as ads:
        for ad_id, copy, cta in ads.execute(
            "SELECT ad_id, ad_copy, cta FROM ads WHERE campaign_id = ?", (campaign_id,)
        ):
            if copy:
                sources.append(SourceText(ad_id, "ad_copy", copy))
            if cta:
                sources.append(SourceText(ad_id, "cta", cta))
    with _db(dataset, "case_scopes.sqlite") as scopes:
        scope_ids = [
            r[0]
            for r in scopes.execute(
                "SELECT scope_id FROM case_scopes WHERE case_id = ?", (case_id,)
            )
        ]
    marks = ",".join("?" * len(scope_ids))
    with _db(dataset, "ad_limits.sqlite") as limits:
        for limit_id, reason in limits.execute(
            f"SELECT limit_id, reason FROM ad_limits WHERE scope_id IN ({marks})", scope_ids
        ):
            sources.append(SourceText(limit_id, "limit_reason", reason))
    with _db(dataset, "delivery_report.sqlite") as deliveries:
        delivery_ids = [
            r[0]
            for r in deliveries.execute(
                f"SELECT delivery_id FROM delivery_report WHERE scope_id IN ({marks})", scope_ids
            )
        ]
    marks = ",".join("?" * len(delivery_ids))
    with _db(dataset, "ab_tests.sqlite") as tests:
        for cid, _arm, assignment, changed, held in tests.execute(
            "SELECT comparison_id, arm_id, assignment_method, changed_element, held_fixed "
            f"FROM ab_tests WHERE delivery_id IN ({marks})",
            delivery_ids,
        ):
            for text in (assignment, changed, held):
                sources.append(SourceText(cid, "ab_test_note", text))
    return sources


def _segments(dataset: Path) -> dict[str, tuple[int, int]]:
    with _db(dataset, "video_segment_metrics.sqlite") as conn:
        return {
            r[0]: (r[1], r[2])
            for r in conn.execute(
                "SELECT segment_report_id, segment_start_ms, segment_end_ms "
                "FROM video_segment_metrics"
            )
        }


# Quotes in the worked answers that no text source confirms, with the reading of why. Both are
# proposed new wording for ad_139 (quoted after "Replace the second sentence with"), so no source
# can hold them; the verifier reports them as unverified (soft), which is correct.
_NEW_SECOND_SENTENCE = (
    "In your practice organization, compare the generated release notes with the expected output."
)
EXPECTED_UNVERIFIED: dict[str, set[str]] = {
    "case_636": {_NEW_SECOND_SENTENCE},
    "case_637": {_NEW_SECOND_SENTENCE},
}
# A quote that is a close rewrite of the current copy, proposed as the new opening line of ad_137
# ("Lead with ..."): contradicted against ad_185's copy by the strict reading, which the verifier
# must report as soft because the field proposes a change.
EXPECTED_CONTRADICTED_AS_PROPOSAL: dict[str, set[str]] = {
    "case_30": {"Run the assigned starter tests before you submit your review."},
}


def _worked(dataset: Path) -> list[tuple[Plan, list[SourceText]]]:
    with open(dataset / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        requests = {r["case_id"]: r for r in csv.DictReader(fh)}
    plans = read_output(dataset / "sample_output.csv")
    return [(plan, case_sources(dataset, requests[plan.case_id])) for plan in plans]


def test_worked_answers_have_no_hard_findings(dataset: Path) -> None:
    segments = _segments(dataset)
    worked = _worked(dataset)
    assert len(worked) == 37
    hard: list[ClaimFinding] = []
    soft: dict[str, set[str]] = {}
    for plan, sources in worked:
        fields = plan_text_fields(plan)
        for finding in verify_plan_text(fields, sources, segments=segments):
            if finding.severity == "hard":
                hard.append(finding)
            else:
                soft.setdefault(plan.case_id, set()).add(finding.claim)
    assert hard == []
    assert soft == {
        case: EXPECTED_UNVERIFIED.get(case, set())
        | EXPECTED_CONTRADICTED_AS_PROPOSAL.get(case, set())
        for case in set(EXPECTED_UNVERIFIED) | set(EXPECTED_CONTRADICTED_AS_PROPOSAL)
    }


def test_worked_answer_quote_statistics(dataset: Path) -> None:
    counts: Counter[str] = Counter()
    for plan, sources in _worked(dataset):
        for text in plan_text_fields(plan).values():
            counts.update(verify_quote(q, sources).status for q in extract_quotes(text))
    assert counts == {"confirmed": 2, "unverified": 2, "contradicted": 1}


def test_order_ahead_quote_is_read_from_the_starbucks_copy(dataset: Path) -> None:
    _, sources = _worked(dataset)[0]
    verdict = verify_quote("Order ahead in the app", sources)
    assert (verdict.status, verdict.source_id, verdict.kind) == ("confirmed", "ad_14", "ad_copy")


def test_a_misquoted_cta_in_a_worked_case_is_contradicted(dataset: Path) -> None:
    _, sources = _worked(dataset)[0]
    verdict = verify_quote("Order Now", sources)
    assert verdict.status == "contradicted"
    assert verdict.passage == "Install Now"


def test_worked_references_match_their_segments(dataset: Path) -> None:
    segments = _segments(dataset)
    checked = 0
    for plan, sources in _worked(dataset):
        for rec in plan.creative_recommendations:
            if rec.source_id in segments and rec.reference:
                checked += 1
                assert not [
                    f
                    for f in verify_plan_text(plan_text_fields(plan), sources, segments=segments)
                    if "reference" in f.field
                ]
    assert checked >= 1
