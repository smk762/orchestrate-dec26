# ruff: noqa: RUF001  (curly quotes and dashes are the inputs under test)
from __future__ import annotations

import pytest

from campaign_agent.claims import (
    SourceText,
    extract_quotes,
    extract_timestamps,
    fold,
    plan_text_fields,
    verify_plan_text,
    verify_quote,
)
from campaign_agent.contract import Plan
from tests.factories import make_plan, plan_payload

pytestmark = pytest.mark.unit

CTA = SourceText("ad_14", "cta", "Install Now")
COPY = SourceText(
    "ad_14",
    "ad_copy",
    "Order ahead in the Starbucks app and save $65 today. Rewards on eligible orders \U0001f3e1✨",
)


# ---- extract_quotes


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Use "Order now" here.', ["Order now"]),
        ("Use “Order now” here.", ["Order now"]),
        ("Use 'Order now' here.", ["Order now"]),
        ("Use ‘Order now’ here.", ["Order now"]),
        ("The client's budget and the clients' cap", []),
        ("It’s the client’s call", []),
        ("Say “He said ‘go now’ twice”.", ["He said ‘go now’ twice"]),
        ("Say “one “two three” four”.", ["one “two three” four"]),
        ('Add "Order \U0001f4f1 now" in white', ["Order \U0001f4f1 now"]),
        ('Price "$55 today" only', ["$55 today"]),
        ('Too short "ab" and "" and "12345"', []),
        ('Keep "Order now" and "order NOW" and "ORDER now"', ["Order now"]),
        ('"Order now" and "Order now and save"', ["Order now and save"]),
        ('"Order" and "Reorder now"', ["Order", "Reorder now"]),
        ('"  padded quote  "', ["padded quote"]),
        ('Unclosed "quote here', []),
    ],
)
def test_extract_quotes(text: str, expected: list[str]) -> None:
    assert extract_quotes(text) == expected


def test_quote_over_200_characters_is_ignored() -> None:
    assert extract_quotes('"' + "a" * 201 + '"') == []
    assert extract_quotes('"' + "a" * 200 + '"') == ["a" * 200]


# ---- extract_timestamps


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("00:03–00:04", 3000, 4000),
        ("00:03—00:04", 3000, 4000),
        ("00:04-00:07.8", 4000, 7800),
        ("at 0:12 the logo", 12000, None),
        ("around 00:31.7.", 31700, None),
        ("00:03 – 00:04", 3000, 4000),
    ],
)
def test_extract_timestamps(text: str, start: int, end: int | None) -> None:
    (ref,) = extract_timestamps(text)
    assert (ref.start_ms, ref.end_ms) == (start, end)
    assert ref.text in text


def test_extract_timestamps_several_and_none() -> None:
    refs = extract_timestamps("00:03–00:04 then 0:12; ratio 3:1 and 12:75")
    assert [(r.start_ms, r.end_ms) for r in refs] == [(3000, 4000), (12000, None)]
    assert extract_timestamps("no times, 1:2:3:4") == []


# ---- fold


def test_fold_unifies_quotes_dashes_case_whitespace_and_emoji() -> None:
    assert fold("  “Order— NOW” \U0001f3e1  today ") == '"order- now" today'


# ---- verify_quote


def test_exact_folded_substring_confirms_with_source_and_kind() -> None:
    verdict = verify_quote("order AHEAD in the starbucks app", [CTA, COPY])
    assert (verdict.status, verdict.source_id, verdict.kind) == ("confirmed", "ad_14", "ad_copy")


def test_trailing_punctuation_and_emoji_ignored() -> None:
    assert verify_quote("Rewards on eligible orders!", [COPY]).status == "confirmed"
    assert verify_quote("Rewards on eligible orders", [COPY]).status == "confirmed"
    assert verify_quote("Rewards ✨ on eligible orders", [COPY]).status == "confirmed"


def test_curly_quote_and_dash_variants_match() -> None:
    src = SourceText("s", "brief", "It’s a two-step check – then go")
    assert verify_quote("It's a two‑step check - then go", [src]).status == "confirmed"


def test_ocr_noise_in_long_words_confirms() -> None:
    src = SourceText("f1", "transcript", "Order ahead in the app")
    assert verify_quote("Ordet ahead in the app", [src]).status == "confirmed"


def test_gap_in_source_within_window_confirms() -> None:
    assert verify_quote("Order ahead in the app", [COPY]).status == "confirmed"


def test_different_long_word_is_not_noise() -> None:
    src = SourceText("f1", "ad_copy", "Order ahead in the app today")
    assert verify_quote("Order ahead in the store today", [src]).status != "confirmed"


def test_short_words_must_match_exactly() -> None:
    src = SourceText("s", "ad_copy", "Try the new app today")
    assert verify_quote("Try the new apps today", [src]).status != "confirmed"


def test_word_inside_a_longer_word_does_not_confirm() -> None:
    src = SourceText("s", "ad_copy", "Do not know why")
    assert verify_quote("not now", [src]).status == "unverified"


def test_cta_misquote_is_contradicted_with_passage_and_difference() -> None:
    verdict = verify_quote("Order now", [CTA])
    assert verdict.status == "contradicted"
    assert (verdict.source_id, verdict.kind) == ("ad_14", "cta")
    assert verdict.passage == "Install Now"
    assert verdict.difference is not None
    assert "'order'" in verdict.difference
    assert "'install'" in verdict.difference


def test_number_strictness() -> None:
    assert verify_quote("save $65 today", [COPY]).status == "confirmed"
    wrong = verify_quote("save $55 today", [COPY])
    assert wrong.status == "contradicted"
    assert wrong.passage is not None
    assert "$65" in wrong.passage
    assert wrong.difference is not None
    assert "$55" in wrong.difference


def test_percentages_and_dates_are_numbers() -> None:
    src = SourceText("s", "ab_test_note", "Ran 2026-05-26 with a 10% limit")
    assert verify_quote("Ran 2026-05-26 with a 10% limit", [src]).status == "confirmed"
    assert verify_quote("Ran 2026-05-27 with a 10% limit", [src]).status == "contradicted"
    assert verify_quote("Ran 2026-05-26 with a 12% limit", [src]).status == "contradicted"


def test_nothing_read_is_unverified_not_contradicted() -> None:
    assert verify_quote("Free shipping all week", [CTA, COPY]).status == "unverified"
    assert verify_quote("Free shipping all week", []).status == "unverified"


def test_transcript_alone_never_contradicts() -> None:
    src = SourceText("frame_3", "transcript", "Install Now")
    assert verify_quote("Order now", [src]).status == "unverified"
    partial = SourceText("frame_3", "transcript", "Order ahead in the apps")
    assert verify_quote("Order ahead in the store", [partial]).status == "unverified"


def test_a_confirming_source_beats_a_contradicting_one() -> None:
    other = SourceText("ad_2", "cta", "Shop Now")
    assert verify_quote("Install now", [other, CTA]).status == "confirmed"


def test_partial_majority_with_one_word_differing_is_contradicted() -> None:
    src = SourceText("ad_9", "ad_copy", "Run the starter tests before submitting your review")
    verdict = verify_quote("Run the starter checks before submitting your review", [src])
    assert verdict.status == "contradicted"


def test_function_word_only_difference_is_not_contradicted() -> None:
    src = SourceText("ad_9", "ad_copy", "Run the starter tests before submitting")
    assert verify_quote("Run a starter tests before submitting", [src]).status == "unverified"


def test_quote_without_tokens_is_unverified() -> None:
    assert verify_quote("!!!", [COPY]).status == "unverified"


def test_unknown_source_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown source kind"):
        SourceText("x", "tweet", "text")


# ---- verify_plan_text


def _fields(**extra: str) -> dict[str, str]:
    base = {
        "creative_recommendations[0].ad_variant_id": "ad_13",
        "creative_recommendations[0].source_id": "video-segment_02",
        "creative_recommendations[0].reference": "00:03–00:04",
        "creative_recommendations[0].proposed_change": "Open with the phone shot.",
    }
    base.update(extra)
    return base


def test_plan_text_fields_walks_every_text_field() -> None:
    payload = plan_payload()
    payload["creative_recommendations"][0].update(reason="why", source_id="video-segment_02")
    payload["comparisons"][0].update(finding="found")
    fields = plan_text_fields(Plan.model_validate(payload))
    assert fields["creative_recommendations[0].proposed_change"] == "Open with the phone shot."
    assert fields["creative_recommendations[0].reference"] == "00:03–00:04"
    assert fields["creative_recommendations[0].reason"] == "why"
    assert fields["creative_recommendations[0].source_id"] == "video-segment_02"
    assert fields["comparisons[0].finding"] == "found"
    assert fields["comparisons[0].arms[1]"] == "phone shot first"
    assert fields["comparisons[0].held_fixed[0]"] == "audience"
    assert fields["comparisons[0].varied[0]"] == "opening scene"
    assert fields["comparisons[0].decision_rule"].startswith("Switch if")
    assert fields["evidence_refs[0].detail"] == "One uninstall in 25."
    assert fields["rationale"] == make_plan().rationale


def test_contradicted_quote_in_a_claim_field_is_hard_and_helpful() -> None:
    fields = {"rationale": 'The ad button reads "Order now" in Boston.'}
    (finding,) = verify_plan_text(fields, [CTA])
    assert finding.severity == "hard"
    assert finding.field == "rationale"
    assert finding.claim == "Order now"
    assert "Install Now" in finding.message
    assert "ad_14" in finding.message


def test_unverified_quote_is_soft() -> None:
    (finding,) = verify_plan_text({"rationale": 'It says "Free shipping today".'}, [CTA])
    assert finding.severity == "soft"


def test_confirmed_quote_has_no_finding() -> None:
    assert verify_plan_text({"rationale": 'The button says "Install Now".'}, [CTA]) == []


def test_proposed_wording_close_to_copy_is_soft_but_cued_existing_text_is_hard() -> None:
    proposal = {"creative_recommendations[0].proposed_change": 'Replace it with "Order now".'}
    (soft,) = verify_plan_text(proposal, [CTA])
    assert soft.severity == "soft"
    existing = {"creative_recommendations[0].proposed_change": 'Keep the current "Order now".'}
    (hard,) = verify_plan_text(existing, [CTA])
    assert hard.severity == "hard"


def test_matching_segment_and_duration_pass() -> None:
    findings = verify_plan_text(
        _fields(),
        [],
        video_durations_ms={"ad_13": 7000},
        segments={"video-segment_02": (3000, 4000)},
    )
    assert findings == []


def test_segment_within_tolerance_passes_and_beyond_fails() -> None:
    segs = {"video-segment_02": (3000, 4000)}
    near = _fields(**{"creative_recommendations[0].reference": "00:03.1–00:03.95"})
    assert verify_plan_text(near, [], segments=segs) == []
    far = _fields(**{"creative_recommendations[0].reference": "00:03–00:05"})
    (finding,) = verify_plan_text(far, [], segments=segs)
    assert finding.severity == "hard"
    assert "00:03.000" in finding.message
    assert "00:04.000" in finding.message


def test_single_point_inside_segment_passes_and_outside_fails() -> None:
    segs = {"video-segment_02": (3000, 4000)}
    inside = _fields(**{"creative_recommendations[0].reference": "00:03.5"})
    assert verify_plan_text(inside, [], segments=segs) == []
    outside = _fields(**{"creative_recommendations[0].reference": "00:09"})
    assert [f.severity for f in verify_plan_text(outside, [], segments=segs)] == ["hard"]


def test_unknown_segment_is_not_checked() -> None:
    assert verify_plan_text(_fields(), [], segments={"video-segment_99": (0, 1)}) == []


def test_timestamp_outside_video_is_hard() -> None:
    fields = _fields(**{"creative_recommendations[0].reference": "00:09–00:12"})
    (finding,) = verify_plan_text(fields, [], video_durations_ms={"ad_13": 7000})
    assert finding.severity == "hard"
    assert "ad_13" in finding.message
    assert "00:07.000" in finding.message


def test_end_of_video_is_allowed_and_durations_optional() -> None:
    fields = _fields(**{"creative_recommendations[0].reference": "00:05–00:07"})
    assert verify_plan_text(fields, [], video_durations_ms={"ad_13": 7000}) == []
    assert verify_plan_text(fields, []) == []
    assert verify_plan_text(fields, [], video_durations_ms={"ad_99": 1}) == []


def test_reversed_range_is_hard() -> None:
    fields = _fields(**{"creative_recommendations[0].reference": "00:07–00:04"})
    findings = verify_plan_text(fields, [])
    assert [f.severity for f in findings] == ["hard"]
    assert "ends at or before it starts" in findings[0].message


def test_timestamps_outside_a_reference_field_are_not_checked() -> None:
    fields = {"rationale": "Clicks peaked at 00:09–00:12."}
    assert verify_plan_text(fields, [], video_durations_ms={"ad_13": 1}) == []
