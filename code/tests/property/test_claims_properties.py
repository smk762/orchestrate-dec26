# ruff: noqa: RUF001  (curly quotes and dashes are the inputs under test)
from __future__ import annotations

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from campaign_agent.claims import (
    SourceText,
    extract_quotes,
    verify_plan_text,
    verify_quote,
)

pytestmark = pytest.mark.property

WORD = st.from_regex(r"[A-Za-z]{1,9}|\$?[0-9]{1,4}(?:\.[0-9]{1,2})?%?", fullmatch=True)
SENTENCE = st.lists(WORD, min_size=3, max_size=25)


@st.composite
def source_and_cut(draw: st.DrawFn) -> tuple[str, str]:
    words = draw(SENTENCE)
    start = draw(st.integers(0, len(words) - 3))
    stop = draw(st.integers(start + 3, len(words)))
    cut = words[start:stop]
    if not any(c.isalpha() for c in " ".join(cut)):
        cut = [*cut[:-1], "word"]
        words = [*words[:start], *cut, *words[stop:]]
    return " ".join(words), " ".join(cut)


@given(source_and_cut(), st.sampled_from(["ad_copy", "cta", "transcript", "brief"]))
def test_word_boundary_cut_of_a_source_is_confirmed(pair: tuple[str, str], kind: str) -> None:
    source, cut = pair
    verdict = verify_quote(cut, [SourceText("s1", kind, source)])
    assert verdict.status == "confirmed"
    assert verdict.source_id == "s1"


def _curly(text: str) -> str:
    return text.replace("'", "’")


@given(source_and_cut(), st.integers(1, 4))
def test_verdict_is_invariant_to_case_quotes_and_whitespace(
    pair: tuple[str, str], spaces: int
) -> None:
    source, cut = pair
    base = verify_quote(cut, [SourceText("s1", "ad_copy", source)])
    noisy_source = source.swapcase().replace(" ", " " * spaces)
    noisy_cut = _curly(cut).upper().replace(" ", "\n" + " " * spaces)
    other = verify_quote(noisy_cut, [SourceText("s1", "ad_copy", noisy_source)])
    assert other.status == base.status


@given(
    st.lists(st.from_regex(r"[a-z]{4,9}", fullmatch=True), min_size=2, max_size=5),
    st.integers(2, 99999),
    st.integers(0, 4),
)
def test_changing_a_digit_of_a_number_is_never_confirmed(
    words: list[str], number: int, where: int
) -> None:
    text = f"{' '.join(words)} {number} {words[0]}"
    source = SourceText("s1", "ad_copy", text)
    assert verify_quote(text, [source]).status == "confirmed"
    digits = str(number)
    i = where % len(digits)
    changed = digits[:i] + str((int(digits[i]) + 1) % 10) + digits[i + 1 :]
    assert verify_quote(text.replace(digits, changed, 1), [source]).status != "confirmed"


QUOTE_CHARS = "\"'“”‘’"
ARBITRARY = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=120)
QUOTEY = st.text(alphabet=QUOTE_CHARS + "abc  ,.$1\n", max_size=60)


@given(st.one_of(ARBITRARY, QUOTEY))
def test_extracted_quotes_have_no_quote_char_at_the_ends(text: str) -> None:
    for quote in extract_quotes(text):
        assert quote[0] not in QUOTE_CHARS
        assert quote[-1] not in QUOTE_CHARS
        assert quote == quote.strip()
        assert any(c.isalpha() for c in quote)
        assert 3 <= len(quote) <= 200


@given(st.one_of(ARBITRARY, QUOTEY))
def test_extract_quotes_is_idempotent_when_rewrapped(text: str) -> None:
    quotes = extract_quotes(text)
    wrapped = " ".join(f"“{q}”" for q in quotes)
    assert extract_quotes(wrapped) == quotes


@given(st.one_of(ARBITRARY, QUOTEY), st.one_of(ARBITRARY, QUOTEY))
@settings(max_examples=200)
def test_verify_plan_text_never_raises(text: str, other: str) -> None:
    fields = {
        "rationale": text,
        "creative_recommendations[0].reference": other,
        "creative_recommendations[0].proposed_change": other + text,
        "creative_recommendations[0].ad_variant_id": "ad_1",
        "creative_recommendations[0].source_id": "seg",
    }
    sources = [SourceText("a", "ad_copy", other), SourceText("t", "transcript", text)]
    findings = verify_plan_text(
        fields, sources, video_durations_ms={"ad_1": 5000}, segments={"seg": (1000, 2000)}
    )
    assert all(f.severity in {"hard", "soft"} and f.message for f in findings)


@given(ARBITRARY, st.lists(ARBITRARY, max_size=3))
def test_verify_quote_never_raises(quote: str, texts: list[str]) -> None:
    sources = [SourceText(f"s{i}", "ad_copy", t) for i, t in enumerate(texts)]
    assert verify_quote(quote, sources).status in {"confirmed", "contradicted", "unverified"}
    assert re.fullmatch(r"s\d+", verify_quote(quote, sources).source_id or "s0")
