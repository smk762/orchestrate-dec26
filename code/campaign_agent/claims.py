"""Quoted text and timestamps in a plan, checked against what the case contains.

A small vision model reads on-screen text badly and fills gaps with plausible
wording, and the planning model repeats that wording in its prose. Every quoted
string and every video timestamp in a plan is therefore a *claim*:

* a quote the sources **contradict** (some of it is found, the rest differs:
  "Order now" when the CTA reads "Install Now", "$55" against "$65") is a hard
  finding fed back to the model;
* a quote nothing confirms is a soft finding: transcriptions of on-screen text
  are incomplete, so a quote nothing of which was read is kept, not dropped;
* a timestamp outside its video, or disagreeing with the segment the
  recommendation cites, is a hard finding.

Everything here is pure and deterministic: no I/O and no model calls.
"""

# ruff: noqa: RUF001, RUF002  (the curly quotes and dashes below are the point)

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Final, Literal, get_args

from campaign_agent.contract import Plan
from campaign_agent.creative import parse_timestamp

SourceKind = Literal[
    "ad_copy",
    "cta",
    "ab_test_note",
    "limit_reason",
    "brief",
    "question",
    "transcript",
    "measurement_definition",
]
SOURCE_KINDS: Final[tuple[str, ...]] = get_args(SourceKind)

QuoteStatus = Literal["confirmed", "contradicted", "unverified"]
Severity = Literal["hard", "soft"]

MIN_QUOTE_CHARS: Final = 3
MAX_QUOTE_CHARS: Final = 200
MATCH_RATIO: Final = 0.8
SHORT_TOKEN_LEN: Final = 3
# Source tokens a quote may skip over inside one window (an ellipsis, a dropped adjective).
WINDOW_SLACK: Final = 3
SEGMENT_TOLERANCE_MS: Final = 100

_FUNCTION_WORDS: Final = frozenset(
    {
        *("a", "an", "the", "of", "and", "or", "in", "on", "at", "to", "for", "by", "with"),
        *("from", "is", "it", "its", "are", "be", "as", "this", "that", "these", "those"),
        *("your", "you", "our", "we", "us", "my", "me", "up", "so", "if", "than", "then"),
        *("into", "onto"),
    }
)


@dataclass(frozen=True)
class SourceText:
    """Text from one case source. ``transcript`` is on-screen text read from an image or frame."""

    source_id: str
    kind: str
    text: str

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"unknown source kind {self.kind!r}; use one of {SOURCE_KINDS}")


@dataclass(frozen=True)
class TimeRef:
    start_ms: int
    end_ms: int | None
    text: str


@dataclass(frozen=True)
class QuoteVerdict:
    quote: str
    status: QuoteStatus
    source_id: str | None = None
    kind: str | None = None
    passage: str | None = None
    difference: str | None = None


@dataclass(frozen=True)
class ClaimFinding:
    severity: Severity
    field: str
    claim: str
    message: str


# --------------------------------------------------------------------------- folding

_DOUBLE_OPEN: Final = "“„‟«"
_DOUBLE_CLOSE: Final = "”»"
_DOUBLE_QUOTES: Final = '"' + _DOUBLE_OPEN + _DOUBLE_CLOSE
_SINGLE_QUOTES: Final = "'‘’‚‛′"
_ALL_QUOTES: Final = _DOUBLE_QUOTES + _SINGLE_QUOTES
_QUOTE_MAP: Final = {
    **dict.fromkeys(_DOUBLE_QUOTES, '"'),
    **dict.fromkeys(_SINGLE_QUOTES, "'"),
    **dict.fromkeys("‐‑‒–—―−", "-"),
}
_TRAILING_PUNCT: Final = ".,;:!?…\"'-"


def _is_ignorable(ch: str) -> bool:
    """Emoji, symbols and joiners: they carry no wording and OCR drops them."""
    return unicodedata.category(ch) in {"So", "Sk", "Cf", "Cs", "Co"} or ch in "⃣️︎"


def _fold_with_map(text: str) -> tuple[str, list[int]]:
    """Fold *text* and map each folded character to its index in the NFKC-normalised text."""
    normal = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(normal):
        if _is_ignorable(ch):
            continue
        if ch.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                index.append(i)
            continue
        ch = _QUOTE_MAP.get(ch, ch)
        for piece in ch.casefold():
            out.append(piece)
            index.append(i)
    if out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index


def fold(text: str) -> str:
    """Unicode-fold *text*: NFKC, casefold, one quote and dash kind, no emoji, single spaces."""
    return _fold_with_map(text)[0]


# --------------------------------------------------------------------------- tokens

_TOKEN_RE: Final = re.compile(
    r"[$€£]?\d+(?:[.,:/-]\d+)*[^\W\d_]*%?|[^\W\d_]+(?:'[^\W\d_]+)*",
)


@dataclass(frozen=True)
class _Token:
    text: str
    start: int  # offsets in the folded string
    end: int

    @property
    def is_number(self) -> bool:
        return any(c.isdigit() for c in self.text)

    @property
    def is_function_word(self) -> bool:
        return self.text in _FUNCTION_WORDS


@dataclass(frozen=True)
class _Prepared:
    folded: str
    index: list[int]
    original: str
    tokens: tuple[_Token, ...]


@lru_cache(maxsize=2048)
def _prepare(text: str) -> _Prepared:
    folded, index = _fold_with_map(text)
    normal = unicodedata.normalize("NFKC", text)
    tokens = tuple(_Token(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(folded))
    return _Prepared(folded, index, normal, tokens)


def _tokens_match(quoted: _Token, source: _Token) -> bool:
    """Numbers and short words must match exactly; longer words may carry OCR-sized noise."""
    if quoted.text == source.text:
        return True
    if quoted.is_number or source.is_number:
        return False
    if min(len(quoted.text), len(source.text)) <= SHORT_TOKEN_LEN:
        return False
    return SequenceMatcher(None, quoted.text, source.text).ratio() >= MATCH_RATIO


# --------------------------------------------------------------------------- quotes


@dataclass
class _Open:
    char: str
    pos: int  # index just after the opening quote
    dirty: bool = False


def _strip_quote_edges(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = text.strip().strip(_ALL_QUOTES).strip()
    return text


def _double_quoted(text: str) -> list[tuple[int, str]]:
    return _scan_doubles(text)[0]


def _scan_doubles(text: str) -> tuple[list[tuple[int, str]], bool]:
    """Strings inside straight or curly double quotes, nested ones included, by start position."""
    stack: list[_Open] = []
    found: list[tuple[int, str]] = []
    stray = False
    for i, ch in enumerate(text):
        if ch not in _DOUBLE_QUOTES:
            continue
        straight = ch == '"'
        is_open = ch in _DOUBLE_OPEN or (straight and not (stack and stack[-1].char == '"'))
        if is_open:
            stack.append(_Open(ch if straight else "“", i + 1))
            continue
        want = '"' if straight else "“"
        depth = next((d for d in range(len(stack) - 1, -1, -1) if stack[d].char == want), None)
        if depth is None:
            stray = True
            for entry in stack:  # a stray closing quote sits inside every open one
                entry.dirty = True
            continue
        entry = stack[depth]
        # Anything opened after the match was never closed: stray inside the matched quote.
        entry.dirty = entry.dirty or depth != len(stack) - 1
        del stack[depth:]
        if not entry.dirty:
            found.append((entry.pos, text[entry.pos : i]))
    return found, not stack and not stray


_SINGLE_RE: Final = re.compile(r"(?<![\w'‘’])['‘]([^'‘’\n]+?)['’](?!\w)")


def _contains_words(outer: str, inner: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(inner)}(?!\w)", outer, re.IGNORECASE) is not None


def extract_quotes(text: str) -> list[str]:
    """Quoted strings in *text*, in order of appearance.

    Double quotes (straight or curly, nested ones too) and single-quoted strings
    that are not apostrophes. Quotes of 3 to 200 characters with a letter are kept,
    deduplicated case-insensitively (first spelling wins); a quote contained
    whole-word in a longer one is dropped.
    """
    spans = _double_quoted(text)
    spans += [(m.start(1), m.group(1)) for m in _SINGLE_RE.finditer(text)]
    first: dict[str, str] = {}
    for _, raw in sorted(spans, key=lambda s: s[0]):
        quote = _strip_quote_edges(raw)
        if (
            MIN_QUOTE_CHARS <= len(quote) <= MAX_QUOTE_CHARS
            and any(c.isalpha() for c in quote)
            and not _has_edge_quote(quote)
            and _scan_doubles(quote)[1]
        ):
            first.setdefault(quote.casefold(), quote)
    unique = list(first.values())
    return [q for q in unique if not any(o is not q and _contains_words(o, q) for o in unique)]


def _has_edge_quote(quote: str) -> bool:
    return quote[0] in _ALL_QUOTES or quote[-1] in _ALL_QUOTES


# --------------------------------------------------------------------------- timestamps

_STAMP: Final = r"\d{1,3}:[0-5]\d(?:\.\d{1,3})?"
_TIMEREF_RE: Final = re.compile(rf"(?<![\d:.])({_STAMP})(?:\s*[–—‒―\-]\s*({_STAMP}))?(?![\d:])")


def extract_timestamps(text: str) -> list[TimeRef]:
    """Timestamps and ranges such as ``00:03–00:04``, ``0:12`` or ``00:04-00:07.8``."""
    refs: list[TimeRef] = []
    for m in _TIMEREF_RE.finditer(text):
        end = parse_timestamp(m.group(2)) if m.group(2) else None
        refs.append(TimeRef(parse_timestamp(m.group(1)), end, m.group(0)))
    return refs


# --------------------------------------------------------------------------- verification


@dataclass(frozen=True)
class _Alignment:
    matched: tuple[tuple[int, int], ...]  # (quote token index, source token index)
    src_start: int
    src_end: int  # exclusive


def _align(quote: tuple[_Token, ...], source: tuple[_Token, ...]) -> list[_Alignment]:
    """Greedy in-order alignment of the quote inside each sliding window of the source."""
    width = len(quote) + WINDOW_SLACK
    results: list[_Alignment] = []
    for start in range(len(source)):
        stop = min(len(source), start + width)
        pairs: list[tuple[int, int]] = []
        cursor = start
        for qi, qt in enumerate(quote):
            for si in range(cursor, stop):
                if _tokens_match(qt, source[si]):
                    pairs.append((qi, si))
                    cursor = si + 1
                    break
        if pairs:
            results.append(_Alignment(tuple(pairs), start, stop))
    return results


def _content(token: _Token) -> bool:
    return token.is_number or not token.is_function_word


def _clean_for_substring(folded_quote: str) -> str:
    return folded_quote.strip().rstrip(_TRAILING_PUNCT).lstrip(" \"'").strip()


def _contains_exact(folded_source: str, needle: str) -> bool:
    return (
        bool(needle) and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", folded_source) is not None
    )


@dataclass(frozen=True)
class _Mismatch:
    ratio: float
    source: SourceText
    passage: str
    difference: str


def _passage(prepared: _Prepared, first: int, last: int) -> str:
    """The original text of tokens ``first..last`` (inclusive)."""
    tokens = prepared.tokens
    begin = prepared.index[tokens[first].start]
    finish = prepared.index[tokens[last].end - 1]
    return prepared.original[begin : finish + 1]


def _closest_mismatch(
    quote_tokens: tuple[_Token, ...], source: SourceText, prepared: _Prepared
) -> _Mismatch | None:
    """The best window if it reads part of the quote and differs on a content token or number."""
    content_total = sum(_content(t) for t in quote_tokens)
    if not content_total or not prepared.tokens:
        return None
    best: tuple[tuple[int, int, int], _Alignment] | None = None
    for alignment in _align(quote_tokens, prepared.tokens):
        hits = sum(_content(quote_tokens[qi]) for qi, _ in alignment.matched)
        span = alignment.matched[-1][1] - alignment.matched[0][1]
        score = (hits, len(alignment.matched), -span)
        if best is None or score > best[0]:
            best = (score, alignment)
    if best is None:
        return None
    (hits, _, _), alignment = best
    matched_q = {qi for qi, _ in alignment.matched}
    missing = [i for i in range(len(quote_tokens)) if i not in matched_q]
    if not any(_content(quote_tokens[i]) for i in missing):
        return None
    short_source = len(prepared.tokens) <= len(quote_tokens) + 1
    if not (hits * 2 > content_total or (hits * 2 == content_total and short_source)):
        return None
    first_q, first_s = alignment.matched[0]
    last_q, last_s = alignment.matched[-1]
    first = max(0, first_s - first_q)
    last = min(len(prepared.tokens) - 1, last_s + (len(quote_tokens) - 1 - last_q))
    matched_s = {si for _, si in alignment.matched}
    other = [prepared.tokens[i].text for i in range(first, last + 1) if i not in matched_s]
    wrong = [quote_tokens[i].text for i in missing]
    if other:
        difference = f"the quote has {_listed(wrong)} where the source has {_listed(other)}"
    else:
        difference = f"the source has no {_listed(wrong)} here"
    return _Mismatch(hits / content_total, source, _passage(prepared, first, last), difference)


def _listed(words: list[str]) -> str:
    return " ".join(f"'{w}'" for w in words)


def verify_quote(quote: str, sources: list[SourceText] | tuple[SourceText, ...]) -> QuoteVerdict:
    """Check *quote* against *sources*.

    ``confirmed`` when some source holds it (exactly after folding, or token by
    token within one window: numbers and words of three letters or fewer exactly,
    longer words at similarity 0.8 or more). ``contradicted`` when a clear majority
    of its content words is found in order in one window of a non-transcript source
    but a content word or number differs. ``unverified`` otherwise: a transcript is
    incomplete, so not finding a quote in one never contradicts it.
    """
    folded = fold(quote)
    needle = _clean_for_substring(folded)
    quote_tokens = _prepare(quote).tokens
    mismatches: list[_Mismatch] = []
    for source in sources:
        prepared = _prepare(source.text)
        if _contains_exact(prepared.folded, needle) or _fuzzy_contains(quote_tokens, prepared):
            return QuoteVerdict(quote, "confirmed", source.source_id, source.kind)
        if source.kind != "transcript":
            mismatch = _closest_mismatch(quote_tokens, source, prepared)
            if mismatch is not None:
                mismatches.append(mismatch)
    if mismatches:
        best = max(mismatches, key=lambda m: m.ratio)
        return QuoteVerdict(
            quote,
            "contradicted",
            best.source.source_id,
            best.source.kind,
            best.passage,
            best.difference,
        )
    return QuoteVerdict(quote, "unverified")


def _fuzzy_contains(quote_tokens: tuple[_Token, ...], prepared: _Prepared) -> bool:
    if not quote_tokens:
        return False
    return any(len(a.matched) == len(quote_tokens) for a in _align(quote_tokens, prepared.tokens))


# --------------------------------------------------------------------------- plan text

_REC_FIELDS: Final = ("proposed_change", "reference", "reason")
_CONTEXT_FIELDS: Final = ("ad_variant_id", "source_id")
_REFERENCE_RE: Final = re.compile(r"^(creative_recommendations\[\d+\])\.reference$")


def plan_text_fields(plan: Plan) -> dict[str, str]:
    """The text-bearing fields of *plan*, by path.

    Creative recommendations also contribute their ``ad_variant_id`` and ``source_id``
    (never searched for quotes) so ``verify_plan_text`` can resolve what a ``reference``
    cites.
    """
    fields: dict[str, str] = {}
    for i, rec in enumerate(plan.creative_recommendations):
        base = f"creative_recommendations[{i}]"
        for name in _REC_FIELDS:
            value = getattr(rec, name)
            if value:
                fields[f"{base}.{name}"] = value
        for name in _CONTEXT_FIELDS:
            value = getattr(rec, name)
            if value:
                fields[f"{base}.{name}"] = value
    for i, comp in enumerate(plan.comparisons):
        base = f"comparisons[{i}]"
        for name in ("finding", "decision_rule"):
            value = getattr(comp, name)
            if value:
                fields[f"{base}.{name}"] = value
        for name in ("varied", "held_fixed", "arms"):
            for j, item in enumerate(getattr(comp, name)):
                if item:
                    fields[f"{base}.{name}[{j}]"] = item
    for i, ref in enumerate(plan.evidence_refs):
        if ref.detail:
            fields[f"evidence_refs[{i}].detail"] = ref.detail
    if plan.rationale:
        fields["rationale"] = plan.rationale
    return fields


_PROPOSAL_FIELD_RE: Final = re.compile(
    r"\.(?:proposed_change|decision_rule)$|\.(?:arms|varied)\[\d+\]$"
)
_EXISTING_CUE_RE: Final = re.compile(
    r"\b(?:keep|keeps|keeping|retain|current|currently|existing|already|unchanged|today)\b",
    re.IGNORECASE,
)
_CUE_REACH: Final = 80


def _proposes_new_wording(field: str, text: str, quote: str) -> bool:
    """A quote in a field that describes a change is new wording unless it is cued as existing.

    "Lead with \u201cRun the assigned starter tests\u201d" proposes copy that is deliberately close
    to the current line; only "keep the current \u201c...\u201d" asserts what the ad says.
    """
    if not _PROPOSAL_FIELD_RE.search(field):
        return False
    at = text.find(quote)
    before = text[max(0, at - _CUE_REACH) : at] if at >= 0 else text
    return _EXISTING_CUE_RE.search(before) is None


def _quote_finding(field: str, text: str, verdict: QuoteVerdict) -> ClaimFinding | None:
    quote = verdict.quote
    if verdict.status == "contradicted":
        detail = f" ({verdict.difference})" if verdict.difference else ""
        where = f'{verdict.kind} {verdict.source_id}, which reads "{verdict.passage}"{detail}'
        if _proposes_new_wording(field, text, quote):
            return ClaimFinding(
                "soft",
                field,
                quote,
                f'The quote "{quote}" in {field} is close to but not the same as {where}. If it is '
                "new wording you propose, say so (for example rewrite it as ...); if you mean the "
                "current text, quote it exactly.",
            )
        return ClaimFinding(
            "hard",
            field,
            quote,
            f'The quote "{quote}" in {field} does not match {where}. '
            "Quote the source exactly or remove the quote.",
        )
    if verdict.status == "unverified":
        return ClaimFinding(
            "soft",
            field,
            quote,
            f'The quote "{quote}" in {field} appears in no source for this case (ad copy, CTA, '
            "test notes, limit reasons, brief, question or transcribed on-screen text). "
            "Keep it only if you read it from the creative; otherwise describe it without quoting.",
        )
    return None


def _fmt_ms(ms: int) -> str:
    minutes, rest = divmod(ms, 60_000)
    return f"{minutes:02d}:{rest // 1000:02d}.{rest % 1000:03d}"


def _timestamp_findings(
    field: str,
    reference: str,
    ad_id: str | None,
    source_id: str | None,
    durations: Mapping[str, int] | None,
    segments: Mapping[str, tuple[int, int]] | None,
) -> list[ClaimFinding]:
    refs = extract_timestamps(reference)
    findings: list[ClaimFinding] = []
    duration = durations.get(ad_id) if durations and ad_id else None
    for ref in refs:
        if ref.end_ms is not None and ref.start_ms >= ref.end_ms:
            findings.append(
                ClaimFinding(
                    "hard",
                    field,
                    ref.text,
                    f"The timestamp range {ref.text} in {field} ends at or before it starts. "
                    "Give the start first, then a later end.",
                )
            )
        last = ref.end_ms if ref.end_ms is not None else ref.start_ms
        if duration is not None and last > duration:
            findings.append(
                ClaimFinding(
                    "hard",
                    field,
                    ref.text,
                    f"The timestamp {ref.text} in {field} is outside {ad_id}, whose video lasts "
                    f"{_fmt_ms(duration)}. Cite a moment within 00:00.000 to {_fmt_ms(duration)}.",
                )
            )
    segment = segments.get(source_id) if segments and source_id else None
    if segment is not None and refs and not any(_agrees(r, segment) for r in refs):
        lo, hi = segment
        findings.append(
            ClaimFinding(
                "hard",
                field,
                reference,
                f"The reference {reference!r} in {field} cites {source_id}, which covers "
                f"{_fmt_ms(lo)} to {_fmt_ms(hi)}. Use that range, or cite the segment that "
                "covers the moment you mean.",
            )
        )
    return findings


def _agrees(ref: TimeRef, segment: tuple[int, int]) -> bool:
    lo, hi = segment
    if ref.end_ms is None:
        return lo - SEGMENT_TOLERANCE_MS <= ref.start_ms <= hi + SEGMENT_TOLERANCE_MS
    return (
        abs(ref.start_ms - lo) <= SEGMENT_TOLERANCE_MS
        and abs(ref.end_ms - hi) <= SEGMENT_TOLERANCE_MS
    )


def verify_plan_text(
    plan_fields: Mapping[str, str],
    sources: list[SourceText] | tuple[SourceText, ...],
    *,
    video_durations_ms: Mapping[str, int] | None = None,
    segments: Mapping[str, tuple[int, int]] | None = None,
) -> list[ClaimFinding]:
    """Findings for every quote and creative timestamp in *plan_fields* (see ``plan_text_fields``).

    ``hard``: a contradicted quote; a timestamp outside the cited ad's video
    (``video_durations_ms``: ad id to duration); a reference that disagrees with the
    video segment its recommendation cites (``segments``: segment report id to
    ``(start_ms, end_ms)``, bounds equal within 100 ms). ``soft``: an unverified quote.
    """
    findings: list[ClaimFinding] = []
    for field, text in plan_fields.items():
        if field.rsplit(".", 1)[-1] in _CONTEXT_FIELDS:
            continue
        for quote in extract_quotes(text):
            finding = _quote_finding(field, text, verify_quote(quote, sources))
            if finding is not None:
                findings.append(finding)
        m = _REFERENCE_RE.match(field)
        if m:
            base = m.group(1)
            findings.extend(
                _timestamp_findings(
                    field,
                    text,
                    plan_fields.get(f"{base}.ad_variant_id"),
                    plan_fields.get(f"{base}.source_id"),
                    video_durations_ms,
                    segments,
                )
            )
    return findings
