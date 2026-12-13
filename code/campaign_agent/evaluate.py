"""Deterministic evaluation of a finished run: evidence, reasoning and decision checks per case.

Roles (ADR 0003, ADR 0005): Sonnet decides, code checks, and a Haiku judge (``evaluate_judge``)
reviews what code cannot. This module is the code half. It reads three artefacts of a run, the
output CSV, one JSONL trace per case and the usage ledger, and never needs the agent module: the
tool names the agent is expected to call are one mapping, :data:`TOOL_NAMES`, below.

Everything here is tolerant. A missing trace, an unknown tool name, a malformed event or an absent
field becomes a finding, never an exception, so one broken case cannot stop a 500-case report.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Final, Literal

from campaign_agent.allocation import AllocationResult, solve, to_cents
from campaign_agent.checker import Violation, check_plan
from campaign_agent.claims import (
    SourceText,
    extract_timestamps,
    plan_text_fields,
    verify_plan_text,
)
from campaign_agent.comparisons import ComparisonAnalysis, analyze_comparison
from campaign_agent.contract import Comparison, Plan
from campaign_agent.cutoff import CaseView, visible_at
from campaign_agent.metrics import pooled_metric
from campaign_agent.options import EngineOptions
from campaign_agent.repository import CaseData
from campaign_agent.submission import SubmissionError, options_from_wire, test_inputs_from_wire
from campaign_agent.testplan import TestInputs
from campaign_agent.writer import row_to_plan

# Role -> tool name the agent is expected to expose. The agent's tool set may change slightly;
# edit this mapping (and nothing else) when it does.
TOOL_NAMES: Final[Mapping[str, str]] = {
    "overview": "get_case_overview",
    "performance": "get_performance",
    "comparisons": "get_comparisons",
    "segments": "get_video_segments",
    "peers": "get_peer_benchmarks",
    "creative": "inspect_creative",
    "solve": "solve_allocation",
    "estimate_test": "estimate_test",
    "submit": "submit_plan",
}
_ROLE_BY_NAME: Final[Mapping[str, str]] = {name: role for role, name in TOOL_NAMES.items()}

Severity = Literal["fail", "warn", "info"]
Group = Literal["evidence", "reasoning", "decision"]
Verdict = Literal["pass", "pass_with_warnings", "fail"]
GROUPS: Final[tuple[Group, ...]] = ("evidence", "reasoning", "decision")
VERDICTS: Final[tuple[Verdict, ...]] = ("pass", "pass_with_warnings", "fail")

JUDGE_PASS_MEAN: Final = 1.5
JUDGE_FAIL_MEAN: Final = 1.0
MAX_REPAIR_ROUNDS: Final = 2
_FAR_FUTURE: Final = "9999-12-31"

VERDICT_RULE: Final = (
    "`fail`: any deterministic fail finding, a judge mean below 1.0, or a coded fallback with a "
    "hard cause. `pass_with_warnings`: no fail, and either a warn finding or a judge mean from 1.0 "
    "up to (not including) 1.5. `pass`: no fail, no warn, and a judge mean of at least 1.5 or the "
    "judge off. Stub (offline) judge scores never count."
)


@dataclass(frozen=True, slots=True)
class Finding:
    group: Group
    severity: Severity
    code: str
    message: str
    seq: tuple[int, ...] = ()
    sources: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolStep:
    seq: int
    name: str
    role: str | None
    is_error: bool
    arguments: Any
    result: str = ""


@dataclass(slots=True)
class TraceInfo:
    """What a trace says, parsed tolerantly."""

    present: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    bad_lines: int = 0
    steps: list[ToolStep] = field(default_factory=list)
    submit: ToolStep | None = None
    final: dict[str, Any] | None = None
    outcome: dict[str, Any] | None = None
    checker_rounds: int = 0
    models: tuple[str, ...] = ()

    @property
    def tool_errors(self) -> int:
        return sum(1 for s in self.steps if s.is_error)

    @property
    def repair_rounds(self) -> int:
        submit_errors = sum(1 for s in self.steps if s.role == "submit" and s.is_error)
        return max(self.checker_rounds, submit_errors)

    @property
    def fallback(self) -> bool:
        # The agent states the fallback in its ``outcome`` event (written after the loop, also
        # when the loop raised and left no ``final`` event); older traces put it in ``final``.
        return any(bool(e and e.get("fallback")) for e in (self.outcome, self.final))


@dataclass(frozen=True, slots=True)
class ExpectedAgreement:
    allocations_match: bool
    unallocated_match: bool
    metric_rows: int
    metric_rows_match: int


@dataclass(slots=True)
class CaseEvaluation:
    case_id: str
    objective: str
    findings: list[Finding] = field(default_factory=list)
    steps: list[ToolStep] = field(default_factory=list)
    options_set: dict[str, Any] = field(default_factory=dict)
    fallback: bool = False
    repair_rounds: int = 0
    tool_errors: int = 0
    allocation_matches_solver: bool | None = None
    agreement: ExpectedAgreement | None = None
    has_plan: bool = False
    # Filled by the judge step, then the verdict.
    judge: Any = None
    verdict: Verdict = "pass"
    reason: str = ""

    def findings_in(self, group: Group) -> list[Finding]:
        return [f for f in self.findings if f.group == group]


# --------------------------------------------------------------------------------------------
# Trace parsing


def load_trace(path: Path) -> TraceInfo:
    """Parse one trace file line by line; unreadable lines are counted, not fatal."""
    info = TraceInfo()
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return info
    info.present = True
    for index, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            info.bad_lines += 1
            continue
        if not isinstance(event, dict):
            info.bad_lines += 1
            continue
        if not isinstance(event.get("seq"), int) or isinstance(event.get("seq"), bool):
            event["seq"] = index
        info.events.append(event)
    return parse_events(info.events, info)


def parse_events(events: Sequence[Any], info: TraceInfo | None = None) -> TraceInfo:
    """Derive steps, the accepted submit call and the final event from raw trace events."""
    info = info or TraceInfo(present=True)
    clean: list[dict[str, Any]] = [e for e in events if isinstance(e, dict)]
    info.events = clean
    info.present = True
    info.steps = []
    info.final = None
    info.outcome = None
    info.checker_rounds = 0
    models: dict[str, None] = {}
    # A rerun of a case (--resume, --retry-fallbacks) appends to the same file. Each attempt
    # starts with a ``request`` event; only the last attempt produced the stored plan.
    starts = [i for i, e in enumerate(clean) if e.get("event") == "request"]
    first = starts[-1] if starts else 0
    for position, event in enumerate(clean[first:], start=first + 1):
        seq = event.get("seq")
        seq = seq if isinstance(seq, int) and not isinstance(seq, bool) else position
        kind = event.get("event")
        if kind == "tool_call":
            name = event.get("name")
            name = name if isinstance(name, str) else "?"
            result = event.get("result")
            info.steps.append(
                ToolStep(
                    seq=seq,
                    name=name,
                    role=_ROLE_BY_NAME.get(name),
                    is_error=bool(event.get("is_error")),
                    arguments=event.get("arguments"),
                    result=result if isinstance(result, str) else "",
                )
            )
        elif kind == "model_call":
            if isinstance(event.get("model"), str):
                models[event["model"]] = None
        elif kind == "checker":
            violations = event.get("violations")
            if isinstance(violations, list) and violations:
                info.checker_rounds += 1
        elif kind == "final":
            info.final = event
        elif kind == "outcome":
            info.outcome = event
    info.models = tuple(models)
    submits = [s for s in info.steps if s.role == "submit"]
    accepted = [s for s in submits if not s.is_error]
    info.submit = (accepted or submits)[-1] if (accepted or submits) else None
    return info


def declared_options(info: TraceInfo) -> tuple[EngineOptions, str | None]:
    """The options the agent declared: from ``submit_plan`` arguments, else the final event."""
    candidates: list[Any] = []
    if info.outcome is not None and info.outcome.get("fallback"):
        # A coded fallback is built under the options its outcome records (the defaults), not
        # under the options of the submission that was rejected before it.
        candidates.append(info.outcome.get("options"))
    if info.submit is not None and isinstance(info.submit.arguments, Mapping):
        candidates.append(info.submit.arguments.get("options"))
    if info.final is not None:
        candidates.append(info.final.get("options"))
        plan = info.final.get("plan")
        if isinstance(plan, Mapping):
            candidates.append(plan.get("options"))
    for raw in candidates:
        if raw is None:
            continue
        # The agent submits options in the strict "wire" shape (every field present, optional
        # values as zero-or-one-item lists); traces written by code may carry the plain model.
        if isinstance(raw, Mapping):
            try:
                return options_from_wire(raw), None
            except (SubmissionError, ValueError, KeyError, TypeError):
                pass
        try:
            return EngineOptions.model_validate(raw), None
        except ValueError as exc:
            return EngineOptions(), f"declared options do not validate ({str(exc)[:160]})"
    return EngineOptions(), None


def options_set(opts: EngineOptions) -> dict[str, Any]:
    """The fields that differ from the defaults: the model's judgement calls."""
    data: dict[str, Any] = opts.model_dump(mode="json", exclude_defaults=True)
    return data


def _wire_test_inputs(view: CaseView, options: Any, test: Any) -> TestInputs:
    """Test inputs in the agent's wire shape; budget and rollout come from the records."""
    opts = options if isinstance(options, EngineOptions) else options_from_wire(options or {})
    rollout = solve(view, opts).allocated_cents / 100
    return test_inputs_from_wire(
        test, budget_usd=view.request.budget_usd, rollout_allocated_usd=rollout
    )


def _test_inputs(info: TraceInfo, view: CaseView, opts: EngineOptions) -> list[TestInputs]:
    """The test inputs the agent stated: in its submission first, then in ``estimate_test`` calls.

    The agent sends both in the wire shape (``submit_plan.comparisons[].test`` and
    ``estimate_test``'s ``{"options", "test"}``); a flat ``TestInputs`` object is also accepted.
    """
    out: list[TestInputs] = []
    if info.submit is not None and isinstance(info.submit.arguments, Mapping):
        comparisons = info.submit.arguments.get("comparisons")
        for comparison in comparisons if isinstance(comparisons, list) else []:
            tests = comparison.get("test") if isinstance(comparison, Mapping) else None
            for test in tests if isinstance(tests, list) else []:
                try:
                    out.append(_wire_test_inputs(view, opts, test))
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
    for step in info.steps:
        if step.role != "estimate_test" or step.is_error or not isinstance(step.arguments, Mapping):
            continue
        args = step.arguments
        try:
            if isinstance(args.get("test"), Mapping):
                out.append(_wire_test_inputs(view, args.get("options"), args["test"]))
            else:
                out.append(TestInputs.model_validate(args))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return out


# --------------------------------------------------------------------------------------------
# Evidence group

_PEER_WORDS: Final = re.compile(r"\b(?:peers?|competitors?|competing)\b", re.IGNORECASE)
# Detail only visible by looking at the creative (copy and CTA come with get_case_overview).
_IMAGE_NOUN: Final = (
    r"(?:images?|frames?|thumbnails?|visuals?|on-screen(?:\s+text)?|screenshots?|backgrounds?|"
    r"logos?|overlays?|photos?|footage|shots?)"
)
_DESCRIBES_AFTER: Final = re.compile(
    rf"\b{_IMAGE_NOUN}\s+(?:of|showing|shows|depicts|depicting|displays|displaying|features|"
    r"featuring|contains|containing|reads|says|with|where|in\s+which|that\s+(?:shows|has))\b",
    re.IGNORECASE,
)
_DESCRIBES_BEFORE: Final = re.compile(
    r"\b(?:shows?|showing|depicts?|depicting|displays?|displaying|pictures?|picturing)\b"
    rf"[^.;:]{{0,60}}\b{_IMAGE_NOUN}\b|\b(?:the|a|an)\s+{_IMAGE_NOUN}\s*(?::|-)\s*\w",
    re.IGNORECASE,
)
_MODIFIED_IMAGE: Final = re.compile(rf"(?<![,;(])\b([\w'-]+)\s+{_IMAGE_NOUN}\b", re.IGNORECASE)
# A word before the noun that only labels or holds the image fixed, not what it shows.
_NEUTRAL_BEFORE: Final = frozenset(
    [
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "same",
        "existing",
        "current",
        "new",
        "old",
        "original",
        "unchanged",
        "single",
        "static",
        "each",
        "its",
        "their",
        "your",
        "our",
        "no",
        "or",
        "and",
        "of",
        "for",
        "to",
        "with",
        "without",
        "keep",
        "keeping",
        "keeps",
        "kept",
        "hold",
        "holding",
        "retain",
        "retaining",
        "leave",
        "leaving",
        "use",
        "using",
        "on",
        "in",
        "at",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "same-day",
        "control",
        "treatment",
        "approved",
        "supplied",
        "chosen",
        "approved",
        "rest",
        "only",
        "both",
        "either",
        "neither",
        "any",
        "all",
        "one",
        "two",
        "another",
        "other",
        "first",
        "second",
        "video",
        "ad",
        "ads",
        "cut",
    ]
)


def _describes_image(text: str) -> bool:
    """True when the text says what an image, frame or shot shows, not merely that it is kept."""
    if _DESCRIBES_AFTER.search(text) or _DESCRIBES_BEFORE.search(text):
        return True
    for m in _MODIFIED_IMAGE.finditer(text):
        word = m.group(1).lower()
        if word in _NEUTRAL_BEFORE or re.fullmatch(r"(?:ad|ab-test|scope|delivery)[_-]\d+", word):
            continue
        if word.isdigit():
            continue
        return True
    return False


def _agent_text(plan: Plan) -> dict[str, str]:
    """Text the agent wrote. Evidence details are code-assembled copies of records, so excluded."""
    return {k: v for k, v in plan_text_fields(plan).items() if not k.startswith("evidence_refs[")}


def _plan_text(plan: Plan) -> str:
    return "\n".join(_agent_text(plan).values())


def _retrieved(info: TraceInfo, role: str, before: int | None) -> list[ToolStep]:
    return [
        s
        for s in info.steps
        if s.role == role and not s.is_error and (before is None or s.seq < before)
    ]


def _evidence(
    case: CaseData,
    view: CaseView,
    plan: Plan | None,
    info: TraceInfo,
) -> list[Finding]:
    out: list[Finding] = []

    def add(
        sev: Severity, code: str, msg: str, seq: Iterable[int] = (), src: Iterable[str] = ()
    ) -> None:
        out.append(Finding("evidence", sev, code, msg, tuple(seq), tuple(src)))

    if not info.present:
        add("fail", "trace_missing", "No trace file for this case, so retrieval cannot be shown.")
        return out
    if not info.events:
        add("fail", "trace_empty", "The trace file holds no events.")
        return out
    if info.bad_lines:
        add("warn", "trace_malformed", f"{info.bad_lines} trace line(s) were not valid JSON.")
    foreign = sorted(
        {
            str(e.get("case_id"))
            for e in info.events
            if e.get("case_id") not in (None, case.request.case_id)
        }
    )
    if foreign:
        add("fail", "trace_wrong_case", f"Trace has events for other cases: {foreign[:3]}.")
    for step in info.steps:
        if step.role is None:
            add("info", "unknown_tool", f"Tool {step.name!r} is not in TOOL_NAMES.", [step.seq])
    if info.tool_errors:
        errs = [s.seq for s in info.steps if s.is_error]
        add("info", "tool_errors", f"{info.tool_errors} tool call(s) returned an error.", errs)
    rounds = info.repair_rounds
    if rounds:
        sev: Severity = "warn" if rounds > MAX_REPAIR_ROUNDS else "info"
        add(sev, "repair_rounds", f"The checker sent the plan back {rounds} time(s).")
    if info.final is None:
        add("warn", "no_final_event", "The trace has no final event.")

    before = info.submit.seq if info.submit is not None else None
    if info.submit is None and not info.fallback:
        add("warn", "no_submit", "The trace has no submit_plan call.")
    for role, code in (
        ("overview", "overview_not_retrieved"),
        ("performance", "performance_not_retrieved"),
    ):
        if not _retrieved(info, role, before):
            add(
                "fail",
                code,
                f"{TOOL_NAMES[role]} was not called successfully before the plan was submitted.",
            )
    if plan is None:
        return out
    text = _plan_text(plan)
    analyzed = [c for c in plan.comparisons if c.status == "analyzed"]
    if analyzed and not _retrieved(info, "comparisons", before):
        add(
            "fail",
            "comparison_not_retrieved",
            f"The plan analyzes {len(analyzed)} comparison(s) but {TOOL_NAMES['comparisons']} "
            "was never called.",
            src=[c.comparison_id or "" for c in analyzed],
        )
    agent_texts = list(_agent_text(plan).values())
    has_time = any(extract_timestamps(t) for t in agent_texts)
    has_image = any(_describes_image(t) for t in agent_texts)
    # Copy and CTA quotes are covered by get_case_overview; only timestamps need segments or
    # inspection, and image or frame detail needs inspection.
    has_segments = bool(_retrieved(info, "segments", before))
    has_inspection = bool(_retrieved(info, "creative", before))
    if has_time and not (has_segments or has_inspection):
        add(
            "warn",
            "creative_not_retrieved",
            f"The plan cites a video timestamp but neither {TOOL_NAMES['segments']} nor "
            f"{TOOL_NAMES['creative']} was called.",
        )
    elif has_image and not has_inspection:
        add(
            "warn",
            "creative_not_retrieved",
            f"The plan describes an image or frame detail but {TOOL_NAMES['creative']} "
            "was not called.",
        )
    peer_ids = [a.ad_id for a in case.ads if a.is_peer]
    leans_on_peer = bool(_PEER_WORDS.search(text)) or any(
        re.search(rf"\b{re.escape(p)}\b", text) for p in peer_ids
    )
    if leans_on_peer and not _retrieved(info, "peers", before):
        add(
            "warn",
            "peers_not_retrieved",
            f"The plan's text leans on a peer ad but {TOOL_NAMES['peers']} was never called.",
        )
    out.extend(_sources(case, view, plan, info))
    return out


_NOT_IN_FORCE: Final = re.compile(
    r"\bnot\s+(?:yet\s+)?(?:in\s+(?:force|effect)|binding|effective)\b"
    r"|\bafter\s+(?:the\s+)?(?:evidence\s+)?(?:cutoff|as[_ ]of)\b"
    r"|\b(?:does|do)\s+not\s+(?:constrain|bind|apply)\b",
    re.IGNORECASE,
)


def _announced_limit(
    view: CaseView, plan: Plan, where: str, limit_id: str, detail: str, seq: tuple[int, ...]
) -> Finding:
    """A cited limit that is announced but not in force: info when the citation says so."""
    lim = next(x for x in view.announced_limits if x.limit_id == limit_id)
    in_force = view.current_limit(lim.scope_id, lim.ad_id)
    announced_amount = lim.max_spend_usd
    funded_at_announced = (
        announced_amount is not None
        and (in_force is None or in_force.max_spend_usd != announced_amount)
        and any(
            a.ad_variant_id == lim.ad_id
            and a.scope.scope_id == lim.scope_id
            and abs(a.allocation_usd - announced_amount) < 0.005
            for a in plan.allocations
        )
    )
    if _NOT_IN_FORCE.search(detail) and not funded_at_announced:
        return Finding(
            "evidence",
            "info",
            "announced_limit_cited_as_not_in_force",
            f"{where} cites {limit_id}, a limit announced by {view.as_of} but not yet in effect, "
            "and its detail says it does not bind today.",
            seq,
            (limit_id,),
        )
    why = (
        "an allocation for that ad and scope equals the announced amount"
        if funded_at_announced
        else "the citation does not say it is not in force"
    )
    return Finding(
        "evidence",
        "warn",
        "limit_not_in_force",
        f"{where} cites {limit_id}, a limit reported by {view.as_of} but not yet in effect; "
        f"it must not constrain today's plan ({why}).",
        seq,
        (limit_id,),
    )


def _sources(case: CaseData, view: CaseView, plan: Plan, info: TraceInfo) -> list[Finding]:
    full = visible_at(case, _FAR_FUTURE).source_ids()
    visible = view.source_ids()
    announced = {lim.limit_id for lim in view.announced_limits}
    seq = (info.submit.seq,) if info.submit is not None else ()
    cited: list[tuple[str, str, str]] = [
        (f"evidence_refs[{i}]", r.source_id, r.detail) for i, r in enumerate(plan.evidence_refs)
    ]
    cited += [
        (f"creative_recommendations[{i}]", r.source_id, "")
        for i, r in enumerate(plan.creative_recommendations)
        if r.source_id
    ]
    cited += [
        (f"comparisons[{i}]", c.comparison_id, "")
        for i, c in enumerate(plan.comparisons)
        if c.status == "analyzed" and c.comparison_id
    ]
    out: list[Finding] = []
    for where, source_id, detail in cited:
        if source_id in visible:
            if source_id in announced:
                out.append(_announced_limit(view, plan, where, source_id, detail, seq))
        elif source_id in full:
            out.append(
                Finding(
                    "evidence",
                    "fail",
                    "after_cutoff_source",
                    f"{where} cites {source_id}, which was reported after the {view.as_of} cutoff.",
                    seq,
                    (source_id,),
                )
            )
        elif not where.startswith("comparisons["):  # unknown_comparison reports those
            out.append(
                Finding(
                    "evidence",
                    "fail",
                    "unknown_source",
                    f"{where} cites {source_id}, which is not a record of {case.request.case_id}.",
                    seq,
                    (source_id,),
                )
            )
    return out


# --------------------------------------------------------------------------------------------
# Reasoning group

_NUMBER_RE: Final = re.compile(r"(?<![\w.])(\$)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%)?(?![\w:])")
_MONTHS: Final = re.compile(
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*$", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class StatedNumber:
    text: str
    value: float
    decimals: int


def extract_numbers(text: str) -> list[StatedNumber]:
    """Dollar amounts, percentages and counts in prose; ids, dates and clock times are skipped."""
    out: list[StatedNumber] = []
    for m in _NUMBER_RE.finditer(text):
        dollar, whole, frac, pct = m.group(1), m.group(2), m.group(3) or "", m.group(4)
        before = text[: m.start()]
        if before.endswith(":") or _MONTHS.search(before):
            continue
        if not dollar and not pct and not frac and len(whole) == 4 and whole[:2] in ("19", "20"):
            continue
        out.append(
            StatedNumber(m.group(0), float(whole.replace(",", "") + frac), max(len(frac) - 1, 0))
        )
    return out


def _engine_values(analysis: ComparisonAnalysis) -> list[float]:
    per_arm: list[list[float]] = []
    for arm in analysis.arms:
        m = arm.metric
        vals = [m.spend_usd, float(len(arm.delivery_ids)), float(len(analysis.arms))]
        for optional in (
            m.qualifying_outcomes,
            m.primary_value,
            m.secondary_value,
            m.numerator,
            m.denominator,
        ):
            if optional is not None:
                vals.append(float(optional))
        per_arm.append(vals)
    flat = [v for vals in per_arm for v in vals]
    for a, b in combinations(per_arm, 2):
        for x, y in zip(a, b, strict=False):
            flat.append(abs(x - y))
            if min(x, y) > 0:
                flat.append(100 * abs(x - y) / min(x, y))
                flat.append(100 * abs(x - y) / max(x, y))
    return flat


def _number_matches(stated: StatedNumber, engine: Iterable[float]) -> bool:
    tol = 0.5 * 10**-stated.decimals + 1e-9
    return any(
        round(v, stated.decimals) == stated.value or abs(v - stated.value) <= tol for v in engine
    )


# Tokens that look like numbers but are not measurements: dates, ranges (age bands such as
# 25-34, 18+), durations and clock times.
_NOT_MEASUREMENTS: Final = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}[:.]\d{2}(?::\d{2})?\b(?=\s*(?:am|pm)\b)"
    r"|(?<![\w$.])\d+(?:\.\d+)?\s*(?:[-\u2013\u2014]|to)\s*\d+(?:\.\d+)?(?![\w%]|\.\d)"
    r"|(?<![\w$.])\d+\+"
    r"|(?<![\w$.])\d+(?:\.\d+)?\s?(?:ms|s|sec|secs|seconds?|min|mins|minutes?)\b",
    re.IGNORECASE,
)
_FRACTION: Final = re.compile(
    r"(?<![\w.])(\d+)\s*(?:/|\bof\b|\bamong\b)\s*(\d+)(?![\w.])", re.IGNORECASE
)
_ID_LIST: Final = re.compile(
    r"\b(?:deliver(?:y|ies)|reports?|ads?|scopes?|limits?|segments?)\s+"
    r"((?:\d+(?:\s*(?:,|and|&|/)\s*)?)+)",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    """Blank out dates, ranges and durations, and the digits of 'deliveries 698 and 699'."""
    text = _NOT_MEASUREMENTS.sub(" ", text)
    return _ID_LIST.sub(lambda m: m.group(0)[: m.start(1) - m.start()] + " ", text)


def _id_numbers(view: CaseView) -> frozenset[str]:
    """Digits of every record id of the case, such as ``698`` for ``delivery_698``."""
    ids = view.source_ids() | {s.scope_id for s in view.scopes}
    return frozenset(m.group(1) for i in ids if (m := re.search(r"[_-](\d+)$", i)))


def _arm_values(view: CaseView, analysis: ComparisonAnalysis, opts: EngineOptions) -> list[float]:
    """Per-delivery figures of each arm (also deliveries in ineligible scopes) and every report."""
    out: list[float] = []
    for arm in analysis.arms:
        for delivery_id in arm.delivery_ids:
            d = view.delivery(delivery_id)
            if d is None:
                continue
            m = pooled_metric(view, d.scope_id, d.ad_id, [d], opts)
            out.append(m.spend_usd)
            for optional in (
                m.qualifying_outcomes,
                m.primary_value,
                m.secondary_value,
                m.numerator,
                m.denominator,
            ):
                if optional is not None:
                    out.append(float(optional))
            # Superseded reports: every report visible at the cutoff, not only the latest.
            out += [
                float(r.count)
                for r in view.outcome_reports
                if r.delivery_id == delivery_id and r.count is not None
            ]
            for r in view.secondary_reports:
                if r.delivery_id == delivery_id:
                    out += [float(x) for x in (r.numerator, r.denominator) if x is not None]
                    if r.numerator is not None and r.denominator:
                        out.append(round(100 * r.numerator / r.denominator, 2))
    return out


def _request_values(view: CaseView) -> list[float]:
    req = view.request
    vals = [req.secondary_limit_pct, req.budget_usd, req.outcome_value_usd, req.incentive_cost_usd]
    return [float(v) for v in vals if v is not None]


def unmatched_numbers(
    finding: str,
    analysis: ComparisonAnalysis,
    view: CaseView | None = None,
    opts: EngineOptions | None = None,
) -> list[str]:
    """Measurements stated in a comparison finding that match no known value.

    Known values are the engine's pooled per-arm figures; with ``view`` also each arm's
    per-delivery figures, earlier superseded reports of those deliveries, the request's limit,
    budget and unit values, and the numbers in the question (operands of explicit arithmetic
    such as ``1/101`` or ``0 among 98``). Record ids, dates, ranges and durations are ignored.
    """
    values = _engine_values(analysis)
    ids: frozenset[str] = frozenset()
    if view is not None:
        values += _arm_values(view, analysis, opts or EngineOptions())
        values += _request_values(view)
        values += [n.value for n in extract_numbers(_clean(view.request.question))]
        ids = _id_numbers(view)
    cleaned = _clean(finding)
    for m in _FRACTION.finditer(cleaned):
        num, den = float(m.group(1)), float(m.group(2))
        if (
            den
            and _number_matches(StatedNumber(m.group(1), num, 0), values)
            and _number_matches(StatedNumber(m.group(2), den, 0), values)
        ):
            values.append(100 * num / den)
    return [
        n.text
        for n in extract_numbers(cleaned)
        if not _number_matches(n, values) and not (n.text in ids and n.text.isdigit())
    ]


_GENERIC_SECONDARY: Final = frozenset(
    {"rate", "day", "days", "seven", "thirty", "percent", "share"}
)


def _mentions_secondary(rule: str, metric: str) -> bool:
    low = rule.lower()
    words = [w for w in re.split(r"[_\W]+", metric.lower()) if w]
    keys = [w for w in words if w not in _GENERIC_SECONDARY and not w.isdigit() and len(w) > 2]
    return any(k in low for k in keys) if keys else " ".join(words) in low


def _mentions_primary(rule: str, view: CaseView) -> bool:
    low = rule.lower()
    req = view.request
    event = req.success_event.lower().replace("_", " ")
    words = {
        "cost_per_outcome": ("cost", "cpa", "cheaper", "per "),
        "net_value": ("net value", "net", "profit", "value"),
        "max_confirmed_outcomes": ("outcome", "confirmed", "volume"),
    }.get(req.objective, ())
    return event in low or any(w in low for w in words)


def _reasoning_comparisons(
    view: CaseView, plan: Plan, opts: EngineOptions, info: TraceInfo
) -> list[Finding]:
    out: list[Finding] = []
    seq = (info.submit.seq,) if info.submit is not None else ()
    for i, comp in enumerate(plan.comparisons):
        where = f"comparisons[{i}]"
        if comp.status == "analyzed":
            for field_name, value in (("varied", comp.varied), ("held_fixed", comp.held_fixed)):
                if not [v for v in value if v.strip()]:
                    out.append(
                        Finding(
                            "reasoning",
                            "fail",
                            "comparison_incomplete",
                            f"{where}: an analyzed comparison must name {field_name}.",
                            seq,
                            (comp.comparison_id or "",) if comp.comparison_id else (),
                        )
                    )
            out.extend(_analyzed(view, comp, where, opts, seq))
        else:
            out.extend(_proposed(view, comp, where, seq))
    return out


def _analyzed(
    view: CaseView, comp: Comparison, where: str, opts: EngineOptions, seq: tuple[int, ...]
) -> list[Finding]:
    if comp.comparison_id is None or not comp.finding:
        return []
    try:
        analysis = analyze_comparison(view, comp.comparison_id, opts)
    except KeyError:
        return []  # the checker reports unknown_comparison
    bad = unmatched_numbers(comp.finding, analysis, view, opts)
    if not bad:
        return []
    return [
        Finding(
            "reasoning",
            "warn",
            "comparison_number_unmatched",
            f"{where} states {bad[:6]} that match no per-arm value of {comp.comparison_id} "
            f"(arms {list(analysis.arm_ids)}).",
            seq,
            (comp.comparison_id,),
        )
    ]


def _proposed(view: CaseView, comp: Comparison, where: str, seq: tuple[int, ...]) -> list[Finding]:
    out: list[Finding] = []

    def add(sev: Severity, code: str, msg: str) -> None:
        out.append(Finding("reasoning", sev, code, f"{where}: {msg}", seq))

    if len([a for a in comp.arms if a.strip()]) < 2:
        add("fail", "comparison_incomplete", "a proposed test needs at least two arms.")
    if not [v for v in comp.varied if v.strip()]:
        add("fail", "comparison_incomplete", "no varied element is named.")
    elif len(comp.varied) > 1:
        add(
            "warn", "test_varied_many", f"{len(comp.varied)} elements vary; one cannot be credited."
        )
    if not [v for v in comp.held_fixed if v.strip()]:
        add("fail", "comparison_incomplete", "held_fixed is empty.")
    rule = (comp.decision_rule or "").strip()
    if not rule:
        add("fail", "comparison_incomplete", "there is no decision rule.")
    else:
        if not _mentions_primary(rule, view):
            add(
                "warn",
                "test_rule_primary",
                "the decision rule does not mention the primary metric.",
            )
        if not _mentions_secondary(rule, view.request.secondary_metric):
            add(
                "warn",
                "test_rule_secondary",
                f"the decision rule does not mention {view.request.secondary_metric}.",
            )
    if (comp.estimated_cost_usd is None) != (comp.fits_budget is None):
        add("warn", "test_cost_fields_partial", "estimated_cost_usd and fits_budget go together.")
    return out


def _claims(case: CaseData, view: CaseView, plan: Plan, info: TraceInfo) -> list[Finding]:
    sources: list[SourceText] = [
        SourceText(view.request.case_id, "question", view.request.question),
    ]
    if view.brief:
        sources.append(SourceText(view.request.campaign_id, "brief", view.brief))
    for ad in view.ads:
        if ad.ad_copy:
            sources.append(SourceText(ad.ad_id, "ad_copy", ad.ad_copy))
        if ad.cta:
            sources.append(SourceText(ad.ad_id, "cta", ad.cta))
    for lim in (*view.limits, *view.announced_limits):
        sources.append(SourceText(lim.limit_id, "limit_reason", lim.reason))
    for row in view.ab_tests:
        note = f"{row.assignment_method} {row.changed_element} {row.held_fixed}"
        sources.append(SourceText(row.comparison_id, "ab_test_note", note))
    for rep in view.outcome_reports:
        if rep.measurement_definition:
            sources.append(
                SourceText(rep.report_id, "measurement_definition", rep.measurement_definition)
            )
    for step in info.steps:
        if step.role == "creative" and not step.is_error and step.result:
            ad_id = ""
            if isinstance(step.arguments, Mapping):
                ad_id = str(
                    step.arguments.get("ad_id") or step.arguments.get("ad_variant_id") or ""
                )
            sources.append(SourceText(ad_id or f"step_{step.seq}", "transcript", step.result))
    segments = {s.segment_report_id: (s.segment_start_ms, s.segment_end_ms) for s in view.segments}
    seq = (info.submit.seq,) if info.submit is not None else ()
    out: list[Finding] = []
    for cf in verify_plan_text(plan_text_fields(plan), sources, segments=segments):
        if cf.severity == "hard" and ("timestamp" in cf.message or "reference" in cf.message):
            code = "timestamp_invalid"
        elif cf.severity == "hard":
            code = "quote_contradicted"
        else:
            code = "quote_unverified"
        out.append(
            Finding("reasoning", "fail" if cf.severity == "hard" else "warn", code, cf.message, seq)
        )
    return out


# --------------------------------------------------------------------------------------------
# Decision group and checker routing

_REASONING_CODES: Final = frozenset(
    {
        "metric_mismatch",
        "verdict_without_value",
        "unknown_metric_row",
        "missing_metric_row",
        "unknown_comparison",
        "unknown_arm",
        "test_available_mismatch",
        "test_fits_budget_mismatch",
        "test_cost_mismatch",
        "test_deadline_mismatch",
    }
)
_HARD_CAUSE: Final = re.compile(
    r"refus|error|exhaust|max[_ ]turns|violation|hard|invalid|timeout|time out|fail|unfundable",
    re.IGNORECASE,
)


def _covered_by_options(opts: EngineOptions, ad_id: str, scope_id: str) -> bool:
    if any(o.ad_id == ad_id and o.scope_id == scope_id for o in opts.secondary_override):
        return True
    return any(
        ln.ad_id == ad_id and ln.scope_id == scope_id
        for option in opts.fixed_options
        for ln in option.lines
    )


def _decision(
    view: CaseView,
    plan: Plan,
    opts: EngineOptions,
    info: TraceInfo,
    result: AllocationResult,
    violations: Sequence[Violation],
) -> tuple[list[Finding], list[Finding], bool]:
    """Return (reasoning findings from the checker, decision findings, solver agreement)."""
    seq = (info.submit.seq,) if info.submit is not None else ()
    reasoning: list[Finding] = []
    decision: list[Finding] = []
    rows = {r.key: r for r in result.metrics}
    flagged: set[str] = set()
    for alloc in plan.allocations:
        key = (alloc.ad_variant_id, alloc.scope.scope_id)
        row = rows.get(key)
        if row is None or alloc.allocation_usd <= 0:
            continue
        if row.secondary_status != "confirmed" or row.meets_limit is not True:
            label = f"{key[0]}/{key[1]}"
            covered = _covered_by_options(opts, *key)
            flagged.add(label)
            decision.append(
                Finding(
                    "decision",
                    "info" if covered else "fail",
                    "secondary_not_met_but_funded",
                    f"{label} is funded with the secondary {row.secondary_status} "
                    f"(meets_limit={row.meets_limit})"
                    + (", covered by a declared option." if covered else ", with no option."),
                    seq,
                    tuple(row.secondary_report_ids),
                )
            )
    for v in violations:
        if v.code == "unknown_source":
            continue  # the evidence group reports it, with the cutoff distinction
        if v.code == "unfundable" and any(v.message.startswith(f"{k} ") for k in flagged):
            continue
        sev: Severity = "fail" if v.severity == "hard" else "warn"
        group: Group = "reasoning" if v.code in _REASONING_CODES else "decision"
        finding = Finding(group, sev, v.code, v.message, seq)
        (reasoning if group == "reasoning" else decision).append(finding)
    solver = {(ln.ad_id, ln.scope_id): ln.amount_cents for ln in result.lines}
    actual: dict[tuple[str, str], int] = defaultdict(int)
    for a in plan.allocations:
        actual[(a.ad_variant_id, a.scope.scope_id)] += to_cents(a.allocation_usd)
    matches = dict(actual) == solver
    changed = options_set(opts)
    if changed:
        decision.append(
            Finding(
                "decision",
                "info",
                "options_declared",
                f"Options set by the agent: {', '.join(sorted(changed))}.",
                seq,
            )
        )
    return reasoning, decision, matches


def _fallback_finding(info: TraceInfo) -> Finding | None:
    if not info.fallback:
        return None
    outcome = info.outcome if info.outcome is not None and info.outcome.get("fallback") else None
    stated = outcome if outcome is not None else (info.final or {})
    reason = str(stated.get("cause") or stated.get("reason") or "")
    hard = bool(_HARD_CAUSE.search(reason)) or info.checker_rounds > 0
    position = stated.get("seq")
    seq = (position if isinstance(position, int) and not isinstance(position, bool) else 0,)
    return Finding(
        "decision",
        "fail" if hard else "warn",
        "coded_fallback",
        f"Code emitted the engine's default plan instead of the agent's"
        f"{': ' + reason[:160] if reason else ''}.",
        seq,
    )


# --------------------------------------------------------------------------------------------
# Worked-answer agreement


def _same(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= 0.005


def compare_expected(plan: Plan, expected: Plan) -> ExpectedAgreement:
    """Allocations, unallocated and metric rows against a worked answer (own small comparison)."""
    got = {
        (a.ad_variant_id, a.scope.scope_id): to_cents(a.allocation_usd) for a in plan.allocations
    }
    want = {
        (a.ad_variant_id, a.scope.scope_id): to_cents(a.allocation_usd)
        for a in expected.allocations
    }
    rows = {
        (m.ad_variant_id, m.scope.scope_id if m.scope else None): m for m in plan.decision_metrics
    }
    matched = 0
    for m in expected.decision_metrics:
        g = rows.get((m.ad_variant_id, m.scope.scope_id if m.scope else None))
        if g is None:
            continue
        if (
            g.primary.status == m.primary.status
            and _same(g.primary.value, m.primary.value)
            and g.secondary.status == m.secondary.status
            and _same(g.secondary.value, m.secondary.value)
            and g.secondary.meets_limit == m.secondary.meets_limit
        ):
            matched += 1
    return ExpectedAgreement(
        allocations_match=got == want,
        unallocated_match=to_cents(plan.unallocated_budget_usd)
        == to_cents(expected.unallocated_budget_usd),
        metric_rows=len(expected.decision_metrics),
        metric_rows_match=matched,
    )


# --------------------------------------------------------------------------------------------
# One case


@dataclass(slots=True)
class CaseArtifacts:
    """What the judge packet needs besides the evaluation itself."""

    view: CaseView | None = None
    plan: Plan | None = None
    result: AllocationResult | None = None
    options: EngineOptions = field(default_factory=EngineOptions)
    trace: TraceInfo = field(default_factory=TraceInfo)


def evaluate_case(
    case: CaseData,
    plan: Plan | None,
    trace: TraceInfo | None,
    *,
    plan_error: str | None = None,
    expected: Plan | None = None,
) -> tuple[CaseEvaluation, CaseArtifacts]:
    """Deterministic checks for one case. Never raises."""
    info = trace if trace is not None else TraceInfo()
    ev = CaseEvaluation(case_id=case.request.case_id, objective=case.request.objective)
    ev.steps = list(info.steps)
    ev.fallback = info.fallback
    ev.repair_rounds = info.repair_rounds
    ev.tool_errors = info.tool_errors
    ev.has_plan = plan is not None
    art = CaseArtifacts(plan=plan, trace=info)

    def guarded(group: Group, name: str, fn: Any) -> Any:
        try:
            return fn()
        except Exception as exc:
            ev.findings.append(
                Finding(
                    group, "fail", "check_crashed", f"{name} raised {type(exc).__name__}: {exc}"
                )
            )
            return None

    view = visible_at(case)
    art.view = view
    opts, opt_problem = declared_options(info)
    art.options = opts
    ev.options_set = options_set(opts)
    if opt_problem:
        ev.findings.append(Finding("decision", "warn", "options_invalid", opt_problem))
    found = guarded("evidence", "evidence checks", lambda: _evidence(case, view, plan, info))
    ev.findings.extend(found or [])
    if plan is None:
        ev.findings.append(
            Finding(
                "decision",
                "fail",
                "plan_missing" if plan_error is None else "plan_unparseable",
                plan_error or "There is no output row for this case.",
            )
        )
        fb = _fallback_finding(info)
        if fb:
            ev.findings.append(fb)
        return ev, art
    if plan.case_id != case.request.case_id:
        ev.findings.append(Finding("decision", "fail", "wrong_case", "Plan is for another case."))
        return ev, art

    def run_checker() -> tuple[AllocationResult, list[Violation]]:
        tests = _test_inputs(info, view, opts)
        return solve(view, opts), check_plan(view, plan, opts, test_inputs=tests)

    solved = guarded("decision", "checker", run_checker)
    if solved is not None:
        result, violations = solved
        art.result = result
        reasoning, decision, matches = _decision(view, plan, opts, info, result, violations)
        ev.allocation_matches_solver = matches
        ev.findings.extend(reasoning)
        ev.findings.extend(decision)
    comps = guarded(
        "reasoning", "comparison checks", lambda: _reasoning_comparisons(view, plan, opts, info)
    )
    ev.findings.extend(comps or [])
    claims = guarded("reasoning", "claim checks", lambda: _claims(case, view, plan, info))
    ev.findings.extend(claims or [])
    fb = _fallback_finding(info)
    if fb:
        ev.findings.append(fb)
    if expected is not None:
        ev.agreement = guarded(
            "decision", "expected comparison", lambda: compare_expected(plan, expected)
        )
        if ev.agreement and not (
            ev.agreement.allocations_match
            and ev.agreement.unallocated_match
            and ev.agreement.metric_rows_match == ev.agreement.metric_rows
        ):
            ev.findings.append(
                Finding(
                    "decision",
                    "info",
                    "differs_from_worked_answer",
                    "Differs from the worked answer.",
                )
            )
    return ev, art


# --------------------------------------------------------------------------------------------
# Verdict


def judge_mean(scores: Mapping[str, int | None]) -> float | None:
    """Mean of the applicable (non-n/a) rubric scores, or None if none apply."""
    values = [s for s in scores.values() if s is not None]
    return sum(values) / len(values) if values else None


def decide_verdict(findings: Sequence[Finding], mean: float | None) -> tuple[Verdict, str]:
    """The verdict rule (:data:`VERDICT_RULE`); ``mean`` is None when the judge does not count."""
    fails = [f for f in findings if f.severity == "fail"]
    warns = [f for f in findings if f.severity == "warn"]
    if fails:
        codes = ", ".join(dict.fromkeys(f.code for f in fails))
        return "fail", f"{len(fails)} fail finding(s): {codes}."
    if mean is not None and mean < JUDGE_FAIL_MEAN:
        return "fail", f"judge mean {mean:.2f} is below {JUDGE_FAIL_MEAN}."
    low_judge = mean is not None and mean < JUDGE_PASS_MEAN
    if warns or low_judge:
        parts = []
        if warns:
            parts.append(f"{len(warns)} warn(s): {', '.join(dict.fromkeys(f.code for f in warns))}")
        if low_judge and mean is not None:
            parts.append(f"judge mean {mean:.2f}")
        return "pass_with_warnings", "; ".join(parts) + "."
    return "pass", "no fail or warn findings" + (
        f", judge mean {mean:.2f}." if mean is not None else "."
    )


# --------------------------------------------------------------------------------------------
# Reading a run


def read_request_ids(requests_csv: Path) -> list[str]:
    with Path(requests_csv).open(encoding="utf-8", newline="") as handle:
        return [row["case_id"] for row in csv.DictReader(handle) if row.get("case_id")]


def read_plans(path: Path) -> tuple[dict[str, Plan], dict[str, str]]:
    """Plans by case id, and a parse error per case id that could not be parsed."""
    plans: dict[str, Plan] = {}
    errors: dict[str, str] = {}
    try:
        text = Path(path).read_bytes().decode("utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"cannot read output file {path}: {exc}") from exc
    for row in csv.DictReader(io.StringIO(text, newline="")):
        case_id = row.get("case_id") or ""
        try:
            plans[case_id] = row_to_plan(row)
        except (ValueError, KeyError, TypeError) as exc:
            errors[case_id] = f"output row does not parse: {str(exc)[:200]}"
    return plans, errors
