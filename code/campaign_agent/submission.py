"""What the model sends: engine options and plan text, never numbers (ADR 0004).

The same ``options`` object is accepted by ``solve_allocation``, ``estimate_test`` and the
terminal ``submit_plan`` tool. Code turns a submission into a plan: it runs the solver with the
options, builds the decision metrics and evidence refs, fills comparison arms from the records
and computes test feasibility. The model supplies judgement (options with reasons) and text.

The schemas are written for strict tool use: every object lists all of its properties as
required and sets ``additionalProperties: false``; there are no unions, numeric or length
constraints. An optional value is a list with zero or one element, and an optional string is
``""``. Range checks happen here, in code, and come back to the model as findings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final

from pydantic import ValidationError

from campaign_agent.allocation import AllocationResult, from_cents, solve
from campaign_agent.contract import Plan
from campaign_agent.cutoff import CaseView
from campaign_agent.evidence import build_plan
from campaign_agent.options import EngineOptions
from campaign_agent.testplan import TestEstimate, TestInputs, estimate_test

# --------------------------------------------------------------------------------------------
# Schema helpers


def _obj(properties: dict[str, Any], description: str | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    if description:
        schema["description"] = description
    return schema


def _arr(items: dict[str, Any], description: str) -> dict[str, Any]:
    return {"type": "array", "items": items, "description": description}


def _str(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _num(description: str) -> dict[str, Any]:
    return {"type": "number", "description": description}


def _int(description: str) -> dict[str, Any]:
    return {"type": "integer", "description": description}


_STRINGS: Final = {"type": "array", "items": {"type": "string"}}

# --------------------------------------------------------------------------------------------
# Engine options

OPTIONS_SCHEMA: Final[dict[str, Any]] = _obj(
    {
        "mode": {
            "type": "string",
            "enum": ["greedy", "single_block", "full_budget_alternative"],
            "description": (
                "greedy (default): fund passing ads by efficiency up to every cap. single_block: "
                "the request says only one complete block/package can be booked and the ad "
                "limits price each block; the solver books the one with the most projected "
                "outcomes. full_budget_alternative: each ad's limit is a reservation that is an "
                "alternative use of the whole budget; the solver books the one with the best "
                "positive projected net value, or nothing."
            ),
        },
        "shared_cap": _arr(
            _obj(
                {
                    "cap_usd": _num("The cap in USD."),
                    "ad_ids": {
                        **_STRINGS,
                        "description": "Ads the cap covers; [] means every ad.",
                    },
                }
            ),
            "Zero or one element. Use when the request states one spending cap shared by "
            "several ads or the whole plan (for example a published combined cap). If several "
            "dated caps are stated, use the latest one dated on or before the cutoff.",
        ),
        "per_ad_value_usd": _arr(
            _obj({"ad_id": _str("Ad id."), "value_usd": _num("Value per qualifying outcome.")}),
            "Use when the request or a limit reason gives a different value (contribution) per "
            "qualifying outcome for specific ads. Replaces the request's outcome value for those "
            "ads; the incentive cost is still deducted.",
        ),
        "min_confirmed_outcomes": _int(
            "0 means no minimum. Use when the request requires at least N confirmed qualifying "
            "outcomes before an option can be funded."
        ),
        "exclude": _arr(
            _obj(
                {
                    "ad_id": _str("Ad id."),
                    "scope_id": _str('Scope id, or "" for every scope.'),
                    "reason": _str("The evidence: limit reason, creative detail, second gate."),
                }
            ),
            "Withhold money from an ad (or an ad in one scope) that passes the metrics but "
            "fails a requirement stated in the request or a limit reason: a creative "
            "requirement you verified with inspect_creative, a second gate such as a zero "
            "tolerance on another count, or a signed placement note.",
        ),
        "force_only": _arr(
            _obj({"ad_id": _str("Ad id."), "scope_id": _str('Scope id, or "" for every scope.')}),
            "If non-empty, only these ads (or ad/scope pairs) may receive money. Use when the "
            "request or a placement note says only a specific creative may run, typically "
            "after a solver tie that the creative decides. Prefer exclude when you can name "
            "what fails.",
        ),
        "secondary_override": _arr(
            _obj(
                {
                    "ad_id": _str("Ad id."),
                    "scope_id": _str("Scope id."),
                    "numerator": _int("Count for the secondary rate's numerator."),
                    "denominator": _int("Count for the denominator; must be positive."),
                    "reason": _str("Where the counts come from."),
                }
            ),
            "Use only when the request supplies an adjudication or bound for a pending "
            "secondary result (for example a stated worst case: settled failures plus all "
            "unresolved items over the full denominator). The decision-metric row still "
            "reports the recorded pending status; only eligibility uses these counts.",
        ),
        "per_scope_secondary_limit": _arr(
            _obj({"scope_id": _str("Scope id."), "limit_pct": _num("Limit in percent.")}),
            "A stricter secondary limit for one market stated in the request, applied with the "
            "request's operator on top of the client's own limit.",
        ),
        "fixed_options": _arr(
            _obj(
                {
                    "name": _str("Short name of the booking option."),
                    "lines": _arr(
                        _obj(
                            {
                                "ad_id": _str("Ad id."),
                                "scope_id": _str("Scope id."),
                                "amount_usd": _num("Price of this line."),
                                "projected_outcomes": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "description": "Zero or one value stated by the request.",
                                },
                                "projected_secondary_numerator": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "description": "Zero or one value stated by the request.",
                                },
                                "projected_secondary_denominator": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "description": "Zero or one value stated by the request.",
                                },
                            }
                        ),
                        "Lines bought together.",
                    ),
                }
            ),
            "Use when the request lists fixed booking options (bundles bought whole or not at "
            "all). One option per allowed combination; the solver picks the feasible option "
            "with the most projected outcomes. Leave [] otherwise.",
        ),
        "exclude_report_ids": {
            **_STRINGS,
            "description": "Outcome or secondary report ids that must not count, when the "
            "request says a different record governs.",
        },
        "exclude_definition_prefixes": {
            **_STRINGS,
            "description": "Outcome rows whose measurement_definition starts with one of these "
            "prefixes do not count (for example an operational export when the request says "
            "a signed reconciliation governs).",
        },
    },
    "Engine options. Every field at its empty value reproduces the default rules.",
)


def strip_descriptions(schema: Any) -> Any:
    """A copy of ``schema`` without descriptions (for tools that repeat a documented object)."""
    if isinstance(schema, dict):
        return {k: strip_descriptions(v) for k, v in schema.items() if k != "description"}
    if isinstance(schema, list):
        return [strip_descriptions(v) for v in schema]
    return schema


OPTIONS_SCHEMA_BRIEF: Final[dict[str, Any]] = {
    **strip_descriptions(OPTIONS_SCHEMA),
    "description": "The same options object as submit_plan.options; its fields are documented "
    "there.",
}

DEFAULT_OPTIONS: Final[dict[str, Any]] = {
    "mode": "greedy",
    "shared_cap": [],
    "per_ad_value_usd": [],
    "min_confirmed_outcomes": 0,
    "exclude": [],
    "force_only": [],
    "secondary_override": [],
    "per_scope_secondary_limit": [],
    "fixed_options": [],
    "exclude_report_ids": [],
    "exclude_definition_prefixes": [],
}

# --------------------------------------------------------------------------------------------
# Test feasibility inputs

TEST_SCHEMA: Final[dict[str, Any]] = _obj(
    {
        "arms": _int("Number of arms, usually 2."),
        "media_per_arm_usd": _num("Media price per arm stated by the request (0 if none)."),
        "one_time_fees_usd": _num("One-time fees stated by the request (0 if none)."),
        "total_price_usd": {
            "type": "array",
            "items": {"type": "number"},
            "description": "Zero or one value: an all-in quoted price that replaces "
            "arms x media + fees.",
        },
        "timing": _arr(
            _obj(
                {
                    "start_date": {"type": "string", "format": "date"},
                    "needed_per_arm": _int("Qualifying results needed per arm."),
                    "assignable_per_arm_per_day": _int("People assignable per arm per day."),
                    "review_days": _int("Days of review or reporting after delivery."),
                    "result_due": {
                        "type": "string",
                        "format": "date",
                        "description": "Date the result must be usable by.",
                    },
                    "available_per_arm": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Zero or one value: people available per arm, if stated.",
                    },
                }
            ),
            "Zero or one element; only when the request gives a date the result is needed by.",
        ),
    },
    "Test prices and timing exactly as stated in the request or a limit reason. Code computes "
    "estimated_cost_usd, available_for_test_usd (budget minus the rollout), fits_budget and "
    "fits_deadline.",
)

# --------------------------------------------------------------------------------------------
# Terminal tool

SUBMIT_TOOL_NAME: Final[str] = "submit_plan"

SUBMIT_DESCRIPTION: Final[str] = (
    "Submit the final plan. Call it once, when you are done. You supply judgement and text; "
    "code computes allocations, unallocated budget, decision metrics, test cost and "
    "feasibility, comparison arm ids and the standard evidence refs from your options, then "
    "checks the plan. If the checker finds problems you get them back as an error: fix them "
    "and submit the complete plan again. A finding marked [soft] can be accepted by "
    "resubmitting with a rationale that addresses it."
)

SUBMIT_SCHEMA: Final[dict[str, Any]] = _obj(
    {
        "options": OPTIONS_SCHEMA,
        "rationale": _str(
            "2 to 4 plain sentences: what is funded and why against the objective, the "
            "secondary limit and the budget; what is left unallocated and why; what would "
            "change the plan."
        ),
        "creative_recommendations": _arr(
            _obj(
                {
                    "ad_variant_id": _str('Ad id, or "" for a new creative with no base ad.'),
                    "element": _str("The part to keep, edit or make: opening, copy line, CTA."),
                    "proposed_change": _str("What to do, concretely."),
                    "reference": _str(
                        'Exact timestamp window (mm:ss\u2013mm:ss), image detail or copy line; "" '
                        "if none."
                    ),
                    "reason": _str('Why, from the evidence; "" if obvious.'),
                    "source_id": _str('Record behind it: segment id, ad id, test id; "" if none.'),
                }
            ),
            "Only when the request asks about a creative, edit, copy, timestamp or brief, or "
            "when a creative detail decides the allocation.",
        ),
        "comparisons": _arr(
            _obj(
                {
                    "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                    "comparison_id": _str('Recorded test id for analyzed; "" for proposed.'),
                    "arms": {
                        **_STRINGS,
                        "description": "Proposed: short arm names. Analyzed: [] (code fills "
                        "the recorded arm ids).",
                    },
                    "varied": {**_STRINGS, "description": "What differs between arms."},
                    "held_fixed": {**_STRINGS, "description": "What stays the same."},
                    "finding": _str(
                        "Analyzed: each arm's primary and secondary result, whether the change "
                        'was isolated, what it supports. Proposed: "".'
                    ),
                    "decision_rule": _str(
                        "Proposed: the primary and secondary result that would make you "
                        'switch. Analyzed: "".'
                    ),
                    "test": _arr(
                        TEST_SCHEMA,
                        "Proposed only: zero or one element, when the request gives test "
                        "prices or a result date.",
                    ),
                }
            ),
            "Completed tests you relied on (analyzed) and tests you propose (proposed).",
        ),
        "extra_evidence_refs": _arr(
            _obj({"source_id": _str("A record id."), "detail": _str("The claim it supports.")}),
            "Records beyond the automatic ones (case, eligible scopes, metric reports, limits, "
            "funded deliveries): trap deliveries you rejected, ads, test ids, segment ids, "
            "peer records.",
        ),
        "include_secondary_counts": {
            "type": "boolean",
            "description": "Add numerator and denominator to each secondary metric; set true "
            "when the request is about room against the secondary limit.",
        },
    }
)

# --------------------------------------------------------------------------------------------
# Strict-mode lint (used by tests; documents the limits we design to)

_UNSUPPORTED: Final = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "maxItems",
        "uniqueItems",
        "anyOf",
        "oneOf",
        "allOf",
        "$ref",
    }
)


def strict_schema_problems(schema: Mapping[str, Any], path: str = "$") -> list[str]:
    """Problems that would make ``schema`` unsafe for strict tool use (empty = fine)."""
    problems = [f"{path}: uses {k}" for k in schema if k in _UNSUPPORTED]
    if isinstance(schema.get("type"), list):
        problems.append(f"{path}: union type")
    if schema.get("type") == "object":
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is not False:
            problems.append(f"{path}: additionalProperties must be false")
        if sorted(schema.get("required", [])) != sorted(props):
            problems.append(f"{path}: every property must be required")
        for name, sub in props.items():
            problems += strict_schema_problems(sub, f"{path}.{name}")
    if schema.get("type") == "array" and "items" in schema:
        problems += strict_schema_problems(schema["items"], f"{path}[]")
    return problems


# --------------------------------------------------------------------------------------------
# Conversion


class SubmissionError(ValueError):
    """The model's options or test inputs are out of range; message says what to fix."""


def _one(values: Sequence[Any], where: str) -> Any | None:
    if len(values) > 1:
        raise SubmissionError(f"{where} takes zero or one value, got {len(values)}")
    return values[0] if values else None


def _scope(value: str) -> str | None:
    return value or None


def options_from_wire(wire: Mapping[str, Any]) -> EngineOptions:
    """Turn the wire object into ``EngineOptions``; raise ``SubmissionError`` on bad values."""
    shared = _one(wire.get("shared_cap", []), "options.shared_cap")
    data: dict[str, Any] = {
        "mode": wire.get("mode", "greedy"),
        "exclude_report_ids": list(wire.get("exclude_report_ids", [])),
        "exclude_definition_prefixes": list(wire.get("exclude_definition_prefixes", [])),
        "per_ad_value_usd": {p["ad_id"]: p["value_usd"] for p in wire.get("per_ad_value_usd", [])},
        "shared_cap_usd": None if shared is None else shared["cap_usd"],
        "shared_cap_ad_ids": [] if shared is None else list(shared["ad_ids"]),
        "min_confirmed_outcomes": wire.get("min_confirmed_outcomes") or None,
        "exclude": [
            {"ad_id": e["ad_id"], "scope_id": _scope(e["scope_id"]), "reason": e["reason"]}
            for e in wire.get("exclude", [])
        ],
        "force_only": [
            {"ad_id": t["ad_id"], "scope_id": _scope(t["scope_id"])}
            for t in wire.get("force_only", [])
        ],
        "secondary_override": list(wire.get("secondary_override", [])),
        "per_scope_secondary_limit": {
            p["scope_id"]: p["limit_pct"] for p in wire.get("per_scope_secondary_limit", [])
        },
        "fixed_options": [
            {
                "name": o["name"],
                "lines": [
                    {
                        "ad_id": ln["ad_id"],
                        "scope_id": ln["scope_id"],
                        "amount_usd": ln["amount_usd"],
                        **{
                            key: _one(ln.get(key, []), f"fixed_options.lines.{key}")
                            for key in (
                                "projected_outcomes",
                                "projected_secondary_numerator",
                                "projected_secondary_denominator",
                            )
                        },
                    }
                    for ln in o["lines"]
                ],
            }
            for o in wire.get("fixed_options", [])
        ],
    }
    try:
        return EngineOptions.model_validate(data)
    except ValidationError as exc:
        raise SubmissionError(_pydantic_message("options", exc)) from None


def options_to_wire(options: EngineOptions) -> dict[str, Any]:
    """Inverse of :func:`options_from_wire` (used by the offline policy and tests)."""
    return {
        "mode": options.mode,
        "shared_cap": (
            []
            if options.shared_cap_usd is None
            else [{"cap_usd": options.shared_cap_usd, "ad_ids": list(options.shared_cap_ad_ids)}]
        ),
        "per_ad_value_usd": [
            {"ad_id": k, "value_usd": v} for k, v in options.per_ad_value_usd.items()
        ],
        "min_confirmed_outcomes": options.min_confirmed_outcomes or 0,
        "exclude": [
            {"ad_id": e.ad_id, "scope_id": e.scope_id or "", "reason": e.reason}
            for e in options.exclude
        ],
        "force_only": [
            {"ad_id": t.ad_id, "scope_id": t.scope_id or ""} for t in options.force_only
        ],
        "secondary_override": [s.model_dump() for s in options.secondary_override],
        "per_scope_secondary_limit": [
            {"scope_id": k, "limit_pct": v} for k, v in options.per_scope_secondary_limit.items()
        ],
        "fixed_options": [
            {
                "name": o.name,
                "lines": [
                    {
                        "ad_id": ln.ad_id,
                        "scope_id": ln.scope_id,
                        "amount_usd": ln.amount_usd,
                        "projected_outcomes": _opt_list(ln.projected_outcomes),
                        "projected_secondary_numerator": _opt_list(
                            ln.projected_secondary_numerator
                        ),
                        "projected_secondary_denominator": _opt_list(
                            ln.projected_secondary_denominator
                        ),
                    }
                    for ln in o.lines
                ],
            }
            for o in options.fixed_options
        ],
        "exclude_report_ids": list(options.exclude_report_ids),
        "exclude_definition_prefixes": list(options.exclude_definition_prefixes),
    }


def _opt_list(value: float | None) -> list[float]:
    return [] if value is None else [value]


def _pydantic_message(prefix: str, exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:6]:
        loc = ".".join(str(p) for p in err["loc"])
        parts.append(f"{prefix}.{loc}: {err['msg']}")
    return "; ".join(parts)


def _date(value: str, where: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise SubmissionError(f"{where} must be a date like 2026-01-31, got {value!r}") from None


def test_inputs_from_wire(
    wire: Mapping[str, Any], *, budget_usd: float, rollout_allocated_usd: float
) -> TestInputs:
    """Build ``TestInputs``; the budget and rollout always come from code, never the model."""
    timing = _one(wire.get("timing", []), "test.timing")
    data: dict[str, Any] = {
        "budget_usd": budget_usd,
        "rollout_allocated_usd": rollout_allocated_usd,
        "arms": wire.get("arms", 2),
        "media_per_arm_usd": wire.get("media_per_arm_usd", 0),
        "one_time_fees_usd": wire.get("one_time_fees_usd", 0),
        "total_price_usd": _one(wire.get("total_price_usd", []), "test.total_price_usd"),
    }
    if timing is not None:
        data |= {
            "start_date": _date(timing["start_date"], "test.timing.start_date"),
            "needed_per_arm": timing["needed_per_arm"],
            "assignable_per_arm_per_day": timing["assignable_per_arm_per_day"] or None,
            "review_days": timing["review_days"],
            "result_due": _date(timing["result_due"], "test.timing.result_due"),
            "available_per_arm": _one(
                timing.get("available_per_arm", []), "test.timing.available_per_arm"
            ),
        }
    try:
        return TestInputs.model_validate(data)
    except ValidationError as exc:
        raise SubmissionError(_pydantic_message("test", exc)) from None


test_inputs_from_wire.__test__ = False  # type: ignore[attr-defined]


def estimate_json(estimate: TestEstimate) -> dict[str, Any]:
    out: dict[str, Any] = {
        "estimated_cost_usd": estimate.estimated_cost_usd,
        "available_for_test_usd": estimate.available_for_test_usd,
        "fits_budget": estimate.fits_budget,
    }
    if estimate.fits_deadline is not None:
        out["fits_deadline"] = estimate.fits_deadline
    return out


# --------------------------------------------------------------------------------------------
# Assembly


@dataclass(frozen=True)
class Assembled:
    """A submission turned into a plan, with everything the checker needs."""

    plan: Plan
    options: EngineOptions
    result: AllocationResult
    tests: tuple[TestInputs, ...] = field(default_factory=tuple)


def _comparison(
    view: CaseView, wire: Mapping[str, Any], rollout_usd: float
) -> tuple[dict[str, Any], TestInputs | None]:
    status = wire["status"]
    varied, held = list(wire.get("varied", [])), list(wire.get("held_fixed", []))
    if status == "analyzed":
        cid = wire.get("comparison_id", "")
        if not cid:
            raise SubmissionError("an analyzed comparison needs its recorded comparison_id")
        if not varied or not held:
            raise SubmissionError(
                f"analyzed comparison {cid}: fill `varied` (what the test changed) and "
                "`held_fixed` (what it kept the same) as short phrases taken from the test's "
                "changed_element and held_fixed notes in get_comparisons"
            )
        if not str(wire.get("finding", "")).strip():
            raise SubmissionError(f"analyzed comparison {cid}: `finding` is empty")
        arms = sorted({r.arm_id for r in view.ab_tests if r.comparison_id == cid})
        out = {
            "status": "analyzed",
            "comparison_id": cid,
            "arms": arms or list(wire.get("arms", [])),
            "varied": varied,
            "held_fixed": held,
        }
        if wire.get("finding"):
            out["finding"] = wire["finding"]
        return out, None
    if wire.get("comparison_id"):
        raise SubmissionError('a proposed comparison must have comparison_id ""')
    if len(wire.get("arms", [])) < 2 or not varied or not held:
        raise SubmissionError(
            "a proposed comparison needs two named arms, `varied` (the one element that "
            "changes) and `held_fixed` (what stays the same)"
        )
    if not str(wire.get("decision_rule", "")).strip():
        raise SubmissionError("a proposed comparison needs a `decision_rule`")
    out = {
        "status": "proposed",
        "comparison_id": None,
        "arms": list(wire.get("arms", [])),
        "varied": varied,
        "held_fixed": held,
    }
    if wire.get("decision_rule"):
        out["decision_rule"] = wire["decision_rule"]
    test_wire = _one(wire.get("test", []), "comparisons.test")
    if test_wire is None:
        return out, None
    inputs = test_inputs_from_wire(
        test_wire, budget_usd=view.request.budget_usd, rollout_allocated_usd=rollout_usd
    )
    out |= estimate_json(estimate_test(inputs))
    return out, inputs


def _creative(wire: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ad_variant_id": wire.get("ad_variant_id") or None,
        "element": wire["element"],
        "proposed_change": wire["proposed_change"],
    }
    for key in ("reference", "reason", "source_id"):
        if wire.get(key):
            out[key] = wire[key]
    return out


def assemble(view: CaseView, submission: Mapping[str, Any]) -> Assembled:
    """Build the plan code-side. Raises ``SubmissionError`` with a fixable message."""
    options = options_from_wire(submission.get("options", DEFAULT_OPTIONS))
    result = solve(view, options)
    rollout = from_cents(result.allocated_cents)
    comparisons: list[dict[str, Any]] = []
    tests: list[TestInputs] = []
    for wire in submission.get("comparisons", []):
        comparison, inputs = _comparison(view, wire, rollout)
        comparisons.append(comparison)
        if inputs is not None:
            tests.append(inputs)
    try:
        plan = build_plan(
            view,
            result,
            rationale=str(submission.get("rationale", "")).strip(),
            creative_recommendations=[
                _creative(c) for c in submission.get("creative_recommendations", [])
            ],
            comparisons=comparisons,
            extra_evidence_refs=[
                {"source_id": r["source_id"], "detail": r["detail"]}
                for r in submission.get("extra_evidence_refs", [])
            ],
            include_secondary_counts=bool(submission.get("include_secondary_counts", False)),
        )
    except ValidationError as exc:
        raise SubmissionError(_pydantic_message("plan", exc)) from None
    return Assembled(plan=plan, options=options, result=result, tests=tuple(tests))
