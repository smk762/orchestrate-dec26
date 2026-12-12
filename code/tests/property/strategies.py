"""Hypothesis strategies that only ever produce contract-valid plans."""

from __future__ import annotations

from typing import Any

from hypothesis import strategies as st

from campaign_agent.contract import METRIC_STATUSES, Plan

# Control characters are excluded from names; rationale adds CR/LF back on purpose.
_text = st.text(alphabet=st.characters(blacklist_categories=("Cs", "Cc")), max_size=20)
_ids = st.from_regex(r"[a-z]{2,6}_[0-9]{1,3}", fullmatch=True)
_usd = st.floats(min_value=0, max_value=1e9, allow_nan=False, allow_infinity=False)
_number = st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False)
_rationale = st.text(
    alphabet=st.one_of(st.characters(blacklist_categories=("Cs", "Cc")), st.sampled_from("\r\n")),
    max_size=40,
)
_scope = st.fixed_dictionaries({"scope_id": _ids})


def _maybe(strategy: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    return st.one_of(st.none(), strategy)


@st.composite
def _optional_keys(
    draw: st.DrawFn, required: dict[str, Any], optional: dict[str, Any]
) -> dict[str, Any]:
    """Required keys always, each optional key present or absent."""
    out = dict(required)
    for key, strategy in optional.items():
        if draw(st.booleans()):
            out[key] = draw(strategy)
    return out


@st.composite
def _metric(draw: st.DrawFn, secondary: bool) -> dict[str, Any]:
    status = draw(st.sampled_from(METRIC_STATUSES))
    value = None if status in ("pending", "unavailable") else draw(_maybe(_number))
    out: dict[str, Any] = {
        "name": draw(_text),
        "value": value,
        "unit": draw(_text),
        "status": status,
    }
    if secondary:
        out |= {
            "operator": draw(st.sampled_from(["<=", "<", ">=", ">"])),
            "limit": draw(_maybe(_number)),
            "meets_limit": None if value is None else draw(st.sampled_from([True, False, None])),
        }
    return out


@st.composite
def _decision_metric(draw: st.DrawFn) -> dict[str, Any]:
    base = {"primary": draw(_metric(False)), "secondary": draw(_metric(True))}
    extras = draw(
        _optional_keys(
            {},
            {"ad_variant_id": _maybe(_ids), "scope": _scope, "spend_usd": _usd},
        )
    )
    return base | extras


@st.composite
def _comparison(draw: st.DrawFn) -> dict[str, Any]:
    status = draw(st.sampled_from(["analyzed", "proposed"]))
    lists = st.lists(_text, max_size=3)
    required = {
        "status": status,
        "comparison_id": draw(_ids) if status == "analyzed" else None,
        "arms": draw(lists),
        "varied": draw(lists),
        "held_fixed": draw(lists),
    }
    optional = {
        "finding": _text,
        "decision_rule": _text,
        "estimated_cost_usd": _usd,
        "available_for_test_usd": _number,
        "fits_budget": _maybe(st.booleans()),
        "fits_deadline": _maybe(st.booleans()),
    }
    return draw(_optional_keys(required, optional))


_allocation = st.fixed_dictionaries(
    {"ad_variant_id": _ids, "scope": _scope, "allocation_usd": _usd}
)
_creative = _optional_keys(
    {},
    {"reference": _maybe(_text), "reason": _text, "source_id": _ids},
).flatmap(
    lambda extra: st.fixed_dictionaries(
        {"ad_variant_id": _maybe(_ids), "element": _text, "proposed_change": _text}
    ).map(lambda base: base | extra)
)
_evidence = st.fixed_dictionaries({"source_id": _ids, "detail": _text})


@st.composite
def plans(draw: st.DrawFn, case_id: str | None = None) -> Plan:
    return Plan.model_validate(
        {
            "case_id": case_id if case_id is not None else draw(_ids),
            "allocations": draw(st.lists(_allocation, max_size=3)),
            "unallocated_budget_usd": draw(_usd),
            "decision_metrics": draw(st.lists(_decision_metric(), max_size=3)),
            "creative_recommendations": draw(st.lists(_creative, max_size=3)),
            "comparisons": draw(st.lists(_comparison(), max_size=3)),
            "evidence_refs": draw(st.lists(_evidence, max_size=3)),
            "rationale": draw(_rationale),
        }
    )


@st.composite
def plan_lists(draw: st.DrawFn, min_size: int = 0) -> list[Plan]:
    """Plans with unique case IDs, as a real output file must have."""
    ids = draw(st.lists(_ids, min_size=min_size, max_size=5, unique=True))
    return [draw(plans(case_id=i)) for i in ids]
