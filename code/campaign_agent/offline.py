"""A scripted stand-in for the model, for CI, demos and tests (no network, no judgement).

It walks the standard tools, previews the allocation, and submits the given engine options
(the defaults unless told otherwise) with a rationale built from the solver's own result. It
resubmits unchanged when the checker objects, so hard findings end in the coded fallback and
soft findings are accepted on the second try, exactly as a live run would be handled.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, Final

from campaign_agent.llm import LLMResponse, RecordedRequest, ScriptedLLM, tool_use_response
from campaign_agent.submission import DEFAULT_OPTIONS, SUBMIT_TOOL_NAME
from campaign_agent.tools import STANDARD_TOOLS
from campaign_agent.usage import UsageLedger

OFFLINE_MODEL: Final[str] = "offline-policy"

Submission = dict[str, Any]


def _tool_results(request: RecordedRequest) -> dict[str, str]:
    """Latest text result per tool name, matched through tool_use ids."""
    names: dict[str, str] = {}
    results: dict[str, str] = {}
    for message in request.messages:
        for block in message.get("content", []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                names[str(block.get("id"))] = str(block.get("name"))
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), str):
                name = names.get(str(block.get("tool_use_id")))
                if name:
                    results[name] = block["content"]
    return results


def default_rationale(solved: Mapping[str, Any] | None) -> str:
    if not solved:
        return "Offline policy: engine default options; the allocation preview was unavailable."
    lines = solved.get("allocations", [])
    funded = (
        "; ".join(f"{ln['ad_id']} in {ln['scope_id']} ${ln['usd']:g}" for ln in lines)
        if lines
        else "nothing"
    )
    return (
        "Offline policy: this plan uses the engine's default options with no question-specific "
        f"judgement. It funds {funded}. ${solved.get('unallocated_usd', 0):g} stays unallocated."
    )


def make_policy(
    options: Mapping[str, Any] | None = None,
    *,
    submission: Callable[[dict[str, str]], Submission] | None = None,
) -> Callable[[RecordedRequest], LLMResponse]:
    """A script for ``ScriptedLLM``: overview, then preview, then submit ``options``."""
    chosen = dict(options or DEFAULT_OPTIONS)

    def build(results: dict[str, str]) -> Submission:
        if submission is not None:
            return submission(results)
        solved = json.loads(results["solve_allocation"]) if "solve_allocation" in results else None
        return {
            "options": chosen,
            "rationale": default_rationale(solved),
            "creative_recommendations": [],
            "comparisons": [],
            "extra_evidence_refs": [],
            "include_secondary_counts": False,
        }

    def policy(request: RecordedRequest) -> LLMResponse:
        turn = sum(1 for m in request.messages if m.get("role") == "assistant")
        if turn == 0:
            return tool_use_response(
                [(f"off-{turn}-{i}", name, {}) for i, name in enumerate(STANDARD_TOOLS)]
            )
        if turn == 1:
            return tool_use_response([(f"off-{turn}-0", "solve_allocation", {"options": chosen})])
        return tool_use_response(
            [(f"off-{turn}-0", SUBMIT_TOOL_NAME, build(_tool_results(request)))]
        )

    return policy


def offline_client(
    ledger: UsageLedger | None = None, options: Mapping[str, Any] | None = None
) -> ScriptedLLM:
    return ScriptedLLM(make_policy(options), ledger=ledger)
