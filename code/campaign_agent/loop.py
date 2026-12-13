"""The hand-written tool loop on the Messages API (see ADR 0002).

No domain logic lives here: tools, prompts and the plan checker are supplied by the caller. The
loop owns conversation correctness: assistant content is appended back unchanged, every tool_use
gets exactly one tool_result in the next user message, and a run always ends within ``max_turns``
model calls.
"""

from __future__ import annotations

import copy
import enum
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from campaign_agent.config import Settings
from campaign_agent.llm import Block, LLMClient, LLMResponse, Message
from campaign_agent.trace import TraceWriter

Handler = Callable[[dict[str, Any]], Any]
Check = Callable[[dict[str, Any]], list[str]]

_BLOCK_TYPES: Final = frozenset({"text", "image"})
_MAX_ERROR_CHARS: Final = 300


# --------------------------------------------------------------------------------------------
# Argument validation (a deliberately small JSON Schema subset; no new dependency)

_TYPE_CHECKS: Final[dict[str, Callable[[Any], bool]]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate_arguments(schema: Mapping[str, Any], value: Any) -> list[str]:
    """Return human-readable problems (empty if valid).

    Supports type, enum, const, required, properties, additionalProperties, items, min/max,
    minLength/maxLength, minItems/maxItems, pattern, anyOf/oneOf/allOf and local ``$ref``.
    """
    errors: list[str] = []
    _validate(schema, value, "$", schema, errors, 0)
    return errors


def _resolve(ref: str, root: Mapping[str, Any]) -> Mapping[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref {ref!r}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node  # type: ignore[no-any-return]


def _validate(
    schema: Mapping[str, Any],
    value: Any,
    path: str,
    root: Mapping[str, Any],
    errors: list[str],
    depth: int,
) -> None:
    if depth > 40:
        errors.append(f"{path}: nesting too deep")
        return
    if "$ref" in schema:
        _validate(_resolve(schema["$ref"], root), value, path, root, errors, depth + 1)
        return
    for sub in schema.get("allOf", []):
        _validate(sub, value, path, root, errors, depth + 1)
    for key in ("anyOf", "oneOf"):
        if key in schema:
            matches = 0
            for sub in schema[key]:
                trial: list[str] = []
                _validate(sub, value, path, root, trial, depth + 1)
                matches += not trial
            if matches == 0 or (key == "oneOf" and matches > 1):
                errors.append(f"{path}: does not satisfy {key}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPE_CHECKS.get(t, lambda _v: False)(value) for t in types):
            errors.append(f"{path}: expected {' or '.join(types)}, got {type(value).__name__}")
            return
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']!r}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: missing required property {name!r}")
        extra = schema.get("additionalProperties", True)
        for name, item in value.items():
            if name in props:
                _validate(props[name], item, f"{path}.{name}", root, errors, depth + 1)
            elif extra is False:
                errors.append(f"{path}: unexpected property {name!r}")
            elif isinstance(extra, Mapping):
                _validate(extra, item, f"{path}.{name}", root, errors, depth + 1)
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: allows at most {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                _validate(schema["items"], item, f"{path}[{i}]", root, errors, depth + 1)
    elif isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: does not match pattern {schema['pattern']!r}")
    elif isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above maximum {schema['maximum']}")


# --------------------------------------------------------------------------------------------
# Tools


@dataclass(frozen=True, slots=True)
class Tool:
    """A model-callable tool. ``handler`` gets the validated arguments and returns a JSON value
    or a list of content blocks (``text`` / ``image``) so a tool can return images."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Handler

    def to_api(self, *, strict: bool = False) -> dict[str, Any]:
        definition: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        if strict:
            definition["strict"] = True
        return definition


class ToolRegistry:
    def __init__(self, tools: Sequence[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def tools(self) -> list[Tool]:
        return [self._tools[n] for n in self.names]


def _is_block_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(b, dict) and b.get("type") in _BLOCK_TYPES for b in value)
    )


def _encode_result(value: Any) -> str | list[Block]:
    if isinstance(value, str):
        return value
    if _is_block_list(value):
        return value  # type: ignore[no-any-return]
    return json.dumps(value, ensure_ascii=False)


# --------------------------------------------------------------------------------------------
# Result


class StopCause(enum.StrEnum):
    SUBMITTED = "submitted"  # accepted by the checker
    REPAIRS_EXHAUSTED = "repairs_exhausted"  # last submission still has violations
    MAX_TURNS = "max_turns"
    REFUSAL = "refusal"
    NO_SUBMISSION = "no_submission"  # ended its turn twice without calling the terminal tool
    TRUNCATED = "truncated"  # stop_reason max_tokens
    UNEXPECTED_STOP = "unexpected_stop"  # any other stop reason


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    stop_cause: StopCause
    submission: dict[str, Any] | None  # accepted submission only
    last_submission: dict[str, Any] | None  # latest attempt, accepted or not
    violations: list[str]  # violations left on last_submission
    turns: int  # model calls made
    repair_rounds: int
    tools_called: list[str]  # every tool_use name, in order (including rejected calls)
    messages: list[Message] = field(repr=False, default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.stop_cause is StopCause.SUBMITTED


REMINDER: Final[str] = (
    "You have not submitted a plan. Finish by calling the {tool} tool with the complete plan; "
    "do not reply with prose alone."
)


def run_agent_loop(
    *,
    client: LLMClient,
    settings: Settings,
    system: Sequence[Block],
    first_user_message: str | Sequence[Block],
    registry: ToolRegistry,
    terminal_tool_name: str,
    terminal_tool_schema: dict[str, Any],
    check: Check,
    trace: TraceWriter,
    case_id: str,
    terminal_tool_description: str = "Submit the final plan. Call this exactly once when done.",
    category: str = "agent",
) -> AgentRunResult:
    """Drive one case to a terminal state. ``check`` returns violations for a submission."""
    if terminal_tool_name in registry:
        raise ValueError(f"terminal tool {terminal_tool_name!r} collides with a registered tool")
    if terminal_tool_schema.get("additionalProperties") is not False:
        raise ValueError("terminal tool schema must set top-level additionalProperties: false")

    terminal = Tool(
        terminal_tool_name, terminal_tool_description, terminal_tool_schema, lambda _a: None
    )
    definitions = sorted(
        [*(t.to_api() for t in registry.tools()), terminal.to_api(strict=settings.strict_submit)],
        key=lambda d: d["name"],
    )
    content = (
        [{"type": "text", "text": first_user_message}]
        if isinstance(first_user_message, str)
        else list(first_user_message)
    )
    messages: list[Message] = [{"role": "user", "content": content}]

    tools_called: list[str] = []
    turns = repairs = 0
    reminders = 0
    last_submission: dict[str, Any] | None = None
    violations: list[str] = []

    def finish(cause: StopCause, accepted: dict[str, Any] | None = None) -> AgentRunResult:
        result = AgentRunResult(
            stop_cause=cause,
            submission=accepted,
            last_submission=last_submission,
            violations=list(violations),
            turns=turns,
            repair_rounds=repairs,
            tools_called=list(tools_called),
            messages=messages,
        )
        trace.final(
            plan=accepted if accepted is not None else None,
            reason=None if accepted is not None else str(cause),
            stop_cause=str(cause),
            turns=turns,
            repair_rounds=repairs,
            violations=violations,
            last_submission=None if accepted is not None else last_submission,
        )
        return result

    while turns < settings.max_turns:
        response: LLMResponse = client.complete(
            model=settings.agent_model,
            system=system,
            messages=messages,
            tools=definitions,
            max_tokens=settings.max_tokens,
            effort=settings.agent_effort,
            category=category,
            case_id=case_id,
        )
        turns += 1
        trace.model_call(
            turn=turns,
            model=response.model or settings.agent_model,
            stop_reason=response.stop_reason,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cache_read_tokens": response.usage.cache_read_tokens,
                "cache_write_tokens": response.usage.cache_write_tokens,
            },
            response_id=response.response_id,
        )
        if response.stop_reason == "refusal":
            return finish(StopCause.REFUSAL)
        if response.stop_reason == "max_tokens":
            return finish(StopCause.TRUNCATED)

        tool_uses = [b for b in response.content if b.get("type") == "tool_use"]
        if not tool_uses:
            if response.stop_reason not in ("end_turn", "stop_sequence"):
                return finish(StopCause.UNEXPECTED_STOP)
            if reminders >= 1:
                return finish(StopCause.NO_SUBMISSION)
            reminders += 1
            # An empty assistant turn is rejected by the API, so give it a placeholder.
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content or [{"type": "text", "text": "(no output)"}],
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": REMINDER.format(tool=terminal_tool_name)}],
                }
            )
            continue

        messages.append({"role": "assistant", "content": response.content})
        results: list[Block] = []
        accepted: dict[str, Any] | None = None
        submitted_this_turn = exhausted = False
        for use in tool_uses:
            name = str(use.get("name"))
            arguments = use.get("input")
            tools_called.append(name)
            result_content: str | list[Block]
            is_error = False
            if name == terminal_tool_name:
                if submitted_this_turn:
                    result_content, is_error = (
                        "Only one submission per turn; this one was ignored.",
                        True,
                    )
                else:
                    problems = (
                        validate_arguments(terminal_tool_schema, arguments)
                        if isinstance(arguments, dict)
                        else ["arguments must be an object"]
                    )
                    if problems or not isinstance(arguments, dict):
                        result_content = _invalid_message(
                            name, problems or ["arguments must be an object"]
                        )
                        is_error = True
                    else:
                        submitted_this_turn = True
                        last_submission = copy.deepcopy(arguments)
                        violations = list(check(copy.deepcopy(arguments)))
                        trace.checker(violations)
                        if not violations:
                            accepted = copy.deepcopy(arguments)
                            result_content = "Submission accepted."
                        elif repairs < settings.max_repair_rounds:
                            repairs += 1
                            result_content = _repair_message(terminal_tool_name, violations)
                            is_error = True
                        else:
                            exhausted = True
                            result_content = "Submission rejected and no repair rounds remain."
                            is_error = True
            else:
                result_content, is_error = _run_tool(registry.get(name), name, arguments)
            trace.tool_call(
                name=name, arguments=arguments, is_error=is_error, result=result_content
            )
            block: Block = {
                "type": "tool_result",
                "tool_use_id": use.get("id"),
                "content": result_content,
            }
            if is_error:
                block["is_error"] = True
            results.append(block)
        messages.append({"role": "user", "content": results})

        if accepted is not None:
            return finish(StopCause.SUBMITTED, accepted)
        if exhausted:
            return finish(StopCause.REPAIRS_EXHAUSTED)

    return finish(StopCause.MAX_TURNS)


def _invalid_message(name: str, problems: list[str]) -> str:
    shown = "; ".join(problems[:8])
    more = f" (+{len(problems) - 8} more)" if len(problems) > 8 else ""
    return f"Invalid arguments for {name}: {shown}{more}. Fix them and call {name} again."


def _repair_message(terminal_name: str, violations: list[str]) -> str:
    lines = "\n".join(f"- {v}" for v in violations)
    return (
        "The plan was rejected by the checker. Fix exactly these problems, change nothing else "
        f"that was correct, and call {terminal_name} again with the complete corrected plan:\n"
        f"{lines}"
    )


def _run_tool(tool: Tool | None, name: str, arguments: Any) -> tuple[str | list[Block], bool]:
    if tool is None:
        return f"Unknown tool {name!r}. Use only the tools you were given.", True
    if not isinstance(arguments, dict):
        return _invalid_message(name, ["arguments must be an object"]), True
    problems = validate_arguments(tool.input_schema, arguments)
    if problems:
        return _invalid_message(name, problems), True
    try:
        return _encode_result(tool.handler(arguments)), False
    except Exception as exc:  # a broken tool must not kill the case; the model sees a short note
        detail = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
        return f"Tool {name} failed: {detail}", True
