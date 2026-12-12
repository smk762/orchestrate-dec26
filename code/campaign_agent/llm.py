"""Model-facing client layer: a Protocol, the Anthropic adapter and a scripted test double.

Conventions that matter to callers:

* Content blocks cross this boundary as plain dicts, ready to be appended back to the conversation
  unchanged (thinking blocks included).
* Every successful call, refusals included, is recorded in the ledger under the caller's category.
* The API key is never read here; the SDK picks it up from the environment.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import anthropic

from campaign_agent.config import Settings
from campaign_agent.usage import UsageLedger

Block = dict[str, Any]
Message = dict[str, Any]

FALLBACK_BETA: Final[str] = "server-side-fallback-2026-07-01"
_EPHEMERAL: Final[Mapping[str, str]] = {"type": "ephemeral"}


class LLMError(Exception):
    """A model call failed. Subclasses say how, so callers can decide what is worth retrying."""

    def __init__(
        self, message: str, *, status_code: int | None = None, request_id: str | None = None
    ):
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class LLMRateLimitError(LLMError):
    """Still rate limited after the SDK's own retries."""


class LLMAuthError(LLMError):
    """Missing, invalid or unauthorised credentials (401/403)."""


class LLMBadRequestError(LLMError):
    """The request itself was rejected (400, 404, 413...). Retrying unchanged will not help."""


class LLMConnectionError(LLMError):
    """Network failure or timeout after the SDK's own retries."""


class LLMRefusalError(LLMError):
    """The model declined (``stop_reason == "refusal"``) and the caller required an answer."""


@dataclass(frozen=True, slots=True)
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True, slots=True)
class LLMResponse:
    content: list[Block]
    stop_reason: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    response_id: str | None = None
    model: str | None = None
    stop_details: dict[str, Any] | None = None

    def require_answer(self) -> LLMResponse:
        """Return self, or raise ``LLMRefusalError`` if the model declined."""
        if self.stop_reason == "refusal":
            category = (self.stop_details or {}).get("category")
            raise LLMRefusalError(f"model refused (category: {category})")
        return self


class LLMClient(Protocol):
    def complete(
        self,
        *,
        model: str,
        system: Sequence[Block],
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
        effort: str,
        category: str,
        case_id: str | None = None,
        output_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse: ...


def _record(
    ledger: UsageLedger | None,
    model: str,
    category: str,
    case_id: str | None,
    usage: LLMUsage,
) -> None:
    if ledger is not None:
        ledger.record(
            model,
            category,
            usage.input_tokens,
            usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            case_id=case_id,
        )


def _dump_block(block: Any) -> Block:
    if isinstance(block, dict):
        return copy.deepcopy(block)
    # exclude_none: the SDK models carry optional fields (e.g. citations) that were never sent.
    dumped: Block = block.model_dump(mode="json", exclude_none=True)
    return dumped


class AnthropicLLM:
    """``LLMClient`` over the official SDK (Messages API, no tool runner)."""

    def __init__(
        self,
        *,
        ledger: UsageLedger | None = None,
        client: Any | None = None,
        refusal_fallback_models: Sequence[str] = (),
        cache_messages: bool = True,
    ) -> None:
        # The SDK retries 429/5xx/connection errors itself (default 2 retries, with backoff).
        self._client = client if client is not None else anthropic.Anthropic()
        self._ledger = ledger
        self._fallback_models = frozenset(refusal_fallback_models)
        self._cache_messages = cache_messages

    def build_request(
        self,
        *,
        model: str,
        system: Sequence[Block],
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
        effort: str,
        output_schema: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Assemble SDK keyword arguments. Pure, so tests can inspect it without a network.

        ``output_schema`` asks for schema-valid JSON in the first text block through
        ``output_config.format`` (structured outputs), with no forced ``tool_choice``.
        """
        system_blocks = [dict(b) for b in system]
        if system_blocks:
            # Render order is tools -> system -> messages, so this one breakpoint caches both.
            system_blocks[-1]["cache_control"] = dict(_EPHEMERAL)
        msgs = list(messages)
        if self._cache_messages and msgs:
            # Moving breakpoint: each turn reads the previous turn's prefix from cache.
            last = copy.deepcopy(msgs[-1])
            content = last["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if content:
                content[-1]["cache_control"] = dict(_EPHEMERAL)
            last["content"] = content
            msgs[-1] = last
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system_blocks,
            "messages": msgs,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort},
        }
        if output_schema is not None:
            request["output_config"]["format"] = {
                "type": "json_schema",
                "schema": copy.deepcopy(dict(output_schema)),
            }
        if tools:
            request["tools"] = [dict(t) for t in tools]
        # No tool_choice (forced choice is a 400 on Sonnet 5.5) and no sampling parameters.
        return request

    def complete(
        self,
        *,
        model: str,
        system: Sequence[Block],
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
        effort: str,
        category: str,
        case_id: str | None = None,
        output_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        request = self.build_request(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            effort=effort,
            output_schema=output_schema,
        )
        try:
            if model in self._fallback_models:
                raw = self._client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks="default", **request
                )
            else:
                raw = self._client.messages.create(**request)
        except anthropic.APIStatusError as exc:
            raise _translate_status(exc) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMConnectionError(f"connection to the API failed: {exc}") from exc

        usage = LLMUsage(
            input_tokens=getattr(raw.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(raw.usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(raw.usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(raw.usage, "cache_creation_input_tokens", 0) or 0,
        )
        _record(self._ledger, model, category, case_id, usage)
        details: Any = getattr(raw, "stop_details", None)
        if details is not None and not isinstance(details, dict):
            details = details.model_dump(mode="json", exclude_none=True)
        return LLMResponse(
            content=[_dump_block(b) for b in raw.content],
            stop_reason=raw.stop_reason or "end_turn",
            usage=usage,
            response_id=getattr(raw, "id", None),
            model=getattr(raw, "model", model),
            stop_details=details,
        )


def _translate_status(exc: anthropic.APIStatusError) -> LLMError:
    # Most specific first: the SDK's classes form a hierarchy under APIStatusError.
    request_id = getattr(exc, "request_id", None)
    kwargs: dict[str, Any] = {"status_code": exc.status_code, "request_id": request_id}
    message = f"API error {exc.status_code}: {exc.message}"
    if isinstance(exc, anthropic.RateLimitError):
        return LLMRateLimitError(message, **kwargs)
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return LLMAuthError(message, **kwargs)
    if isinstance(exc, anthropic.BadRequestError | anthropic.NotFoundError):
        return LLMBadRequestError(message, **kwargs)
    return LLMError(message, **kwargs)


def build_llm(
    settings: Settings, ledger: UsageLedger | None = None, *, client: Any | None = None
) -> AnthropicLLM:
    """The production client: server-side refusal fallback only for the agent model, if enabled."""
    fallback = (settings.agent_model,) if settings.refusal_fallback else ()
    return AnthropicLLM(ledger=ledger, client=client, refusal_fallback_models=fallback)


# --------------------------------------------------------------------------------------------
# Test double


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    """What ``ScriptedLLM`` was asked, with messages snapshotted at call time."""

    call_index: int
    model: str
    system: list[Block]
    messages: list[Message]
    tools: list[dict[str, Any]]
    max_tokens: int
    effort: str
    category: str
    case_id: str | None
    output_schema: dict[str, Any] | None = None


class ScriptExhaustedError(RuntimeError):
    """The scripted list ran out of responses."""


Script = Sequence[LLMResponse] | Callable[[RecordedRequest], LLMResponse]


class ScriptedLLM:
    """Replays scripted responses and records requests; reports synthetic usage to the ledger."""

    def __init__(self, script: Script, *, ledger: UsageLedger | None = None) -> None:
        self._script = script
        self._ledger = ledger
        self._lock = threading.Lock()
        self.requests: list[RecordedRequest] = []
        self.responses: list[LLMResponse] = []

    def complete(
        self,
        *,
        model: str,
        system: Sequence[Block],
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
        effort: str,
        category: str,
        case_id: str | None = None,
        output_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        with self._lock:
            index = len(self.requests)
            request = RecordedRequest(
                call_index=index,
                model=model,
                system=copy.deepcopy(list(system)),
                messages=copy.deepcopy(list(messages)),
                tools=copy.deepcopy([dict(t) for t in tools]),
                max_tokens=max_tokens,
                effort=effort,
                category=category,
                case_id=case_id,
                output_schema=copy.deepcopy(dict(output_schema)) if output_schema else None,
            )
            self.requests.append(request)
            if callable(self._script):
                scripted = self._script(request)
            elif index < len(self._script):
                scripted = self._script[index]
            else:
                raise ScriptExhaustedError(f"no scripted response for call {index}")
            response = copy.deepcopy(scripted)
            if response.usage == LLMUsage():
                # Deterministic stand-in so ledger totals are non-trivial in offline runs.
                size = len(json.dumps(request.messages, default=str))
                response = LLMResponse(
                    content=response.content,
                    stop_reason=response.stop_reason,
                    usage=LLMUsage(input_tokens=size // 4 + 1, output_tokens=50),
                    response_id=response.response_id or f"scripted-{index}",
                    model=response.model or model,
                    stop_details=response.stop_details,
                )
            self.responses.append(response)
        _record(self._ledger, model, category, case_id, response.usage)
        return response


def text_response(text: str, *, stop_reason: str = "end_turn") -> LLMResponse:
    return LLMResponse(content=[{"type": "text", "text": text}], stop_reason=stop_reason)


def tool_use_response(
    calls: Sequence[tuple[str, str, Mapping[str, Any]]],
    *,
    text: str | None = None,
) -> LLMResponse:
    """A turn that calls tools: ``calls`` is ``(tool_use_id, name, input)`` triples."""
    content: list[Block] = [{"type": "text", "text": text}] if text else []
    content += [{"type": "tool_use", "id": i, "name": n, "input": dict(a)} for i, n, a in calls]
    return LLMResponse(content=content, stop_reason="tool_use")


def refusal_response(category: str = "general_harms") -> LLMResponse:
    return LLMResponse(
        content=[], stop_reason="refusal", stop_details={"type": "refusal", "category": category}
    )
