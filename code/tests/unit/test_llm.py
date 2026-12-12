from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from campaign_agent.config import Settings
from campaign_agent.llm import (
    AnthropicLLM,
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMResponse,
    ScriptedLLM,
    ScriptExhaustedError,
    build_llm,
    refusal_response,
    text_response,
    tool_use_response,
)
from campaign_agent.usage import UsageLedger

pytestmark = pytest.mark.unit

SYSTEM = [{"type": "text", "text": "rules"}, {"type": "text", "text": "more rules"}]
TOOLS = [
    {"name": "a", "description": "d", "input_schema": {"type": "object"}},
    {"name": "submit", "description": "d", "input_schema": {"type": "object"}, "strict": True},
]
MESSAGES = [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "a", "input": {}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
]


class _Block:
    def __init__(self, **data: Any) -> None:
        self._data = data

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return dict(self._data)


def _raw(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "id": "msg_1",
        "model": "claude-sonnet-5-5",
        "stop_reason": "tool_use",
        "content": [
            _Block(type="thinking", thinking="", signature="sig"),
            _Block(type="tool_use", id="t2", name="a", input={"x": 1}),
        ],
        "usage": SimpleNamespace(
            input_tokens=10,
            output_tokens=20,
            cache_read_input_tokens=300,
            cache_creation_input_tokens=40,
        ),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class FakeSDK:
    def __init__(self, raw: Any = None, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._raw = raw if raw is not None else _raw()
        self._error = error
        self.messages = SimpleNamespace(create=self._create("plain"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create("beta")))

    def _create(self, kind: str) -> Any:
        def create(**kwargs: Any) -> Any:
            self.calls.append((kind, kwargs))
            if self._error:
                raise self._error
            return self._raw

        return create


def _call(llm: AnthropicLLM, model: str = "claude-sonnet-5-5", **kw: Any) -> LLMResponse:
    return llm.complete(
        model=model,
        system=SYSTEM,
        messages=MESSAGES,
        tools=TOOLS,
        max_tokens=16000,
        effort="medium",
        category="agent",
        case_id="C1",
        **kw,
    )


def test_request_construction() -> None:
    sdk = FakeSDK()
    _call(AnthropicLLM(client=sdk))
    (kind, req) = sdk.calls[0]
    assert kind == "plain"
    assert "tool_choice" not in req
    assert not {"temperature", "top_p", "top_k"} & req.keys()
    assert req["output_config"] == {"effort": "medium"}
    assert req["thinking"] == {"type": "adaptive"}
    assert req["max_tokens"] == 16000
    assert req["tools"][1]["strict"] is True and "strict" not in req["tools"][0]
    # one breakpoint on the last system block (caches tools + system), one on the last message block
    assert "cache_control" not in req["system"][0]
    assert req["system"][1]["cache_control"] == {"type": "ephemeral"}
    assert all("cache_control" not in t for t in req["tools"])
    assert req["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in req["messages"][0]["content"]


def test_inputs_not_mutated() -> None:
    sdk = FakeSDK()
    _call(AnthropicLLM(client=sdk))
    assert "cache_control" not in SYSTEM[-1]
    assert "cache_control" not in MESSAGES[-1]["content"][-1]


def test_string_content_becomes_cached_text_block() -> None:
    req = AnthropicLLM(client=FakeSDK()).build_request(
        model="m",
        system=[],
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        max_tokens=5,
        effort="low",
    )
    assert req["messages"][0]["content"] == [
        {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
    ]
    assert "tools" not in req and req["system"] == []


def test_message_caching_can_be_disabled() -> None:
    req = AnthropicLLM(client=FakeSDK(), cache_messages=False).build_request(
        model="m", system=SYSTEM, messages=MESSAGES, tools=TOOLS, max_tokens=5, effort="low"
    )
    assert "cache_control" not in req["messages"][-1]["content"][-1]


def test_response_conversion_and_ledger() -> None:
    ledger = UsageLedger()
    res = _call(AnthropicLLM(client=FakeSDK(), ledger=ledger))
    assert res.content == [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "t2", "name": "a", "input": {"x": 1}},
    ]
    assert res.stop_reason == "tool_use" and res.response_id == "msg_1"
    assert (res.usage.input_tokens, res.usage.output_tokens) == (10, 20)
    assert (res.usage.cache_read_tokens, res.usage.cache_write_tokens) == (300, 40)
    (rec,) = ledger.records
    assert (rec.model, rec.category, rec.case_id) == ("claude-sonnet-5-5", "agent", "C1")
    assert (rec.input_tokens, rec.cache_read_tokens, rec.cache_write_tokens) == (10, 300, 40)


def test_refusal_is_returned_and_recorded() -> None:
    ledger = UsageLedger()
    raw = _raw(
        stop_reason="refusal",
        content=[],
        stop_details=SimpleNamespace(model_dump=lambda **_: {"category": "bio"}),
    )
    res = _call(AnthropicLLM(client=FakeSDK(raw), ledger=ledger))
    assert res.stop_reason == "refusal" and res.stop_details == {"category": "bio"}
    assert len(ledger.records) == 1
    with pytest.raises(LLMRefusalError, match="bio"):
        res.require_answer()


def test_fallback_only_for_listed_models() -> None:
    sdk = FakeSDK()
    llm = AnthropicLLM(client=sdk, refusal_fallback_models=["claude-sonnet-5-5"])
    _call(llm)
    _call(llm, model="claude-haiku-5-5")
    assert [k for k, _ in sdk.calls] == ["beta", "plain"]
    beta = sdk.calls[0][1]
    assert beta["betas"] == ["server-side-fallback-2026-07-01"] and beta["fallbacks"] == "default"
    assert "fallbacks" not in sdk.calls[1][1]


def test_build_llm_respects_setting() -> None:
    assert (
        build_llm(Settings(refusal_fallback=False), client=FakeSDK())._fallback_models
        == frozenset()
    )
    assert build_llm(Settings(refusal_fallback=True), client=FakeSDK())._fallback_models == {
        "claude-sonnet-5-5"
    }


_REQ = httpx.Request("POST", "https://api.example/v1/messages")


def _status(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    return cls("boom", response=httpx.Response(code, request=_REQ), body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status(anthropic.RateLimitError, 429), LLMRateLimitError),
        (_status(anthropic.AuthenticationError, 401), LLMAuthError),
        (_status(anthropic.PermissionDeniedError, 403), LLMAuthError),
        (_status(anthropic.BadRequestError, 400), LLMBadRequestError),
        (_status(anthropic.NotFoundError, 404), LLMBadRequestError),
        (_status(anthropic.InternalServerError, 500), LLMError),
        (anthropic.APIConnectionError(request=_REQ), LLMConnectionError),
        (anthropic.APITimeoutError(request=_REQ), LLMConnectionError),
    ],
)
def test_errors_translated(error: Exception, expected: type[LLMError]) -> None:
    ledger = UsageLedger()
    with pytest.raises(expected) as info:
        _call(AnthropicLLM(client=FakeSDK(error=error), ledger=ledger))
    assert type(info.value) is expected
    assert ledger.records == []  # failed calls cost nothing and are not recorded
    if isinstance(error, anthropic.APIStatusError):
        assert info.value.status_code == error.status_code


def test_scripted_llm_replays_and_records() -> None:
    ledger = UsageLedger()
    llm = ScriptedLLM([tool_use_response([("t1", "a", {})]), text_response("done")], ledger=ledger)
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
    r1 = llm.complete(
        model="m",
        system=SYSTEM,
        messages=msgs,
        tools=TOOLS,
        max_tokens=9,
        effort="low",
        category="agent",
        case_id="C",
    )
    msgs.append({"role": "assistant", "content": r1.content})
    llm.complete(
        model="m",
        system=SYSTEM,
        messages=msgs,
        tools=[],
        max_tokens=9,
        effort="low",
        category="judge",
    )
    assert len(llm.requests[0].messages) == 1  # snapshot, not the live list
    assert len(llm.requests[1].messages) == 2
    assert [r.category for r in ledger.records] == ["agent", "judge"]
    assert all(r.input_tokens > 0 and r.output_tokens > 0 for r in ledger.records)
    assert r1.response_id == "scripted-0"
    with pytest.raises(ScriptExhaustedError):
        llm.complete(
            model="m",
            system=[],
            messages=msgs,
            tools=[],
            max_tokens=9,
            effort="low",
            category="agent",
        )


def test_scripted_llm_callable_script() -> None:
    llm = ScriptedLLM(lambda req: text_response(f"call {req.call_index} sees {len(req.messages)}"))
    res = llm.complete(
        model="m",
        system=[],
        messages=[{"role": "user", "content": "x"}],
        tools=[],
        max_tokens=1,
        effort="low",
        category="agent",
    )
    assert res.content[0]["text"] == "call 0 sees 1"


def test_refusal_helper() -> None:
    assert refusal_response("cyber").stop_details == {"type": "refusal", "category": "cyber"}


def test_output_schema_becomes_structured_output_format() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
    llm = AnthropicLLM(client=FakeSDK())
    req = llm.build_request(
        model="m",
        system=SYSTEM,
        messages=MESSAGES,
        tools=[],
        max_tokens=5,
        effort="low",
        output_schema=schema,
    )
    assert req["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": schema},
    }
    assert "tool_choice" not in req and "tools" not in req
    plain = llm.build_request(
        model="m", system=SYSTEM, messages=MESSAGES, tools=[], max_tokens=5, effort="low"
    )
    assert plain["output_config"] == {"effort": "low"}


def test_output_schema_reaches_the_sdk_and_scripted_double() -> None:
    sdk = FakeSDK()
    schema = {"type": "object"}
    AnthropicLLM(client=sdk).complete(
        model="m",
        system=SYSTEM,
        messages=MESSAGES,
        tools=[],
        max_tokens=5,
        effort="low",
        category="judge",
        output_schema=schema,
    )
    assert sdk.calls[0][1]["output_config"]["format"]["schema"] == schema
    scripted = ScriptedLLM([text_response("{}")])
    scripted.complete(
        model="m",
        system=[],
        messages=MESSAGES,
        tools=[],
        max_tokens=5,
        effort="low",
        category="judge",
        output_schema=schema,
    )
    assert scripted.requests[0].output_schema == schema
