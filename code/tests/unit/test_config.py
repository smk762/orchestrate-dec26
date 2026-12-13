from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from campaign_agent.config import ConfigError, Settings, load_settings
from campaign_agent.usage import ModelPrice

pytestmark = pytest.mark.unit


def test_defaults() -> None:
    s = load_settings({})
    assert (s.agent_model, s.judge_model) == ("claude-sonnet-5-5", "claude-haiku-5-5")
    assert (s.agent_effort, s.judge_effort) == ("medium", "low")
    assert (s.max_tokens, s.max_turns, s.max_repair_rounds, s.concurrency) == (16000, 12, 2, 4)
    assert s.refusal_fallback is False
    assert s.prices["claude-sonnet-5-5"] == ModelPrice(2.0, 10.0, 0.10, 2.50)
    assert s.prices["claude-haiku-5-5"].input == 0.10


def test_every_field_overridable() -> None:
    s = load_settings(
        {
            "ORCH_AGENT_MODEL": "a",
            "ORCH_JUDGE_MODEL": "j",
            "ORCH_AGENT_EFFORT": "high",
            "ORCH_JUDGE_EFFORT": "medium",
            "ORCH_MAX_TOKENS": "1000",
            "ORCH_MAX_TURNS": "5",
            "ORCH_MAX_REPAIR_ROUNDS": "0",
            "ORCH_CONCURRENCY": "8",
            "ORCH_REFUSAL_FALLBACK": "true",
            "ORCH_PRICES": '{"a": {"input": 1, "output": 2}}',
        }
    )
    assert (s.agent_model, s.judge_model, s.agent_effort, s.judge_effort) == (
        "a",
        "j",
        "high",
        "medium",
    )
    assert (s.max_tokens, s.max_turns, s.max_repair_rounds, s.concurrency) == (1000, 5, 0, 8)
    assert s.refusal_fallback is True
    assert s.prices["a"] == ModelPrice(1, 2)
    assert "claude-sonnet-5-5" in s.prices  # overrides merge with defaults


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ORCH_MAX_TURNS", "many"),
        ("ORCH_MAX_TURNS", "0"),
        ("ORCH_AGENT_EFFORT", "extreme"),
        ("ORCH_REFUSAL_FALLBACK", "maybe"),
        ("ORCH_PRICES", "not json"),
        ("ORCH_PRICES", '{"m": {"bogus": 1}}'),
        ("ORCH_MAX_REPAIR_ROUNDS", "-1"),
    ],
)
def test_bad_values_raise(name: str, value: str) -> None:
    with pytest.raises(ConfigError):
        load_settings({name: value})


def test_settings_frozen_and_has_no_secret_field() -> None:
    s = Settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.max_turns = 1  # type: ignore[misc]
    assert not any(
        "key" in f.name or "token" in f.name.replace("max_tokens", "")
        for f in dataclasses.fields(s)
    )


def test_dotenv_loaded_without_overriding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "ORCH_MAX_TURNS=7\nORCH_CONCURRENCY=3\nANTHROPIC_API_KEY=sk-ant-test-123456\n"
    )
    monkeypatch.setenv("ORCH_CONCURRENCY", "9")
    monkeypatch.delenv("ORCH_MAX_TURNS", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = load_settings(dotenv_path=env_file)
    assert s.max_turns == 7  # from .env
    assert s.concurrency == 9  # existing env wins
    assert "sk-ant" not in repr(s)
    monkeypatch.delenv("ORCH_MAX_TURNS")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_strict_submit_defaults_off_and_reads_env() -> None:
    assert load_settings({}, dotenv_path=None).strict_submit is False
    assert load_settings({"ORCH_STRICT_SUBMIT": "true"}, dotenv_path=None).strict_submit is True
    with pytest.raises(ConfigError):
        load_settings({"ORCH_STRICT_SUBMIT": "maybe"}, dotenv_path=None)
