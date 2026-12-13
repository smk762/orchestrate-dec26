"""Run settings, overridable through ``ORCH_*`` environment variables.

The API key is deliberately not a setting: the Anthropic SDK reads
``ANTHROPIC_API_KEY`` itself, so the key never lands in an object that could be
logged, traced or serialised by accident.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from dotenv import load_dotenv

from campaign_agent.usage import ModelPrice

EFFORT_LEVELS: Final[tuple[str, ...]] = ("low", "medium", "high", "xhigh", "max")
ENV_PREFIX: Final[str] = "ORCH_"
REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]

AGENT_MODEL: Final[str] = "claude-sonnet-5-5"
JUDGE_MODEL: Final[str] = "claude-haiku-5-5"

# USD per million tokens. Cache writes are the 5-minute rate (1.25x input); Haiku 5.5 is priced
# at its short-prompt (<= 100K tokens) card, which is what these requests stay under.
DEFAULT_PRICES: Final[Mapping[str, ModelPrice]] = MappingProxyType(
    {
        AGENT_MODEL: ModelPrice(input=2.00, output=10.00, cache_read=0.10, cache_write=2.50),
        JUDGE_MODEL: ModelPrice(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
    }
)


class ConfigError(ValueError):
    """An ``ORCH_*`` value could not be parsed or is out of range."""


@dataclass(frozen=True, slots=True)
class Settings:
    agent_model: str = AGENT_MODEL
    judge_model: str = JUDGE_MODEL
    agent_effort: str = "medium"
    judge_effort: str = "low"
    max_tokens: int = 16000
    max_turns: int = 12
    max_repair_rounds: int = 2
    concurrency: int = 4
    # Server-side refusal fallback (beta ``server-side-fallback-2026-07-01``); agent model only.
    refusal_fallback: bool = False
    # ``strict: true`` on the terminal tool. Off by default: the API rejects the submit schema
    # under strict mode ("compiled grammar is too large"); the loop validates arguments itself.
    strict_submit: bool = False
    prices: Mapping[str, ModelPrice] = field(default_factory=lambda: dict(DEFAULT_PRICES))

    def __post_init__(self) -> None:
        for name in ("agent_effort", "judge_effort"):
            if getattr(self, name) not in EFFORT_LEVELS:
                raise ConfigError(
                    f"{name} must be one of {EFFORT_LEVELS}, got {getattr(self, name)!r}"
                )
        for name in ("max_tokens", "max_turns", "concurrency"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be at least 1")
        if self.max_repair_rounds < 0:
            raise ConfigError("max_repair_rounds must be 0 or more")
        for name in ("agent_model", "judge_model"):
            if not getattr(self, name):
                raise ConfigError(f"{name} must not be empty")


_INT_FIELDS: Final = ("max_tokens", "max_turns", "max_repair_rounds", "concurrency")
_STR_FIELDS: Final = ("agent_model", "judge_model", "agent_effort", "judge_effort")
_TRUE: Final = frozenset({"1", "true", "yes", "on"})
_FALSE: Final = frozenset({"0", "false", "no", "off"})


def _parse_prices(raw: str) -> dict[str, ModelPrice]:
    try:
        data = json.loads(raw)
        return {str(model): ModelPrice(**vals) for model, vals in data.items()}
    except (ValueError, TypeError, AttributeError) as exc:
        raise ConfigError(
            "ORCH_PRICES must be JSON like "
            '{"model": {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5}}'
        ) from exc


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    dotenv_path: Path | None = None,
) -> Settings:
    """Build settings from defaults, then ``ORCH_*`` variables.

    With ``env=None`` the repo-root ``.env`` is loaded first (never overriding variables that are
    already set) and ``os.environ`` is read. Passing ``env`` skips both, for tests.
    """
    if env is None:
        load_dotenv(dotenv_path or REPO_ROOT / ".env", override=False)
        env = os.environ
    values: dict[str, Any] = {}
    for name in _STR_FIELDS:
        raw = env.get(ENV_PREFIX + name.upper())
        if raw is not None:
            values[name] = raw.strip()
    for name in _INT_FIELDS:
        raw = env.get(ENV_PREFIX + name.upper())
        if raw is not None:
            try:
                values[name] = int(raw.strip())
            except ValueError as exc:
                raise ConfigError(
                    f"{ENV_PREFIX}{name.upper()} must be an integer, got {raw!r}"
                ) from exc
    raw = env.get(ENV_PREFIX + "REFUSAL_FALLBACK")
    if raw is not None:
        flag = raw.strip().lower()
        if flag not in _TRUE | _FALSE:
            raise ConfigError(f"ORCH_REFUSAL_FALLBACK must be a boolean, got {raw!r}")
        values["refusal_fallback"] = flag in _TRUE
    raw = env.get(ENV_PREFIX + "STRICT_SUBMIT")
    if raw is not None:
        flag = raw.strip().lower()
        if flag not in _TRUE | _FALSE:
            raise ConfigError(f"ORCH_STRICT_SUBMIT must be a boolean, got {raw!r}")
        values["strict_submit"] = flag in _TRUE
    raw = env.get(ENV_PREFIX + "PRICES")
    if raw is not None:
        values["prices"] = {**DEFAULT_PRICES, **_parse_prices(raw)}
    return Settings(**values)


SETTING_NAMES: Final[tuple[str, ...]] = tuple(f.name for f in fields(Settings))
