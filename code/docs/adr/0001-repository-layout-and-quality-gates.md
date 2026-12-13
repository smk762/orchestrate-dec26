# 0001. Repository layout and quality gates

## Context

The challenge ships `code/` as `code.zip`, so everything the solution needs (package, tests, lockfile,
docs) must live there. The dataset is read-only input at the repository root and `output.csv` is
scored by contract, not by inspection. Several people will add agent logic later, so the shape of the
output and the rules that guard it must be fixed before that logic exists.

## Decision

- All code lives under `code/`, managed with `uv` (`pyproject.toml` plus a committed `uv.lock`).
  Only `.github/` sits at the repository root. The project is not packaged as a wheel
  (`tool.uv.package = false`); tests import `campaign_agent` through `pythonpath = ["."]`.
- `campaign_agent/contract.py` is the single definition of the output contract: header, status
  vocabularies and pydantic models. Models allow extra keys (the field guide invites forecasts and
  feasibility fields) but enforce the rules the evaluator depends on: analyzed comparisons carry an
  ID and proposed ones do not, pending or unavailable metrics carry no value, and a null secondary
  value cannot carry a pass or fail verdict.
- `writer.py` owns both writing and reading `output.csv` (UTF-8, LF, compact JSON), and
  `validate_output.py` is the gate every generated file must pass against the request list.
- `usage.py` records every model call in a thread-safe, append-only JSONL ledger and takes prices as
  an argument, so no model name or price is hard-coded and the usage report reflects the real run.
- `paths.py` resolves the dataset relative to the package, overridable with `ORCH_DATASET_DIR`.
- Tests are split by marker (`unit`, `property`, `integration`). Integration tests include a SHA-256
  manifest of every non-media dataset file so accidental edits to the inputs fail CI; after an
  intentional dataset update, regenerate it with
  `uv run python -m tests.integration.make_dataset_manifest`.
- CI runs ruff (check and format), mypy strict on `campaign_agent`, and the full test suite with a
  85% coverage floor. It uses no secrets and makes no model API calls.

## Alternatives considered

- Packaging as an installable wheel: unnecessary for a zipped directory and adds a build backend.
- A strict contract with no extra keys: the worked sample plans already carry fields such as
  `spend_usd` and `qualifying_outcomes`, and the problem statement asks for forecasts, so rejecting
  unknown keys would fail valid plans.
- Hard-coding model prices in the ledger: prices change and differ by run; a passed-in table keeps
  the report honest.

## Consequences

- Contract changes are made in one module and exercised by the sample-output integration test.
- Dataset updates need a manifest regeneration in the same commit.
- Agent and evaluator entry points were stubs when this was written; both are implemented now
  (ADR 0004 and ADR 0005).

## Status

Accepted

Date: 2026-12-13
