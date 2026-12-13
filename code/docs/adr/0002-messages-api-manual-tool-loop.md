# 0002. Messages API with a hand-written tool loop

## Context

For each of the 500 requests the agent calls deterministic tools and then submits a budget plan,
which a checker validates before it is accepted. The submission needs per-case traces, a token and
cost ledger split by category (agent, judge), checker-driven repair rounds and runs that can be
replayed from the saved inputs. The model is Claude Sonnet 5.5 (judge: Claude Haiku 5.5), which
constrains the request shape:

- Forced `tool_choice` (`any` or `tool`) returns a 400, so a tool call cannot be guaranteed.
- Thinking cannot be disabled. Cost is controlled with adaptive thinking and `output_config.effort`.
- A reply can end with `stop_reason == "refusal"` instead of content.
- Thinking blocks are bound to the conversation: assistant content must be appended back unchanged
  and history must stay append-only.
- Sampling parameters (`temperature`, `top_p`, `top_k`) are not accepted.

## Decision

We drive the model with a hand-written loop on the Messages API (`campaign_agent/loop.py`) behind a
small `LLMClient` protocol (`campaign_agent/llm.py`).

- The loop executes every `tool_use` block of a turn, answers them all in one user message in
  order, and returns handler errors, unknown tools and schema-invalid arguments as `is_error`
  results instead of raising.
- The plan is submitted through a terminal tool. It was designed as `strict: true`, but the first
  live call was rejected ("compiled grammar is too large") for the submit schema, so strict mode is
  now a setting (`ORCH_STRICT_SUBMIT`, default off) and the loop validates the arguments against
  the schema itself (amended 2026-12-13, issue #19). Because a call cannot be
  forced, the prompt tells the model to submit through it; a turn that ends without a call gets one
  reminder, then fails with a typed cause.
- A `check` callback validates the submission. Violations go back as an `is_error` result naming
  exactly what to fix, up to `max_repair_rounds`; when they run out the last submission and its
  violations are returned so the caller decides.
- Every model call is recorded in the `UsageLedger` under its category, and every case writes a
  JSONL trace (`campaign_agent/trace.py`).
- Tools plus system prompt carry one cache breakpoint (they are identical across cases) and the
  newest message carries a second so each turn reads the previous one from cache.
- Server-side refusal fallback (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`) is
  available for the agent model behind `ORCH_REFUSAL_FALLBACK`, off by default. Without it a refusal
  ends the case with the `refusal` cause.
- `ScriptedLLM` lives in the package so tests and an offline demo run the real loop with no network.

## Alternatives considered

- Claude Managed Agents: state and the tool loop live on the server, so we could not apply our own
  checker between turns, would get coarser cost attribution, and would lose replayability from
  local inputs.
- The SDK tool runner (`tool_runner`, beta): it hides the loop. We need to intercept the terminal
  tool for the checker, count repair rounds, write a trace event per call and record usage per call;
  the runner exposes none of that without giving up its convenience.
- Forced tool choice for submission: rejected by the API on this model.
- Structured outputs for the final plan instead of a tool: the plan must pass through the checker
  and repair cycle inside the same conversation, which the tool-result channel gives us for free.

## Consequences

- We own loop correctness: message alternation, one result per `tool_use`, byte-identical assistant
  content and termination within `max_turns`. Hypothesis tests drive the loop with arbitrary
  scripts, including bad calls and refusals, to hold those invariants.
- The adapter is the only module that touches the SDK, so an SDK or model change is a local edit.
- Changing effort, tools or system text between calls invalidates the cache; they are fixed per run.
- The fallback path returns beta response types and `fallback` blocks, which are untested against the
  live API; turn it on only after a supervised trial.
- Revisit if the dataset grows enough that batch processing is worth losing the repair loop for.

## Status

Accepted

Date: 2026-12-13
