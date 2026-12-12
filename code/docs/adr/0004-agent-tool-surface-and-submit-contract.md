# 0004. Agent tool surface and submit contract

## Context

ADR 0003 splits the work three ways: Sonnet decides, deterministic code computes and checks, and
a Haiku judge reviews the traces afterwards. This ADR fixes what the model sees and sends.
It covers:

- the read tools;
- what the terminal tool accepts;
- how checker findings come back;
- what happens when a case does not finish.

The forces at play:

- **Every number is checkable.** The checker recomputes everything from one `CaseView`, so any
  number the model types is either redundant or wrong.
- **Constraints from the model and API** (ADR 0002):
  - forced tool choice is unavailable;
  - strict tool use guarantees schema-valid arguments only for schemas without unions, numeric
    or length constraints, and with `additionalProperties: false` on every object.
- **Every result is re-read.** Each tool result is read again on every later turn, so result size
  is paid repeatedly.
- **Every case needs a row.** All 500 cases need a row in `output.csv` even when a model call
  fails, and the run is capped by spend.

## Decision

**Tools.** Every tool reads the one `CaseView` built for the case by `visible_at`:

- `get_case_overview`, `get_performance` and `get_comparisons`, called together in the first turn;
- `get_video_segments`;
- `get_peer_benchmarks`;
- `inspect_creative`, limited to the case's own ads;
- `solve_allocation` and `estimate_test`, which preview the engine under options.

`get_performance` also returns the material the model must see in order to reject it:

- superseded reports;
- funnel look-alikes;
- results from ineligible scopes;
- limits announced but not yet in force.

Results are compact JSON.

**Submit contract.** `submit_plan` (strict) takes:

- `options`: the same object the preview tools take;
- the text: `rationale`, `creative_recommendations`, `comparisons`, `extra_evidence_refs` and
  `include_secondary_counts`.

The model never sends allocations, metric values, arm ids or test figures. Code works them out:

- it runs `solve(view, options)` and `build_plan`;
- for an analyzed comparison it fills the arm ids from the records;
- for a proposed test it computes `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`
  and `fits_deadline` from the stated prices and dates, the budget and the rollout.

To fit strict mode, every field is required. An optional value is a list of zero or one item, or an
empty string, and range checks run in code. `strict_schema_problems` lints the schema in tests.

**Findings.**
- **Hard.** `checker.check_plan` and `claims.verify_plan_text` run on every submission. Hard
  findings go back as a tool error every time, within `max_repair_rounds` (2).
- **Soft.** Soft findings go back once. If the model resubmits and the same soft finding remains,
  the plan is accepted and the finding is recorded in the trace and in the case outcome.
- **Repairs exhausted.** A last submission with only soft findings is accepted.

**Fallback.** When a case does not end in an accepted plan, `run_case` emits the engine's
default-options plan. This covers:

- hard findings left when repairs run out;
- reaching the turn limit;
- a refusal;
- truncation;
- no submission;
- an API error after the SDK's retries;
- an internal error.

The fallback is disclosed in three places:

- the rationale starts with "Engine default plan" and names the cause;
- the trace records `fallback: true` with the cause;
- the stored plan and the CLI summary count fallbacks.

Authentication errors stop the run instead, because every later case would fail the same way.

**Running.** `main.py`:

- runs cases concurrently;
- stores one plan per case;
- stops starting cases once the run directory's priced spend reaches `--max-spend-usd`;
- resumes without redoing finished cases;
- refuses a live run without a cap;
- writes a `MODE` file so that offline (scripted-policy) and live runs never share a run
  directory.

## Alternatives considered

- **The model writes the full plan (numbers included) and the checker rejects errors.** Every
  repair round would then be spent on arithmetic the code already did. A model under repair also
  tends to "fix" one number by moving another. Sending numbers adds no information, because the
  checker would only accept the values code computes.
- **Return soft findings every time, or never.** Every time, a justified soft finding (for example
  a tie the model settled from the creative in a way the heuristic does not recognise) would burn
  all repair rounds and end in a fallback. Never, the model would not learn about a likely mistake
  such as an unquoted claim or an unresolved tie. Once is enough to prompt a second look and still
  leaves the judgement with the model.
- **No coded fallback: write an empty row or drop the case.** Either breaks the output contract,
  or loses a case whose default answer is right more often than not: the default options
  reproduce all 37 samples. Disclosure keeps the fallback honest for the evaluator.
- **Optional properties or nullable unions in the submit schema.** Strict mode limits these, and
  the limits apply across all strict tools. Lists of zero or one item express the same thing
  inside the documented subset.

## Consequences

- The model's output is small: options plus text. Any wrong number is a bug in code, which tests
  can find.
- What stays nondeterministic is the model's choices:
  - which options it sets;
  - which records it cites beyond the automatic ones;
  - the wording of the rationale, findings and recommendations;
  - whether it inspects creatives.

  For the same options, everything else (allocations, metrics, references, feasibility) is
  deterministic. Concurrency changes the order in which usage records are written, but no plan.
- Judgement errors stay possible. Examples are a missed shared cap, an exclusion for the wrong
  reason, or a misread creative. Code cannot catch these. The trace shows the options and reasons,
  and the Haiku judge reviews them afterwards.
- The submit schema and the system prompt are part of the cached prefix and must stay identical
  across cases. Case data goes only in the first user message and in tool results.
- The coded fallback cannot settle question-specific families (creative-gated choices, shared
  caps, block bookings). A high fallback count is therefore a quality problem even when the output
  is valid, and the run summary reports it.

## Status

Accepted

Date: 2026-12-13
