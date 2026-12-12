# 0003. Code owns every number, the model owns judgement

## Context

Each scored request asks for a budget plan built from cited records:

- allocations within caps, limits and budget;
- decision metrics with exact values and statuses;
- comparisons with feasibility figures;
- creative recommendations with timestamps.

The 37 worked samples show that every number follows from fixed rules:

- an `as_of` cutoff;
- latest-report-wins;
- `round(spend / n, 2)`;
- a global greedy fill in integer cents.

`docs/decision-rules.md` documents those rules, and code reproduces them exactly: 37/37 allocations
and 270/270 metric rows.

The scored set adds cases that no fixed rule can settle:

- tied candidates where only the creative decides (the shipped image, the footage window, the
  signed note);
- question-level conditions such as a shared cap, a block booking, a worst-case bound or a second
  gate;
- free-text rationale and findings.

The organisers penalise rule engines that pattern-match the question. Those parts need a model that
reads the question and inspects the creative.

## Decision

Deterministic code computes and checks every number. The model makes every judgement, and passes
it to the code as typed options.

- **Evidence tools.** These are plain Python and need no model:
  - `repository.py` loads a case;
  - `cutoff.visible_at` is the only constructor of a `CaseView`, so no tool can read past `as_of`;
  - `metrics.py` builds the decision-metric rows in the sample shape;
  - `allocation.solve` funds the plan and reports each candidate's rank, binding constraint and any
    ties;
  - `comparisons.py`, `testplan.estimate_test` and `evidence.py` provide the comparisons, the test
    estimates and the evidence references.
- **Judgement goes in as options.** The engine never parses the question text. When the question or
  a creative changes a rule, the model sets a field on `EngineOptions` (`campaign_agent/options.py`):
  - `shared_cap_usd`, `per_ad_value_usd` or `mode`;
  - `min_confirmed_outcomes`;
  - `exclude` or `force_only`, each with a reason;
  - `secondary_override`, `per_scope_secondary_limit` or `fixed_options`;
  - `exclude_report_ids` or `exclude_definition_prefixes`.

  Every option defaults to the behaviour the samples show.
- **Three roles.**
  - **Sonnet decides.** The agent model reads the question and the creatives, calls the tools,
    chooses options and writes the plan.
  - **Code checks.** The checker is deterministic code, `checker.check_plan`, not a model. It
    recomputes everything from the same evidence engine the tools use, under the options the model
    declared.
    - Hard violations go back to the model as a tool error for at most two repair rounds.
    - Soft findings must be fixed, or justified in the rationale.
  - **A Haiku judge reviews afterwards.** The judge sits in the evaluator and reads traces after the
    run. It checks what code cannot: whether the rationale and the creative claims follow from the
    cited evidence.

## Alternatives considered

- **The model computes the metrics itself** from the raw records in the prompt. This was rejected
  for four reasons:
  - Exact rounding and cent arithmetic are unreliable.
  - It must hold 5–20 report rows per case while also applying the cutoff and latest-wins.
  - Every number would need a second check anyway.
  - It spends tokens on arithmetic instead of judgement.
- **A rules engine with regexes over the question text** to switch modes, caps and exclusions. This
  is what an early research prototype did. It was rejected for three reasons:
  - The organisers penalise it.
  - It is brittle against paraphrase across 500 questions.
  - It cannot read creatives. The 64 creative-gated cases turn on what an image or video frame
    shows, which no text pattern can see.
- **Letting the model judge its own plan** instead of a code checker. This was rejected because the
  same failure modes that produce a wrong number also hide it from the model. Only a recomputation
  catches an over-cap line or an off-by-one rounding.

## Consequences

- Numbers are reproducible and tested:
  - golden tests on all 37 samples;
  - every one of the 500 scored default plans has no hard violations;
  - Hypothesis properties check the cutoff, solver feasibility, monotonicity in budget and that row
    order does not matter.
- The model's choices show up as typed options in the trace. A wrong answer can be traced either
  to a bad judgement (the wrong option) or to a bad rule (the engine), and each is fixed in its own
  place.
- Covering a new kind of question means adding an option and a test, not a prompt tweak. Options
  must stay small, explicit and default-off, so the default stays equal to the samples.
- Judgements the engine cannot verify, such as an exclusion reason or a creative match, are
  recorded but not checked by code. The Haiku judge reviews them afterwards, and the evaluation
  report must show them.
- The inferred rules (`[I]` in `docs/decision-rules.md`) are pinned by tests. A change to one of
  them must update the test and the rules document together.

## Status

Accepted

Date: 2026-12-13
