# 0005. Evaluator: deterministic checks first, a Haiku judge for the rest

## Context

The task asks for an evaluator that reviews every scored case from evidence retrieval to the
recommendation, and a usage report for the run that produced `output.csv`. Three facts shape it:

- Most of what makes a plan right is checkable by code: source ids and the cutoff, metric rows,
  comparison ids and arm numbers, test arithmetic, quotes and timestamps, eligibility, caps and
  budget reconciliation. The evidence engine and `checker.check_plan` already do this (ADR 0003).
- Some of it is not: whether the rationale answers the question that was asked, whether an option
  the agent set is justified by something it read, whether a creative claim follows from what it
  retrieved, whether a test isolates the element it credits, and whether the plan says what would
  change it.
- The evaluator runs after the fact over 500 cases, so its cost per case matters, and a verdict
  must be explainable from a trace without rerunning the agent.

## Decision

`campaign_agent/evaluate.py` runs deterministic checks per case, in three groups: evidence
(trace shows the brief, performance and the right supporting tools were retrieved; every cited
source id exists for the case and is visible at `as_of`), reasoning (metric rows against the
engine under the options the agent declared, comparison figures against `analyze_comparison`,
proposed-test design and arithmetic, quotes and timestamps via `claims`) and decision
(`check_plan`, secondary-limit funding, solver agreement, declared options, coded fallbacks).
Each finding has a severity (fail, warn, info), a short code and the trace step numbers or source
ids it refers to. Retrieval is checked by what a tool returns: ad copy and CTA text come with
`get_case_overview`, so only a video timestamp (needs `get_video_segments` or `inspect_creative`)
or an image or frame detail (needs `inspect_creative`) raises `creative_not_retrieved`. The
image rule fires only when the text says what an image, frame or shot shows or contains; naming
the image as something to keep fixed ("keep the image unchanged", `held_fixed: ["image"]`) does
not. Numbers in an analyzed comparison's finding are matched against the engine's pooled per-arm
values, each arm's per-delivery values (also in ineligible scopes), counts from earlier superseded
reports, the request's limit, budget and unit values, and the numbers in the question; ids,
dates, ranges, durations and explicit arithmetic on matched operands are not measurements, and
what remains is `comparison_number_unmatched`. Citing a limit that is reported but not yet in
effect is `info` (`announced_limit_cited_as_not_in_force`) when the citing evidence detail says it
is not in force, and stays a `warn` (`limit_not_in_force`) when it does not, or when an allocation
for that ad and scope equals the announced amount. An
analyzed comparison with no `varied` or `held_fixed`, and a proposed test with fewer than two
arms, no `varied`, no `held_fixed` or no decision rule, are fails with one code,
`comparison_incomplete`. By default only the requests that have an output row are evaluated and
the report states how many have no plan; `--require-all` (the full run) fails every absent case.
Tool names live in one mapping, `TOOL_NAMES`, and every missing or unknown
input becomes a finding instead of an error.

A judge (`evaluate_judge.py`, `claude-haiku-5-5` through `LLMClient`, category `judge`) then
scores five rubric items 0, 1 or 2, or n/a, with a one-sentence reason each. It sees a compact
packet that code builds: the question, objective, limit and budget, the final plan, the engine's
candidate table under the declared options, the options the agent set and the solver ties, the
tools called in order with their arguments, short excerpts of what the creative and segment tools
returned (at most 500 characters each, six calls), a `retrieval_coverage` note saying which
tool results cover which kind of claim (copy and CTA from the overview), and the deterministic
findings. Sub-requests for rubric item (a) come from the question text only, and items marked n/a
are left out of the mean (all five n/a means the judge adds nothing to the verdict). It does not see
full tool results, the raw dataset, the agent's reasoning or any other case. The rubric is a
stable system block so it can be cached; the packet is the user message. Output is requested with
a JSON schema (`output_config.format`) rather than a forced tool call, because forced tool choice
is rejected on the newest models.

The judge cannot override code. A verdict is `fail` for any deterministic fail finding, a judge
mean below 1.0, or a coded fallback with a hard cause; `pass_with_warnings` for warns or a judge
mean from 1.0 up to 1.5; `pass` otherwise. The judge's text is untrusted: it is parsed against the
schema, shortened, stripped of markup and only ever fills the rubric. A judge that is unavailable,
unparseable or over its spend cap adds a warning for that case. The offline judge (a scripted
client with a fixed rubric, used in CI) is recorded as a stub and never counts toward a verdict.

Live judging makes API calls and therefore needs a spend cap (`--max-spend-usd` or
`ORCH_MAX_SPEND_USD`); without one the CLI refuses before creating a client.

## Alternatives considered

- **A judge only.** One model call per case would be simpler, but it would re-derive numbers that
  code reproduces exactly, miss a misquoted CTA that a string comparison finds, and cost more
  tokens to be less reliable.
- **Code only.** Cheaper and fully reproducible, but it cannot say whether a rationale answers the
  question or whether a test isolates an element, which are what the problem statement asks the
  evaluation to review.
- **The agent's own model (Sonnet) as the judge.** Better at reading, about twenty times the cost
  per case at list prices, and the same family as the agent, so it shares more of its habits.
  Haiku is an independent and cheaper reader, and a packet that code has already narrowed keeps
  the task within what a small model does well.
- **Letting the judge adjust or cancel findings.** Rejected: a model's agreement must never turn
  a recomputed over-cap line into a pass.

## Consequences

- Every fail can be traced to a code, a message and trace steps, with no model in the loop. The
  judge adds scores and reasons only where code cannot see.
- Evaluating 500 cases costs one small call per case (a packet of roughly 4,000 to 9,000 characters,
  a system block of about 2,100) and the spend cap bounds it. Concurrent calls can overshoot the
  cap by at most the calls in flight.
- Known weakness: Haiku 5.5 is in the same model family as the agent, so it can share blind spots,
  for example approving a plausible reading of a creative that is wrong. Mitigations: code checks
  every claim it can; the report shows the options the agent set so a reader can audit them;
  and the evaluator is scored against the 37 worked answers (allocations, unallocated and metric
  rows) with its own small comparison, independent of the agent's scoring code. The judge's rubric
  scores for items (b) to (d) should be read as a triage signal, not a measurement.
- The judge sees only bounded excerpts of creative results, so a claim that depends on detail
  outside the excerpt can be scored down unfairly; the reason text names what was missing.
- Adding a tool means adding it to `TOOL_NAMES`; an unlisted tool is reported as `unknown_tool`
  and counts toward nothing.

## Status

Accepted

Date: 2026-12-13
