# Campaign budget agent

This is an agent that answers each marketing request in the challenge with a budget plan: which ads to fund, in which placements, how much, what stays unallocated, and why. The work is split three ways. Claude Sonnet 5.5 decides: it reads the request and the creatives and chooses how the special rules in the request apply. Deterministic code computes every number (metrics, allocations, test costs) and checks every plan before it is accepted. Claude Haiku 5.5 reviews the finished traces afterwards, in the evaluator, for the things code cannot check. The reasoning behind this split is in [ADR 0003](docs/adr/0003-code-owns-numbers-model-owns-judgement.md).

## Setup

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From this directory (`code/`):

  ```bash
  uv sync --frozen
  ```

  `uv.lock` pins every dependency. Without uv you can install the three runtime packages with `pip install anthropic python-dotenv "pydantic>=2"`, but versions are then not pinned, and the project has no build backend, so `pip install .` does not work. The test tools (pytest, hypothesis, ruff, mypy) are in the `dev` group of `pyproject.toml`.
- `ffmpeg` and `ffprobe` must be on `PATH`. The `inspect_creative` tool uses them to cut frames from videos (`creative.py`). Extracted frames are cached under `code/.cache/` (override with `ORCH_CACHE_DIR`); delete that directory before packaging.
- The dataset is not in `code.zip`. By default the code reads `<repo root>/dataset/`, where the repo root is the parent of `code/`. If you unzip this archive into a directory called `code/` next to the kickoff `dataset/`, nothing else is needed. Otherwise set `ORCH_DATASET_DIR=/path/to/dataset`.
- The API key is read from `ANTHROPIC_API_KEY`, either from the environment or from a `.env` file at the repo root (the parent of `code/`, not `code/` itself). `.env.example` shows the format. The key is never stored in settings, traces or reports, and `.env` must not be committed or zipped.

## Reproduce `output.csv`

One command runs the full scored set. A live run refuses to start without a spend cap, set either with `--max-spend-usd` or `ORCH_MAX_SPEND_USD`:

```bash
uv run python main.py --max-spend-usd <cap in USD>
```

This calls the Anthropic API for each of the 500 requests in `dataset/marketing_requests.csv`, four cases at a time by default (`--concurrency`). It stops starting new cases once the run's priced spend reaches the cap. The cap counts spend already recorded in the run directory, so it is a limit for the whole run, not per invocation. The pilot cost per case (see [Cost and nondeterminism](#cost-and-nondeterminism)) is a guide for choosing it.

What it writes:

- `output.csv` at the repo root, and only for a live run over the full scored file. Offline, partial (`--cases`, `--limit`) and sample runs write `<run dir>/output.csv` instead, and a non-live run refuses to write the root file. The file is checked by `validate_output.py` against the request list and the header, and the command exits non-zero if it fails.
- The run directory `code/runs/live/` (or `code/runs/<name>` with `--name`), containing:
  - `plans/<case_id>.json`: the accepted plan for each finished case, with the options chosen, the turn and repair counts, and whether it is a fallback;
  - `traces/<case_id>.jsonl`: the scored agent trace for each case (request, every model call, every tool call and result, checker findings, final outcome);
  - `usage.jsonl`: one line per model call, appended as it happens, so a crashed run loses nothing;
  - `MODE`: `live` or `offline`. The two never share a run directory.

If the run stops (spend cap, a crash, an authentication error, Ctrl-C), run the same command again with `--resume`. Finished cases are kept and only the rest are run. Add `--retry-fallbacks` to also rerun the cases that ended in the coded fallback (described below), for example after a transient API outage. Raise the cap if the cap was the reason it stopped. The command prints a per-case line, a count of outcomes and a token and cost table.

Offline mode (`--offline`) replaces the model with a scripted policy that submits the engine's default options and calls no API. It exists for CI and for a demo without a key. It is not the submitted run: it cannot settle a tie, a shared cap or a creative question, and it prints a warning to that effect. For example:

```bash
uv run python main.py --offline --requests ../dataset/sample_marketing_requests.csv --name demo
```

### Evaluate and score

The evaluator reads the output, the traces and the usage ledger of a finished run and writes `evaluation/evaluation.md`, `evaluation/usage_report.md` and `evaluation/evaluation.json`. For the full live run:

```bash
uv run python evaluation/main.py \
  --output ../output.csv --requests ../dataset/marketing_requests.csv \
  --traces runs/live/traces --usage runs/live/usage.jsonl \
  --judge live --max-spend-usd <cap in USD>
```

`--judge off` runs only the deterministic checks and needs no key. `--judge offline` adds a scripted stand-in for the judge whose scores never count toward a verdict; it exists for CI. `--judge live` calls Haiku once per case and needs a cap; its calls are recorded in `evaluation/judge_usage.jsonl` and added to the usage report. By default the reports overwrite the placeholders in `code/evaluation/`; pass `--report-dir` to write elsewhere.

The 37 worked answers in `dataset/sample_output.csv` belong to the sample requests, so they are used for a pilot rather than the scored run. Run the agent on `dataset/sample_marketing_requests.csv`, then score it:

```bash
uv run python -m campaign_agent.scoring runs/<name>/output.csv --expected ../dataset/sample_output.csv
```

This compares allocations, unallocated budget, decision-metric rows, comparisons, creative recommendations and evidence references with the worked answers, prints a per-case table, and writes `<output>.score.json`. Free text is not scored. The same `--expected` option works on the evaluator and adds an agreement line per case.

## How it works

One case, in order:

```text
request -> cutoff gate -> CaseView
   turn 1:  get_case_overview + get_performance + get_comparisons
   turn 2:  solve_allocation (defaults) -> candidates, binding limits, ties
   turn 2+: solve_allocation (options) / inspect_creative / get_video_segments /
            get_peer_benchmarks / estimate_test, only when the request calls for them
   last:    submit_plan(options + text)
              -> code builds allocations, metrics, test figures, evidence refs
              -> checker.check_plan + claims.verify_plan_text
                   hard finding: back to the model, up to 2 repair rounds
                   soft finding: back once; if kept with a reason, accepted and recorded
              -> accepted plan                      or  coded fallback plan (disclosed)
```

The model is given the request and then calls tools (defined in `tools.py`) that read one `CaseView` of the data. It calls `solve_allocation`, which runs the solver in `allocation.py` under a set of typed `EngineOptions`: a shared cap, a value per outcome, a single-block or full-budget mode, an exclusion with a reason, a creative-forced choice, fixed booking options, a worst-case secondary bound, and so on. All options default to the behaviour shown by the worked samples, and the engine never parses the question text; the model reads the question and sets the option. When the solver reports a tie, the model inspects the creatives (`inspect_creative` shows frames and images to a vision model) and settles the tie with an option, never by ad id.

`submit_plan` carries only the options and the text: rationale, creative recommendations, comparison findings and extra evidence references. The model never sends an allocation, a metric value, an arm id or a test cost. Code runs the solver under the options, builds the metric rows, fills arm ids from the records and computes each proposed test's cost, available budget and fit ([ADR 0004](docs/adr/0004-agent-tool-surface-and-submit-contract.md)). The tool schema is therefore small, and any wrong number is a bug in code rather than in the model.

The checker (`checker.py`) recomputes the whole plan from the same evidence under the options the model declared. `claims.py` checks every quoted string and video timestamp against the case's records: a quote contradicted by the sources or a timestamp outside its video is a hard finding, and a quote nothing confirms is a soft one. Hard findings go back to the model as a tool error naming exactly what to fix. If repairs run out, or the case ends in a turn limit, a refusal, a truncation, no submission, an API error or an internal error, `run_case` writes the engine's default-options plan instead. That fallback is disclosed in three places: the rationale starts with "Engine default plan" and names the cause, the trace records `fallback: true` with the cause, and the stored plan and the run summary count fallbacks. An authentication error stops the run, since every later case would fail the same way.

The cutoff gate is `cutoff.visible_at`. It is the only way to build a `CaseView`, and every tool and the checker read through it. A record exists for a case only if it was reported on or before the request's `as_of` date; the same day counts. For each delivery, the latest visible report wins, even when it is pending, and an ad limit applies only if it is effective by `as_of`. Limits announced but not yet in force are shown to the model for the narrative but never bind. The trace records how many rows the cutoff hid. A pending result is never funded. The rules are listed in [docs/decision-rules.md](docs/decision-rules.md).

## How comparisons are used

A comparison is an A/B test in the database; there are two kinds.

**Completed tests.** `get_comparisons` lists the tests visible at `as_of`. Code pools an arm that spans several deliveries (sums of spend, outcomes, numerators and denominators) and gives each arm's primary and secondary result with its counts, plus the recorded changed element, held-fixed list and assignment notes. The model judges whether the pooling is supported by the notes and whether the test isolates one element. It credits an element only when the test changed that element alone; if two things changed, the finding says the result compares whole ads and credits neither. The plan's analyzed entry uses the recorded `comparison_id`, and code fills the arm ids and checks the cited figures against the engine. A comparison feeds a funding choice only through the same rules as other evidence: a pending secondary result is not a pass.

**Proposed tests.** When the request asks for a test, the model names a single varied element, lists what is held fixed (audience, placement, offer, copy, CTA, spend per arm), and writes a decision rule that uses both the primary metric and the secondary limit ("switch if the primary improves and the secondary stays at or below the limit after both arms settle"). If the request gives prices, a start date or a result date, the model calls `estimate_test`; at submission, code computes the cost, the budget left after the rollout allocations, whether the cost fits, and whether the result date (delivery days plus review days, with enough people per arm) lands by the stated date ([decision rules, section 6](docs/decision-rules.md)). A proposed test that changes a creative element must come with a creative recommendation giving the edit itself.

## How the evaluator reviews decisions

`evaluation/main.py` runs per case, from the trace and the output, without rerunning the agent ([ADR 0005](docs/adr/0005-evaluator-deterministic-checks-plus-haiku-judge.md)). Deterministic checks come in three groups:

- **Evidence:** the trace shows that the brief, the performance data and the supporting tools were retrieved, and every cited source id exists for the case and is visible at `as_of`.
- **Reasoning:** metric rows against the engine under the declared options; comparison figures against the analysis; proposed-test design and arithmetic; quotes and timestamps.
- **Decision:** the plan against the checker, secondary-limit funding, solver agreement, the declared options and any coded fallback.

Each finding has a severity (fail, warn, info), a code and the trace steps or source ids it refers to. The Haiku judge then scores five rubric items 0, 1 or 2 (or n/a) with a one-sentence reason each: the rationale answers the question; each declared option is justified; creative claims follow from retrieved evidence and cite an exact reference; comparison findings credit an element only when the test isolates it; unsupported spend stays unallocated and the plan says what would change it. It sees a compact packet built by code (question, plan, options, tool sequence, short creative excerpts and the findings), not the raw data.

Verdicts: `fail` for any deterministic fail finding, a judge mean below 1.0, or a fallback with a hard cause; `pass_with_warnings` for warns or a judge mean from 1.0 to below 1.5; `pass` otherwise. The judge cannot override code, and its text is parsed against a schema and shortened. `evaluation.md` has a summary and one verdict per scored case with its reasons, the findings by group, the options the agent set, the tools called and the judge's scores. `usage_report.md` has model calls, tokens and cost by model and category for the run that produced the CSV and for the evaluation calls, the price table used, and any unpriced calls.

## Invariants and tests

- Nothing after `as_of` is read; the cutoff is applied in one place.
- A pending or unavailable result is never funded; money a cap blocks stays unallocated.
- The plan reconciles: allocations plus unallocated budget equal the request budget, in integer cents, within every scope cap, ad limit and shared cap.
- Code computes every number; the model sends options and text only.
- `output.csv` at the repo root is written only by a live, full run over the scored file, never by hand, and it is validated before the command exits with success.
- There is no case-specific logic: no branch on a case id, and no pattern matching on question text.

Tests run without an API key and make no model call. Run them from `code/`:

```bash
uv run pytest -m unit          # fast, isolated, per module
uv run pytest -m property      # Hypothesis properties (cutoff, solver feasibility, loop invariants)
uv run pytest -m integration   # reads the real dataset/; needs ffmpeg
```

The integration tier includes the golden test (`tests/integration/test_engine_golden.py`): the engine reproduces the 37 worked answers, including allocations, unallocated budget and every metric row. A SHA-256 manifest of the dataset fails the tests if an input file changes. CI also runs `ruff check`, `ruff format --check`, `mypy` in strict mode, and requires 85% coverage.

## Cost and nondeterminism

Defaults are in `config.py` and can be overridden with `ORCH_*` variables (`ORCH_AGENT_MODEL`, `ORCH_JUDGE_MODEL`, `ORCH_AGENT_EFFORT`, `ORCH_JUDGE_EFFORT`, `ORCH_MAX_TOKENS`, `ORCH_MAX_TURNS`, `ORCH_MAX_REPAIR_ROUNDS`, `ORCH_CONCURRENCY`, `ORCH_REFUSAL_FALLBACK`, `ORCH_STRICT_SUBMIT`, `ORCH_PRICES`, `ORCH_MAX_SPEND_USD`). The agent is `claude-sonnet-5-5` at medium effort and the judge is `claude-haiku-5-5` at low effort, with at most 12 turns and 2 repair rounds per case. The API does not accept sampling parameters, so there is no temperature to fix. Prices are in `DEFAULT_PRICES` in `config.py`, in USD per million tokens, and the usage report states the table it used. Calls whose model has no price are listed as unpriced and cost zero in the totals.

Pilot figures (2026-12-13, Sonnet 5.5 agent, not the final run): on ten worked samples, allocations, unallocated budget and all 52 metric rows matched the worked answers, and comparison entries matched, with no repairs and no fallbacks. A case took about 2.8 model calls and about $0.039. Seven scored cases from the judgement families (shared cap, single block, full-budget alternative, creative tie, creative gate, worst-case bound, fixed options) all resolved to the expected option choice. The Haiku judge cost about $0.0006 per case. The final run's figures are in `evaluation/usage_report.md`.

### The submitted run

The submitted `output.csv` comes from one live pass over the 500 requests on 2026-12-13, with the prompt and code in this archive.

- 500 plans submitted by the agent, no coded fallbacks, 1,362 Sonnet calls, $15.99 (about $0.032 per case). The pass was started on 100 cases and continued with `--resume` for the other 400; no case was run twice.
- `output.csv` was written by the run command from that pass. No row was edited by hand, and no row was chosen from another attempt.
- `evaluation/usage_report.md` covers that pass plus the judge calls that produced `evaluation/evaluation.md`. An earlier judge pass over the same output ($0.23) and the pilots described above are not in it.

After the run, a review of 74 cases (every case where a creative decided the plan, plus the lowest judge scores) found no plan it disagreed with. It did find 12 cases where the agent sampled a whole video when only a window of it is played. A revised prompt that inspects the played window was tried on 21 cases: 19 kept the same allocation with better evidence, and 2 changed to an empty allocation that the records do not support. Those results are not in the submission, and the revised prompt is not in this archive, so that the shipped prompt is the one that produced every row. The revised wording is in the repository history (pull requests 28 and 29) as tested follow-up work.

What varies between runs: the model's wording (rationale, findings, recommendations), which extra records it cites, whether it inspects a creative, and the options it chooses on judgement cases. What does not vary: for the same options, allocations, unallocated budget, metrics, evidence references and test figures, because code computes them. Concurrency changes the order of lines in `usage.jsonl` but not any plan. A rerun can therefore differ in text and, on a hard judgement call, in an option and the numbers that follow from it. Fallback counts can differ with API availability.

What is cached: the Anthropic prompt cache holds the tools and system prompt (identical for every case) and the latest message of each turn, which lowers cost and shows in the cache columns of the usage report. Creative frames are cached on disk by file hash. Nothing else is cached, and results are not reused between runs except through `--resume`.

## Layout

```text
main.py                 entry point for a run (campaign_agent/run.py)
evaluation/main.py      entry point for the evaluator
evaluation/             evaluation.md, usage_report.md (placeholders until the full run is evaluated)
pyproject.toml, uv.lock dependencies, pinned
.env.example            names the one secret, ANTHROPIC_API_KEY
docs/                   decision-rules.md and ADRs 0001 to 0005
tests/                  unit, property, integration
campaign_agent/
  run.py, agent.py      run CLI, per-case driver and the coded fallback
  loop.py, llm.py       hand-written tool loop and the only module that touches the SDK
  tools.py, submission.py  the agent's tools; the submit_plan schema and its translation
  prompts/system.md     the system prompt
  config.py, paths.py   settings and prices; dataset location
  repository.py, cutoff.py  read-only data access; the as_of gate
  metrics.py, allocation.py, options.py  metrics, the solver, the typed options
  comparisons.py, testplan.py, evidence.py  A/B analysis, test feasibility, evidence refs
  checker.py, claims.py, creative.py  plan checks, quote and timestamp checks, frame extraction
  contract.py, writer.py, validate_output.py  output contract, CSV writing, final validation
  trace.py, usage.py    per-case traces, usage ledger and prices
  evaluate*.py          evaluator: checks, judge, run, reports, CLI
  scoring.py            comparison with the worked answers
  offline.py            the scripted policy for --offline
```

The run writes traces to `code/runs/<name>/traces/`, not to a top-level `traces/` directory, and `runs/` is git-ignored. Zipping `code/` as it stands would therefore carry them as `runs/live/traces/`, together with plans, the ledger and a copy of the CSV. The reviewer-facing layout (`traces/` and `evaluation/` at the archive root) needs a copy step after the full run and the evaluation: `cp -r runs/live/traces traces`, and remove `.cache/` and `.env` from the staged files.

## Limits and known weaknesses

- Creative reference wording does not always match a human's. The reference for an edit (a timestamp window, a quoted sentence or an image detail) is checked against the records, but which sentence or window a person would choose differs, and wording is not scored by code.
- The judge is in the same model family as the agent and can share its blind spots, for example accepting a plausible but wrong reading of a creative. Its scores are a triage signal. Code checks every claim it can, and the report shows the options the agent set so a reader can audit them.
- Ties settled from a creative depend on the vision model reading the frames correctly, and the judge sees only short excerpts of what the creative tools returned. Code cannot verify the reading; it can verify quotes and timestamps only.
- The strict tool schema for `submit_plan` was rejected by the API ("compiled grammar is too large"), so strict mode is off by default (`ORCH_STRICT_SUBMIT`) and the loop validates the arguments in code instead. A submission that fails the schema comes back to the model as an error and does not use a repair round, so only the turn limit bounds it; a value that fails a range check in code (`invalid_submission`) does use one.
- The coded fallback cannot settle question-specific families (creative-gated choices, shared caps, block bookings), so a high fallback count is a quality problem even when the CSV is valid. The run summary and the evaluator both report it.
- The text-claim check rejects an exact quote of an event name that the tools returned (for example `test_drive_booked`), because event names are not among the texts it compares quotes with. In the submitted run this cost a repair round in 8 cases; the model reworded and resubmitted, and no wrong plan was traced to it. Found in review after the run and left unfixed so that this code is the code that produced the output ([issue 34](https://github.com/smk762/orchestrate-dec26/issues/34)).
- The same check reads a clock time or a ratio in a creative reference ("10:01 AM", "9:16") as a position in the video and rejects it as outside the video. In the submitted run this cost a repair round in 2 cases, and the model dropped a detail it had correctly seen in the frame. Allocations were not affected. Left unfixed for the same reason ([issue 35](https://github.com/smk762/orchestrate-dec26/issues/35)).
- Rules marked inferred in `docs/decision-rules.md` have no worked answer to confirm them; tests pin them, but they are judgements about the data.
