# Evaluation

- Requests: `requests.csv`, 3 cases evaluated; output `output.csv` with 3 parsed plans.
- Coverage: all 3 requests in the file have a plan.
- Agent models seen in traces: claude-sonnet-5-5. Judge model: claude-haiku-5-5.
- Date: 2026-12-13. Judge: live `claude-haiku-5-5`, spend cap $1, spent $0.0123.
- Verdict rule: `fail`: any deterministic fail finding, a judge mean below 1.0, or a coded fallback with a hard cause. `pass_with_warnings`: no fail, and either a warn finding or a judge mean from 1.0 up to (not including) 1.5. `pass`: no fail, no warn, and a judge mean of at least 1.5 or the judge off. Stub (offline) judge scores never count.

## Summary

| Verdict | Cases |
| --- | --- |
| pass | 1 |
| pass_with_warnings | 1 |
| fail | 1 |

Coded fallbacks: 0. Tool errors: 0. Cases where the agent set options: 0. Allocation equal to the solver's under the declared options: 2 of 3.

Pass rate by objective (`pass` only; no-fail also counts `pass_with_warnings`):

| Objective | Cases | pass | pass_with_warnings | fail | Pass rate | No-fail rate |
| --- | --- | --- | --- | --- | --- | --- |
| cost_per_outcome | 3 | 1 | 1 | 1 | 33.3% | 66.7% |

Repair rounds per case: 0 round(s): 3 case(s).

Findings by code (cases affected; one case counts once per code):

| Code | fail | warn | info | Cases |
| --- | --- | --- | --- | --- |
| comparison_not_retrieved | 1 | 0 | 0 | 1 |
| differs_from_solver | 0 | 1 | 0 | 1 |
| fundable_left_unfunded | 0 | 1 | 0 | 1 |
| ineligible_scope | 1 | 0 | 0 | 1 |
| peers_not_retrieved | 0 | 1 | 0 | 1 |
| performance_not_retrieved | 1 | 0 | 0 | 1 |
| unallocated_mismatch | 1 | 0 | 0 | 1 |
| unknown_comparison | 1 | 0 | 0 | 1 |

Judge: 3 cases scored, mean 1.75 (a Answers the question asked; b Options are justified; c Creative claims follow from evidence; d Comparisons credit only isolated elements; e Unsupported spend left unallocated; says what would change the plan).

## Cases

### case_a: pass
Reason: no fail or warn findings, judge mean 1.75. Objective: cost_per_outcome.
- Trace: 2 case_overview, 3 performance, 4 solve_allocation, 5 submit_plan; tool errors 0; repair rounds 0.
- Options set by the agent: none (defaults).
- Evidence, reasoning, decision: all ok
- Judge: a=2 b=n/a c=2 d=1 e=2 (mean 1.75)
  - d=1: The test changes two elements.

### case_b: pass_with_warnings
Reason: 1 warn(s): peers_not_retrieved. Objective: cost_per_outcome.
- Trace: 2 case_overview, 3 performance, 4 solve_allocation, 5 submit_plan; tool errors 0; repair rounds 0.
- Options set by the agent: none (defaults).
- Evidence:
  - [warn] `peers_not_retrieved`: The plan's text leans on a peer ad but get_peer_benchmarks was never called.
- Reasoning: ok
- Decision: ok
- Judge: a=2 b=n/a c=2 d=1 e=2 (mean 1.75)
  - d=1: The test changes two elements.

### case_c: fail
Reason: 5 fail finding(s): performance_not_retrieved, comparison_not_retrieved, unknown_comparison, ineligible_scope, unallocated_mismatch. Objective: cost_per_outcome.
- Trace: 2 case_overview, 3 submit_plan; tool errors 0; repair rounds 0.
- Options set by the agent: none (defaults).
- Evidence:
  - [fail] `performance_not_retrieved`: get_performance was not called successfully before the plan was submitted.
  - [fail] `comparison_not_retrieved` (comparison_nope): The plan analyzes 1 comparison(s) but get_comparisons was never called.
- Reasoning:
  - [fail] `unknown_comparison` (seq 3): comparisons[0]: comparison_nope does not exist or was reported after 2026-01-10; visible: ['comparison_1'].
- Decision:
  - [fail] `ineligible_scope` (seq 3): scope_2 is an ineligible scope; move the $20 to an eligible scope or leave it unallocated.
  - [fail] `unallocated_mismatch` (seq 3): unallocated_budget_usd is $70 but budget $100 minus allocations $20 is $80.
  - [warn] `differs_from_solver` (seq 3): allocation differs from solve() under the declared options: solver {'ad_1/scope_1': 50.0, 'ad_2/scope_1': 30.0}. Declare the option that explains the difference or use the solver result.
  - [warn] `fundable_left_unfunded` (seq 3): ad_1/scope_1 passes every gate and has $50 of room while budget remains; fund it or state why not.
  - [warn] `fundable_left_unfunded` (seq 3): ad_2/scope_1 passes every gate and has $80 of room while budget remains; fund it or state why not.
- Judge: a=2 b=n/a c=2 d=1 e=2 (mean 1.75)
  - d=1: The test changes two elements.
