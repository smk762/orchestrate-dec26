# Decision rules: from dataset records to the expected answer

These are the rules the evidence engine (`campaign_agent/repository.py`, `cutoff.py`, `metrics.py`,
`allocation.py`, `comparisons.py`, `testplan.py`, `evidence.py`, `checker.py`) implements. They were
derived from the 37 worked samples in `sample_output.csv`, plus a scan of the 500 scored requests.

Labels:

- **[V]** verified: code reproduces `sample_output.csv` exactly
  (`tests/integration/test_engine_golden.py`).
- **[I]** inferred: no expected answer exists for scored cases. The behaviour is pinned by a test in
  `tests/integration/test_inferred_rules.py` or `tests/unit/test_engine_units.py`, so a change is
  deliberate.

The engine never reads the question text. When a question changes a rule, the model reads it and
passes an explicit `EngineOptions` field (`campaign_agent/options.py`). Every option defaults to
the behaviour the samples show.

## Golden results [V]

| Field | Match |
| --- | --- |
| allocations (as a set) | 37/37 |
| allocations (list order) | 36/37: case_01 is hand-written and lists them in another order |
| `unallocated_budget_usd` | 37/37 |
| decision-metric rows (ad, scope) | 37/37 |
| primary value and status; secondary value and status; `meets_limit` | 270/270 each |
| `spend_usd`, `qualifying_outcomes` | 266/266 (case_01 omits them) |
| secondary numerator and denominator (case_636, case_637) | 4/4 |
| sample plans passed through `check_plan` | 37/37 with no violations, hard or soft |

The rationale, findings and creative wording are free text, so the engine does not reproduce them.

## 1. Cutoff (`cutoff.visible_at`)

`visible_at(case, as_of)` returns a `CaseView`. It is the only way to build one: the constructor
rejects a direct call. Every other module reads the case through this view.

- **Outcome and secondary reports [V].** A report counts if `reported_on <= as_of`; the same day
  counts. For each (delivery, event) or (delivery, metric), the latest visible row wins, even when
  it is pending. In 30 samples a secondary row is reported between `as_of` and the deadline, and
  every one of them is `pending` in the expected answer. Example: case_189, where the latest row is
  pending although an earlier row was settled.
- **Ad limits [V on samples; I on scored].** A limit applies if `effective_on <= as_of`. For each
  (scope, ad) the latest `effective_on` wins. Ties go to the later `reported_on`, then the higher
  `limit_id`.
  - 68 scored limits are reported by `as_of` but take effect later ("Next allocation window…").
    The view keeps them in `announced_limits`, for the model's narrative only. They never bind.
    Example: case_62.
- **A/B rows and video segments [I].** These count if `reported_on <= as_of`. Every row in the data
  meets this anyway.
- **Deliveries [I].** A delivery counts if `delivery_date <= as_of`. No delivery in the data is
  dated later.
- **Hidden-row counts.** `CaseView.hidden_counts` records how many rows the cutoff removed, per
  table, so a trace can show that the cutoff was applied.

## 2. The qualifying outcome and the secondary metric [V]

- The qualifying outcome is the outcome row whose `event == request.success_event`. It is always
  `stage = 'outcome'`.
- Funnel look-alikes are never counted. These are planning-deck credits, sandbox dashboard rows,
  outbound clicks, engaged sessions and installs: 34, 19 and 19 rows of decoys.
- The secondary metric is the row whose `metric == request.secondary_metric`. In 10 scored cases a
  delivery carries a second secondary metric (for example an audited share with `>=`). Only the one
  the request names is used.
- **Operational dashboard rows [I].** These rows are not excluded by default. Two scored cases
  (case_164, case_323) say a signed reconciliation governs over an "Operational dashboard export"
  row.
  - The model can pass `exclude_definition_prefixes=["Operational dashboard export"]`, or
    `exclude_report_ids=[...]`.
  - Each `MetricRow` exposes `outcome_report_ids`, and each `OutcomeReport` exposes
    `measurement_definition`, so the model can see which row was used.
  - Example: in case_164, ad_01 has 27 outcomes by default and 23 with the exclusion.

## 3. Metric values (`metrics.compute_metrics`)

| Objective | Primary value | Unit | Efficiency used for ranking |
| --- | --- | --- | --- |
| `cost_per_outcome` [V] | `round(spend / n, 2)` | USD | spend / n, ascending |
| `net_value` [V] | `round(n * (value - incentive) - spend, 2)` | USD | net / spend, descending |
| `max_confirmed_outcomes` [V] | n (written as an int) | count | spend / n, ascending |

- **Rounding [V].** The engine uses Python `round` on the float, so 82/16 = 5.125 becomes 5.12.
  Adding an epsilon gave 9 mismatches.
- **Secondary value [V].** `round(100 * numerator / denominator, 2)`, unit `percent`. `meets_limit`
  compares with the request operator, and equal to the limit passes. Example: case_38, where
  82/1025 = 8.0 meets `<= 8`.
- **Statuses.**
  - `pending` [V]: the latest row has a NULL count or numerator. The value and `meets_limit` are
    then null.
  - `unavailable` [I] applies when:
    - a delivery in the pair has no visible report;
    - n = 0 for `cost_per_outcome` (10 scored cases, for example case_55);
    - the denominator is 0;
    - `net_value` has no outcome value.
  - When a pooled pair has both a pending report and a missing one, unavailable wins.
- **Pooling [I].** When one ad has several deliveries in one scope, spend, outcomes, numerators and
  denominators are summed. This happens in 10 scored cases, for example case_107: 168 outcomes,
  $582.48, 80/936.
- **Per-ad value (`per_ad_value_usd`) [I].** This replaces the request's outcome value for named
  ads, with the incentive still deducted.
  - Examples: case_36, case_44 and case_158 ($22 against $25); case_296, case_532 and case_569
    ($18 against $25).
  - With $18 against $25, the leader changes.
- **Rows [V].** There is one row per (ad, scope) for every client ad that has a delivery in an
  eligible client scope. This includes scopes with cap 0, and ads that fail or are pending.
  Ineligible and peer scopes get no row.
  - `decision_metric_dict` writes the sample field order.
  - `include_counts=True` adds `numerator` and `denominator`, as in case_636 and case_637.

## 4. Allocation (`allocation.solve`)

### Default mode `greedy` [V: 37/37]

1. **Gate.** A pair is a candidate only if every check passes, taken in this order:
   1. it is not excluded and passes `force_only`;
   2. the primary is not pending;
   3. n > 0;
   4. the primary is not unavailable;
   5. n meets `min_confirmed_outcomes`;
   6. the secondary is confirmed and meets the limit. `secondary_override` and
      `per_scope_secondary_limit` can replace this test.
2. **Rank.** Candidates are sorted globally by efficiency, not per scope. The alternatives fail on
   the samples:
   - scope-first ordering fails 3;
   - largest cap first fails 5;
   - smallest cap first fails 2;
   - sorting by secondary rate fails 6;
   - ranking net value by the absolute amount fails case_12.
3. **Fund.** Walking the ranked list, each candidate gets the smallest of:
   - the remaining scope cap;
   - the ad limit in force;
   - the remaining shared cap;
   - the remaining budget.

   A NULL scope cap means uncapped (73 scored cases, for example case_38). A limit of 0 blocks the
   ad in that scope only (case_17, case_35). The next ad fills what a binding ad limit leaves in a
   scope (case_16, case_26).
4. **Money.** All arithmetic is in integer cents. Whole dollars are written as an int.
   `unallocated_budget_usd` is the budget minus the sum of allocations.

Each `CandidateDecision` carries its rank, efficiency, amount and `binding`: the constraint that
stopped it, or the gate that excluded it. `AllocationResult.ties` lists candidates whose efficiency
ties exactly. Ties occur in 31 scored cases. They are deliberate and are settled from the creative,
never by ID.

### Options that change the allocation [I]

| Option | Effect | Scored cases |
| --- | --- | --- |
| `shared_cap_usd`, `shared_cap_ad_ids` | Adds one cap across the listed ads. Use the latest cap dated on or before `as_of`. | 18 (case_82: 110 → ad_135 $72, ad_136 $38, $15 unallocated) |
| `mode="single_block"` | Funds the one passing block whose price is the current ad limit and has the highest projection, `floor(price * n / spend)`. Ties go to the better greedy rank. | 10 (case_54: ad_41 $150, 11 against 7, $10 left) |
| `mode="full_budget_alternative"` | Each block is an alternative. Net = `floor(price * n / spend) * (value - incentive) - price`. Funds the best positive one, or nothing. Value comes from `per_ad_value_usd` (read from the limit reason) or the request. | 10 (case_59 → ad_101; case_470 → empty) |
| `min_confirmed_outcomes` | Requires n ≥ k before funding. | 40 (the default is already right) |
| `exclude` (with a reason) | Removes an ad, or an ad in one scope, for example a failed second gate or a creative mismatch. | case_382, case_429; creative families |
| `force_only` | Restricts candidates to the listed targets. | Creative-gated families |
| `secondary_override` | Replaces a pending secondary with an adjudicated count, for example a worst-case bound. | case_642 (2/100 → ad_191), case_643 (3/100 → ad_107) |
| `per_scope_secondary_limit` | Uses a stricter limit in a named scope. | case_442 |
| `fixed_options` | When non-empty, the solver chooses among the question's booking options instead (result mode `fixed_options`). It picks the feasible option with the most projected outcomes, then the lower cost, then the name. | case_293 (Seattle + Boston $60 each), case_442 (bundle $42/$58, $20 left) |

## 5. Comparisons and segments (`comparisons.py`)

- **Analyzed comparisons [V on case_01 and case_32].**
  - `list_comparisons` returns every A/B test with rows visible by `as_of`.
  - `analyze_comparison` gives each arm's pooled metric, `changed_element`, `held_fixed` and the
    assignment notes. The model judges whether the change was isolated: case_32 changed two
    elements, so neither can take the credit.
- **Segments [V on case_34].** `segment_stats` computes CTA per 100 playbacks as
  `cta_clicks / playbacks_at_start * 100` (29/549 = 5.28), plus retention.
  - The reference is `mm:ss` joined by an en dash. Decimals are shown only when needed:
    `00:03–00:04`, `00:04–00:07.8`.
  - Segment times are measured from the start of the source video. In case_71, ad_201 plays
    31.7–35.8 s of the same mp4.

## 6. Proposed tests (`testplan.estimate_test`)

- **Budget [V on case_636 and case_637].**
  - `estimated_cost_usd` = arms × media per arm + one-time fees, or a stated total price.
  - `available_for_test_usd` = budget − rollout allocations.
  - `fits_budget` = cost ≤ available. Example: 50 against 60 fits; 50 against 30 does not.
- **Deadline [I].**
  - Result date = start + ceil(needed per arm / assignable per arm per day) + review days.
  - `fits_deadline` requires that date to be on or before the due date, and enough audience per
    arm.
  - Example, case_50: start Jan 28, 15 needed at 18 a day, 2 review days, so the result is Jan 31
    and it fits.
  - The inputs come from limit reasons, which the model reads and passes in.

## 7. Evidence references (`evidence.evidence_refs`) [V on cases 02–31]

The references are cited in this order, with duplicates removed:

1. the case;
2. each eligible scope ("Eligible placement in the Northeast. Spend cap $N.");
3. for each metric row, the outcome report and the secondary report used, including pending ones
   ("… is pending. Expected Mon D.");
4. the ad limit in force for each pair, with its reason;
5. one delivery for each funded pair.

The model adds trap deliveries, ads, comparison IDs and segment IDs through `extra_evidence_refs`.

## 8. Checker (`checker.check_plan`)

`check_plan` recomputes from the same `CaseView` and returns `Violation(severity, code, message)`.
Each message names the fix.

- **Hard violations.** The plan is wrong and must be repaired.
  - Wrong case; unknown, peer or ineligible ad or scope.
  - A non-positive or duplicate line, or a line with no evidence.
  - Funding a pair that is gated out, unless a declared fixed-option line covers it.
  - Going over the scope cap, ad limit, shared cap or budget, or an unallocated amount that does
    not add up.
  - A verdict with no value.
  - Metric values that do not match the engine.
  - Unknown comparisons or arms, or test feasibility figures that do not match `estimate_test`.
  - Citing a source that is not visible at the cutoff.
- **Soft findings.** The model must fix these or justify them in the rationale.
  - A missing metric row.
  - An allocation that differs from the solver under the declared options.
  - A fundable candidate left unfunded in greedy mode.
  - A tie with nothing to settle it: no creative recommendation with a reference, and no
    `exclude` or `force_only` naming a tied ad.

On the scored set, the default plan has no hard violations in any of the 500 cases. The only soft
finding is `unresolved_tie`, in 31 cases.

## 9. Scored-set traps never seen in the samples

| Trap | Count | Handling |
| --- | --- | --- |
| Pending primary at `as_of` | 31 cases | Gate: `primary_pending` |
| Pending secondary | 12 cases | Gate: `secondary_pending` |
| Primary count 0 | 10 cases | `unavailable`, gate `no_outcomes` |
| Ad limit effective after `as_of` | 142 cases (68 reported by `as_of`) | `announced_limits`, never binding |
| Several limits per ad | 152 cases | Latest `effective_on` wins |
| Ad limit 0 | 17 cases | Blocks that pair only |
| NULL scope cap on an eligible scope | 73 cases | Uncapped |
| Scope cap 0 | 20 cases | Row present, $0 |
| Conflicting reports before `as_of` | 54 cases | Latest wins |
| Operational dashboard export | 2 cases | `exclude_definition_prefixes` |
| Pooled deliveries | 10 cases | Summed |
| Exact efficiency tie (creative-gated) | 31 cases | `ties`, settled by `force_only` / `exclude` |

## 10. Question families (500 scored)

The families overlap. Most scored cases come in twin pairs: the same question with data changed to
flip the answer, such as case_642/643 and case_36/532.

| Family | Cases | Examples | Engine handling |
| --- | --- | --- | --- |
| Past report / reference-delivery decoy | 82 | case_46, 57 | Default (ineligible scopes have no rows) |
| Minimum-outcomes gate on an unproven option | 40 | case_43, 139 | Default, or `min_confirmed_outcomes` |
| Which version to fund (planning-deck decoy) | 34 | case_37, 150 | Default |
| Rollout + proposed comparison | 34 | case_100, 195 | Default + `estimate_test` |
| … of which with a shared cap | 18 | case_82 | `shared_cap_usd` |
| Claim from a completed A/B | 30 | case_41, 47 | `analyze_comparison` |
| Go-live with cited timestamp | 30 | case_71, 78 | Creative inspection, then `exclude` / `force_only` |
| Commit now with a zero-count ad | 20 | case_55, 83 | Default |
| Placement-review creative match | 20 | case_61, 64 | Creative inspection, then `force_only` |
| Peer benchmark | 19 | case_68, 72 | Default (peer ads unfundable) |
| A/B edit with pending treatment secondary | 18 | case_85, 89 | Default |
| Where the next $N goes | 12 | case_65, 67 | Default |
| Block projection | 10 | case_54 | `mode="single_block"` |
| Reservation net value | 10 | case_59, 470 | `mode="full_budget_alternative"` + `per_ad_value_usd` |
| Signed note / render / artwork | ~14 | case_75, 101 | Creative inspection, then `force_only` |
| Product lead with per-ad value | 6 | case_36, 532 | `per_ad_value_usd` |
| Test pricing with a deadline | ~7 | case_50, 88 | `estimate_test` |
| Zero-misroute second gate | 2 | case_382, 429 | `exclude` |
| Worst-case bound on a pending secondary | 2 | case_642, 643 | `secondary_override` |
| Fixed booking options | 2 | case_293, 442 | `fixed_options` |

Objectives across the scored set: `cost_per_outcome` 418, `net_value` 52,
`max_confirmed_outcomes` 30. Operators: `<=` 490, `>=` 10.
