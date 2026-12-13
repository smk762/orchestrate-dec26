"""Validate a submitted plan against the engine under the options the agent declared.

``hard`` violations make the plan wrong (fix before submitting); ``soft`` ones
flag a likely mistake that a stated judgement may justify. Every message says
what to change.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from campaign_agent.allocation import AllocationResult, gate, solve, to_cents
from campaign_agent.contract import Plan
from campaign_agent.cutoff import CaseView
from campaign_agent.metrics import MetricRow
from campaign_agent.options import EngineOptions
from campaign_agent.testplan import TestInputs, estimate_test

Severity = Literal["hard", "soft"]
_TOLERANCE = 0.005


@dataclass(frozen=True, slots=True)
class Violation:
    severity: Severity
    code: str
    message: str


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= _TOLERANCE


def _usd(cents: int) -> str:
    return f"${cents / 100:g}"


class _Checker:
    def __init__(
        self, view: CaseView, plan: Plan, opts: EngineOptions, tests: Sequence[TestInputs]
    ) -> None:
        self.view = view
        self.plan = plan
        self.opts = opts
        self.tests = tests
        self.result: AllocationResult = solve(view, opts)
        self.rows: dict[tuple[str, str], MetricRow] = {r.key: r for r in self.result.metrics}
        self.out: list[Violation] = []

    def hard(self, code: str, message: str) -> None:
        self.out.append(Violation("hard", code, message))

    def soft(self, code: str, message: str) -> None:
        self.out.append(Violation("soft", code, message))

    # -- allocations ---------------------------------------------------------------------------

    def allocations(self) -> dict[tuple[str, str], int]:
        view, opts = self.view, self.opts
        per_pair: dict[tuple[str, str], int] = {}
        per_scope: dict[str, int] = defaultdict(int)
        fixed_lines = {(ln.ad_id, ln.scope_id) for o in opts.fixed_options for ln in o.lines}
        for alloc in self.plan.allocations:
            ad_id, scope_id = alloc.ad_variant_id, alloc.scope.scope_id
            cents = to_cents(alloc.allocation_usd)
            key = (ad_id, scope_id)
            ad = view.ad(ad_id)
            scope = view.scope(scope_id)
            if ad is None:
                self.hard("unknown_ad", f"{ad_id} is not an ad of {view.case_id}; remove it.")
                continue
            if ad.is_peer:
                self.hard("peer_ad", f"{ad_id} is a peer ad; peer ads cannot receive client money.")
            if scope is None:
                self.hard("unknown_scope", f"{scope_id} is not a scope of {view.case_id}.")
                continue
            if scope.is_peer or not scope.eligible:
                self.hard(
                    "ineligible_scope",
                    f"{scope_id} is {'a peer' if scope.is_peer else 'an ineligible'} scope; "
                    f"move the {_usd(cents)} to an eligible scope or leave it unallocated.",
                )
            if cents <= 0:
                self.hard("non_positive_amount", f"{ad_id}/{scope_id} has {_usd(cents)}; drop it.")
            if key in per_pair:
                self.hard(
                    "duplicate_allocation", f"{ad_id}/{scope_id} is listed twice; merge them."
                )
            per_pair[key] = per_pair.get(key, 0) + cents
            per_scope[scope_id] += cents
            row = self.rows.get(key)
            if row is None:
                if not scope.is_peer and scope.eligible:
                    self.hard(
                        "no_evidence",
                        f"{ad_id} has no delivery in {scope_id}; there is no evidence to fund it.",
                    )
                continue
            blocked = gate(view, row, opts)
            if blocked is not None and key not in fixed_lines:
                self.hard(
                    "unfundable",
                    f"{ad_id}/{scope_id} cannot be funded: {blocked.replace('_', ' ')} "
                    f"(primary {row.primary_status} {row.primary_value}, secondary "
                    f"{row.secondary_status} {row.secondary_value} {row.operator} {row.limit}). "
                    "Remove it, or declare the option that justifies it.",
                )
        for scope_id, cents in per_scope.items():
            scope = view.scope(scope_id)
            if scope is not None and scope.max_spend_usd is not None:
                cap = to_cents(scope.max_spend_usd)
                if cents > cap:
                    self.hard(
                        "over_scope_cap",
                        f"{scope_id} gets {_usd(cents)} but its cap is {_usd(cap)}; "
                        f"cut {_usd(cents - cap)}.",
                    )
        for (ad_id, scope_id), cents in per_pair.items():
            limit = view.current_limit(scope_id, ad_id)
            if limit is not None and limit.max_spend_usd is not None:
                cap = to_cents(limit.max_spend_usd)
                if cents > cap:
                    self.hard(
                        "over_ad_limit",
                        f"{ad_id}/{scope_id} gets {_usd(cents)} but {limit.limit_id} allows "
                        f"{_usd(cap)}; cut {_usd(cents - cap)}.",
                    )
        if opts.shared_cap_usd is not None:
            covered = sum(
                c
                for (a, _), c in per_pair.items()
                if not opts.shared_cap_ad_ids or a in opts.shared_cap_ad_ids
            )
            cap = to_cents(opts.shared_cap_usd)
            if covered > cap:
                self.hard(
                    "over_shared_cap",
                    f"ads under the shared cap get {_usd(covered)} but the cap is {_usd(cap)}.",
                )
        budget = to_cents(view.request.budget_usd)
        total = sum(to_cents(a.allocation_usd) for a in self.plan.allocations)
        if total > budget:
            self.hard(
                "over_budget", f"allocations total {_usd(total)} but the budget is {_usd(budget)}."
            )
        unallocated = to_cents(self.plan.unallocated_budget_usd)
        if unallocated != budget - total:
            self.hard(
                "unallocated_mismatch",
                f"unallocated_budget_usd is {_usd(unallocated)} but budget {_usd(budget)} minus "
                f"allocations {_usd(total)} is {_usd(budget - total)}.",
            )
        return per_pair

    # -- metrics -------------------------------------------------------------------------------

    def metrics(self) -> None:
        projection_mode = self.opts.mode != "greedy" or bool(self.opts.fixed_options)
        seen: set[tuple[str, str]] = set()
        for i, dm in enumerate(self.plan.decision_metrics):
            key = (dm.ad_variant_id or "", dm.scope.scope_id if dm.scope else "")
            seen.add(key)
            row = self.rows.get(key)
            where = f"decision_metrics[{i}] {key[0]}/{key[1]}"
            if dm.secondary.value is None and dm.secondary.meets_limit is not None:
                self.hard("verdict_without_value", f"{where}: meets_limit must be null.")
            if row is None:
                self.hard(
                    "unknown_metric_row",
                    f"{where}: the engine has no row for this ad and eligible scope; remove it.",
                )
                continue
            checks: list[tuple[str, object, object]] = [
                ("primary.status", dm.primary.status, row.primary_status),
                ("secondary.status", dm.secondary.status, row.secondary_status),
                ("secondary.meets_limit", dm.secondary.meets_limit, row.meets_limit),
            ]
            skip_primary = projection_mode and dm.primary.status == "projected"
            if skip_primary:
                checks = checks[1:]
            for name, got, want in checks:
                if got != want:
                    self.hard(
                        "metric_mismatch", f"{where}: {name} is {got!r}; engine says {want!r}."
                    )
            numbers: list[tuple[str, float | None, float | None]] = [
                ("secondary.value", dm.secondary.value, row.secondary_value)
            ]
            if not skip_primary:
                numbers.append(("primary.value", dm.primary.value, row.primary_value))
            extras = dm.model_extra or {}
            if "spend_usd" in extras:
                numbers.append(("spend_usd", extras["spend_usd"], row.spend_usd))
            if "qualifying_outcomes" in extras:
                q = extras["qualifying_outcomes"]
                numbers.append(
                    (
                        "qualifying_outcomes",
                        q,
                        None if row.qualifying_outcomes is None else float(row.qualifying_outcomes),
                    )
                )
            for name, got_v, want_v in numbers:
                if not _close(got_v, want_v):
                    self.hard(
                        "metric_mismatch", f"{where}: {name} is {got_v!r}; engine says {want_v!r}."
                    )
        for key in self.rows:
            if key not in seen:
                self.soft(
                    "missing_metric_row",
                    f"no decision_metrics row for {key[0]}/{key[1]}; add the engine row.",
                )

    # -- comparisons and evidence --------------------------------------------------------------

    def comparisons(self, allocated: int) -> None:
        arms_by_id: dict[str, set[str]] = defaultdict(set)
        for r in self.view.ab_tests:
            arms_by_id[r.comparison_id].add(r.arm_id)
        estimates = [estimate_test(t) for t in self.tests]
        available = to_cents(self.view.request.budget_usd) - allocated
        for i, c in enumerate(self.plan.comparisons):
            where = f"comparisons[{i}]"
            if c.status == "analyzed":
                if c.comparison_id not in arms_by_id:
                    self.hard(
                        "unknown_comparison",
                        f"{where}: {c.comparison_id} does not exist or was reported after "
                        f"{self.view.as_of}; visible: {sorted(arms_by_id) or 'none'}.",
                    )
                elif not set(c.arms) <= arms_by_id[c.comparison_id]:
                    self.hard(
                        "unknown_arm",
                        f"{where}: arms {c.arms} not in {sorted(arms_by_id[c.comparison_id])}.",
                    )
                continue
            if c.available_for_test_usd is not None and to_cents(c.available_for_test_usd) != (
                available
            ):
                self.hard(
                    "test_available_mismatch",
                    f"{where}: available_for_test_usd should be {_usd(available)} "
                    "(budget minus rollout allocations).",
                )
            if c.estimated_cost_usd is not None and c.fits_budget is not None:
                fits = to_cents(c.estimated_cost_usd) <= available
                if c.fits_budget != fits:
                    self.hard(
                        "test_fits_budget_mismatch",
                        f"{where}: fits_budget should be {fits} (cost "
                        f"{_usd(to_cents(c.estimated_cost_usd))} vs {_usd(available)}).",
                    )
            if estimates and c.estimated_cost_usd is not None:
                match = [
                    e
                    for e in estimates
                    if to_cents(e.estimated_cost_usd) == to_cents(c.estimated_cost_usd)
                ]
                if not match:
                    self.hard(
                        "test_cost_mismatch",
                        f"{where}: estimated_cost_usd {c.estimated_cost_usd} matches no "
                        f"estimate_test result {[e.estimated_cost_usd for e in estimates]}.",
                    )
                elif c.fits_deadline is not None and c.fits_deadline != match[0].fits_deadline:
                    self.hard(
                        "test_deadline_mismatch",
                        f"{where}: fits_deadline should be {match[0].fits_deadline} "
                        f"(result date {match[0].result_date}).",
                    )

    def evidence(self) -> None:
        known = self.view.source_ids()
        cited = [
            (f"evidence_refs[{i}]", r.source_id) for i, r in enumerate(self.plan.evidence_refs)
        ]
        cited += [
            (f"creative_recommendations[{i}]", r.source_id)
            for i, r in enumerate(self.plan.creative_recommendations)
            if r.source_id
        ]
        for where, source_id in cited:
            if source_id not in known:
                self.hard(
                    "unknown_source",
                    f"{where}: {source_id} does not exist in {self.view.case_id} or is hidden by "
                    f"the {self.view.as_of} cutoff; cite a visible record instead.",
                )

    # -- soft checks ---------------------------------------------------------------------------

    def judgement(self, per_pair: dict[tuple[str, str], int]) -> None:
        solver = {(ln.ad_id, ln.scope_id): ln.amount_cents for ln in self.result.lines}
        if solver != per_pair:
            self.soft(
                "differs_from_solver",
                f"allocation differs from solve() under the declared options: solver "
                f"{ {f'{a}/{s}': c / 100 for (a, s), c in solver.items()} }. Declare the option "
                "that explains the difference or use the solver result.",
            )
        if self.opts.mode == "greedy" and not self.opts.fixed_options:
            self._unfunded_room(per_pair)
        creative_ads = {
            r.ad_variant_id
            for r in self.plan.creative_recommendations
            if r.reference or r.source_id
        }
        excluded_ads = {e.ad_id for e in self.opts.exclude}
        excluded_ads |= {t.ad_id for t in self.opts.force_only}
        for group in self.result.ties:
            amounts = {per_pair.get(k, 0) for k in group}
            ads = {a for a, _ in group}
            if len(amounts) > 1 and not ads & (creative_ads | excluded_ads):
                self.soft(
                    "unresolved_tie",
                    f"{[f'{a}/{s}' for a, s in group]} tie exactly on efficiency but are funded "
                    "differently; cite the creative detail that decides (creative recommendation "
                    "with a reference, or an exclusion with a reason).",
                )

    def _unfunded_room(self, per_pair: dict[tuple[str, str], int]) -> None:
        view = self.view
        budget_left = to_cents(view.request.budget_usd) - sum(per_pair.values())
        scope_used: dict[str, int] = defaultdict(int)
        for (_, s), c in per_pair.items():
            scope_used[s] += c
        shared_ads = self.opts.shared_cap_ad_ids
        shared_left: int | None = None
        if self.opts.shared_cap_usd is not None:
            shared_left = to_cents(self.opts.shared_cap_usd) - sum(
                c for (a, _), c in per_pair.items() if not shared_ads or a in shared_ads
            )
        for row in self.result.metrics:
            if row.key in per_pair or gate(view, row, self.opts) is not None:
                continue
            scope = view.scope(row.scope_id)
            room = [budget_left]
            if shared_left is not None and (not shared_ads or row.ad_id in shared_ads):
                room.append(shared_left)  # a declared shared cap that is used up leaves no room
            if scope is not None and scope.max_spend_usd is not None:
                room.append(to_cents(scope.max_spend_usd) - scope_used[row.scope_id])
            limit = view.current_limit(row.scope_id, row.ad_id)
            if limit is not None and limit.max_spend_usd is not None:
                room.append(to_cents(limit.max_spend_usd))
            if min(room) > 0:
                self.soft(
                    "fundable_left_unfunded",
                    f"{row.ad_id}/{row.scope_id} passes every gate and has {_usd(min(room))} of "
                    "room while budget remains; fund it or state why not.",
                )


def check_plan(
    view: CaseView,
    plan: Plan,
    options_used: EngineOptions | None = None,
    *,
    test_inputs: Sequence[TestInputs] = (),
) -> list[Violation]:
    if plan.case_id != view.case_id:
        return [Violation("hard", "wrong_case", f"plan is for {plan.case_id}, not {view.case_id}.")]
    checker = _Checker(view, plan, options_used or EngineOptions(), test_inputs)
    per_pair = checker.allocations()
    checker.metrics()
    checker.comparisons(sum(per_pair.values()))
    checker.evidence()
    checker.judgement(per_pair)
    return checker.out


def hard_violations(violations: Sequence[Violation]) -> list[Violation]:
    return [v for v in violations if v.severity == "hard"]
