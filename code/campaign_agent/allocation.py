"""Budget allocation (rule 5 of ``docs/decision-rules.md``).

Default (``mode="greedy"``, verified 37/37 on the worked samples): every
fundable (ad, eligible scope) pair is ranked globally by efficiency -- lowest
spend per qualifying outcome for ``cost_per_outcome`` and
``max_confirmed_outcomes``, highest net value per observed dollar for
``net_value`` -- and funded in that order with
``min(remaining scope cap, ad limit in force, remaining budget)``. Several
ads may share a scope when an ad limit binds below the scope cap.

All money is handled in integer cents so ``unallocated + sum == budget`` holds
exactly.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

from campaign_agent.cutoff import CaseView
from campaign_agent.metrics import MetricRow, compute_metrics, passes, round2
from campaign_agent.options import EngineOptions, FixedOption

Binding = Literal[
    "scope_cap",
    "ad_limit",
    "shared_cap",
    "budget",
    "fully_funded_option",
    "excluded",
    "not_in_force_only",
    "not_eligible",
    "peer_scope",
    "secondary_failed",
    "secondary_pending",
    "secondary_unavailable",
    "primary_pending",
    "primary_unavailable",
    "no_outcomes",
    "below_min_outcomes",
    "not_selected",
    "non_positive_net",
    "no_block_price",
    "fixed_options_mode",
]

GATE_BINDINGS: frozenset[str] = frozenset(
    {
        "excluded",
        "not_in_force_only",
        "not_eligible",
        "peer_scope",
        "secondary_failed",
        "secondary_pending",
        "secondary_unavailable",
        "primary_pending",
        "primary_unavailable",
        "no_outcomes",
        "below_min_outcomes",
    }
)


def to_cents(usd: float) -> int:
    return round(usd * 100)


def from_cents(cents: int) -> float:
    return cents / 100


def usd_json(cents: int) -> int | float:
    """Whole dollars as int (``55``), otherwise a 2-dp float."""
    return cents // 100 if cents % 100 == 0 else round(cents / 100, 2)


@dataclass(frozen=True, slots=True)
class AllocationLine:
    ad_id: str
    scope_id: str
    amount_cents: int

    @property
    def amount_usd(self) -> float:
        return from_cents(self.amount_cents)

    def to_json(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": usd_json(self.amount_cents),
        }


@dataclass(frozen=True, slots=True)
class CandidateDecision:
    ad_id: str
    scope_id: str
    rank: int | None
    """1-based position in the efficiency order among fundable candidates."""
    efficiency: float | None
    """Spend per outcome (lower is better) or net value per dollar (higher is better)."""
    amount_usd: float
    binding: Binding
    detail: str


@dataclass(frozen=True, slots=True)
class BlockProjection:
    ad_id: str
    scope_id: str
    price_usd: float
    projected_outcomes: int
    projected_net_value_usd: float | None
    selected: bool


@dataclass(frozen=True, slots=True)
class FixedOptionResult:
    name: str
    feasible: bool
    problems: tuple[str, ...]
    total_usd: float
    projected_outcomes: float
    combined_secondary_pct: float | None
    selected: bool


@dataclass(frozen=True, slots=True)
class AllocationResult:
    case_id: str
    mode: str
    budget_cents: int
    lines: tuple[AllocationLine, ...]
    candidates: tuple[CandidateDecision, ...]
    ties: tuple[tuple[tuple[str, str], ...], ...]
    """Fundable (ad, scope) groups with exactly equal efficiency: the creative must decide."""
    metrics: tuple[MetricRow, ...]
    options: EngineOptions
    projections: tuple[BlockProjection, ...] = field(default_factory=tuple)
    fixed_options: tuple[FixedOptionResult, ...] = field(default_factory=tuple)

    @property
    def allocated_cents(self) -> int:
        return sum(line.amount_cents for line in self.lines)

    @property
    def unallocated_cents(self) -> int:
        return self.budget_cents - self.allocated_cents

    @property
    def unallocated_usd(self) -> float:
        return from_cents(self.unallocated_cents)

    def allocations_json(self) -> list[dict[str, Any]]:
        return [line.to_json() for line in self.lines]

    def unallocated_json(self) -> int | float:
        return usd_json(self.unallocated_cents)


def _efficiency(view: CaseView, row: MetricRow) -> Fraction | None:
    """Sort key: smaller is better. Exact, so ties can be detected."""
    if not row.qualifying_outcomes or row.primary_value is None:
        return None
    spend = to_cents(row.spend_usd)
    if view.request.objective == "net_value":
        if spend == 0:
            return None
        return -Fraction(to_cents(row.primary_value), spend)
    return Fraction(spend, row.qualifying_outcomes)


def _efficiency_display(view: CaseView, eff: Fraction | None) -> float | None:
    if eff is None:
        return None
    value = float(-eff) if view.request.objective == "net_value" else float(eff) / 100
    return round(value, 4)


def _secondary_ok(view: CaseView, row: MetricRow, opts: EngineOptions) -> Binding | None:
    """Return the gate that blocks the row on its secondary metric, or None if it passes."""
    req = view.request
    override = next(
        (o for o in opts.secondary_override if o.ad_id == row.ad_id and o.scope_id == row.scope_id),
        None,
    )
    if override is not None:
        value = round2(100 * override.numerator / override.denominator)
    elif row.secondary_status == "pending":
        return "secondary_pending"
    elif row.secondary_status != "confirmed" or row.secondary_value is None:
        return "secondary_unavailable"
    else:
        value = row.secondary_value
    if not passes(value, req.secondary_operator, req.secondary_limit_pct):
        return "secondary_failed"
    extra = opts.per_scope_secondary_limit.get(row.scope_id)
    if extra is not None and not passes(value, req.secondary_operator, extra):
        return "secondary_failed"
    return None


def gate(view: CaseView, row: MetricRow, opts: EngineOptions) -> Binding | None:
    """Why ``row`` cannot receive money under ``opts`` (None if it can)."""
    if any(e.matches(row.ad_id, row.scope_id) for e in opts.exclude):
        return "excluded"
    if opts.force_only and not any(t.matches(row.ad_id, row.scope_id) for t in opts.force_only):
        return "not_in_force_only"
    if row.primary_status == "pending":
        return "primary_pending"
    if row.qualifying_outcomes == 0:
        return "no_outcomes"
    if row.primary_status != "confirmed" or row.primary_value is None:
        return "primary_unavailable"
    if (
        opts.min_confirmed_outcomes is not None
        and (row.qualifying_outcomes or 0) < opts.min_confirmed_outcomes
    ):
        return "below_min_outcomes"
    return _secondary_ok(view, row, opts)


def _gate_detail(binding: Binding, row: MetricRow, opts: EngineOptions) -> str:
    if binding == "excluded":
        reasons = [e.reason for e in opts.exclude if e.matches(row.ad_id, row.scope_id)]
        return f"excluded by caller: {'; '.join(reasons)}"
    if binding == "secondary_failed":
        return f"{row.secondary_name} {row.secondary_value} fails {row.operator} {row.limit}"
    if binding == "secondary_pending":
        return f"{row.secondary_name} pending at the cutoff"
    if binding == "primary_pending":
        return "qualifying outcome still pending at the cutoff"
    if binding == "below_min_outcomes":
        return f"{row.qualifying_outcomes} < required {opts.min_confirmed_outcomes} outcomes"
    return binding.replace("_", " ")


class _Ledger:
    """Remaining room per scope, per ad limit, under the shared cap and in the budget (cents)."""

    def __init__(self, view: CaseView, opts: EngineOptions) -> None:
        self.view = view
        self.opts = opts
        self.budget = to_cents(view.request.budget_usd)
        self.scope_room: dict[str, int | None] = {
            s.scope_id: None if s.max_spend_usd is None else to_cents(s.max_spend_usd)
            for s in view.eligible_scopes
        }
        self.ad_spent: dict[tuple[str, str], int] = defaultdict(int)
        self.shared = None if opts.shared_cap_usd is None else to_cents(opts.shared_cap_usd)

    def shared_covers(self, ad_id: str) -> bool:
        return self.shared is not None and (
            not self.opts.shared_cap_ad_ids or ad_id in self.opts.shared_cap_ad_ids
        )

    def ad_room(self, ad_id: str, scope_id: str) -> int | None:
        limit = self.view.current_limit(scope_id, ad_id)
        if limit is None or limit.max_spend_usd is None:
            return None  # remaining_capacity alone is a unit count, not a dollar cap
        return max(0, to_cents(limit.max_spend_usd) - self.ad_spent[(ad_id, scope_id)])

    def room(self, ad_id: str, scope_id: str) -> tuple[int, Binding]:
        bounds: list[tuple[int, Binding]] = []
        ad_room = self.ad_room(ad_id, scope_id)
        if ad_room is not None:
            bounds.append((ad_room, "ad_limit"))
        scope_room = self.scope_room.get(scope_id)
        if scope_room is not None:
            bounds.append((scope_room, "scope_cap"))
        if self.shared_covers(ad_id) and self.shared is not None:
            bounds.append((self.shared, "shared_cap"))
        bounds.append((self.budget, "budget"))
        return min(bounds, key=lambda b: b[0])  # stable: first listed wins on equal room

    def spend(self, ad_id: str, scope_id: str, cents: int) -> None:
        self.budget -= cents
        room = self.scope_room.get(scope_id)
        if room is not None:
            self.scope_room[scope_id] = room - cents
        self.ad_spent[(ad_id, scope_id)] += cents
        if self.shared_covers(ad_id) and self.shared is not None:
            self.shared -= cents


def _non_case_candidates(view: CaseView) -> list[CandidateDecision]:
    out: list[CandidateDecision] = []
    seen: set[tuple[str, str]] = set()
    for d in sorted(view.deliveries, key=lambda d: d.delivery_id):
        scope = view.scope(d.scope_id)
        if scope is None or scope.eligible or (d.ad_id, d.scope_id) in seen:
            continue
        seen.add((d.ad_id, d.scope_id))
        binding: Binding = "peer_scope" if scope.is_peer else "not_eligible"
        out.append(CandidateDecision(d.ad_id, d.scope_id, None, None, 0.0, binding, binding))
    return out


def _ties(view: CaseView, ranked: list[MetricRow]) -> tuple[tuple[tuple[str, str], ...], ...]:
    groups: dict[Fraction, list[tuple[str, str]]] = defaultdict(list)
    for row in ranked:
        eff = _efficiency(view, row)
        if eff is not None:
            groups[eff].append(row.key)
    return tuple(tuple(g) for _, g in sorted(groups.items()) if len(g) > 1)


def _project(row: MetricRow, price_cents: int) -> int:
    """floor(price * historical outcomes / historical spend)."""
    return math.floor(
        Fraction(price_cents * (row.qualifying_outcomes or 0), to_cents(row.spend_usd))
    )


def solve(view: CaseView, options: EngineOptions | None = None) -> AllocationResult:
    opts = options or EngineOptions()
    rows = compute_metrics(view, opts)
    gates = {row.key: gate(view, row, opts) for row in rows}
    fundable = [row for row in rows if gates[row.key] is None]
    fundable.sort(key=lambda r: (_efficiency(view, r) or Fraction(0), r.ad_id, r.scope_id))
    rank = {row.key: i + 1 for i, row in enumerate(fundable)}
    base: dict[str, Any] = {
        "case_id": view.case_id,
        "budget_cents": to_cents(view.request.budget_usd),
        "ties": _ties(view, fundable),
        "metrics": tuple(rows),
        "options": opts,
    }

    gated: list[CandidateDecision] = []
    for row in rows:
        g = gates[row.key]
        if g is not None:
            gated.append(
                CandidateDecision(
                    row.ad_id,
                    row.scope_id,
                    None,
                    _efficiency_display(view, _efficiency(view, row)),
                    0.0,
                    g,
                    _gate_detail(g, row, opts),
                )
            )
    tail = gated + _non_case_candidates(view)

    if opts.fixed_options:
        return _solve_fixed(view, opts, rows, fundable, rank, tail, base)
    if opts.mode in ("single_block", "full_budget_alternative"):
        return _solve_block(view, opts, fundable, rank, tail, base)

    ledger = _Ledger(view, opts)
    lines: list[AllocationLine] = []
    decided: list[CandidateDecision] = []
    for row in fundable:
        room, binding = ledger.room(row.ad_id, row.scope_id)
        amount = max(0, room)
        if amount > 0:
            ledger.spend(row.ad_id, row.scope_id, amount)
            lines.append(AllocationLine(row.ad_id, row.scope_id, amount))
        decided.append(
            CandidateDecision(
                row.ad_id,
                row.scope_id,
                rank[row.key],
                _efficiency_display(view, _efficiency(view, row)),
                from_cents(amount),
                binding,
                f"amount set by {binding.replace('_', ' ')}",
            )
        )
    return AllocationResult(
        mode="greedy", lines=tuple(lines), candidates=tuple(decided + tail), **base
    )


def _solve_block(
    view: CaseView,
    opts: EngineOptions,
    fundable: list[MetricRow],
    rank: dict[tuple[str, str], int],
    tail: list[CandidateDecision],
    base: dict[str, Any],
) -> AllocationResult:
    """One indivisible booking at the price of the ad limit in force.

    ``single_block``: pick the most projected outcomes. ``full_budget_alternative``:
    pick the highest positive projected net value; nothing if none is positive.
    """
    req = view.request
    ledger = _Ledger(view, opts)
    scored: list[tuple[Fraction, MetricRow, int, int, float | None]] = []
    projections: list[BlockProjection] = []
    blocked: dict[tuple[str, str], tuple[Binding, str]] = {}
    for row in fundable:
        limit = view.current_limit(row.scope_id, row.ad_id)
        if limit is None or not limit.max_spend_usd:
            blocked[row.key] = ("no_block_price", "no ad limit in force gives a block price")
            continue
        price = to_cents(limit.max_spend_usd)
        room, room_binding = ledger.room(row.ad_id, row.scope_id)
        if price > room:
            blocked[row.key] = (
                room_binding,
                f"block price ${price / 100:g} exceeds {room_binding}",
            )
            continue
        projected = _project(row, price)
        net: float | None = None
        if opts.mode == "full_budget_alternative":
            value = opts.per_ad_value_usd.get(row.ad_id, req.outcome_value_usd)
            if value is None:
                blocked[row.key] = ("primary_unavailable", "no value per outcome supplied")
                continue
            net_frac = (
                projected * Fraction(to_cents(value - (req.incentive_cost_usd or 0.0))) - price
            )
            net = float(net_frac) / 100
            score = net_frac
        else:
            score = Fraction(projected)
        scored.append((score, row, price, projected, net))
    scored.sort(key=lambda s: (-s[0], rank[s[1].key]))
    chosen = scored[0] if scored else None
    if chosen is not None and opts.mode == "full_budget_alternative" and chosen[0] <= 0:
        chosen = None
    lines: list[AllocationLine] = []
    decided: list[CandidateDecision] = []
    for score, row, price, projected, net in scored:
        selected = chosen is not None and chosen[1].key == row.key
        projections.append(
            BlockProjection(row.ad_id, row.scope_id, price / 100, projected, net, selected)
        )
        if selected:
            lines.append(AllocationLine(row.ad_id, row.scope_id, price))
            outcome: Binding = "fully_funded_option"
        elif opts.mode == "full_budget_alternative" and score <= 0:
            outcome = "non_positive_net"
        else:
            outcome = "not_selected"
        decided.append(
            CandidateDecision(
                row.ad_id,
                row.scope_id,
                rank[row.key],
                _efficiency_display(view, _efficiency(view, row)),
                price / 100 if selected else 0.0,
                outcome,
                f"projected {projected} outcomes" + ("" if net is None else f", net ${net:g}"),
            )
        )
    for row in fundable:
        if row.key in blocked:
            b, why = blocked[row.key]
            decided.append(
                CandidateDecision(row.ad_id, row.scope_id, rank[row.key], None, 0.0, b, why)
            )
    return AllocationResult(
        mode=opts.mode,
        lines=tuple(lines),
        candidates=tuple(decided + tail),
        projections=tuple(projections),
        **base,
    )


def _evaluate_option(
    view: CaseView, opts: EngineOptions, option: FixedOption, rows: dict[tuple[str, str], MetricRow]
) -> FixedOptionResult:
    req = view.request
    problems: list[str] = []
    ledger = _Ledger(view, opts)
    outcomes = 0.0
    num = 0.0
    den = 0.0
    have_projection = True
    for line in option.lines:
        scope = view.scope(line.scope_id)
        if scope is None or not scope.eligible:
            problems.append(f"{line.scope_id} is not an eligible client scope")
            continue
        if view.ad(line.ad_id) is None:
            problems.append(f"{line.ad_id} is not an ad of this case")
            continue
        if any(e.matches(line.ad_id, line.scope_id) for e in opts.exclude):
            problems.append(f"{line.ad_id} in {line.scope_id} is excluded")
        cents = to_cents(line.amount_usd)
        room, binding = ledger.room(line.ad_id, line.scope_id)
        if cents > room:
            problems.append(
                f"${line.amount_usd:g} for {line.ad_id} in {line.scope_id} exceeds {binding}"
            )
        ledger.spend(line.ad_id, line.scope_id, min(cents, max(room, 0)))
        row = rows.get((line.ad_id, line.scope_id))
        if line.projected_outcomes is not None:
            outcomes += line.projected_outcomes
        elif row is not None and row.qualifying_outcomes:
            outcomes += _project(row, cents)
        if (
            line.projected_secondary_numerator is not None
            and line.projected_secondary_denominator is not None
        ):
            num += line.projected_secondary_numerator
            den += line.projected_secondary_denominator
            pct = round2(
                100 * line.projected_secondary_numerator / line.projected_secondary_denominator
            )
            extra = opts.per_scope_secondary_limit.get(line.scope_id)
            if extra is not None and not passes(pct, req.secondary_operator, extra):
                problems.append(
                    f"{line.scope_id} projected {pct}% fails the per-market limit {extra}"
                )
        else:
            have_projection = False
            if row is None or _secondary_ok(view, row, opts) is not None:
                problems.append(
                    f"{line.ad_id} in {line.scope_id} has no projected secondary "
                    "and no passing historical secondary"
                )
    combined = round2(100 * num / den) if have_projection and den else None
    if combined is not None and not passes(
        combined, req.secondary_operator, req.secondary_limit_pct
    ):
        problems.append(f"combined projected {combined}% fails the {req.secondary_limit_pct} limit")
    total = sum(to_cents(line.amount_usd) for line in option.lines)
    return FixedOptionResult(
        option.name, not problems, tuple(problems), total / 100, outcomes, combined, False
    )


def _solve_fixed(
    view: CaseView,
    opts: EngineOptions,
    rows: list[MetricRow],
    fundable: list[MetricRow],
    rank: dict[tuple[str, str], int],
    tail: list[CandidateDecision],
    base: dict[str, Any],
) -> AllocationResult:
    by_key = {r.key: r for r in rows}
    results = [_evaluate_option(view, opts, o, by_key) for o in opts.fixed_options]
    feasible = [(r, o) for r, o in zip(results, opts.fixed_options, strict=True) if r.feasible]
    feasible.sort(key=lambda ro: (-ro[0].projected_outcomes, ro[0].total_usd, ro[0].name))
    chosen = feasible[0][1] if feasible else None
    merged: dict[tuple[str, str], int] = defaultdict(int)
    if chosen is not None:
        for line in chosen.lines:
            merged[(line.ad_id, line.scope_id)] += to_cents(line.amount_usd)
    lines = tuple(AllocationLine(a, s, c) for (a, s), c in merged.items())
    final = tuple(
        FixedOptionResult(
            r.name,
            r.feasible,
            r.problems,
            r.total_usd,
            r.projected_outcomes,
            r.combined_secondary_pct,
            chosen is not None and r.name == chosen.name,
        )
        for r in results
    )
    decided = [
        CandidateDecision(
            row.ad_id,
            row.scope_id,
            rank[row.key],
            _efficiency_display(view, _efficiency(view, row)),
            from_cents(merged.get(row.key, 0)),
            "fully_funded_option" if row.key in merged else "fixed_options_mode",
            "funded by the chosen fixed option"
            if row.key in merged
            else "not in the chosen option",
        )
        for row in fundable
    ]
    return AllocationResult(
        mode="fixed_options",
        lines=lines,
        candidates=tuple(decided + tail),
        fixed_options=final,
        **base,
    )
