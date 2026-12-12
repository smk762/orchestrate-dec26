"""Hypothesis strategies for synthetic, in-memory cases and engine options."""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta
from typing import Any

from hypothesis import strategies as st

from campaign_agent.options import (
    EngineOptions,
    Exclusion,
    FixedLine,
    FixedOption,
    SecondaryOverride,
    Target,
)
from campaign_agent.repository import (
    AbTestRow,
    AdLimit,
    AdRecord,
    CaseData,
    DeliveryRecord,
    OutcomeReport,
    Request,
    ScopeRecord,
    SecondaryReport,
    VideoSegment,
)

BASE = date(2026, 1, 1)
EVENT = "qualifying_event"
METRIC = "bad_rate"
CASE = "case_x"


def day(n: int) -> str:
    return (BASE + timedelta(days=n)).isoformat()


_day = st.integers(min_value=0, max_value=20)
_report_day = st.integers(min_value=0, max_value=12)
_rarely = st.integers(0, 4).map(lambda n: n == 4)
_money = st.integers(min_value=0, max_value=40_000).map(lambda c: c / 100)


@st.composite
def cases(draw: st.DrawFn) -> CaseData:
    objective = draw(st.sampled_from(["cost_per_outcome", "net_value", "max_confirmed_outcomes"]))
    operator = draw(st.sampled_from(["<=", ">="]))
    request = Request(
        case_id=CASE,
        campaign_id="campaign_x",
        question="synthetic",
        as_of=day(draw(st.integers(min_value=5, max_value=20))),
        decision_deadline=day(22),
        budget_usd=draw(
            st.integers(0, 40_000).map(lambda c: c / 100)
            | st.integers(5_000, 40_000).map(lambda c: c / 100)
        ),
        objective=objective,
        success_event=EVENT,
        outcome_value_usd=draw(st.one_of(st.none(), st.integers(1, 50).map(float))),
        incentive_cost_usd=draw(st.one_of(st.none(), st.integers(0, 3).map(float))),
        secondary_metric=METRIC,
        secondary_operator=operator,
        secondary_limit_pct=float(draw(st.sampled_from([0, 5, 20, 50, 80, 100]))),
    )
    n_scopes = draw(st.integers(1, 3))
    scopes = tuple(
        ScopeRecord(
            scope_id=f"scope_{i}",
            case_id=CASE,
            country="US",
            region=f"Region {i}",
            audience="aud",
            platform="p",
            channel="c",
            device=None,
            os=None,
            language=None,
            age_band=None,
            eligible=draw(st.sampled_from([True, True, False])),
            max_spend_usd=draw(
                st.one_of(st.none(), _money, st.integers(5_000, 30_000).map(lambda c: c / 100))
            ),
        )
        for i in range(n_scopes)
    )
    ad_ids = [f"ad_{i}" for i in range(draw(st.integers(1, 3)))]
    ads = tuple(AdRecord(a, "campaign_x", "copy", "CTA", "", "campaign", "Brand") for a in ad_ids)
    deliveries: list[DeliveryRecord] = []
    outcomes: list[OutcomeReport] = []
    secondaries: list[SecondaryReport] = []
    limits: list[AdLimit] = []
    ab_rows: list[AbTestRow] = []
    segments: list[VideoSegment] = []
    serial = 0
    for scope in scopes:
        for ad in ad_ids:
            for _ in range(draw(st.sampled_from([1, 1, 2, 0]))):
                serial += 1
                did = f"delivery_{serial}"
                deliveries.append(
                    DeliveryRecord(
                        did,
                        scope.scope_id,
                        day(draw(st.integers(0, 4))),
                        1000,
                        10,
                        None,
                        None,
                        draw(st.integers(1, 50_000)) / 100,
                        ad,
                    )
                )
                for k, rep in enumerate(
                    sorted(set(draw(st.lists(_report_day, min_size=1, max_size=3))))
                ):
                    pending = draw(_rarely)
                    outcomes.append(
                        OutcomeReport(
                            f"outcome-report_{serial}_{k}",
                            did,
                            draw(st.sampled_from([EVENT, EVENT, EVENT, "funnel_event"])),
                            "outcome",
                            None if pending else draw(st.integers(1, 60) | st.just(0)),
                            day(rep),
                            day(rep + 2) if pending else None,
                            draw(
                                st.sampled_from([None, "Operational dashboard export.", "Signed"])
                            ),
                        )
                    )
                for k, rep in enumerate(
                    sorted(set(draw(st.lists(_report_day, min_size=1, max_size=2))))
                ):
                    den = draw(st.integers(0, 80))
                    pending = draw(_rarely)
                    secondaries.append(
                        SecondaryReport(
                            f"secondary-report_{serial}_{k}",
                            did,
                            METRIC,
                            None if pending else draw(st.integers(0, den)),
                            den,
                            3,
                            day(rep),
                            day(rep + 1) if pending else None,
                        )
                    )
                if draw(st.booleans()):
                    ab_rows.append(
                        AbTestRow(
                            "ab-test_x",
                            draw(st.sampled_from(["arm_01", "arm_02"])),
                            did,
                            "random",
                            "copy",
                            "audience",
                            day(draw(_day)),
                        )
                    )
                if draw(st.booleans()):
                    segments.append(
                        VideoSegment(f"video-segment_{serial}", did, 0, 3000, 100, 60, 4, day(3))
                    )
            for k in range(draw(st.integers(0, 2))):
                reported = draw(_day)
                limits.append(
                    AdLimit(
                        f"ad-limit_{scope.scope_id}_{ad}_{k}",
                        scope.scope_id,
                        ad,
                        draw(_money),
                        None,
                        day(reported + draw(st.integers(0, 4))),
                        day(reported),
                        "limit",
                    )
                )
    return CaseData(
        request=request,
        brief=None,
        scopes=scopes,
        peer_scopes=(),
        ads=ads,
        deliveries=tuple(deliveries),
        outcome_reports=tuple(outcomes),
        secondary_reports=tuple(secondaries),
        limits=tuple(limits),
        ab_tests=tuple(ab_rows),
        segments=tuple(segments),
    )


def shuffled(case: CaseData, rnd: Any) -> CaseData:
    """The same case with every row tuple permuted."""
    fields: dict[str, Any] = {}
    for f in dataclasses.fields(case):
        value = getattr(case, f.name)
        if isinstance(value, tuple):
            items = list(value)
            rnd.shuffle(items)
            value = tuple(items)
        fields[f.name] = value
    return CaseData(**fields)


@st.composite
def options_for(draw: st.DrawFn, case: CaseData) -> EngineOptions:
    ad_ids = [a.ad_id for a in case.ads]
    scope_ids = [s.scope_id for s in case.scopes]
    target = st.builds(
        Target, ad_id=st.sampled_from(ad_ids), scope_id=st.none() | st.sampled_from(scope_ids)
    )
    exclusion = st.builds(
        Exclusion,
        ad_id=st.sampled_from(ad_ids),
        scope_id=st.none() | st.sampled_from(scope_ids),
        reason=st.just("creative"),
    )
    override = st.builds(
        SecondaryOverride,
        ad_id=st.sampled_from(ad_ids),
        scope_id=st.sampled_from(scope_ids),
        numerator=st.integers(0, 10),
        denominator=st.integers(10, 50),
        reason=st.just("worst case"),
    )
    line = st.builds(
        FixedLine,
        ad_id=st.sampled_from(ad_ids),
        scope_id=st.sampled_from(scope_ids),
        amount_usd=st.integers(1, 20_000).map(lambda c: c / 100),
        projected_outcomes=st.none() | st.integers(0, 30).map(float),
        projected_secondary_numerator=st.none() | st.integers(0, 5).map(float),
        projected_secondary_denominator=st.none() | st.integers(5, 40).map(float),
    )
    fixed = st.lists(
        st.builds(
            FixedOption,
            name=st.sampled_from(["a", "b", "c"]),
            lines=st.lists(line, min_size=1, max_size=2),
        ),
        max_size=3,
        unique_by=lambda o: o.name,
    )
    kwargs: dict[str, Any] = {
        "mode": draw(st.sampled_from(["greedy", "single_block", "full_budget_alternative"])),
        "shared_cap_usd": draw(st.none() | _money),
        "shared_cap_ad_ids": draw(st.lists(st.sampled_from(ad_ids), unique=True, max_size=2)),
        "min_confirmed_outcomes": draw(st.none() | st.integers(0, 30)),
        "exclude": draw(st.lists(exclusion, max_size=2)),
        "force_only": draw(st.lists(target, max_size=2)),
        "secondary_override": draw(st.lists(override, max_size=2)),
        "per_ad_value_usd": draw(
            st.dictionaries(st.sampled_from(ad_ids), st.integers(1, 40).map(float), max_size=2)
        ),
        "per_scope_secondary_limit": draw(
            st.dictionaries(st.sampled_from(scope_ids), st.integers(0, 100).map(float), max_size=2)
        ),
        "fixed_options": draw(fixed) if draw(st.integers(0, 4)) == 0 else [],
        "exclude_definition_prefixes": draw(
            st.sampled_from([[], ["Operational dashboard export"]])
        ),
    }
    return EngineOptions(**kwargs)
