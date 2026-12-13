from collections.abc import Sequence

import pytest

from talent_scout.domain.models import (
    AnalysedPosting,
    ConfidenceLevel,
    DemandStats,
    LocationScope,
    MarketStats,
    OutlookRating,
    PayPeriod,
    PostedSalary,
    PostingExtraction,
    RecencyStats,
    SalarySource,
    SalaryStats,
    SearchPlan,
    Seniority,
    SkillStats,
)
from talent_scout.domain.services.broadening import SearchBroadener
from talent_scout.domain.services.confidence import ConfidencePolicy
from talent_scout.domain.services.facts import FactSheetBuilder
from talent_scout.domain.services.market_stats import MarketStatsCalculator, MarketStatsInput
from talent_scout.domain.services.markets import DEFAULT_MARKETS
from talent_scout.domain.services.outlook import OutlookAssessor
from tests.fakes import NOW, inr, make_posting

INDIA = DEFAULT_MARKETS.get("in")


def analysed(
    index: int,
    *,
    salary: PostedSalary | None = None,
    stated: PostedSalary | None = None,
    skills: Sequence[str] = (),
    relevant: bool = True,
    seniority: Seniority = Seniority.ANY,
    company: str | None = None,
    age_days: float = 1,
) -> AnalysedPosting:
    posting = make_posting(
        f"p{index}",
        company=company or f"Employer {index}",
        salary=salary,
        age_days=age_days,
    )
    return AnalysedPosting(
        posting=posting,
        extraction=PostingExtraction(
            posting_id=posting.posting_id,
            is_relevant=relevant,
            seniority=seniority,
            skills=list(skills),
            stated_salary=stated,
        ),
        extraction_source="llm",
    )


def calculate(items: Sequence[AnalysedPosting], *, total: int | None = None) -> MarketStats:
    return MarketStatsCalculator().calculate(
        MarketStatsInput(
            market=INDIA,
            postings_fetched=len(items),
            unique_postings=[item.posting for item in items],
            analysed=items,
            market_total_available=total,
            market_total_query="'Data Analyst' in Bangalore",
            failed_batches=0,
            location_broadened=False,
            now=NOW,
        )
    )


class TestConfidencePolicy:
    @pytest.mark.parametrize(
        ("postings", "level"),
        [
            (30, ConfidenceLevel.HIGH),
            (29, ConfidenceLevel.MEDIUM),
            (10, ConfidenceLevel.MEDIUM),
            (9, ConfidenceLevel.LOW),
        ],
    )
    def test_sample_size_sets_the_base_level(self, postings: int, level: ConfidenceLevel) -> None:
        assert ConfidencePolicy().assess(postings).level == level

    def test_each_weakness_downgrades_one_level(self) -> None:
        policy = ConfidencePolicy()

        assert policy.assess(50, dispersion=0.9).level == ConfidenceLevel.MEDIUM
        assert policy.assess(50, disclosure_rate=0.1).level == ConfidenceLevel.MEDIUM
        assert policy.assess(50, location_broadened=True).level == ConfidenceLevel.MEDIUM
        assert (
            policy.assess(50, dispersion=0.9, disclosure_rate=0.1, location_broadened=True).level
            == ConfidenceLevel.LOW
        )

    def test_reason_explains_every_factor(self) -> None:
        reason = ConfidencePolicy().assess(12, dispersion=0.8, disclosure_rate=0.05).reason

        assert "12 postings" in reason
        assert "wide spread" in reason
        assert "5% of postings disclose pay" in reason


class TestMarketStats:
    def test_pay_percentiles_use_advertised_then_description_salary(self) -> None:
        items = [
            analysed(1, salary=inr(1_000_000, 1_000_000)),
            analysed(2, salary=inr(1_200_000, 1_200_000)),
            analysed(
                3,
                stated=PostedSalary(
                    minimum=100_000,
                    maximum=100_000,
                    currency="INR",
                    period=PayPeriod.MONTH,
                    source=SalarySource.DESCRIPTION,
                ),
            ),
            analysed(4, salary=inr(900_000, 900_000, estimate=True)),
            analysed(5),
        ]

        pay = calculate(items).compensation

        assert pay.sample_size == 3
        assert pay.median == 1_200_000
        assert pay.p25 == 1_100_000
        assert pay.advertised_count == 2
        assert pay.description_count == 1
        assert pay.estimated_excluded == 1
        assert pay.disclosure_rate == 0.6

    def test_extreme_salaries_are_removed_once_the_sample_is_large_enough(self) -> None:
        items = [
            analysed(i, salary=inr(1_000_000 + i * 10_000, 1_000_000 + i * 10_000))
            for i in range(10)
        ]
        items.append(analysed(99, salary=inr(90_000_000, 90_000_000)))

        pay = calculate(items).compensation

        assert pay.outliers_excluded == 1
        assert pay.maximum is not None and pay.maximum < 2_000_000

    def test_skills_are_counted_once_per_posting(self) -> None:
        items = [
            analysed(1, skills=["SQL", "sql", "Postgres", "PostgreSQL"]),
            analysed(2, skills=["SQL"]),
            analysed(3, skills=[]),
        ]

        skills = {skill.name: skill for skill in calculate(items).skills.top_skills}

        assert skills["SQL"].postings == 2
        assert skills["PostgreSQL"].postings == 1
        assert skills["SQL"].share == 0.6667
        assert calculate(items).skills.postings_with_skills == 2

    def test_irrelevant_postings_are_excluded_from_every_statistic(self) -> None:
        items = [analysed(1), analysed(2, relevant=False, salary=inr(5_000_000, 5_000_000))]

        stats = calculate(items)

        assert stats.demand.relevant_postings == 1
        assert stats.compensation.sample_size == 0
        assert stats.analysed_postings == 2

    def test_demand_reports_employers_recency_and_mix(self) -> None:
        items = [
            analysed(1, company="Acme", age_days=2, seniority=Seniority.SENIOR),
            analysed(2, company="Acme", age_days=10),
            analysed(3, company="Globex", age_days=25),
        ]

        demand = calculate(items, total=480).demand

        assert demand.market_total_available == 480
        assert demand.distinct_employers == 2
        assert demand.top_employers[0].name == "Acme"
        assert demand.top_employers[0].postings == 2
        assert demand.recency.share_last_7_days == 0.3333
        assert demand.recency.share_last_14_days == 0.6667
        assert demand.seniority_mix == {"unspecified": 2, "senior": 1}


def stats_for(
    *,
    relevant: int,
    total: int | None,
    employers: int,
    fresh: float,
    seniority_mix: dict[str, int],
    broadened: bool = False,
) -> MarketStats:
    return MarketStats(
        currency="INR",
        demand=DemandStats(
            postings_fetched=relevant,
            unique_postings=relevant,
            relevant_postings=relevant,
            market_total_available=total,
            distinct_employers=employers,
            recency=RecencyStats(dated_postings=relevant, share_last_14_days=fresh),
            seniority_mix=seniority_mix,
        ),
        compensation=SalaryStats(currency="INR", sample_size=0, disclosure_rate=0.0),
        skills=SkillStats(postings_with_skills=0),
        analysed_postings=relevant,
        location_broadened=broadened,
    )


class TestOutlook:
    def test_low_volume_market_is_favourable(self) -> None:
        stats = stats_for(relevant=12, total=12, employers=6, fresh=0.2, seniority_mix={})

        assert OutlookAssessor().assess(stats).rating == OutlookRating.FAVOURABLE

    def test_high_volume_broad_market_is_competitive(self) -> None:
        stats = stats_for(
            relevant=200, total=1500, employers=120, fresh=0.6, seniority_mix={"mid": 50}
        )

        assessment = OutlookAssessor().assess(stats)

        assert assessment.rating == OutlookRating.COMPETITIVE
        assert assessment.confidence == ConfidenceLevel.HIGH

    def test_high_demand_for_senior_profiles_is_hard_to_fill(self) -> None:
        stats = stats_for(
            relevant=200,
            total=1800,
            employers=150,
            fresh=0.7,
            seniority_mix={"senior": 60, "lead": 10, "mid": 30, "unspecified": 100},
        )

        assessment = OutlookAssessor().assess(stats)

        assert assessment.rating == OutlookRating.HARD_TO_FILL
        assert assessment.signals.seniority_pressure == 0.7
        assert "senior" in assessment.default_reason

    def test_no_data_defaults_to_competitive_with_low_confidence(self) -> None:
        stats = stats_for(relevant=0, total=None, employers=0, fresh=0.0, seniority_mix={})

        assessment = OutlookAssessor().assess(stats)

        assert assessment.rating == OutlookRating.COMPETITIVE
        assert assessment.confidence == ConfidenceLevel.LOW
        assert "neutral default" in assessment.default_reason

    def test_broadened_location_lowers_confidence(self) -> None:
        stats = stats_for(
            relevant=80, total=80, employers=40, fresh=0.5, seniority_mix={}, broadened=True
        )

        assert OutlookAssessor().assess(stats).confidence == ConfidenceLevel.MEDIUM


class TestFacts:
    def test_fact_sheet_covers_demand_pay_and_skills(self) -> None:
        items = [
            analysed(i, salary=inr(800_000 + i * 20_000, 900_000 + i * 20_000), skills=["SQL"])
            for i in range(12)
        ]

        facts = {
            fact.fact_id: fact for fact in FactSheetBuilder().build(calculate(items, total=90))
        }

        assert {"demand.volume", "compensation.range", "skills.sql"} <= set(facts)
        assert facts["demand.volume"].postings_count == 12
        assert facts["demand.volume"].confidence == ConfidenceLevel.MEDIUM
        assert "INR" in facts["compensation.range"].statement
        assert facts["skills.sql"].evidence_posting_ids

    def test_empty_market_yields_a_single_no_data_fact(self) -> None:
        facts = FactSheetBuilder().build(calculate([]))

        assert [fact.fact_id for fact in facts] == ["demand.none"]
        assert facts[0].confidence == ConfidenceLevel.LOW


class TestBroadening:
    plan = SearchPlan(
        primary_title="Data Analyst",
        country_code="in",
        location="Pune",
        location_scope=LocationScope.CITY,
        max_days_old=30,
    )

    def test_first_retry_widens_window_text_and_radius(self) -> None:
        step = SearchBroadener().broaden(self.plan, 1)

        assert step.plan.max_days_old == 60
        assert step.plan.title_only is False
        assert step.plan.distance_km == 50
        assert step.plan.location == "Pune"
        assert step.location_broadened is True

    def test_second_retry_drops_the_location(self) -> None:
        step = SearchBroadener().broaden(self.plan, 2)

        assert step.plan.location is None
        assert step.plan.location_scope == LocationScope.COUNTRY
        assert step.plan.max_days_old == 90
        assert "Pune" in step.description

    def test_nationwide_plan_only_widens_the_window(self) -> None:
        nationwide = self.plan.model_copy(update={"location": None})

        step = SearchBroadener().broaden(nationwide, 1)

        assert step.plan.max_days_old == 60
        assert step.location_broadened is False
