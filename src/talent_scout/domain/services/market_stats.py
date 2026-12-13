import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from statistics import median

from talent_scout.domain.models import (
    AnalysedPosting,
    DemandStats,
    EmployerCount,
    JobPosting,
    MarketStats,
    RecencyStats,
    SalarySource,
    SalaryStats,
    Seniority,
    SkillCount,
    SkillStats,
    WorkMode,
)
from talent_scout.domain.services.markets import Market
from talent_scout.domain.services.salary import AnnualSalary, SalaryDecision, SalaryNormalizer
from talent_scout.domain.services.skills import SkillCanonicalizer
from talent_scout.domain.services.statistics import iqr_fences, percentile, share
from talent_scout.domain.services.text import clean_text, normalize_key

_TITLE_SPLIT = re.compile(r"\s[-–|/]\s|\(|,")
_EVIDENCE_LIMIT = 5
_TOP_EMPLOYERS = 5
_TOP_TITLES = 5
_TOP_SKILLS = 12
_MIN_SAMPLE_FOR_OUTLIERS = 8


@dataclass(frozen=True, slots=True)
class MarketStatsInput:
    market: Market
    postings_fetched: int
    unique_postings: Sequence[JobPosting]
    analysed: Sequence[AnalysedPosting]
    market_total_available: int | None
    market_total_query: str | None
    failed_batches: int
    location_broadened: bool
    now: datetime


class MarketStatsCalculator:
    def __init__(self, skill_canonicalizer: SkillCanonicalizer | None = None) -> None:
        self._skills = skill_canonicalizer or SkillCanonicalizer()

    def calculate(self, data: MarketStatsInput) -> MarketStats:
        relevant = [item for item in data.analysed if item.extraction.is_relevant]
        return MarketStats(
            currency=data.market.currency,
            demand=self._demand(data, relevant),
            compensation=self._compensation(data.market, relevant),
            skills=self._skill_stats(relevant),
            analysed_postings=len(data.analysed),
            failed_batches=data.failed_batches,
            location_broadened=data.location_broadened,
        )

    def _demand(self, data: MarketStatsInput, relevant: Sequence[AnalysedPosting]) -> DemandStats:
        employers = Counter(
            clean_text(item.posting.company)
            for item in relevant
            if clean_text(item.posting.company)
        )
        total = len(relevant)
        return DemandStats(
            postings_fetched=data.postings_fetched,
            unique_postings=len(data.unique_postings),
            relevant_postings=total,
            market_total_available=data.market_total_available,
            market_total_query=data.market_total_query,
            distinct_employers=len(employers),
            top_employers=[
                EmployerCount(name=name, postings=count, share=share(count, total))
                for name, count in employers.most_common(_TOP_EMPLOYERS)
            ],
            recency=self._recency(relevant, data.now),
            seniority_mix=self._mix(item.extraction.seniority for item in relevant),
            work_mode_mix=self._mix(item.extraction.work_mode for item in relevant),
            top_titles=self._top_titles(relevant),
        )

    @staticmethod
    def _mix(values: Iterable[StrEnum]) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for value in values:
            label = "unspecified" if value in (Seniority.ANY, WorkMode.ANY) else str(value)
            counts[label] += 1
        return dict(counts.most_common())

    @staticmethod
    def _recency(relevant: Sequence[AnalysedPosting], now: datetime) -> RecencyStats:
        reference = now if now.tzinfo else now.replace(tzinfo=UTC)
        ages = [
            max(0.0, (reference - created).total_seconds() / 86_400)
            for created in (item.posting.created_at for item in relevant)
            if created is not None
        ]
        if not ages:
            return RecencyStats(dated_postings=0)
        count = len(ages)
        return RecencyStats(
            dated_postings=count,
            newest_age_days=int(min(ages)),
            median_age_days=round(median(ages), 1),
            share_last_7_days=share(sum(age <= 7 for age in ages), count),
            share_last_14_days=share(sum(age <= 14 for age in ages), count),
            share_last_30_days=share(sum(age <= 30 for age in ages), count),
        )

    @staticmethod
    def _top_titles(relevant: Sequence[AnalysedPosting]) -> list[EmployerCount]:
        counts: Counter[str] = Counter()
        display: dict[str, str] = {}
        for item in relevant:
            base = _TITLE_SPLIT.split(clean_text(item.posting.title))[0].strip()
            key = normalize_key(base)
            if not key:
                continue
            display.setdefault(key, base)
            counts[key] += 1
        total = len(relevant)
        return [
            EmployerCount(name=display[key], postings=count, share=share(count, total))
            for key, count in counts.most_common(_TOP_TITLES)
        ]

    def _compensation(self, market: Market, relevant: Sequence[AnalysedPosting]) -> SalaryStats:
        normalizer = SalaryNormalizer(market)
        collected: list[AnnualSalary] = []
        estimated = 0
        other_currency = 0
        for item in relevant:
            advertised = normalizer.normalise(item.posting.posting_id, item.posting.salary)
            if advertised.salary is not None:
                collected.append(advertised.salary)
                continue
            described = normalizer.normalise(item.posting.posting_id, item.extraction.stated_salary)
            if described.salary is not None:
                collected.append(described.salary)
                continue
            if SalaryDecision.ESTIMATE in (advertised.decision, described.decision):
                estimated += 1
            if SalaryDecision.OTHER_CURRENCY in (advertised.decision, described.decision):
                other_currency += 1
        kept, outliers = self._remove_outliers(collected)
        values = [salary.annual_value for salary in kept]
        base = SalaryStats(
            currency=market.currency,
            sample_size=len(kept),
            disclosure_rate=share(len(kept), len(relevant)),
            advertised_count=sum(s.source == SalarySource.ADVERTISED for s in kept),
            description_count=sum(s.source == SalarySource.DESCRIPTION for s in kept),
            estimated_excluded=estimated,
            outliers_excluded=outliers,
            other_currency_excluded=other_currency,
            period_inferred_count=sum(s.period_inferred for s in kept),
            evidence_posting_ids=[s.posting_id for s in kept[:_EVIDENCE_LIMIT]],
        )
        if not values:
            return base
        return base.model_copy(
            update={
                "p25": round(percentile(values, 0.25), -2),
                "median": round(percentile(values, 0.5), -2),
                "p75": round(percentile(values, 0.75), -2),
                "minimum": round(min(values), -2),
                "maximum": round(max(values), -2),
            }
        )

    @staticmethod
    def _remove_outliers(salaries: list[AnnualSalary]) -> tuple[list[AnnualSalary], int]:
        if len(salaries) < _MIN_SAMPLE_FOR_OUTLIERS:
            return salaries, 0
        lower, upper = iqr_fences([s.annual_value for s in salaries])
        kept = [s for s in salaries if lower <= s.annual_value <= upper]
        return kept, len(salaries) - len(kept)

    def _skill_stats(self, relevant: Sequence[AnalysedPosting]) -> SkillStats:
        counts: Counter[str] = Counter()
        evidence: defaultdict[str, list[str]] = defaultdict(list)
        with_skills = 0
        for item in relevant:
            skills = self._skills.canonical_set(item.extraction.skills)
            if skills:
                with_skills += 1
            for skill in skills:
                counts[skill] += 1
                if len(evidence[skill]) < _EVIDENCE_LIMIT:
                    evidence[skill].append(item.posting.posting_id)
        total = len(relevant)
        return SkillStats(
            postings_with_skills=with_skills,
            top_skills=[
                SkillCount(
                    name=name,
                    postings=count,
                    share=share(count, total),
                    evidence_posting_ids=evidence[name],
                )
                for name, count in counts.most_common(_TOP_SKILLS)
            ],
        )
