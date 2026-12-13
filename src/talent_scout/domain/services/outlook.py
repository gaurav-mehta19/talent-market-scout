import math
from dataclasses import dataclass

from talent_scout.domain.models import (
    ConfidenceLevel,
    MarketStats,
    OutlookRating,
    OutlookSignals,
)
from talent_scout.domain.services.confidence import ConfidencePolicy
from talent_scout.domain.services.statistics import clamp

_SENIOR_LEVELS = ("senior", "lead")


@dataclass(frozen=True, slots=True)
class OutlookAssessment:
    rating: OutlookRating
    confidence: ConfidenceLevel
    confidence_reason: str
    signals: OutlookSignals
    default_reason: str


@dataclass(frozen=True, slots=True)
class OutlookThresholds:
    volume_saturation: int = 2000
    breadth_full_sample: int = 30
    competitive_demand: float = 0.45
    hard_demand: float = 0.6
    hard_seniority: float = 0.5
    very_hard_demand: float = 0.75
    very_hard_seniority: float = 0.35


class OutlookAssessor:
    def __init__(
        self,
        policy: ConfidencePolicy | None = None,
        thresholds: OutlookThresholds | None = None,
    ) -> None:
        self._policy = policy or ConfidencePolicy()
        self._thresholds = thresholds or OutlookThresholds()

    def assess(self, stats: MarketStats) -> OutlookAssessment:
        signals = self._signals(stats)
        relevant = stats.demand.relevant_postings
        if relevant == 0:
            return OutlookAssessment(
                rating=OutlookRating.COMPETITIVE,
                confidence=ConfidenceLevel.LOW,
                confidence_reason="no relevant postings were found",
                signals=signals,
                default_reason=(
                    "No relevant postings were found, so Competitive is used as a neutral "
                    "default rather than a measured result."
                ),
            )
        rating = self._rate(signals)
        confidence = self._policy.assess(relevant, location_broadened=stats.location_broadened)
        return OutlookAssessment(
            rating=rating,
            confidence=confidence.level,
            confidence_reason=confidence.reason,
            signals=signals,
            default_reason=self._default_reason(rating, signals),
        )

    def _signals(self, stats: MarketStats) -> OutlookSignals:
        demand = stats.demand
        volume_base = demand.market_total_available or demand.relevant_postings
        volume = clamp(
            math.log10(max(volume_base, 1)) / math.log10(self._thresholds.volume_saturation)
        )
        freshness = demand.recency.share_last_14_days
        freshness = 0.5 if freshness is None else freshness
        breadth_raw = (
            demand.distinct_employers / demand.relevant_postings if demand.relevant_postings else 0
        )
        sample_weight = clamp(demand.relevant_postings / self._thresholds.breadth_full_sample)
        breadth = clamp(breadth_raw) * sample_weight
        stated = {k: v for k, v in demand.seniority_mix.items() if k != "unspecified"}
        stated_total = sum(stated.values())
        seniority = (
            sum(stated.get(level, 0) for level in _SENIOR_LEVELS) / stated_total
            if stated_total
            else 0.0
        )
        score = 0.5 * volume + 0.25 * freshness + 0.25 * breadth
        return OutlookSignals(
            market_volume=round(volume, 3),
            freshness=round(freshness, 3),
            employer_breadth=round(breadth, 3),
            seniority_pressure=round(seniority, 3),
            pay_transparency=round(stats.compensation.disclosure_rate, 3),
            score=round(score, 3),
        )

    def _rate(self, signals: OutlookSignals) -> OutlookRating:
        limits = self._thresholds
        demand = signals.score
        seniority = signals.seniority_pressure
        if (demand >= limits.hard_demand and seniority >= limits.hard_seniority) or (
            demand >= limits.very_hard_demand and seniority >= limits.very_hard_seniority
        ):
            return OutlookRating.HARD_TO_FILL
        if demand >= limits.competitive_demand:
            return OutlookRating.COMPETITIVE
        return OutlookRating.FAVOURABLE

    @staticmethod
    def _default_reason(rating: OutlookRating, signals: OutlookSignals) -> str:
        if rating == OutlookRating.HARD_TO_FILL:
            return (
                f"High demand (score {signals.score:.2f}) is concentrated on senior profiles "
                f"({signals.seniority_pressure:.0%} of postings that state seniority)."
            )
        if rating == OutlookRating.COMPETITIVE:
            return (
                f"Demand is strong (score {signals.score:.2f}) with many employers posting "
                "for the same profile."
            )
        return (
            f"Demand is modest (score {signals.score:.2f}), so standard offers should attract "
            "candidates."
        )
