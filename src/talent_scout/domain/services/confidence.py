from dataclasses import dataclass

from talent_scout.domain.models import ConfidenceLevel

_ORDER = (ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM, ConfidenceLevel.HIGH)


@dataclass(frozen=True, slots=True)
class ConfidenceAssessment:
    level: ConfidenceLevel
    reason: str


@dataclass(frozen=True, slots=True)
class ConfidencePolicy:
    high_min_postings: int = 30
    medium_min_postings: int = 10
    high_dispersion: float = 0.75
    low_disclosure_rate: float = 0.2

    def assess(
        self,
        postings: int,
        *,
        dispersion: float | None = None,
        disclosure_rate: float | None = None,
        location_broadened: bool = False,
    ) -> ConfidenceAssessment:
        if postings >= self.high_min_postings:
            index = 2
            reasons = [f"{postings} postings (≥{self.high_min_postings})"]
        elif postings >= self.medium_min_postings:
            index = 1
            reasons = [
                f"{postings} postings ({self.medium_min_postings}–{self.high_min_postings - 1})"
            ]
        else:
            index = 0
            reasons = [f"only {postings} postings (<{self.medium_min_postings})"]
        if dispersion is not None and dispersion > self.high_dispersion:
            index -= 1
            reasons.append(f"wide spread (IQR is {dispersion:.0%} of the median)")
        if disclosure_rate is not None and disclosure_rate < self.low_disclosure_rate:
            index -= 1
            reasons.append(f"only {disclosure_rate:.0%} of postings disclose pay")
        if location_broadened:
            index -= 1
            reasons.append("search was broadened beyond the requested location")
        level = _ORDER[max(0, min(index, 2))]
        return ConfidenceAssessment(level=level, reason="; ".join(reasons))
