from dataclasses import dataclass
from enum import StrEnum

from talent_scout.domain.models import PayPeriod, PostedSalary, SalarySource
from talent_scout.domain.services.markets import Market

ANNUALISATION_FACTORS: dict[PayPeriod, int] = {
    PayPeriod.HOUR: 2080,
    PayPeriod.DAY: 260,
    PayPeriod.WEEK: 52,
    PayPeriod.MONTH: 12,
    PayPeriod.YEAR: 1,
}


class SalaryDecision(StrEnum):
    USED = "used"
    ESTIMATE = "estimate"
    OTHER_CURRENCY = "other_currency"
    EMPTY = "empty"


@dataclass(frozen=True, slots=True)
class AnnualSalary:
    posting_id: str
    annual_value: float
    source: SalarySource
    period_inferred: bool


@dataclass(frozen=True, slots=True)
class SalaryNormalization:
    decision: SalaryDecision
    salary: AnnualSalary | None = None


class SalaryNormalizer:
    def __init__(self, market: Market) -> None:
        self._market = market

    @property
    def currency(self) -> str:
        return self._market.currency

    def infer_period(self, value: float) -> PayPeriod:
        if value <= self._market.hourly_ceiling:
            return PayPeriod.HOUR
        if value <= self._market.monthly_ceiling:
            return PayPeriod.MONTH
        return PayPeriod.YEAR

    def normalise(self, posting_id: str, salary: PostedSalary | None) -> SalaryNormalization:
        if salary is None or not salary.has_value:
            return SalaryNormalization(SalaryDecision.EMPTY)
        if salary.is_estimate:
            return SalaryNormalization(SalaryDecision.ESTIMATE)
        if salary.currency.upper() != self._market.currency:
            return SalaryNormalization(SalaryDecision.OTHER_CURRENCY)
        values = [value for value in (salary.minimum, salary.maximum) if value and value > 0]
        if not values:
            return SalaryNormalization(SalaryDecision.EMPTY)
        midpoint = sum(values) / len(values)
        period_inferred = salary.period == PayPeriod.UNKNOWN
        period = self.infer_period(midpoint) if period_inferred else salary.period
        annual_value = round(midpoint * ANNUALISATION_FACTORS[period], 2)
        return SalaryNormalization(
            SalaryDecision.USED,
            AnnualSalary(
                posting_id=posting_id,
                annual_value=annual_value,
                source=salary.source,
                period_inferred=period_inferred,
            ),
        )
