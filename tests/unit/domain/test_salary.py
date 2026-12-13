import pytest

from talent_scout.domain.models import PayPeriod, PostedSalary, SalarySource
from talent_scout.domain.services.markets import DEFAULT_MARKETS
from talent_scout.domain.services.salary import SalaryDecision, SalaryNormalizer

INDIA = SalaryNormalizer(DEFAULT_MARKETS.get("in"))
US = SalaryNormalizer(DEFAULT_MARKETS.get("us"))


def salary(
    minimum: float | None,
    maximum: float | None,
    *,
    currency: str = "USD",
    period: PayPeriod = PayPeriod.UNKNOWN,
    estimate: bool = False,
) -> PostedSalary:
    return PostedSalary(
        minimum=minimum, maximum=maximum, currency=currency, period=period, is_estimate=estimate
    )


@pytest.mark.parametrize(
    ("period", "amount", "annual"),
    [
        (PayPeriod.HOUR, 50, 104_000),
        (PayPeriod.DAY, 400, 104_000),
        (PayPeriod.WEEK, 2_000, 104_000),
        (PayPeriod.MONTH, 8_000, 96_000),
        (PayPeriod.YEAR, 120_000, 120_000),
    ],
)
def test_stated_periods_are_annualised(period: PayPeriod, amount: float, annual: float) -> None:
    result = US.normalise("p1", salary(amount, amount, period=period))

    assert result.decision == SalaryDecision.USED
    assert result.salary is not None
    assert result.salary.annual_value == annual
    assert result.salary.period_inferred is False


@pytest.mark.parametrize(
    ("amount", "period"),
    [(45, PayPeriod.HOUR), (9_000, PayPeriod.MONTH), (95_000, PayPeriod.YEAR)],
)
def test_unknown_periods_are_inferred_from_magnitude(amount: float, period: PayPeriod) -> None:
    assert US.infer_period(amount) == period


def test_hourly_and_annual_postings_end_up_on_the_same_scale() -> None:
    hourly = US.normalise("hourly", salary(48, 52))
    annual = US.normalise("annual", salary(100_000, 108_000))

    assert hourly.salary is not None and annual.salary is not None
    assert hourly.salary.annual_value == 104_000
    assert annual.salary.annual_value == 104_000
    assert hourly.salary.period_inferred is True


def test_midpoint_uses_the_single_bound_when_only_one_is_given() -> None:
    result = INDIA.normalise("p1", salary(None, 1_200_000, currency="INR"))

    assert result.salary is not None
    assert result.salary.annual_value == 1_200_000


@pytest.mark.parametrize(
    ("posted", "decision"),
    [
        (None, SalaryDecision.EMPTY),
        (salary(None, None), SalaryDecision.EMPTY),
        (salary(0, 0), SalaryDecision.EMPTY),
        (salary(90_000, 110_000, estimate=True), SalaryDecision.ESTIMATE),
        (salary(90_000, 110_000, currency="EUR"), SalaryDecision.OTHER_CURRENCY),
    ],
)
def test_unusable_salaries_are_rejected_with_a_reason(
    posted: PostedSalary | None, decision: SalaryDecision
) -> None:
    result = US.normalise("p1", posted)

    assert result.decision == decision
    assert result.salary is None


def test_salary_source_is_preserved() -> None:
    posted = PostedSalary(
        minimum=80_000, maximum=90_000, currency="usd", source=SalarySource.DESCRIPTION
    )

    result = US.normalise("p1", posted)

    assert result.salary is not None
    assert result.salary.source == SalarySource.DESCRIPTION
