import pytest

from talent_scout.domain.services.formatting import format_count_list, format_money, format_percent
from talent_scout.domain.services.grounding import NumberGrounding, extract_numbers
from talent_scout.domain.services.statistics import clamp, iqr_fences, percentile, share


def test_percentile_interpolates_linearly() -> None:
    values = [10, 20, 30, 40]

    assert percentile(values, 0.0) == 10
    assert percentile(values, 0.5) == 25
    assert percentile(values, 0.25) == pytest.approx(17.5)
    assert percentile([5], 0.9) == 5


def test_percentile_requires_values() -> None:
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_iqr_fences_use_the_multiplier() -> None:
    lower, upper = iqr_fences([10, 20, 30, 40], multiplier=1.0)

    assert lower == pytest.approx(2.5)
    assert upper == pytest.approx(47.5)


def test_share_and_clamp_handle_edges() -> None:
    assert share(1, 3) == 0.3333
    assert share(5, 0) == 0.0
    assert clamp(1.7) == 1.0
    assert clamp(-0.2) == 0.0


def test_formatting_helpers() -> None:
    assert format_money(1234567, "INR") == "INR 1,234,567"
    assert format_percent(0.256) == "26%"
    assert format_percent(None) == "n/a"
    assert format_count_list([("Acme", 3), ("Globex", 2)]) == "Acme (3), Globex (2)"


def test_numbers_are_normalised_for_comparison() -> None:
    assert extract_numbers("1,200,000 and 45.50 and 7") == {"1200000", "45.5", "7"}


def test_grounding_flags_numbers_missing_from_the_sources() -> None:
    grounding = NumberGrounding(["Median pay is INR 1,200,000 across 85 postings (42%)."])

    assert grounding.is_grounded("85 postings report a median of INR 1,200,000.")
    assert grounding.ungrounded("Pay rose 15% to INR 1,200,000.") == {"15"}
    assert grounding.is_grounded("Pay is competitive.")
