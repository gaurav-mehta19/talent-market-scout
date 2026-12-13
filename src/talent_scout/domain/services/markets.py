from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Market:
    country_code: str
    name: str
    currency: str
    hourly_ceiling: float
    monthly_ceiling: float


_MARKETS: tuple[Market, ...] = (
    Market("gb", "United Kingdom", "GBP", 150, 12_000),
    Market("us", "United States", "USD", 200, 15_000),
    Market("at", "Austria", "EUR", 150, 12_000),
    Market("au", "Australia", "AUD", 200, 15_000),
    Market("be", "Belgium", "EUR", 150, 12_000),
    Market("br", "Brazil", "BRL", 300, 60_000),
    Market("ca", "Canada", "CAD", 200, 15_000),
    Market("ch", "Switzerland", "CHF", 300, 20_000),
    Market("de", "Germany", "EUR", 150, 12_000),
    Market("es", "Spain", "EUR", 150, 12_000),
    Market("fr", "France", "EUR", 150, 12_000),
    Market("in", "India", "INR", 2_000, 150_000),
    Market("it", "Italy", "EUR", 150, 12_000),
    Market("mx", "Mexico", "MXN", 1_000, 150_000),
    Market("nl", "Netherlands", "EUR", 150, 12_000),
    Market("nz", "New Zealand", "NZD", 200, 15_000),
    Market("pl", "Poland", "PLN", 300, 50_000),
    Market("sg", "Singapore", "SGD", 200, 25_000),
    Market("za", "South Africa", "ZAR", 1_000, 200_000),
)


class MarketCatalog:
    def __init__(self, markets: tuple[Market, ...] = _MARKETS) -> None:
        self._by_code = {market.country_code: market for market in markets}

    @property
    def country_codes(self) -> list[str]:
        return list(self._by_code)

    def is_supported(self, country_code: str | None) -> bool:
        return country_code is not None and country_code.lower() in self._by_code

    def get(self, country_code: str) -> Market:
        market = self._by_code.get(country_code.lower())
        if market is None:
            raise KeyError(f"Unsupported market: {country_code}")
        return market

    def describe(self) -> str:
        return ", ".join(
            f"{market.name} ({market.country_code})" for market in self._by_code.values()
        )


DEFAULT_MARKETS = MarketCatalog()
