import threading
from dataclasses import dataclass
from typing import Protocol

import httpx

from talent_scout.domain.errors import FxRateUnavailableError


@dataclass(frozen=True, slots=True)
class FxQuote:
    base: str
    target: str
    rate: float
    rate_date: str
    source: str


class FxRateProvider(Protocol):
    def quote(self, base: str, target: str) -> FxQuote: ...


class FrankfurterFxProvider:
    source = "Frankfurter (European Central Bank reference rates)"

    def __init__(
        self, base_url: str, timeout_seconds: float, http_client: httpx.Client | None = None
    ):
        self._base_url = base_url.rstrip("/")
        self._http = http_client or httpx.Client(timeout=timeout_seconds)
        self._cache: dict[tuple[str, str], FxQuote] = {}
        self._lock = threading.Lock()

    def quote(self, base: str, target: str) -> FxQuote:
        key = (base.upper(), target.upper())
        with self._lock:
            cached = self._cache.get(key)
        if cached:
            return cached
        quote = self._fetch(*key)
        with self._lock:
            self._cache[key] = quote
        return quote

    def _fetch(self, base: str, target: str) -> FxQuote:
        try:
            response = self._http.get(
                f"{self._base_url}/latest", params={"base": base, "symbols": target}
            )
            response.raise_for_status()
            payload = response.json()
            rate = float(payload["rates"][target])
            rate_date = str(payload["date"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise FxRateUnavailableError(
                f"Exchange rate {base}->{target} unavailable ({type(error).__name__})"
            ) from error
        return FxQuote(base=base, target=target, rate=rate, rate_date=rate_date, source=self.source)

    def close(self) -> None:
        self._http.close()
