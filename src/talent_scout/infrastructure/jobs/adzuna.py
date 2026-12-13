import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from talent_scout.domain.errors import (
    JobSearchAuthError,
    JobSearchError,
    JobSearchInvalidQueryError,
    JobSearchRateLimitError,
    JobSearchUnavailableError,
)
from talent_scout.domain.models import SearchPage, SearchQuery
from talent_scout.domain.services.markets import DEFAULT_MARKETS, MarketCatalog
from talent_scout.infrastructure.jobs.adzuna_mapper import SOURCE_NAME, map_page
from talent_scout.infrastructure.jobs.rate_limiter import SlidingWindowRateLimiter

logger = logging.getLogger(__name__)

_MAX_RETRY_AFTER_SECONDS = 30.0


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        base_url: str,
        timeout_seconds: float,
        max_attempts: int,
        rate_limiter: SlidingWindowRateLimiter,
        markets: MarketCatalog = DEFAULT_MARKETS,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._credentials = {"app_id": app_id, "app_key": app_key}
        self._base_url = base_url.rstrip("/")
        self._max_attempts = max_attempts
        self._rate_limiter = rate_limiter
        self._markets = markets
        self._http = http_client or httpx.Client(timeout=timeout_seconds)
        self._sleep = sleep or time.sleep

    @property
    def source_name(self) -> str:
        return SOURCE_NAME

    def close(self) -> None:
        self._http.close()

    def search(self, query: SearchQuery) -> SearchPage:
        if not self._markets.is_supported(query.country_code):
            raise JobSearchInvalidQueryError(
                f"Country '{query.country_code}' is not covered by Adzuna."
            )
        market = self._markets.get(query.country_code)
        url = f"{self._base_url}/{market.country_code}/search/{query.page}"
        payload = self._get_with_retry(url, self._params(query))
        return map_page(payload, currency=market.currency, query=query.keywords)

    def _params(self, query: SearchQuery) -> dict[str, Any]:
        params: dict[str, Any] = {
            **self._credentials,
            "results_per_page": query.results_per_page,
            "max_days_old": query.max_days_old,
        }
        params["title_only" if query.title_only else "what"] = query.keywords
        if query.location:
            params["where"] = query.location
            if query.distance_km:
                params["distance"] = query.distance_km
        return params

    def _get_with_retry(self, url: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        retrying = Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._wait_strategy,
            retry=retry_if_exception(
                lambda error: isinstance(error, JobSearchError) and error.retryable
            ),
            before_sleep=self._log_retry,
            reraise=True,
            sleep=self._sleep,
        )
        return retrying(self._get, url, params)

    @staticmethod
    def _wait_strategy(state: RetryCallState) -> float:
        error = state.outcome.exception() if state.outcome else None
        if isinstance(error, JobSearchRateLimitError) and error.retry_after:
            return min(error.retry_after, _MAX_RETRY_AFTER_SECONDS)
        return wait_exponential_jitter(initial=1, max=20)(state)

    @staticmethod
    def _log_retry(state: RetryCallState) -> None:
        error = state.outcome.exception() if state.outcome else None
        logger.warning("Adzuna request failed (%s); retry %d", error, state.attempt_number)

    def _get(self, url: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        self._rate_limiter.acquire()
        try:
            response = self._http.get(url, params=params, headers={"Accept": "application/json"})
        except httpx.TimeoutException as error:
            raise JobSearchUnavailableError("Adzuna request timed out") from error
        except httpx.TransportError as error:
            raise JobSearchUnavailableError(
                f"Could not reach Adzuna ({type(error).__name__})"
            ) from error
        self._raise_for_status(response)
        try:
            payload = response.json()
        except ValueError as error:
            raise JobSearchUnavailableError("Adzuna returned a non-JSON response") from error
        if not isinstance(payload, Mapping):
            raise JobSearchUnavailableError("Adzuna returned an unexpected payload shape")
        return payload

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            return
        detail = AdzunaClient._error_detail(response)
        if status in (401, 403):
            raise JobSearchAuthError(
                "Adzuna rejected the credentials; check ADZUNA_APP_ID and ADZUNA_APP_KEY",
                status_code=status,
            )
        if status == 429:
            raise JobSearchRateLimitError(
                "Adzuna rate limit reached",
                retry_after=AdzunaClient._retry_after(response),
            )
        if status >= 500:
            raise JobSearchUnavailableError(
                f"Adzuna is unavailable (HTTP {status})", status_code=status
            )
        raise JobSearchInvalidQueryError(
            f"Adzuna rejected the query (HTTP {status}): {detail}", status_code=status
        )

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        value = response.headers.get("Retry-After")
        try:
            return float(value) if value else None
        except ValueError:
            return None

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            body = response.json()
        except ValueError:
            return response.text[:200]
        if isinstance(body, Mapping):
            return str(body.get("display") or body.get("exception") or body)[:200]
        return str(body)[:200]
