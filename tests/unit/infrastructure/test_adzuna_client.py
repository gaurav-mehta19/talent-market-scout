from collections.abc import Callable
from typing import Any

import httpx
import pytest

from talent_scout.domain.errors import (
    JobSearchAuthError,
    JobSearchInvalidQueryError,
    JobSearchRateLimitError,
    JobSearchUnavailableError,
)
from talent_scout.domain.models import SearchQuery
from talent_scout.infrastructure.jobs.adzuna import AdzunaClient
from talent_scout.infrastructure.jobs.rate_limiter import SlidingWindowRateLimiter

SECRET_KEY = "super-secret-key"

RESULT = {
    "id": "4242",
    "title": "<strong>Senior</strong> Data Analyst",
    "company": {"display_name": "Acme &amp; Co"},
    "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka"]},
    "description": "Work with SQL and Power BI...",
    "created": "2026-11-28T09:30:00Z",
    "redirect_url": "https://www.adzuna.in/details/4242",
    "salary_min": 1_400_000,
    "salary_max": 1_000_000,
    "salary_is_predicted": "0",
    "contract_time": "full_time",
    "category": {"label": "IT Jobs"},
}


def page(*results: dict[str, Any], count: int = 1234) -> dict[str, Any]:
    return {"count": count, "results": list(results)}


def client_for(
    handler: Callable[[httpx.Request], httpx.Response], *, max_attempts: int = 3
) -> tuple[AdzunaClient, list[float]]:
    sleeps: list[float] = []
    client = AdzunaClient(
        "app-id",
        SECRET_KEY,
        base_url="https://api.adzuna.com/v1/api/jobs",
        timeout_seconds=5,
        max_attempts=max_attempts,
        rate_limiter=SlidingWindowRateLimiter(1000, sleep=lambda _: None),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=sleeps.append,
    )
    return client, sleeps


def query(**overrides: Any) -> SearchQuery:
    values: dict[str, Any] = {
        "keywords": "Data Analyst",
        "country_code": "in",
        "location": "Bangalore",
    }
    return SearchQuery(**{**values, **overrides})


def test_maps_results_into_clean_postings() -> None:
    client, _ = client_for(lambda request: httpx.Response(200, json=page(RESULT)))

    result = client.search(query())
    posting = result.postings[0]

    assert result.total_available == 1234
    assert posting.posting_id == "adzuna:4242"
    assert posting.title == "Senior Data Analyst"
    assert posting.company == "Acme & Co"
    assert posting.location_area == ["India", "Karnataka"]
    assert posting.salary is not None
    assert (posting.salary.minimum, posting.salary.maximum) == (1_000_000, 1_400_000)
    assert posting.salary.currency == "INR"
    assert posting.salary.is_estimate is False
    assert posting.created_at is not None and posting.created_at.tzinfo is not None


def test_predicted_salaries_are_flagged_and_bad_rows_skipped() -> None:
    predicted = {**RESULT, "id": "1", "salary_is_predicted": "1"}
    broken = {"id": None, "title": "No id"}
    client, _ = client_for(lambda request: httpx.Response(200, json=page(predicted, broken, "x")))

    postings = client.search(query()).postings

    assert len(postings) == 1
    assert postings[0].salary is not None and postings[0].salary.is_estimate is True


def test_builds_title_only_and_full_text_queries() -> None:
    seen: list[httpx.QueryParams] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params)
        return httpx.Response(200, json=page())

    client, _ = client_for(handler)
    client.search(query(page=2, max_days_old=14, results_per_page=50))
    client.search(query(title_only=False, distance_km=50, location=None))

    assert seen[0]["title_only"] == "Data Analyst"
    assert seen[0]["where"] == "Bangalore"
    assert seen[0]["max_days_old"] == "14"
    assert seen[1]["what"] == "Data Analyst"
    assert "where" not in seen[1] and "distance" not in seen[1]


def test_rate_limit_is_retried_after_the_server_delay() -> None:
    responses = iter(
        [httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200, json=page(RESULT))]
    )
    client, sleeps = client_for(lambda request: next(responses))

    result = client.search(query())

    assert len(result.postings) == 1
    assert sleeps == [2.0]


def test_server_errors_are_retried_then_reported() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, text="maintenance")

    client, sleeps = client_for(handler, max_attempts=3)

    with pytest.raises(JobSearchUnavailableError, match="HTTP 503"):
        client.search(query())
    assert len(calls) == 3
    assert len(sleeps) == 2


def test_persistent_rate_limiting_surfaces_a_rate_limit_error() -> None:
    client, _ = client_for(lambda request: httpx.Response(429), max_attempts=2)

    with pytest.raises(JobSearchRateLimitError):
        client.search(query())


def test_timeouts_become_unavailable_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client, _ = client_for(handler, max_attempts=2)

    with pytest.raises(JobSearchUnavailableError, match="timed out"):
        client.search(query())


def test_bad_credentials_fail_fast_without_leaking_the_key() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"exception": "AUTH_FAIL"})

    client, _ = client_for(handler)

    with pytest.raises(JobSearchAuthError) as error:
        client.search(query())
    assert len(calls) == 1
    assert SECRET_KEY not in str(error.value)


def test_bad_queries_are_not_retried() -> None:
    client, sleeps = client_for(
        lambda request: httpx.Response(400, json={"display": "Invalid location"})
    )

    with pytest.raises(JobSearchInvalidQueryError, match="Invalid location"):
        client.search(query())
    assert sleeps == []


def test_unsupported_countries_are_rejected_locally() -> None:
    client, _ = client_for(lambda request: pytest.fail("no request expected"))

    with pytest.raises(JobSearchInvalidQueryError, match="not covered"):
        client.search(query(country_code="jp"))


def test_non_json_payload_is_reported() -> None:
    client, _ = client_for(lambda request: httpx.Response(200, text="<html>"), max_attempts=1)

    with pytest.raises(JobSearchUnavailableError, match="non-JSON"):
        client.search(query())
