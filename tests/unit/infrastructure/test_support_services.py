from pathlib import Path

import httpx
import pytest
from langgraph.store.memory import InMemoryStore

from talent_scout.application.container import STATE_MODULES
from talent_scout.domain.errors import FxRateUnavailableError
from talent_scout.domain.models import ConfidenceLevel, UserPreferences
from talent_scout.infrastructure.fx.provider import FrankfurterFxProvider
from talent_scout.infrastructure.jobs.rate_limiter import SlidingWindowRateLimiter
from talent_scout.infrastructure.persistence.checkpoint import (
    build_persistence,
    serializable_types,
)
from talent_scout.infrastructure.persistence.preferences import PreferenceRepository
from tests.harness import make_settings


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_waits_once_the_window_is_full() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(2, 60, clock=clock, sleep=clock.sleep)

    limiter.acquire()
    clock.now = 10
    limiter.acquire()
    clock.now = 20
    limiter.acquire()

    assert clock.sleeps == [40]


def test_rate_limiter_does_not_wait_below_the_limit() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(3, 60, clock=clock, sleep=clock.sleep)

    for _ in range(3):
        limiter.acquire()

    assert clock.sleeps == []


def fx_client(handler: httpx.MockTransport) -> FrankfurterFxProvider:
    return FrankfurterFxProvider(
        "https://fx.test/v1", 5, http_client=httpx.Client(transport=handler)
    )


def test_fx_quotes_are_fetched_once_and_cached() -> None:
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        return httpx.Response(200, json={"date": "2026-11-30", "rates": {"USD": 0.0118}})

    provider = fx_client(httpx.MockTransport(handler))

    first = provider.quote("inr", "usd")
    second = provider.quote("INR", "USD")

    assert first == second
    assert first.rate == 0.0118
    assert first.rate_date == "2026-11-30"
    assert len(calls) == 1
    assert calls[0].params["base"] == "INR"


@pytest.mark.parametrize(
    "response",
    [httpx.Response(500), httpx.Response(200, json={"rates": {}}), httpx.Response(200, text="?")],
)
def test_fx_failures_raise_a_domain_error(response: httpx.Response) -> None:
    provider = fx_client(httpx.MockTransport(lambda request: response))

    with pytest.raises(FxRateUnavailableError):
        provider.quote("INR", "USD")


def test_preferences_round_trip_per_user() -> None:
    repository = PreferenceRepository(InMemoryStore())

    repository.save("alice", UserPreferences(currency="EUR", country_code="de"))

    assert repository.load("alice") == UserPreferences(currency="EUR", country_code="de")
    assert repository.load("bob").is_empty()


def test_malformed_preferences_are_ignored() -> None:
    store = InMemoryStore()
    store.put(("users", "alice"), "preferences", {"currency": ["not", "a", "string"]})

    assert PreferenceRepository(store).load("alice").is_empty()


def test_missing_store_is_tolerated() -> None:
    repository = PreferenceRepository(None)

    repository.save("alice", UserPreferences(currency="EUR"))

    assert repository.load("alice").is_empty()


def test_checkpoint_allowlist_covers_domain_and_state_types() -> None:
    allowed = set(serializable_types(STATE_MODULES))

    assert ("talent_scout.agent.state", "PlanReview") in allowed
    assert ("talent_scout.agent.node_names", "SearchMode") in allowed
    assert ("talent_scout.agent.state", "ScoutState") not in allowed


def test_sqlite_persistence_survives_reopening(tmp_path: Path) -> None:
    settings = make_settings(persistence="sqlite", data_dir=tmp_path)
    first = build_persistence(settings)
    PreferenceRepository(first.store).save("alice", UserPreferences(currency="GBP"))
    first.close()

    second = build_persistence(settings)
    try:
        assert PreferenceRepository(second.store).load("alice").currency == "GBP"
    finally:
        second.close()


def test_confidence_enum_values_are_the_brief_labels() -> None:
    assert [level.value for level in ConfidenceLevel] == ["High", "Medium", "Low"]
