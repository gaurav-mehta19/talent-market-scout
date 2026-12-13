import json

from talent_scout.agent.search_executor import SearchExecutor, SearchSpec
from talent_scout.agent.tools import build_search_jobs_tool
from talent_scout.domain.errors import JobSearchAuthError, JobSearchUnavailableError
from talent_scout.domain.models import SearchOutcome
from talent_scout.domain.services.markets import DEFAULT_MARKETS
from tests.fakes import FakeJobBoard, inventory

POOL = inventory("Data Analyst", 120, location="Pune")


def spec(pages: int = 4) -> SearchSpec:
    return SearchSpec(
        keywords="Data Analyst",
        country_code="in",
        location="Pune",
        distance_km=None,
        max_days_old=30,
        pages=pages,
        title_only=True,
    )


def test_pages_until_a_short_page() -> None:
    board = FakeJobBoard(lambda _: POOL)
    executor = SearchExecutor(board, results_per_page=50, max_pages=4)

    outcome = executor.execute(spec(), attempt=1)

    assert [query.page for query in board.queries] == [1, 2, 3]
    assert outcome.record.postings_returned == 120
    assert outcome.record.total_available == 120
    assert outcome.record.attempt == 1
    assert outcome.fatal is False


def test_page_requests_are_capped() -> None:
    board = FakeJobBoard(lambda _: POOL)

    SearchExecutor(board, results_per_page=50, max_pages=2).execute(spec(pages=9))

    assert len(board.queries) == 2


def test_transient_errors_are_recorded_not_raised() -> None:
    board = FakeJobBoard(lambda _: POOL, error=JobSearchUnavailableError("Adzuna is down"))

    outcome = SearchExecutor(board, results_per_page=50, max_pages=4).execute(spec())

    assert outcome.record.error == "Adzuna is down"
    assert outcome.fatal is False
    assert outcome.postings == []


def test_auth_errors_are_fatal() -> None:
    board = FakeJobBoard(lambda _: POOL, error=JobSearchAuthError("bad key"))

    outcome = SearchExecutor(board, results_per_page=50, max_pages=4).execute(spec())

    assert outcome.fatal is True


def test_tool_returns_a_compact_summary_and_the_postings_as_artifact() -> None:
    board = FakeJobBoard(lambda _: POOL)
    tool = build_search_jobs_tool(
        SearchExecutor(board, results_per_page=50, max_pages=4), DEFAULT_MARKETS
    )

    message = tool.invoke(
        {
            "name": "search_jobs",
            "args": {
                "query": " Data Analyst ",
                "country_code": "IN",
                "location": "Pune",
                "pages": 1,
            },
            "id": "call_1",
            "type": "tool_call",
        }
    )
    summary = json.loads(message.content)

    assert summary["postings_returned"] == 50
    assert summary["total_available"] == 120
    assert len(summary["sample_titles"]) <= 8
    assert isinstance(message.artifact, SearchOutcome)
    assert board.queries[0].country_code == "in"
    assert board.queries[0].keywords == "Data Analyst"


def test_tool_reports_invalid_arguments_to_the_model() -> None:
    tool = build_search_jobs_tool(
        SearchExecutor(FakeJobBoard(lambda _: POOL), results_per_page=50, max_pages=4),
        DEFAULT_MARKETS,
    )

    message = tool.invoke(
        {"name": "search_jobs", "args": {"pages": "many"}, "id": "call_1", "type": "tool_call"}
    )

    assert message.status == "error"
