import json

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from talent_scout.agent.search_executor import SearchExecutor, SearchSpec
from talent_scout.domain.models import SearchOutcome
from talent_scout.domain.services.markets import MarketCatalog

SEARCH_TOOL_NAME = "search_jobs"
_SAMPLE_TITLES = 8


class SearchJobsInput(BaseModel):
    query: str = Field(description="Job title or keywords to search for, e.g. 'Data Analyst'.")
    country_code: str = Field(description="Two-letter lowercase country code of the job market.")
    location: str | None = Field(
        default=None,
        description="City or region inside the country. Omit to search the whole country.",
    )
    distance_km: int | None = Field(
        default=None, description="Search radius in km around the location, if the plan sets one."
    )
    max_days_old: int = Field(default=30, description="Only postings from the last N days (1-90).")
    pages: int = Field(
        default=1, description="Number of result pages to fetch, 50 postings per page (1-4)."
    )
    title_only: bool = Field(
        default=True,
        description="True to match the query against job titles only; False for full text.",
    )


def summarise_outcome(outcome: SearchOutcome) -> str:
    record = outcome.record
    titles: dict[str, None] = {}
    for posting in outcome.postings:
        if len(titles) >= _SAMPLE_TITLES:
            break
        titles.setdefault(posting.title, None)
    summary = {
        "query": record.keywords,
        "location": record.location or "nationwide",
        "postings_returned": record.postings_returned,
        "total_available": record.total_available,
        "pages_fetched_up_to": record.pages_requested,
        "sample_titles": list(titles),
        "error": record.error,
    }
    return json.dumps(summary, ensure_ascii=False)


def build_search_jobs_tool(executor: SearchExecutor, markets: MarketCatalog) -> BaseTool:
    description = (
        "Search the Adzuna jobs API for live job postings and return how many were found, the "
        "total available, and sample titles. Supported country codes: "
        f"{', '.join(markets.country_codes)}. Each page returns up to "
        f"{executor.results_per_page} postings; at most {executor.max_pages} pages per call."
    )

    def search_jobs(
        query: str,
        country_code: str,
        location: str | None = None,
        distance_km: int | None = None,
        max_days_old: int = 30,
        pages: int = 1,
        title_only: bool = True,
    ) -> tuple[str, SearchOutcome]:
        outcome = executor.execute(
            SearchSpec(
                keywords=query.strip(),
                country_code=country_code.strip().lower(),
                location=location.strip() if location and location.strip() else None,
                distance_km=distance_km,
                max_days_old=max_days_old,
                pages=pages,
                title_only=title_only,
            )
        )
        return summarise_outcome(outcome), outcome

    return StructuredTool.from_function(
        func=search_jobs,
        name=SEARCH_TOOL_NAME,
        description=description,
        args_schema=SearchJobsInput,
        response_format="content_and_artifact",
        handle_tool_error=True,
        handle_validation_error=True,
    )
