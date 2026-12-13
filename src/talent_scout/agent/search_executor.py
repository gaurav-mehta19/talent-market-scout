import logging
from dataclasses import dataclass

from talent_scout.domain.errors import JobSearchAuthError, JobSearchError
from talent_scout.domain.models import JobPosting, SearchOutcome, SearchQuery, SearchRecord
from talent_scout.infrastructure.jobs.base import JobSearchGateway

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SearchSpec:
    keywords: str
    country_code: str
    location: str | None
    distance_km: int | None
    max_days_old: int
    pages: int
    title_only: bool


class SearchExecutor:
    def __init__(self, gateway: JobSearchGateway, *, results_per_page: int, max_pages: int):
        self._gateway = gateway
        self._results_per_page = results_per_page
        self._max_pages = max_pages

    @property
    def results_per_page(self) -> int:
        return self._results_per_page

    @property
    def max_pages(self) -> int:
        return self._max_pages

    def execute(
        self, spec: SearchSpec, *, attempt: int = 0, origin: str = "agent"
    ) -> SearchOutcome:
        pages = max(1, min(spec.pages, self._max_pages))
        max_days_old = max(1, min(spec.max_days_old, 365))
        postings: list[JobPosting] = []
        total_available: int | None = None
        error: str | None = None
        fatal = False
        for page in range(1, pages + 1):
            query = SearchQuery(
                keywords=spec.keywords,
                country_code=spec.country_code,
                location=spec.location,
                distance_km=spec.distance_km,
                max_days_old=max_days_old,
                page=page,
                results_per_page=self._results_per_page,
                title_only=spec.title_only,
            )
            try:
                result = self._gateway.search(query)
            except JobSearchAuthError as exc:
                error, fatal = str(exc), True
                break
            except JobSearchError as exc:
                error = str(exc)
                logger.warning("Search '%s' page %d failed: %s", spec.keywords, page, exc)
                break
            postings.extend(result.postings)
            if total_available is None:
                total_available = result.total_available
            if len(result.postings) < self._results_per_page:
                break
        record = SearchRecord(
            attempt=attempt,
            keywords=spec.keywords,
            country_code=spec.country_code,
            location=spec.location,
            distance_km=spec.distance_km,
            max_days_old=max_days_old,
            pages_requested=pages,
            postings_returned=len(postings),
            total_available=total_available,
            error=error,
            origin=origin,
        )
        return SearchOutcome(record=record, postings=postings, fatal=fatal)
