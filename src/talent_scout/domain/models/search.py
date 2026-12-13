from pydantic import BaseModel, Field

from talent_scout.domain.models.posting import JobPosting
from talent_scout.domain.models.request import LocationScope


class SearchPlan(BaseModel):
    primary_title: str
    title_variants: list[str] = Field(default_factory=list)
    country_code: str
    location: str | None = None
    location_scope: LocationScope = LocationScope.UNKNOWN
    distance_km: int | None = None
    max_days_old: int = 30
    target_postings: int = 150
    title_only: bool = True
    rationale: str = ""

    @property
    def all_titles(self) -> list[str]:
        seen: dict[str, str] = {}
        for title in [self.primary_title, *self.title_variants]:
            key = title.strip().lower()
            if key and key not in seen:
                seen[key] = title.strip()
        return list(seen.values())

    @property
    def display_location(self) -> str:
        if self.location:
            return f"{self.location}, {self.country_code.upper()}"
        return f"All of {self.country_code.upper()}"


class SearchQuery(BaseModel):
    keywords: str
    country_code: str
    location: str | None = None
    distance_km: int | None = None
    max_days_old: int = 30
    page: int = 1
    results_per_page: int = 50
    title_only: bool = True


class SearchPage(BaseModel):
    postings: list[JobPosting] = Field(default_factory=list)
    total_available: int | None = None


class SearchRecord(BaseModel):
    attempt: int
    keywords: str
    country_code: str
    location: str | None = None
    distance_km: int | None = None
    max_days_old: int
    pages_requested: int
    postings_returned: int = 0
    total_available: int | None = None
    error: str | None = None
    origin: str = "agent"


class SearchOutcome(BaseModel):
    record: SearchRecord
    postings: list[JobPosting] = Field(default_factory=list)
    fatal: bool = False
