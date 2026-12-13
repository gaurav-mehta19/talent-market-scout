from enum import StrEnum

from pydantic import BaseModel, Field


class WorkMode(StrEnum):
    ANY = "any"
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


class Seniority(StrEnum):
    ANY = "any"
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"


class LocationScope(StrEnum):
    CITY = "city"
    REGION = "region"
    COUNTRY = "country"
    UNKNOWN = "unknown"


class HiringRequest(BaseModel):
    raw_text: str
    role: str | None = None
    location: str | None = None
    location_scope: LocationScope = LocationScope.UNKNOWN
    country_code: str | None = None
    seniority: Seniority = Seniority.ANY
    work_mode: WorkMode = WorkMode.ANY
    currency: str | None = None

    @property
    def display_location(self) -> str:
        parts = [part for part in (self.location, (self.country_code or "").upper()) if part]
        return ", ".join(parts) if parts else "Unspecified location"


class ClarifyingQuestion(BaseModel):
    question_id: str
    question: str
    options: list[str] = Field(default_factory=list)
    reason: str = ""


class ClarificationExchange(BaseModel):
    round_number: int
    question_id: str
    question: str
    answer: str


class UserPreferences(BaseModel):
    currency: str | None = None
    country_code: str | None = None

    def is_empty(self) -> bool:
        return self.currency is None and self.country_code is None
