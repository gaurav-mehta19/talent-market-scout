from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class PayPeriod(StrEnum):
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"
    UNKNOWN = "unknown"


class SalarySource(StrEnum):
    ADVERTISED = "advertised"
    DESCRIPTION = "description"


class PostedSalary(BaseModel):
    minimum: float | None = None
    maximum: float | None = None
    currency: str
    period: PayPeriod = PayPeriod.UNKNOWN
    is_estimate: bool = False
    source: SalarySource = SalarySource.ADVERTISED

    @property
    def has_value(self) -> bool:
        return self.minimum is not None or self.maximum is not None


class JobPosting(BaseModel):
    posting_id: str
    source: str
    title: str
    company: str | None = None
    location: str | None = None
    location_area: list[str] = Field(default_factory=list)
    description: str = ""
    created_at: datetime | None = None
    url: str | None = None
    salary: PostedSalary | None = None
    contract_type: str | None = None
    contract_time: str | None = None
    category: str | None = None
    matched_query: str = ""
