from enum import StrEnum

from pydantic import BaseModel, Field

from talent_scout.domain.models.posting import JobPosting, PostedSalary
from talent_scout.domain.models.request import Seniority, WorkMode


class ConfidenceLevel(StrEnum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class FactCategory(StrEnum):
    DEMAND = "demand"
    RECENCY = "recency"
    EMPLOYERS = "employers"
    COMPENSATION = "compensation"
    SKILLS = "skills"
    SENIORITY = "seniority"
    WORK_MODE = "work_mode"


class PostingExtraction(BaseModel):
    posting_id: str
    is_relevant: bool
    seniority: Seniority = Seniority.ANY
    work_mode: WorkMode = WorkMode.ANY
    skills: list[str] = Field(default_factory=list)
    stated_salary: PostedSalary | None = None


class BatchOutcome(BaseModel):
    batch_index: int
    posting_ids: list[str]
    extractions: list[PostingExtraction] = Field(default_factory=list)
    model: str | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


class AnalysedPosting(BaseModel):
    posting: JobPosting
    extraction: PostingExtraction
    extraction_source: str


class EmployerCount(BaseModel):
    name: str
    postings: int
    share: float


class RecencyStats(BaseModel):
    dated_postings: int
    newest_age_days: int | None = None
    median_age_days: float | None = None
    share_last_7_days: float | None = None
    share_last_14_days: float | None = None
    share_last_30_days: float | None = None


class DemandStats(BaseModel):
    postings_fetched: int
    unique_postings: int
    relevant_postings: int
    market_total_available: int | None = None
    market_total_query: str | None = None
    distinct_employers: int
    top_employers: list[EmployerCount] = Field(default_factory=list)
    recency: RecencyStats
    seniority_mix: dict[str, int] = Field(default_factory=dict)
    work_mode_mix: dict[str, int] = Field(default_factory=dict)
    top_titles: list[EmployerCount] = Field(default_factory=list)


class ConvertedSalary(BaseModel):
    currency: str
    rate: float
    rate_date: str
    source: str
    p25: float
    median: float
    p75: float


class SalaryStats(BaseModel):
    currency: str
    period: str = "year"
    sample_size: int
    disclosure_rate: float
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    advertised_count: int = 0
    description_count: int = 0
    estimated_excluded: int = 0
    outliers_excluded: int = 0
    other_currency_excluded: int = 0
    period_inferred_count: int = 0
    evidence_posting_ids: list[str] = Field(default_factory=list)
    converted: ConvertedSalary | None = None

    @property
    def has_data(self) -> bool:
        return self.sample_size > 0 and self.median is not None

    @property
    def dispersion(self) -> float | None:
        if self.median is None or self.p25 is None or self.p75 is None or not self.median:
            return None
        return (self.p75 - self.p25) / self.median


class SkillCount(BaseModel):
    name: str
    postings: int
    share: float
    evidence_posting_ids: list[str] = Field(default_factory=list)


class SkillStats(BaseModel):
    postings_with_skills: int
    top_skills: list[SkillCount] = Field(default_factory=list)


class MarketStats(BaseModel):
    currency: str
    demand: DemandStats
    compensation: SalaryStats
    skills: SkillStats
    analysed_postings: int
    failed_batches: int = 0
    location_broadened: bool = False


class MarketFact(BaseModel):
    fact_id: str
    category: FactCategory
    statement: str
    postings_count: int
    confidence: ConfidenceLevel
    confidence_reason: str
    evidence_posting_ids: list[str] = Field(default_factory=list)
