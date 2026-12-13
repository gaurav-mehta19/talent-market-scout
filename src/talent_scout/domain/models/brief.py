from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from talent_scout.domain.models.analysis import (
    ConfidenceLevel,
    FactCategory,
    MarketStats,
)
from talent_scout.domain.models.request import ClarificationExchange, HiringRequest
from talent_scout.domain.models.search import SearchPlan, SearchRecord


class OutlookRating(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class Insight(BaseModel):
    category: FactCategory
    finding: str
    confidence: ConfidenceLevel
    postings_count: int
    confidence_reason: str
    fact_id: str
    evidence_posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    minimum: float
    maximum: float
    currency: str
    period: str
    basis: str


class Recommendations(BaseModel):
    job_title: str
    alternative_titles: list[str] = Field(default_factory=list)
    salary_band: SalaryBand | None = None
    converted_salary_band: SalaryBand | None = None
    lead_skills: list[str] = Field(default_factory=list)
    rationale: str = ""


class OutlookSignals(BaseModel):
    market_volume: float
    freshness: float
    employer_breadth: float
    seniority_pressure: float
    pay_transparency: float
    score: float


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str
    confidence: ConfidenceLevel
    signals: OutlookSignals


class ModelUsage(BaseModel):
    task: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class PostingCounts(BaseModel):
    fetched: int
    unique: int
    relevant: int
    analysed: int
    with_disclosed_salary: int


class RunNotes(BaseModel):
    clarifications: list[ClarificationExchange] = Field(default_factory=list)
    search_plan: SearchPlan | None = None
    plan_review: str | None = None
    searches: list[SearchRecord] = Field(default_factory=list)
    fetch_attempts: int = 0
    broaden_steps: list[str] = Field(default_factory=list)
    posting_counts: PostingCounts
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)
    llm_usage: list[ModelUsage] = Field(default_factory=list)
    data_source: str = "Adzuna Jobs API"
    generated_at: datetime


class PostingReference(BaseModel):
    posting_id: str
    title: str
    company: str | None = None
    location: str | None = None
    created_at: datetime | None = None
    url: str | None = None


class MarketBrief(BaseModel):
    request: HiringRequest
    role: str
    location: str
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    market_snapshot: MarketStats
    run_notes: RunNotes
    sources: list[PostingReference] = Field(default_factory=list)
