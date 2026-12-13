import operator
from enum import StrEnum
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field

from talent_scout.agent.node_names import HaltReason, SearchMode
from talent_scout.domain.models import (
    BatchOutcome,
    ClarificationExchange,
    ClarifyingQuestion,
    HiringOutlook,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketFact,
    MarketStats,
    ModelUsage,
    SearchOutcome,
    SearchPlan,
    UserPreferences,
)


class RunOptions(BaseModel):
    user_id: str = "default"
    require_plan_approval: bool = True


class RunLimits(BaseModel):
    max_clarification_rounds: int
    max_plan_revisions: int
    max_search_turns: int
    max_tool_calls_per_turn: int
    max_broaden_retries: int
    min_relevant_postings: int
    max_analysed_postings: int
    analysis_batch_size: int


class PlanReviewDecision(StrEnum):
    APPROVED = "approved"
    EDITED = "edited"
    REVISE = "revise"


class PlanEdits(BaseModel):
    primary_title: str | None = None
    title_variants: list[str] | None = None
    location: str | None = None
    search_nationwide: bool = False
    max_days_old: int | None = Field(default=None, ge=1, le=365)
    target_postings: int | None = Field(default=None, ge=10)

    def apply_to(self, plan: SearchPlan) -> SearchPlan:
        updates = self.model_dump(exclude_none=True, exclude={"search_nationwide", "location"})
        if self.search_nationwide:
            updates["location"] = None
        elif self.location:
            updates["location"] = self.location
        return plan.model_copy(update=updates)


class PlanReview(BaseModel):
    decision: PlanReviewDecision
    feedback: str = ""
    edits: PlanEdits = Field(default_factory=PlanEdits)


class ScoutState(TypedDict, total=False):
    request: HiringRequest
    options: RunOptions
    limits: RunLimits
    preferences: UserPreferences

    request_is_clear: bool
    pending_questions: list[ClarifyingQuestion]
    clarification_round: int
    clarifications: Annotated[list[ClarificationExchange], operator.add]

    search_plan: SearchPlan
    approved_plan: SearchPlan
    plan_review: PlanReview | None
    plan_revisions: int

    search_messages: list[AnyMessage]
    search_mode: SearchMode
    search_turns: int
    fetch_attempt: int
    search_outcomes: Annotated[list[SearchOutcome], operator.add]
    postings: list[JobPosting]
    postings_fetched: int
    title_relevant_count: int
    halt_reason: HaltReason | None
    broaden_steps: Annotated[list[str], operator.add]
    location_broadened: bool

    analysis_postings: list[JobPosting]
    batch_outcomes: Annotated[list[BatchOutcome], operator.add]
    market_stats: MarketStats
    relevant_posting_ids: list[str]
    facts: list[MarketFact]
    outlook: HiringOutlook

    brief: MarketBrief

    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    llm_usage: Annotated[list[ModelUsage], operator.add]


class BatchTask(TypedDict):
    batch_index: int
    postings: list[JobPosting]
    request: HiringRequest
    search_plan: SearchPlan
