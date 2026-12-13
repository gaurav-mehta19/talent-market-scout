from pydantic import BaseModel, Field

from talent_scout.domain.models import LocationScope, PayPeriod, Seniority, WorkMode


class ClarifyingQuestionDraft(BaseModel):
    question: str = Field(
        description="One short, specific question that resolves a single ambiguity."
    )
    options: list[str] = Field(
        description="Two to four concrete suggested answers the user can pick from."
    )
    reason: str = Field(description="Which ambiguity this question resolves, in a few words.")


class RequestAssessmentDraft(BaseModel):
    role: str | None = Field(
        description=(
            "The specific occupation as it would appear in a job title, e.g. 'Software Engineer' "
            "or 'Civil Engineer'. Null if the request names no role at all."
        )
    )
    location: str | None = Field(
        description=(
            "The place to search as a job board would understand it (a city or a region/state). "
            "Null when the whole country should be searched."
        )
    )
    location_scope: LocationScope = Field(
        description="Whether the location is a city, a region/state, the whole country, or unknown."
    )
    country_code: str | None = Field(
        description="Two-letter lowercase ISO country code of the job market, e.g. 'in', 'us'."
    )
    seniority: Seniority = Field(description="Requested seniority, or 'any' if not stated.")
    work_mode: WorkMode = Field(description="Requested work mode, or 'any' if not stated.")
    currency: str | None = Field(
        description="Three-letter currency code if the user stated or implied one, else null."
    )
    is_clear: bool = Field(
        description=(
            "True only if role and location are specific enough to run a meaningful job search "
            "without guessing between materially different interpretations."
        )
    )
    questions: list[ClarifyingQuestionDraft] = Field(
        description="Zero questions when clear; otherwise one to three targeted questions."
    )
    assumptions: list[str] = Field(
        description=(
            "Interpretations you made that the user did not state explicitly, written as short "
            "sentences. Required when proceeding despite remaining ambiguity."
        )
    )


class SearchPlanDraft(BaseModel):
    primary_title: str = Field(description="The most common job-board title for this role.")
    title_variants: list[str] = Field(
        description=(
            "Two to five alternative titles employers use for the same job. Same occupation and "
            "seniority band only; no adjacent roles."
        )
    )
    location: str | None = Field(
        description="City or region to search, or null to search the whole country."
    )
    max_days_old: int = Field(description="How many days back to search, between 7 and 90.")
    target_postings: int = Field(
        description="How many unique postings to aim for, between 50 and 400."
    )
    rationale: str = Field(description="One or two sentences explaining the plan.")


class StatedSalaryDraft(BaseModel):
    minimum: float | None = Field(description="Lower bound as a plain number, or null.")
    maximum: float | None = Field(description="Upper bound as a plain number, or null.")
    currency: str = Field(description="Three-letter currency code of the stated amount.")
    period: PayPeriod = Field(
        description="Pay period as stated; 'unknown' if the text does not say."
    )


class PostingExtractionDraft(BaseModel):
    posting_id: str = Field(description="The id exactly as given in the input.")
    is_relevant: bool = Field(
        description=(
            "True if the posting is genuinely for the target role (same occupation; any "
            "seniority unless the request specifies one). False for different occupations, "
            "training courses, or aggregator spam."
        )
    )
    seniority: Seniority = Field(
        description="Seniority implied by the title or text; 'any' if it cannot be determined."
    )
    work_mode: WorkMode = Field(
        description="remote, hybrid or onsite if stated; 'any' if not stated."
    )
    skills: list[str] = Field(
        description=(
            "Concrete skills, tools or qualifications explicitly requested in the text, using "
            "canonical names (e.g. 'PostgreSQL', 'Power BI', 'Python'). At most 12. Empty if "
            "none are mentioned. Never infer skills that are not written."
        )
    )
    stated_salary: StatedSalaryDraft | None = Field(
        description=(
            "Pay explicitly written in the description text. Null if the text states no amount."
        )
    )


class BatchExtractionDraft(BaseModel):
    postings: list[PostingExtractionDraft] = Field(
        description="Exactly one entry per input posting, in the same order."
    )


class InsightDraft(BaseModel):
    fact_id: str = Field(description="The id of the single fact this insight is based on.")
    finding: str = Field(
        description=(
            "One sentence a client can act on. Use only numbers that appear in the cited fact."
        )
    )


class BriefDraft(BaseModel):
    summary: str = Field(
        description=(
            "Two or three sentences on the market for this role and location. Use only numbers "
            "that appear in the facts."
        )
    )
    insights: list[InsightDraft] = Field(
        description="Four to seven insights, each grounded in exactly one fact."
    )
    recommended_title: str = Field(
        description="The job title to advertise with, chosen from the observed titles."
    )
    alternative_titles: list[str] = Field(
        description="Up to three other observed titles worth testing in ads."
    )
    lead_skills: list[str] = Field(
        description="Three to six skills from the skill facts to lead the job description with."
    )
    recommendation_rationale: str = Field(
        description="One or two sentences explaining the title and skills recommendation."
    )
    outlook_reason: str = Field(
        description=(
            "One line explaining the given hiring outlook using the provided signals and facts."
        )
    )
