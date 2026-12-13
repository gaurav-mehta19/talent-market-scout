import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from itertools import count
from typing import Any, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from talent_scout.agent.schemas import (
    BatchExtractionDraft,
    BriefDraft,
    ClarifyingQuestionDraft,
    InsightDraft,
    PostingExtractionDraft,
    RequestAssessmentDraft,
    SearchPlanDraft,
)
from talent_scout.domain.errors import FxRateUnavailableError, LLMGenerationError
from talent_scout.domain.models import (
    JobPosting,
    LocationScope,
    PayPeriod,
    PostedSalary,
    SearchPage,
    SearchQuery,
    Seniority,
    WorkMode,
)
from talent_scout.infrastructure.fx.provider import FxQuote
from talent_scout.infrastructure.llm.contracts import StructuredResult, TokenUsage, ToolCallResult

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
FAKE_MODEL = "fake-model"

Responder = Callable[[Sequence[BaseMessage]], BaseModel]
ToolResponder = Callable[[Sequence[BaseMessage]], AIMessage]


def in_order(*values: BaseModel | Exception) -> Responder:
    queue = list(values)

    def respond(_: Sequence[BaseMessage]) -> BaseModel:
        value = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(value, Exception):
            raise value
        return value

    return respond


class ScriptedLLM:
    def __init__(
        self,
        responders: Mapping[type[BaseModel], Responder] | None = None,
        tool_responder: ToolResponder | None = None,
    ) -> None:
        self._responders = dict(responders or {})
        self._tool_responder = tool_responder
        self.tasks: list[str] = []
        self.prompts: dict[str, list[Sequence[BaseMessage]]] = {}

    def generate[T: BaseModel](
        self, schema: type[T], messages: Sequence[BaseMessage], *, task: str
    ) -> StructuredResult[T]:
        self._record(task, messages)
        responder = self._responders.get(schema)
        if responder is None:
            raise LLMGenerationError(f"No scripted response for {schema.__name__}")
        value = responder(messages)
        if not isinstance(value, schema):
            raise TypeError(f"Scripted {type(value).__name__} does not match {schema.__name__}")
        return StructuredResult(
            value=cast(T, value), model=FAKE_MODEL, usage=TokenUsage(FAKE_MODEL, 120, 40)
        )

    def call_tools(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, task: str
    ) -> ToolCallResult:
        self._record(task, messages)
        if self._tool_responder is None:
            raise LLMGenerationError("No scripted tool responses")
        return ToolCallResult(
            message=self._tool_responder(messages),
            model=FAKE_MODEL,
            usage=TokenUsage(FAKE_MODEL, 200, 30),
        )

    def _record(self, task: str, messages: Sequence[BaseMessage]) -> None:
        self.tasks.append(task)
        self.prompts.setdefault(task, []).append(list(messages))


def assessment(
    role: str | None,
    location: str | None,
    country: str | None,
    *,
    clear: bool = True,
    questions: Sequence[ClarifyingQuestionDraft] = (),
    scope: LocationScope = LocationScope.CITY,
    currency: str | None = None,
    seniority: Seniority = Seniority.ANY,
    assumptions: Sequence[str] = (),
) -> RequestAssessmentDraft:
    return RequestAssessmentDraft(
        role=role,
        location=location,
        location_scope=scope,
        country_code=country,
        seniority=seniority,
        work_mode=WorkMode.ANY,
        currency=currency,
        is_clear=clear,
        questions=list(questions),
        assumptions=list(assumptions),
    )


def question(text: str, *options: str) -> ClarifyingQuestionDraft:
    return ClarifyingQuestionDraft(question=text, options=list(options), reason="ambiguous")


def plan_draft(
    primary: str,
    variants: Sequence[str] = (),
    location: str | None = None,
    *,
    days: int = 30,
    target: int = 150,
) -> SearchPlanDraft:
    return SearchPlanDraft(
        primary_title=primary,
        title_variants=list(variants),
        location=location,
        max_days_old=days,
        target_postings=target,
        rationale="Search the main title and its common variants.",
    )


def _human_text(messages: Sequence[BaseMessage]) -> str:
    human = [message for message in messages if isinstance(message, HumanMessage)]
    return str(human[-1].content) if human else ""


def plan_in_prompt(messages: Sequence[BaseMessage]) -> dict[str, Any]:
    text = _human_text(messages).split("Plan:\n", 1)[1].split("\n\nUnique postings", 1)[0]
    return cast(dict[str, Any], json.loads(text))


def search_agent(pages: int = 4) -> ToolResponder:
    ids = count(1)

    def respond(messages: Sequence[BaseMessage]) -> AIMessage:
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Enough postings collected.")
        plan = plan_in_prompt(messages)
        calls = [
            {
                "name": "search_jobs",
                "args": {
                    "query": title,
                    "country_code": plan["country_code"],
                    "location": plan["location"],
                    "distance_km": plan["distance_km"],
                    "max_days_old": plan["max_days_old"],
                    "pages": pages,
                    "title_only": plan["title_only"],
                },
                "id": f"call_{next(ids)}",
                "type": "tool_call",
            }
            for title in plan["titles"]
        ]
        return AIMessage(content="", tool_calls=calls)

    return respond


SKILL_SETS = (
    ["SQL", "Python", "Power BI"],
    ["sql", "Excel", "Postgres", "PostgreSQL"],
    ["SQL", "Tableau", "Data Visualisation"],
)


def posting_rows(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    block = _human_text(messages).split("one JSON object per line:\n", 1)[1]
    return [json.loads(line) for line in block.splitlines() if line.strip()]


def batch_extractor(irrelevant_marker: str = "Course") -> Responder:
    def respond(messages: Sequence[BaseMessage]) -> BaseModel:
        rows = posting_rows(messages)
        return BatchExtractionDraft(
            postings=[
                PostingExtractionDraft(
                    posting_id=row["id"],
                    is_relevant=irrelevant_marker not in row["title"],
                    seniority=Seniority.SENIOR if "Senior" in row["title"] else Seniority.ANY,
                    work_mode=WorkMode.HYBRID if "Hybrid" in row["title"] else WorkMode.ANY,
                    skills=SKILL_SETS[index % len(SKILL_SETS)],
                    stated_salary=None,
                )
                for index, row in enumerate(rows)
            ]
        )

    return respond


_FACT_LINE = re.compile(r"^\[([^\]]+)\] \([^)]*\) (.+)$", re.MULTILINE)


def brief_writer(title: str, *, fabricated_finding: str | None = None) -> Responder:
    def respond(messages: Sequence[BaseMessage]) -> BaseModel:
        facts = _FACT_LINE.findall(_human_text(messages))
        insights = [InsightDraft(fact_id=fact_id, finding=text) for fact_id, text in facts[:6]]
        if fabricated_finding and insights:
            insights[0] = InsightDraft(fact_id=insights[0].fact_id, finding=fabricated_finding)
        return BriefDraft(
            summary=facts[0][1] if facts else "No data.",
            insights=insights,
            recommended_title=title,
            alternative_titles=[],
            lead_skills=["SQL", "Python", "Underwater Basket Weaving"],
            recommendation_rationale="Lead with the most requested skills.",
            outlook_reason="Signals point to steady demand from many employers.",
        )

    return respond


TITLE_SUFFIXES = ("", " - SQL", " (Hybrid)", " II", " - Reporting", " - Finance", " - Operations")
AREA_SUFFIXES = ("", " Central", " North", " South")


def make_posting(
    posting_id: str,
    title: str = "Data Analyst",
    *,
    company: str | None = "Acme",
    location: str | None = "Bangalore",
    age_days: float = 1,
    salary: PostedSalary | None = None,
    description: str = "",
    query: str = "",
) -> JobPosting:
    return JobPosting(
        posting_id=posting_id,
        source="fake",
        title=title,
        company=company,
        location=location,
        description=description,
        created_at=NOW - timedelta(days=age_days),
        url=f"https://jobs.example.com/{posting_id}",
        salary=salary,
        matched_query=query,
    )


def inr(minimum: float, maximum: float, *, estimate: bool = False) -> PostedSalary:
    return PostedSalary(minimum=minimum, maximum=maximum, currency="INR", is_estimate=estimate)


def inventory(
    title: str,
    size: int,
    *,
    location: str | None,
    currency: str = "INR",
    base_salary: float = 600_000,
    companies: int = 40,
    prefix: str | None = None,
) -> list[JobPosting]:
    key = prefix or re.sub(r"\W+", "-", f"{title}-{location}".lower())
    postings: list[JobPosting] = []
    for index in range(size):
        salary = None
        if index % 3 == 0:
            low = base_salary + index * 2_000
            salary = PostedSalary(
                minimum=low,
                maximum=low * 1.4,
                currency=currency,
                period=PayPeriod.UNKNOWN,
                is_estimate=index % 10 == 9,
            )
        if index % 10 == 9 and salary is None:
            salary = PostedSalary(
                minimum=base_salary, maximum=base_salary * 1.2, currency=currency, is_estimate=True
            )
        seniority = "Senior " if index % 5 == 0 else ""
        postings.append(
            make_posting(
                f"fake:{key}:{index}",
                f"{seniority}{title}{TITLE_SUFFIXES[index % len(TITLE_SUFFIXES)]}",
                company=f"Employer {index % companies}",
                location=f"{location or 'Remote'}{AREA_SUFFIXES[index % len(AREA_SUFFIXES)]}",
                age_days=index % 30,
                salary=salary,
                query=title,
            )
        )
    return postings


Catalogue = Callable[[SearchQuery], Sequence[JobPosting]]


class FakeJobBoard:
    def __init__(self, catalogue: Catalogue, *, error: Exception | None = None) -> None:
        self._catalogue = catalogue
        self._error = error
        self.queries: list[SearchQuery] = []

    @property
    def source_name(self) -> str:
        return "fake"

    def search(self, query: SearchQuery) -> SearchPage:
        self.queries.append(query)
        if self._error is not None:
            raise self._error
        pool = list(self._catalogue(query))
        start = (query.page - 1) * query.results_per_page
        return SearchPage(
            postings=pool[start : start + query.results_per_page], total_available=len(pool)
        )


class FixedFxProvider:
    def __init__(self, rate: float = 0.012, *, fail: bool = False) -> None:
        self._rate = rate
        self._fail = fail
        self.calls: list[tuple[str, str]] = []

    def quote(self, base: str, target: str) -> FxQuote:
        self.calls.append((base, target))
        if self._fail:
            raise FxRateUnavailableError(f"Exchange rate {base}->{target} unavailable (test)")
        return FxQuote(
            base=base, target=target, rate=self._rate, rate_date="2026-11-30", source="Test rates"
        )
