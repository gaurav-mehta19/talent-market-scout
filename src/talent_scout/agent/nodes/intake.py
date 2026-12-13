import logging
from typing import Any

from langgraph.types import interrupt

from talent_scout.agent import prompts
from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.interrupts import ClarificationPrompt, parse_clarification_answers
from talent_scout.agent.node_names import HaltReason
from talent_scout.agent.nodes.common import usage_entry
from talent_scout.agent.schemas import RequestAssessmentDraft
from talent_scout.agent.state import ScoutState
from talent_scout.domain.errors import LLMGenerationError
from talent_scout.domain.models import (
    ClarificationExchange,
    ClarifyingQuestion,
    HiringRequest,
    LocationScope,
    UserPreferences,
)

logger = logging.getLogger(__name__)

_MAX_QUESTIONS = 3
_TASK = "assess_request"


class AssessRequestNode:
    def __init__(self, deps: ScoutDependencies) -> None:
        self._llm = deps.reasoning_llm
        self._markets = deps.markets

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        request = state["request"]
        limits = state["limits"]
        preferences = state.get("preferences") or UserPreferences()
        round_used = state.get("clarification_round", 0)
        final_round = round_used >= limits.max_clarification_rounds
        messages = prompts.assessment_messages(
            request.raw_text,
            state.get("clarifications", []),
            preferences,
            markets_description=self._markets.describe(),
            round_number=round_used,
            max_rounds=limits.max_clarification_rounds,
            final_round=final_round,
        )
        try:
            result = self._llm.generate(RequestAssessmentDraft, messages, task=_TASK)
        except LLMGenerationError as error:
            logger.warning("Request assessment failed: %s", error)
            return self._literal_reading(request, preferences, str(error))
        draft = result.value
        updated, assumptions = self._apply(request, draft, preferences)
        supported = self._markets.is_supported(updated.country_code)
        usage = [usage_entry(_TASK, result.usage)]
        needs_answers = not draft.is_clear or not updated.role or not supported
        if needs_answers and not final_round:
            return {
                "request": updated,
                "request_is_clear": False,
                "pending_questions": self._questions(draft, updated, supported, round_used + 1),
                "llm_usage": usage,
            }
        return self._proceed(updated, assumptions, supported, usage)

    def _proceed(
        self,
        request: HiringRequest,
        assumptions: list[str],
        supported: bool,
        usage: list[Any],
    ) -> dict[str, Any]:
        warnings: list[str] = []
        if not request.role:
            request = request.model_copy(update={"role": request.raw_text.strip()})
            assumptions.append(f"Treated the whole request '{request.raw_text}' as the role.")
        if not supported:
            warnings.append(
                f"The job market '{request.country_code or 'unknown'}' is not covered by Adzuna, "
                "so no postings could be fetched."
            )
        return {
            "request": request,
            "request_is_clear": True,
            "pending_questions": [],
            "assumptions": assumptions,
            "warnings": warnings,
            "halt_reason": None if supported else HaltReason.UNSUPPORTED_MARKET,
            "llm_usage": usage,
        }

    @staticmethod
    def _apply(
        request: HiringRequest, draft: RequestAssessmentDraft, preferences: UserPreferences
    ) -> tuple[HiringRequest, list[str]]:
        assumptions = [text.strip() for text in draft.assumptions if text.strip()]
        country = (draft.country_code or "").strip().lower() or None
        if country is None and preferences.country_code:
            country = preferences.country_code
            assumptions.append(f"Used your saved job market ({country.upper()}).")
        currency = (draft.currency or "").strip().upper() or None
        if currency is None and preferences.currency:
            currency = preferences.currency
            assumptions.append(f"Pay is also converted to your saved currency ({currency}).")
        location = (draft.location or "").strip() or None
        updated = request.model_copy(
            update={
                "role": (draft.role or "").strip() or None,
                "location": location,
                "location_scope": LocationScope.COUNTRY
                if location is None
                else draft.location_scope,
                "country_code": country,
                "seniority": draft.seniority,
                "work_mode": draft.work_mode,
                "currency": currency,
            }
        )
        return updated, assumptions

    def _questions(
        self,
        draft: RequestAssessmentDraft,
        request: HiringRequest,
        supported: bool,
        round_number: int,
    ) -> list[ClarifyingQuestion]:
        drafted = [
            ClarifyingQuestion(
                question_id=f"r{round_number}q{index + 1}",
                question=item.question.strip(),
                options=[option.strip() for option in item.options if option.strip()][:4],
                reason=item.reason.strip(),
            )
            for index, item in enumerate(draft.questions[:_MAX_QUESTIONS])
            if item.question.strip()
        ]
        if drafted:
            return drafted
        fallback: list[ClarifyingQuestion] = []
        if not request.role:
            fallback.append(
                ClarifyingQuestion(
                    question_id=f"r{round_number}q{len(fallback) + 1}",
                    question="Which role are you hiring for? Please give a specific job title.",
                    reason="No specific role was given.",
                )
            )
        if not supported:
            fallback.append(
                ClarifyingQuestion(
                    question_id=f"r{round_number}q{len(fallback) + 1}",
                    question="Which country's job market should I search?",
                    options=["India", "United States", "United Kingdom", "Germany"],
                    reason=f"Supported markets: {self._markets.describe()}.",
                )
            )
        return fallback or [
            ClarifyingQuestion(
                question_id=f"r{round_number}q1",
                question="Could you give a more specific role and location?",
                reason="The request is too broad to search reliably.",
            )
        ]

    def _literal_reading(
        self, request: HiringRequest, preferences: UserPreferences, error: str
    ) -> dict[str, Any]:
        role, _, location = request.raw_text.partition(",")
        country = preferences.country_code
        updated = request.model_copy(
            update={
                "role": role.strip() or None,
                "location": location.strip() or None,
                "country_code": country,
                "currency": preferences.currency,
            }
        )
        supported = self._markets.is_supported(country)
        result = self._proceed(
            updated,
            [
                "The request was read literally as 'role, location' because the model was "
                "unavailable."
            ],
            supported,
            [],
        )
        result["warnings"] = [*result["warnings"], f"Request assessment failed: {error[:200]}"]
        return result


class AskClarificationNode:
    def __call__(self, state: ScoutState) -> dict[str, Any]:
        questions = state.get("pending_questions") or []
        round_number = state.get("clarification_round", 0) + 1
        if not questions:
            return {"clarification_round": round_number}
        prompt = ClarificationPrompt(
            round_number=round_number,
            max_rounds=state["limits"].max_clarification_rounds,
            request_text=state["request"].raw_text,
            questions=questions,
        )
        response = interrupt(prompt.model_dump(mode="json"))
        answers = parse_clarification_answers(response, questions)
        return {
            "clarifications": [
                ClarificationExchange(
                    round_number=round_number,
                    question_id=question.question_id,
                    question=question.question,
                    answer=answers[question.question_id],
                )
                for question in questions
            ],
            "clarification_round": round_number,
            "pending_questions": [],
        }
