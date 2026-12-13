import logging
from typing import Any

from langgraph.types import interrupt

from talent_scout.agent import prompts
from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.interrupts import PlanReviewPrompt, parse_plan_review
from talent_scout.agent.nodes.common import usage_entry
from talent_scout.agent.schemas import SearchPlanDraft
from talent_scout.agent.state import PlanReview, PlanReviewDecision, ScoutState
from talent_scout.domain.errors import LLMGenerationError
from talent_scout.domain.models import HiringRequest, LocationScope, SearchPlan

logger = logging.getLogger(__name__)

_TASK = "plan_search"
_MAX_VARIANTS = 5
_MIN_DAYS, _MAX_DAYS = 7, 90
_MIN_TARGET = 50


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


class PlanSearchNode:
    def __init__(self, deps: ScoutDependencies) -> None:
        self._llm = deps.reasoning_llm
        self._settings = deps.settings

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        request = state["request"]
        review = state.get("plan_review")
        revising = review is not None and review.decision == PlanReviewDecision.REVISE
        previous = state.get("search_plan") if revising else None
        messages = prompts.plan_messages(
            request,
            default_days=self._settings.default_max_days_old,
            default_target=self._settings.default_target_postings,
            max_target=self._settings.max_target_postings,
            feedback=review.feedback if revising and review else None,
            previous_plan=previous,
        )
        revisions = state.get("plan_revisions", 0) + (1 if revising else 0)
        try:
            result = self._llm.generate(SearchPlanDraft, messages, task=_TASK)
        except LLMGenerationError as error:
            logger.warning("Search planning failed: %s", error)
            return {
                "search_plan": self._default_plan(request),
                "plan_review": None,
                "plan_revisions": revisions,
                "warnings": [
                    f"Search planning model failed; used a default plan ({str(error)[:150]})."
                ],
            }
        return {
            "search_plan": self._to_plan(request, result.value),
            "plan_review": None,
            "plan_revisions": revisions,
            "llm_usage": [usage_entry(_TASK, result.usage)],
        }

    def _to_plan(self, request: HiringRequest, draft: SearchPlanDraft) -> SearchPlan:
        primary = draft.primary_title.strip() or request.role or request.raw_text
        variants = [
            variant.strip()
            for variant in draft.title_variants
            if variant.strip() and variant.strip().lower() != primary.lower()
        ][:_MAX_VARIANTS]
        location = (draft.location or "").strip() or None
        return SearchPlan(
            primary_title=primary,
            title_variants=variants,
            country_code=request.country_code or "",
            location=location,
            location_scope=request.location_scope if location else LocationScope.COUNTRY,
            max_days_old=_clamp(draft.max_days_old, _MIN_DAYS, _MAX_DAYS),
            target_postings=_clamp(
                draft.target_postings, _MIN_TARGET, self._settings.max_target_postings
            ),
            title_only=True,
            rationale=draft.rationale.strip(),
        )

    def _default_plan(self, request: HiringRequest) -> SearchPlan:
        return SearchPlan(
            primary_title=request.role or request.raw_text,
            country_code=request.country_code or "",
            location=request.location,
            location_scope=request.location_scope,
            max_days_old=self._settings.default_max_days_old,
            target_postings=self._settings.default_target_postings,
            rationale="Default plan built from the request because the planner was unavailable.",
        )


class ReviewPlanNode:
    def __init__(self, deps: ScoutDependencies) -> None:
        self._settings = deps.settings

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        can_revise = state.get("plan_revisions", 0) < state["limits"].max_plan_revisions
        prompt = PlanReviewPrompt(plan=plan, can_revise=can_revise)
        response = interrupt(prompt.model_dump(mode="json"))
        review, problem = parse_plan_review(response)
        warnings = [problem] if problem else []
        if review.decision == PlanReviewDecision.REVISE and not can_revise:
            warnings.append("Plan revision limit reached; continued with the current plan.")
            review = PlanReview(decision=PlanReviewDecision.APPROVED, feedback=review.feedback)
        if review.decision == PlanReviewDecision.EDITED:
            plan = self._apply_edits(plan, review)
        return {"plan_review": review, "search_plan": plan, "warnings": warnings}

    def _apply_edits(self, plan: SearchPlan, review: PlanReview) -> SearchPlan:
        edited = review.edits.apply_to(plan)
        return edited.model_copy(
            update={
                "max_days_old": _clamp(edited.max_days_old, 1, 365),
                "target_postings": _clamp(
                    edited.target_postings, 10, self._settings.max_target_postings
                ),
                "location_scope": LocationScope.COUNTRY
                if edited.location is None
                else plan.location_scope,
            }
        )
