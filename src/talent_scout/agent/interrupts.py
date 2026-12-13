from collections.abc import Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, ValidationError

from talent_scout.agent.state import PlanEdits, PlanReview, PlanReviewDecision
from talent_scout.domain.models import ClarifyingQuestion, SearchPlan

_APPROVAL_WORDS = frozenset({"", "approve", "approved", "yes", "y", "ok", "okay", "go", "proceed"})
_NO_ANSWER = "(no answer)"


class InterruptKind(StrEnum):
    CLARIFICATION = "clarification"
    PLAN_REVIEW = "plan_review"


class ClarificationPrompt(BaseModel):
    kind: InterruptKind = InterruptKind.CLARIFICATION
    round_number: int
    max_rounds: int
    request_text: str
    questions: list[ClarifyingQuestion]


class PlanReviewPrompt(BaseModel):
    kind: InterruptKind = InterruptKind.PLAN_REVIEW
    plan: SearchPlan
    can_revise: bool


def parse_clarification_answers(
    response: object, questions: Sequence[ClarifyingQuestion]
) -> dict[str, str]:
    ids = [question.question_id for question in questions]
    answers: dict[str, str] = {}
    if isinstance(response, Mapping):
        source = response.get("answers", response)
        if isinstance(source, Mapping):
            answers = {str(key): str(value) for key, value in source.items() if value is not None}
    elif isinstance(response, list | tuple):
        answers = {qid: str(value) for qid, value in zip(ids, response, strict=False)}
    elif isinstance(response, str) and response.strip():
        answers = dict.fromkeys(ids, response)
    return {qid: answers.get(qid, "").strip() or _NO_ANSWER for qid in ids}


def parse_plan_review(response: object) -> tuple[PlanReview, str | None]:
    if response is None or response is True:
        return PlanReview(decision=PlanReviewDecision.APPROVED), None
    if isinstance(response, str):
        text = response.strip()
        if text.lower() in _APPROVAL_WORDS:
            return PlanReview(decision=PlanReviewDecision.APPROVED), None
        return PlanReview(decision=PlanReviewDecision.REVISE, feedback=text), None
    if not isinstance(response, Mapping):
        return (
            PlanReview(decision=PlanReviewDecision.APPROVED),
            f"Unrecognised plan review response ({type(response).__name__}); plan approved as is.",
        )
    action = str(response.get("action", "approve")).strip().lower()
    feedback = str(response.get("feedback") or "").strip()
    if action in {"revise", "replan"} and feedback:
        return PlanReview(decision=PlanReviewDecision.REVISE, feedback=feedback), None
    if action == "edit":
        try:
            edits = PlanEdits.model_validate(response.get("edits") or {})
        except ValidationError as error:
            return (
                PlanReview(decision=PlanReviewDecision.APPROVED),
                f"Plan edits were invalid ({error.error_count()} errors); plan approved as is.",
            )
        return PlanReview(decision=PlanReviewDecision.EDITED, feedback=feedback, edits=edits), None
    return PlanReview(decision=PlanReviewDecision.APPROVED, feedback=feedback), None
