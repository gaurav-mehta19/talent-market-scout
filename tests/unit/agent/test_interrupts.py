import pytest

from talent_scout.agent.interrupts import parse_clarification_answers, parse_plan_review
from talent_scout.agent.state import PlanEdits, PlanReviewDecision
from talent_scout.domain.models import ClarifyingQuestion, LocationScope, SearchPlan

QUESTIONS = [
    ClarifyingQuestion(question_id="r1q1", question="Which engineer?"),
    ClarifyingQuestion(question_id="r1q2", question="Which city?"),
]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ({"answers": {"r1q1": "Software", "r1q2": "Austin"}}, ["Software", "Austin"]),
        ({"r1q1": "Software"}, ["Software", "(no answer)"]),
        (["Software", "Austin"], ["Software", "Austin"]),
        ("Software engineer in Austin", ["Software engineer in Austin"] * 2),
        (None, ["(no answer)", "(no answer)"]),
        ({"answers": {"r1q1": "  ", "r1q2": None}}, ["(no answer)", "(no answer)"]),
    ],
)
def test_clarification_answers_accept_every_reasonable_shape(
    response: object, expected: list[str]
) -> None:
    answers = parse_clarification_answers(response, QUESTIONS)

    assert [answers["r1q1"], answers["r1q2"]] == expected


@pytest.mark.parametrize("response", [None, True, "", "approve", "Yes", {"action": "approve"}])
def test_approvals(response: object) -> None:
    review, problem = parse_plan_review(response)

    assert review.decision == PlanReviewDecision.APPROVED
    assert problem is None


def test_free_text_requests_a_revision() -> None:
    review, _ = parse_plan_review("Add backend titles")

    assert review.decision == PlanReviewDecision.REVISE
    assert review.feedback == "Add backend titles"


def test_revision_without_feedback_is_an_approval() -> None:
    review, _ = parse_plan_review({"action": "revise", "feedback": " "})

    assert review.decision == PlanReviewDecision.APPROVED


def test_valid_edits_are_parsed() -> None:
    review, problem = parse_plan_review(
        {"action": "edit", "edits": {"max_days_old": 14, "search_nationwide": True}}
    )

    assert review.decision == PlanReviewDecision.EDITED
    assert review.edits.max_days_old == 14
    assert problem is None


def test_invalid_edits_fall_back_to_approval_with_a_warning() -> None:
    review, problem = parse_plan_review({"action": "edit", "edits": {"max_days_old": 0}})

    assert review.decision == PlanReviewDecision.APPROVED
    assert problem is not None and "invalid" in problem


def test_unrecognised_responses_are_approved_with_a_warning() -> None:
    review, problem = parse_plan_review(42)

    assert review.decision == PlanReviewDecision.APPROVED
    assert problem is not None and "int" in problem


def test_plan_edits_apply_on_top_of_the_plan() -> None:
    plan = SearchPlan(
        primary_title="Data Analyst",
        country_code="in",
        location="Pune",
        location_scope=LocationScope.CITY,
    )

    nationwide = PlanEdits(search_nationwide=True, location="Mumbai").apply_to(plan)
    moved = PlanEdits(location="Mumbai", title_variants=["BI Analyst"]).apply_to(plan)

    assert nationwide.location is None
    assert moved.location == "Mumbai"
    assert moved.title_variants == ["BI Analyst"]
    assert moved.primary_title == "Data Analyst"
