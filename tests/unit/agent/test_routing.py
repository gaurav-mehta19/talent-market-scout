from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Send

from talent_scout.agent import routing
from talent_scout.agent.node_names import HaltReason, Node, SearchMode
from talent_scout.agent.state import PlanReview, PlanReviewDecision, RunLimits, RunOptions
from talent_scout.domain.models import HiringRequest, SearchOutcome, SearchPlan, SearchRecord
from tests.fakes import make_posting

LIMITS = RunLimits(
    max_clarification_rounds=2,
    max_plan_revisions=2,
    max_search_turns=3,
    max_tool_calls_per_turn=6,
    max_broaden_retries=2,
    min_relevant_postings=25,
    max_analysed_postings=400,
    analysis_batch_size=50,
)
PLAN = SearchPlan(primary_title="Data Analyst", country_code="in")


def state(**values: Any) -> Any:
    return {"limits": LIMITS, **values}


def outcome(*, fatal: bool = False) -> SearchOutcome:
    record = SearchRecord(
        attempt=0, keywords="x", country_code="in", max_days_old=30, pages_requested=1
    )
    return SearchOutcome(record=record, fatal=fatal)


def test_assessment_routes_to_questions_plan_or_halt() -> None:
    assert routing.route_after_assessment(state(request_is_clear=False)) == Node.ASK_CLARIFICATION
    assert (
        routing.route_after_assessment(state(request_is_clear=False, clarification_round=2))
        == Node.PLAN_SEARCH
    )
    assert routing.route_after_assessment(state(request_is_clear=True)) == Node.PLAN_SEARCH
    assert (
        routing.route_after_assessment(
            state(request_is_clear=True, halt_reason=HaltReason.UNSUPPORTED_MARKET)
        )
        == Node.PREPARE_ANALYSIS
    )


def test_plan_review_is_optional() -> None:
    approval = RunOptions(require_plan_approval=True)
    no_approval = RunOptions(require_plan_approval=False)

    assert routing.route_after_plan(state(options=approval)) == Node.REVIEW_PLAN
    assert routing.route_after_plan(state(options=no_approval)) == Node.SEARCH_AGENT


def test_revision_loops_back_to_planning() -> None:
    revise = PlanReview(decision=PlanReviewDecision.REVISE, feedback="more titles")
    approve = PlanReview(decision=PlanReviewDecision.APPROVED)

    assert routing.route_after_review(state(plan_review=revise)) == Node.PLAN_SEARCH
    assert routing.route_after_review(state(plan_review=approve)) == Node.SEARCH_AGENT


def test_search_agent_loop_runs_tools_until_done() -> None:
    calling = AIMessage(
        content="", tool_calls=[{"name": "search_jobs", "args": {}, "id": "1", "type": "tool_call"}]
    )
    done = AIMessage(content="done")

    assert routing.route_after_search_agent(state(search_messages=[calling])) == (
        Node.EXECUTE_SEARCHES
    )
    assert routing.route_after_search_agent(state(search_messages=[done])) == Node.COLLECT_POSTINGS
    assert routing.route_after_search_agent(state(search_mode=SearchMode.PLANNED)) == (
        Node.EXECUTE_SEARCHES
    )


def test_execution_returns_to_the_agent_until_a_stop_condition() -> None:
    assert routing.route_after_execute(state(search_turns=1)) == Node.SEARCH_AGENT
    assert routing.route_after_execute(state(search_turns=3)) == Node.COLLECT_POSTINGS
    assert routing.route_after_execute(
        state(search_turns=1, search_outcomes=[outcome(fatal=True)])
    ) == (Node.COLLECT_POSTINGS)
    assert routing.route_after_execute(state(search_mode=SearchMode.PLANNED)) == (
        Node.COLLECT_POSTINGS
    )


def test_collection_broadens_at_most_twice() -> None:
    assert routing.route_after_collect(state(title_relevant_count=30)) == Node.PREPARE_ANALYSIS
    assert routing.route_after_collect(state(title_relevant_count=3, fetch_attempt=0)) == (
        Node.BROADEN_SEARCH
    )
    assert routing.route_after_collect(state(title_relevant_count=3, fetch_attempt=1)) == (
        Node.BROADEN_SEARCH
    )
    assert routing.route_after_collect(state(title_relevant_count=3, fetch_attempt=2)) == (
        Node.PREPARE_ANALYSIS
    )
    assert (
        routing.route_after_collect(
            state(title_relevant_count=0, halt_reason=HaltReason.JOB_SOURCE_AUTH)
        )
        == Node.PREPARE_ANALYSIS
    )


def test_batches_fan_out_with_send() -> None:
    postings = [make_posting(f"p{i}") for i in range(120)]
    request = HiringRequest(raw_text="Data Analyst, Pune")

    sends = routing.dispatch_batches(
        state(analysis_postings=postings, request=request, approved_plan=PLAN)
    )

    assert isinstance(sends, list)
    assert all(isinstance(send, Send) and send.node == Node.ANALYSE_BATCH for send in sends)
    assert [len(send.arg["postings"]) for send in sends] == [50, 50, 20]
    assert [send.arg["batch_index"] for send in sends] == [0, 1, 2]


def test_no_postings_skip_straight_to_aggregation() -> None:
    assert routing.dispatch_batches(state(analysis_postings=[], search_plan=PLAN)) == (
        Node.AGGREGATE_MARKET
    )
