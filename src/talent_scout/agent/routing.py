from langchain_core.messages import AIMessage
from langgraph.types import Send

from talent_scout.agent.node_names import Node, SearchMode
from talent_scout.agent.state import BatchTask, PlanReviewDecision, ScoutState
from talent_scout.domain.services.batching import chunk


def route_after_assessment(state: ScoutState) -> Node:
    limits = state["limits"]
    rounds_left = state.get("clarification_round", 0) < limits.max_clarification_rounds
    if not state.get("request_is_clear", False) and rounds_left:
        return Node.ASK_CLARIFICATION
    if state.get("halt_reason"):
        return Node.PREPARE_ANALYSIS
    return Node.PLAN_SEARCH


def route_after_plan(state: ScoutState) -> Node:
    options = state.get("options")
    if options is None or options.require_plan_approval:
        return Node.REVIEW_PLAN
    return Node.SEARCH_AGENT


def route_after_review(state: ScoutState) -> Node:
    review = state.get("plan_review")
    if review is not None and review.decision == PlanReviewDecision.REVISE:
        return Node.PLAN_SEARCH
    return Node.SEARCH_AGENT


def route_after_search_agent(state: ScoutState) -> Node:
    if state.get("search_mode") == SearchMode.PLANNED:
        return Node.EXECUTE_SEARCHES
    messages = state.get("search_messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return Node.EXECUTE_SEARCHES
    return Node.COLLECT_POSTINGS


def route_after_execute(state: ScoutState) -> Node:
    if state.get("search_mode") == SearchMode.PLANNED:
        return Node.COLLECT_POSTINGS
    if any(outcome.fatal for outcome in state.get("search_outcomes", [])):
        return Node.COLLECT_POSTINGS
    if state.get("search_turns", 0) >= state["limits"].max_search_turns:
        return Node.COLLECT_POSTINGS
    return Node.SEARCH_AGENT


def route_after_collect(state: ScoutState) -> Node:
    limits = state["limits"]
    if state.get("halt_reason"):
        return Node.PREPARE_ANALYSIS
    if state.get("title_relevant_count", 0) >= limits.min_relevant_postings:
        return Node.PREPARE_ANALYSIS
    if state.get("fetch_attempt", 0) < limits.max_broaden_retries:
        return Node.BROADEN_SEARCH
    return Node.PREPARE_ANALYSIS


def dispatch_batches(state: ScoutState) -> list[Send] | Node:
    postings = state.get("analysis_postings") or []
    plan = state.get("approved_plan") or state.get("search_plan")
    if not postings or plan is None:
        return Node.AGGREGATE_MARKET
    batches = chunk(postings, state["limits"].analysis_batch_size)
    return [
        Send(
            Node.ANALYSE_BATCH,
            BatchTask(
                batch_index=index,
                postings=batch,
                request=state["request"],
                search_plan=plan,
            ),
        )
        for index, batch in enumerate(batches)
    ]
