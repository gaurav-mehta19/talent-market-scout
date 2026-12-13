from collections.abc import Callable, Mapping
from typing import Any

from talent_scout.agent.node_names import Node

ProgressFormatter = Callable[[Mapping[str, Any]], str]


def _assessed(update: Mapping[str, Any]) -> str:
    if update.get("request_is_clear"):
        request = update.get("request")
        role = getattr(request, "role", None) or "the role"
        where = getattr(request, "display_location", "")
        return f"Request is clear: {role} in {where}."
    questions = update.get("pending_questions") or []
    return f"Request needs clarification ({len(questions)} question(s))."


def _planned(update: Mapping[str, Any]) -> str:
    plan = update.get("search_plan")
    if plan is None:
        return "Drafted the search plan."
    titles = ", ".join(plan.all_titles)
    return f"Planned searches for {titles} in {plan.display_location}."


def _executed(update: Mapping[str, Any]) -> str:
    outcomes = update.get("search_outcomes") or []
    returned = sum(outcome.record.postings_returned for outcome in outcomes)
    failed = sum(1 for outcome in outcomes if outcome.record.error)
    suffix = f", {failed} failed" if failed else ""
    return f"Ran {len(outcomes)} search(es) returning {returned} postings{suffix}."


def _collected(update: Mapping[str, Any]) -> str:
    postings = update.get("postings") or []
    return (
        f"{len(postings)} unique postings so far "
        f"({update.get('title_relevant_count', 0)} match the target titles)."
    )


def _broadened(update: Mapping[str, Any]) -> str:
    steps = update.get("broaden_steps") or []
    return steps[-1] if steps else "Broadened the search."


def _prepared(update: Mapping[str, Any]) -> str:
    postings = update.get("analysis_postings") or []
    return f"Sending {len(postings)} postings for analysis."


def _batch(update: Mapping[str, Any]) -> str:
    outcomes = update.get("batch_outcomes") or []
    if not outcomes:
        return "Analysed a batch."
    outcome = outcomes[0]
    status = "done" if outcome.succeeded else "failed"
    return (
        f"Analysis batch {outcome.batch_index + 1} ({len(outcome.posting_ids)} postings) {status}."
    )


def _aggregated(update: Mapping[str, Any]) -> str:
    stats = update.get("market_stats")
    outlook = update.get("outlook")
    if stats is None:
        return "Computed market statistics."
    rating = getattr(outlook, "rating", "n/a")
    return (
        f"Computed statistics from {stats.demand.relevant_postings} relevant postings; "
        f"outlook {rating}."
    )


_FORMATTERS: dict[str, ProgressFormatter] = {
    Node.LOAD_PREFERENCES: lambda update: "Loaded saved preferences.",
    Node.ASSESS_REQUEST: _assessed,
    Node.ASK_CLARIFICATION: lambda update: "Received clarification answers.",
    Node.PLAN_SEARCH: _planned,
    Node.REVIEW_PLAN: lambda update: "Search plan reviewed.",
    Node.SEARCH_AGENT: lambda update: "Search agent chose its next queries.",
    Node.EXECUTE_SEARCHES: _executed,
    Node.COLLECT_POSTINGS: _collected,
    Node.BROADEN_SEARCH: _broadened,
    Node.PREPARE_ANALYSIS: _prepared,
    Node.ANALYSE_BATCH: _batch,
    Node.AGGREGATE_MARKET: _aggregated,
    Node.WRITE_BRIEF: lambda update: "Wrote the market brief.",
    Node.REMEMBER_PREFERENCES: lambda update: "Saved preferences for next time.",
}


def describe_progress(node: str, update: Mapping[str, Any] | None) -> str:
    formatter = _FORMATTERS.get(node)
    if formatter is None:
        return f"Finished step {node}."
    return formatter(update or {})
