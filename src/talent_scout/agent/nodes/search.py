import logging
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from talent_scout.agent import prompts
from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.node_names import HaltReason, SearchMode
from talent_scout.agent.nodes.common import usage_entry
from talent_scout.agent.search_executor import SearchSpec
from talent_scout.agent.state import ScoutState
from talent_scout.domain.errors import LLMGenerationError
from talent_scout.domain.models import SearchOutcome, SearchPlan
from talent_scout.domain.services.broadening import SearchBroadener
from talent_scout.domain.services.dedupe import deduplicate_postings
from talent_scout.domain.services.relevance import TitleRelevanceMatcher

logger = logging.getLogger(__name__)

_TASK = "search_agent"
_SEARCH_CONCURRENCY = 3
_SKIPPED_CALL = "Skipped: the per-turn call limit was reached. Request it next turn if needed."


def _unique_count(outcomes: list[SearchOutcome]) -> int:
    return len(deduplicate_postings(p for outcome in outcomes for p in outcome.postings))


class SearchAgentNode:
    def __init__(self, deps: ScoutDependencies) -> None:
        self._llm = deps.reasoning_llm
        self._tool = deps.search_tool

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        turns = state.get("search_turns", 0)
        attempt = state.get("fetch_attempt", 0)
        messages: list[BaseMessage] = list(state.get("search_messages") or [])
        if not messages:
            broaden_steps = state.get("broaden_steps") or []
            messages = list(
                prompts.search_messages(
                    plan,
                    attempt=attempt,
                    previous_searches=[o.record for o in state.get("search_outcomes", [])],
                    unique_postings=_unique_count(state.get("search_outcomes", [])),
                    max_calls=state["limits"].max_tool_calls_per_turn,
                    broaden_note=broaden_steps[-1] if attempt and broaden_steps else None,
                )
            )
        update: dict[str, Any] = {"search_turns": turns + 1}
        if turns == 0:
            update["approved_plan"] = state.get("approved_plan") or plan
        try:
            result = self._llm.call_tools(messages, [self._tool], task=_TASK)
        except LLMGenerationError as error:
            logger.warning("Search agent failed: %s", error)
            if turns == 0:
                update["search_mode"] = SearchMode.PLANNED
            update["warnings"] = [
                f"Search agent unavailable; ran the plan's searches directly ({str(error)[:150]})."
            ]
            return update
        update["search_messages"] = [*messages, result.message]
        update["llm_usage"] = [usage_entry(_TASK, result.usage)]
        if not result.message.tool_calls and turns == 0:
            update["search_mode"] = SearchMode.PLANNED
            update["warnings"] = [
                "The search agent made no tool calls; ran the plan's searches directly."
            ]
        return update


class ExecuteSearchesNode:
    def __init__(self, deps: ScoutDependencies) -> None:
        self._tool = deps.search_tool
        self._executor = deps.search_executor

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        if state.get("search_mode") == SearchMode.PLANNED:
            return self._run_plan(state)
        return self._run_tool_calls(state)

    def _run_tool_calls(self, state: ScoutState) -> dict[str, Any]:
        messages = list(state.get("search_messages") or [])
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return {}
        attempt = state.get("fetch_attempt", 0)
        limit = state["limits"].max_tool_calls_per_turn
        executable, skipped = last.tool_calls[:limit], last.tool_calls[limit:]
        results = self._tool.batch(
            list(executable),
            config={"max_concurrency": _SEARCH_CONCURRENCY},
            return_exceptions=True,
        )
        outcomes: list[SearchOutcome] = []
        replies: list[ToolMessage] = []
        for call, result in zip(executable, results, strict=True):
            if isinstance(result, ToolMessage):
                if isinstance(result.artifact, SearchOutcome):
                    record = result.artifact.record.model_copy(update={"attempt": attempt})
                    outcomes.append(result.artifact.model_copy(update={"record": record}))
                replies.append(
                    ToolMessage(
                        content=result.content,
                        tool_call_id=call["id"] or "",
                        name=call["name"],
                        status=result.status,
                    )
                )
                continue
            logger.warning("Tool call %s failed: %s", call["name"], result)
            replies.append(
                ToolMessage(
                    content=f"Error: {type(result).__name__}: {str(result)[:200]}",
                    tool_call_id=call["id"] or "",
                    name=call["name"],
                    status="error",
                )
            )
        replies.extend(
            ToolMessage(
                content=_SKIPPED_CALL,
                tool_call_id=call["id"] or "",
                name=call["name"],
                status="error",
            )
            for call in skipped
        )
        if replies:
            collected = _unique_count([*state.get("search_outcomes", []), *outcomes])
            progress = (
                f"\nProgress: {collected} unique postings collected so far "
                f"(target {state['search_plan'].target_postings})."
            )
            last_reply = replies[-1]
            replies[-1] = last_reply.model_copy(
                update={"content": f"{last_reply.content}{progress}"}
            )
        return {"search_messages": [*messages, *replies], "search_outcomes": outcomes}

    def _run_plan(self, state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        attempt = state.get("fetch_attempt", 0)
        already_run = {
            (o.record.keywords.lower(), o.record.location, o.record.max_days_old)
            for o in state.get("search_outcomes", [])
            if o.record.attempt == attempt
        }
        specs = [
            spec
            for spec in self._planned_specs(plan)
            if (spec.keywords.lower(), spec.location, spec.max_days_old) not in already_run
        ]
        with ThreadPoolExecutor(max_workers=_SEARCH_CONCURRENCY) as pool:
            outcomes = list(
                pool.map(
                    lambda spec: self._executor.execute(spec, attempt=attempt, origin="planned"),
                    specs,
                )
            )
        return {"search_outcomes": outcomes}

    def _planned_specs(self, plan: SearchPlan) -> list[SearchSpec]:
        titles = plan.all_titles
        per_page = self._executor.results_per_page
        pages = max(
            1,
            min(
                self._executor.max_pages, math.ceil(plan.target_postings / (len(titles) * per_page))
            ),
        )
        return [
            SearchSpec(
                keywords=title,
                country_code=plan.country_code,
                location=plan.location,
                distance_km=plan.distance_km,
                max_days_old=plan.max_days_old,
                pages=pages,
                title_only=plan.title_only,
            )
            for title in titles
        ]


class CollectPostingsNode:
    def __call__(self, state: ScoutState) -> dict[str, Any]:
        outcomes = state.get("search_outcomes", [])
        attempt = state.get("fetch_attempt", 0)
        all_postings = [posting for outcome in outcomes for posting in outcome.postings]
        unique = deduplicate_postings(all_postings)
        plan = state.get("approved_plan") or state["search_plan"]
        relevant = len(TitleRelevanceMatcher(plan.all_titles).filter(unique))
        warnings: list[str] = []
        halt = state.get("halt_reason")
        if any(outcome.fatal for outcome in outcomes):
            halt = HaltReason.JOB_SOURCE_AUTH
            warnings.append("Adzuna rejected the API credentials, so no further searches were run.")
        failed = [o.record for o in outcomes if o.record.error and o.record.attempt == attempt]
        if failed:
            warnings.append(
                f"{len(failed)} search call(s) failed in attempt {attempt + 1}; "
                f"first error: {failed[0].error}"
            )
        if not outcomes and halt is None:
            warnings.append(f"No searches were executed in attempt {attempt + 1}.")
        return {
            "postings": unique,
            "postings_fetched": len(all_postings),
            "title_relevant_count": relevant,
            "halt_reason": halt,
            "warnings": warnings,
        }


class BroadenSearchNode:
    def __init__(self, broadener: SearchBroadener | None = None) -> None:
        self._broadener = broadener or SearchBroadener()

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        retry = state.get("fetch_attempt", 0) + 1
        step = self._broadener.broaden(state["search_plan"], retry)
        found = state.get("title_relevant_count", 0)
        minimum = state["limits"].min_relevant_postings
        note = (
            f"Retry {retry}: only {found} relevant postings found (minimum {minimum}). "
            f"{step.description}"
        )
        return {
            "search_plan": step.plan,
            "fetch_attempt": retry,
            "search_turns": 0,
            "search_messages": [],
            "search_mode": SearchMode.AGENT,
            "broaden_steps": [note],
            "location_broadened": state.get("location_broadened", False) or step.location_broadened,
        }
