from typing import Any

from langgraph.runtime import Runtime

from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.node_names import SearchMode
from talent_scout.agent.state import RunLimits, RunOptions, ScoutState
from talent_scout.domain.models import UserPreferences
from talent_scout.infrastructure.persistence.preferences import PreferenceRepository


class LoadPreferencesNode:
    def __init__(self, deps: ScoutDependencies) -> None:
        self._settings = deps.settings

    def __call__(self, state: ScoutState, runtime: Runtime) -> dict[str, Any]:
        settings = self._settings
        options = state.get("options") or RunOptions(user_id=settings.default_user_id)
        preferences = PreferenceRepository(runtime.store).load(options.user_id)
        limits = RunLimits(
            max_clarification_rounds=settings.max_clarification_rounds,
            max_plan_revisions=settings.max_plan_revisions,
            max_search_turns=settings.max_search_turns,
            max_tool_calls_per_turn=settings.max_tool_calls_per_turn,
            max_broaden_retries=settings.max_broaden_retries,
            min_relevant_postings=settings.min_relevant_postings,
            max_analysed_postings=settings.max_analysed_postings,
            analysis_batch_size=settings.analysis_batch_size,
        )
        return {
            "options": options,
            "preferences": preferences,
            "limits": limits,
            "clarification_round": 0,
            "plan_revisions": 0,
            "plan_review": None,
            "fetch_attempt": 0,
            "search_turns": 0,
            "search_messages": [],
            "search_mode": SearchMode.AGENT,
            "location_broadened": False,
            "halt_reason": None,
        }


class RememberPreferencesNode:
    def __call__(self, state: ScoutState, runtime: Runtime) -> dict[str, Any]:
        request = state["request"]
        previous = state.get("preferences") or UserPreferences()
        updated = UserPreferences(
            currency=request.currency or previous.currency,
            country_code=request.country_code or previous.country_code,
        )
        if updated != previous and not updated.is_empty():
            PreferenceRepository(runtime.store).save(state["options"].user_id, updated)
        return {"preferences": updated}
