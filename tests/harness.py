from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.memory import InMemoryStore

from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.graph import compile_graph
from talent_scout.agent.search_executor import SearchExecutor
from talent_scout.agent.tools import build_search_jobs_tool
from talent_scout.application.container import STATE_MODULES
from talent_scout.application.events import EventType, RunEvent
from talent_scout.application.service import ScoutService
from talent_scout.config.settings import Settings
from talent_scout.domain.models import MarketBrief
from talent_scout.domain.services.markets import DEFAULT_MARKETS
from talent_scout.infrastructure.fx.provider import FxRateProvider
from talent_scout.infrastructure.persistence.checkpoint import build_serializer
from tests.fakes import NOW, FakeJobBoard, ScriptedLLM


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **{"persistence": "memory", **overrides})


@dataclass
class Harness:
    graph: CompiledStateGraph
    service: ScoutService
    reasoning: ScriptedLLM
    extraction: ScriptedLLM
    board: FakeJobBoard
    store: InMemoryStore


def build_harness(
    *,
    reasoning: ScriptedLLM,
    board: FakeJobBoard,
    extraction: ScriptedLLM | None = None,
    settings: Settings | None = None,
    fx: FxRateProvider | None = None,
    store: InMemoryStore | None = None,
) -> Harness:
    resolved = settings or make_settings()
    executor = SearchExecutor(
        board,
        results_per_page=resolved.adzuna_results_per_page,
        max_pages=resolved.max_pages_per_query,
    )
    extractor = extraction or reasoning
    deps = ScoutDependencies(
        settings=resolved,
        reasoning_llm=reasoning,
        extraction_llm=extractor,
        search_executor=executor,
        search_tool=build_search_jobs_tool(executor, DEFAULT_MARKETS),
        fx_provider=fx,
        markets=DEFAULT_MARKETS,
        clock=lambda: NOW,
    )
    memory_store = store if store is not None else InMemoryStore()
    graph = compile_graph(
        deps,
        checkpointer=InMemorySaver(serde=build_serializer(STATE_MODULES)),
        store=memory_store,
    )
    return Harness(
        graph=graph,
        service=ScoutService(graph),
        reasoning=reasoning,
        extraction=extractor,
        board=board,
        store=memory_store,
    )


@dataclass
class RunResult:
    events: list[RunEvent] = field(default_factory=list)

    @property
    def interrupts(self) -> list[dict[str, Any]]:
        return [
            event.interrupt
            for event in self.events
            if event.type == EventType.INTERRUPT and event.interrupt is not None
        ]

    @property
    def errors(self) -> list[str]:
        return [event.message or "" for event in self.events if event.type == EventType.ERROR]

    @property
    def brief(self) -> MarketBrief:
        completed = [event for event in self.events if event.type == EventType.COMPLETED]
        assert completed, f"run did not complete: {self.errors}"
        brief = completed[-1].brief
        assert brief is not None
        return brief


def drive(
    service: ScoutService,
    request: str,
    responses: Sequence[Any] = (),
    *,
    user_id: str = "tester",
    require_plan_approval: bool = False,
) -> RunResult:
    pending = list(responses)
    result = RunResult(
        list(service.start(request, user_id=user_id, require_plan_approval=require_plan_approval))
    )
    while result.events[-1].type == EventType.INTERRUPT:
        assert pending, f"unexpected pause: {result.events[-1].interrupt}"
        thread_id = result.events[-1].thread_id
        result.events.extend(service.resume(thread_id, pending.pop(0)))
    assert not pending, f"{len(pending)} scripted responses were not used"
    return result
