from collections.abc import Callable
from dataclasses import dataclass, field

from langgraph.graph.state import CompiledStateGraph

from talent_scout.agent import interrupts, node_names, state
from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.graph import compile_graph
from talent_scout.agent.search_executor import SearchExecutor
from talent_scout.agent.tools import build_search_jobs_tool
from talent_scout.application.service import ScoutService
from talent_scout.config.settings import Settings, get_settings
from talent_scout.domain.errors import ConfigurationError
from talent_scout.domain.services.markets import DEFAULT_MARKETS
from talent_scout.infrastructure.fx.provider import FrankfurterFxProvider
from talent_scout.infrastructure.jobs.adzuna import AdzunaClient
from talent_scout.infrastructure.jobs.rate_limiter import SlidingWindowRateLimiter
from talent_scout.infrastructure.llm.factory import build_gateway
from talent_scout.infrastructure.persistence.checkpoint import Persistence, build_persistence

STATE_MODULES = (state, node_names, interrupts)


@dataclass
class Application:
    settings: Settings
    graph: CompiledStateGraph
    service: ScoutService
    _closers: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for closer in reversed(self._closers):
            closer()
        self._closers.clear()


def validate_credentials(settings: Settings) -> None:
    missing = [
        name
        for name, value in (
            ("ANTHROPIC_API_KEY", settings.anthropic_api_key),
            ("ADZUNA_APP_ID", settings.adzuna_app_id),
            ("ADZUNA_APP_KEY", settings.adzuna_app_key),
        )
        if not value
    ]
    if missing:
        raise ConfigurationError(
            f"Missing required settings: {', '.join(missing)}. Copy .env.example to .env and fill "
            "them in."
        )


def build_dependencies(settings: Settings) -> tuple[ScoutDependencies, list[Callable[[], None]]]:
    validate_credentials(settings)
    adzuna = AdzunaClient(
        settings.adzuna_app_id or "",
        settings.adzuna_app_key.get_secret_value() if settings.adzuna_app_key else "",
        base_url=settings.adzuna_base_url,
        timeout_seconds=settings.adzuna_timeout_seconds,
        max_attempts=settings.adzuna_max_attempts,
        rate_limiter=SlidingWindowRateLimiter(settings.adzuna_requests_per_minute),
        markets=DEFAULT_MARKETS,
    )
    executor = SearchExecutor(
        adzuna,
        results_per_page=settings.adzuna_results_per_page,
        max_pages=settings.max_pages_per_query,
    )
    fx = FrankfurterFxProvider(settings.fx_base_url, settings.fx_timeout_seconds)
    deps = ScoutDependencies(
        settings=settings,
        reasoning_llm=build_gateway(settings, settings.reasoning_effort),
        extraction_llm=build_gateway(settings, settings.extraction_effort),
        search_executor=executor,
        search_tool=build_search_jobs_tool(executor, DEFAULT_MARKETS),
        fx_provider=fx,
        markets=DEFAULT_MARKETS,
    )
    return deps, [adzuna.close, fx.close]


def build_application(
    settings: Settings | None = None, persistence: Persistence | None = None
) -> Application:
    resolved = settings or get_settings()
    deps, closers = build_dependencies(resolved)
    storage = persistence or build_persistence(resolved, STATE_MODULES)
    graph = compile_graph(deps, checkpointer=storage.checkpointer, store=storage.store)
    return Application(
        settings=resolved,
        graph=graph,
        service=ScoutService(graph),
        _closers=[*closers, storage.close],
    )
