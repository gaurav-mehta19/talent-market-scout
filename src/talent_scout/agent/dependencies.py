from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from langchain_core.tools import BaseTool

from talent_scout.agent.search_executor import SearchExecutor
from talent_scout.config.settings import Settings
from talent_scout.domain.services.markets import DEFAULT_MARKETS, MarketCatalog
from talent_scout.infrastructure.fx.provider import FxRateProvider
from talent_scout.infrastructure.llm.contracts import StructuredLLM, ToolCallingLLM


class ReasoningLLM(StructuredLLM, ToolCallingLLM, Protocol):
    pass


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ScoutDependencies:
    settings: Settings
    reasoning_llm: ReasoningLLM
    extraction_llm: StructuredLLM
    search_executor: SearchExecutor
    search_tool: BaseTool
    fx_provider: FxRateProvider | None = None
    markets: MarketCatalog = DEFAULT_MARKETS
    clock: Callable[[], datetime] = field(default=utc_now)
