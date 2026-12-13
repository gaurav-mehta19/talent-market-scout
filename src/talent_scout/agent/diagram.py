from collections.abc import Sequence

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.graph import build_graph
from talent_scout.agent.search_executor import SearchExecutor
from talent_scout.agent.tools import build_search_jobs_tool
from talent_scout.config.settings import Settings
from talent_scout.domain.errors import LLMGenerationError
from talent_scout.domain.models import SearchPage, SearchQuery
from talent_scout.domain.services.markets import DEFAULT_MARKETS
from talent_scout.infrastructure.llm.contracts import StructuredResult, ToolCallResult


class _OfflineLLM:
    def generate[T: BaseModel](
        self, schema: type[T], messages: Sequence[BaseMessage], *, task: str
    ) -> StructuredResult[T]:
        raise LLMGenerationError("Offline model used for diagrams only")

    def call_tools(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, task: str
    ) -> ToolCallResult:
        raise LLMGenerationError("Offline model used for diagrams only")


class _OfflineJobs:
    @property
    def source_name(self) -> str:
        return "offline"

    def search(self, query: SearchQuery) -> SearchPage:
        return SearchPage()


def render_mermaid() -> str:
    executor = SearchExecutor(_OfflineJobs(), results_per_page=50, max_pages=1)
    deps = ScoutDependencies(
        settings=Settings(),
        reasoning_llm=_OfflineLLM(),
        extraction_llm=_OfflineLLM(),
        search_executor=executor,
        search_tool=build_search_jobs_tool(executor, DEFAULT_MARKETS),
    )
    return build_graph(deps).compile().get_graph().draw_mermaid()
