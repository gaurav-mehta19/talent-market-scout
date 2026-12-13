from langgraph.graph.state import CompiledStateGraph

from talent_scout.agent.graph import build_graph
from talent_scout.application.container import build_dependencies
from talent_scout.config.settings import get_settings


def make_graph() -> CompiledStateGraph:
    deps, _ = build_dependencies(get_settings())
    return build_graph(deps).compile()
