from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from talent_scout.agent import routing
from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.node_names import Node
from talent_scout.agent.nodes.analysis import AnalyseBatchNode, PrepareAnalysisNode
from talent_scout.agent.nodes.brief import AggregateMarketNode, WriteBriefNode
from talent_scout.agent.nodes.intake import AskClarificationNode, AssessRequestNode
from talent_scout.agent.nodes.planning import PlanSearchNode, ReviewPlanNode
from talent_scout.agent.nodes.preferences import LoadPreferencesNode, RememberPreferencesNode
from talent_scout.agent.nodes.search import (
    BroadenSearchNode,
    CollectPostingsNode,
    ExecuteSearchesNode,
    SearchAgentNode,
)
from talent_scout.agent.state import ScoutState


def build_graph(deps: ScoutDependencies) -> StateGraph:
    graph = StateGraph(ScoutState)

    graph.add_node(Node.LOAD_PREFERENCES, LoadPreferencesNode(deps))
    graph.add_node(Node.ASSESS_REQUEST, AssessRequestNode(deps))
    graph.add_node(Node.ASK_CLARIFICATION, AskClarificationNode())
    graph.add_node(Node.PLAN_SEARCH, PlanSearchNode(deps))
    graph.add_node(Node.REVIEW_PLAN, ReviewPlanNode(deps))
    graph.add_node(Node.SEARCH_AGENT, SearchAgentNode(deps))
    graph.add_node(Node.EXECUTE_SEARCHES, ExecuteSearchesNode(deps))
    graph.add_node(Node.COLLECT_POSTINGS, CollectPostingsNode())
    graph.add_node(Node.BROADEN_SEARCH, BroadenSearchNode())
    graph.add_node(Node.PREPARE_ANALYSIS, PrepareAnalysisNode())
    graph.add_node(Node.ANALYSE_BATCH, AnalyseBatchNode(deps))
    graph.add_node(Node.AGGREGATE_MARKET, AggregateMarketNode(deps))
    graph.add_node(Node.WRITE_BRIEF, WriteBriefNode(deps))
    graph.add_node(Node.REMEMBER_PREFERENCES, RememberPreferencesNode())

    graph.add_edge(START, Node.LOAD_PREFERENCES)
    graph.add_edge(Node.LOAD_PREFERENCES, Node.ASSESS_REQUEST)
    graph.add_conditional_edges(
        Node.ASSESS_REQUEST,
        routing.route_after_assessment,
        [Node.ASK_CLARIFICATION, Node.PLAN_SEARCH, Node.PREPARE_ANALYSIS],
    )
    graph.add_edge(Node.ASK_CLARIFICATION, Node.ASSESS_REQUEST)
    graph.add_conditional_edges(
        Node.PLAN_SEARCH, routing.route_after_plan, [Node.REVIEW_PLAN, Node.SEARCH_AGENT]
    )
    graph.add_conditional_edges(
        Node.REVIEW_PLAN, routing.route_after_review, [Node.PLAN_SEARCH, Node.SEARCH_AGENT]
    )
    graph.add_conditional_edges(
        Node.SEARCH_AGENT,
        routing.route_after_search_agent,
        [Node.EXECUTE_SEARCHES, Node.COLLECT_POSTINGS],
    )
    graph.add_conditional_edges(
        Node.EXECUTE_SEARCHES,
        routing.route_after_execute,
        [Node.SEARCH_AGENT, Node.COLLECT_POSTINGS],
    )
    graph.add_conditional_edges(
        Node.COLLECT_POSTINGS,
        routing.route_after_collect,
        [Node.BROADEN_SEARCH, Node.PREPARE_ANALYSIS],
    )
    graph.add_edge(Node.BROADEN_SEARCH, Node.SEARCH_AGENT)
    graph.add_conditional_edges(
        Node.PREPARE_ANALYSIS,
        routing.dispatch_batches,
        [Node.ANALYSE_BATCH, Node.AGGREGATE_MARKET],
    )
    graph.add_edge(Node.ANALYSE_BATCH, Node.AGGREGATE_MARKET)
    graph.add_edge(Node.AGGREGATE_MARKET, Node.WRITE_BRIEF)
    graph.add_edge(Node.WRITE_BRIEF, Node.REMEMBER_PREFERENCES)
    graph.add_edge(Node.REMEMBER_PREFERENCES, END)
    return graph


def compile_graph(
    deps: ScoutDependencies,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph:
    return build_graph(deps).compile(checkpointer=checkpointer, store=store)
