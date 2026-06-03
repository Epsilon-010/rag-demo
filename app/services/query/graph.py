from typing import Literal

from langgraph.graph import END, START, StateGraph

from app.services.query.nodes import QueryNodes
from app.services.query.state import QueryState


def build_query_graph(nodes: QueryNodes, max_rewrites: int):
    def decide_after_grade(state: QueryState) -> Literal["retry", "generate"]:
        if state.is_relevant:
            return "generate"
        if state.attempts < max_rewrites:
            return "retry"
        return "generate"

    builder = StateGraph(QueryState)
    builder.add_node("rewrite", nodes.rewrite)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("grade", nodes.grade)
    builder.add_node("generate", nodes.generate)

    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        decide_after_grade,
        {"retry": "rewrite", "generate": "generate"},
    )
    builder.add_edge("generate", END)
    return builder.compile()
