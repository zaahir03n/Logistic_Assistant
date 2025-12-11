# src/langgraphagenticai/graph/graph.py
"""
Flow:
    intent_node
        ├── sql_node
        ├── vector_node
        ├── hybrid_node
        └── chat_node
    → answer_node
    → END
"""

from langgraph.graph import StateGraph, END

from langgraphagenticai.state.agent_state import AgentState
from langgraphagenticai.nodes.node import (
    intent_node,
    sql_node,
    vector_node,
    hybrid_node,
    chat_node,
    answer_node,
)


# Router function
def router(state: AgentState) -> str:
    """
    Reads state["intent"] and returns the name of the next node to run.

    Valid intents: "sql", "vector", "hybrid", "chat"
    Defaults to "chat_node" if something unexpected occurs.
    """
    intent = (state.get("intent") or "").lower()

    if intent == "sql":
        return "sql_node"
    if intent == "vector":
        return "vector_node"
    if intent == "hybrid":
        return "hybrid_node"
    # Fallback
    return "chat_node"


# Graph
def create_graph():
    """
    Builds and compiles the assistant graph.
    """
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("intent_node", intent_node)
    graph.add_node("sql_node", sql_node)
    graph.add_node("vector_node", vector_node)
    graph.add_node("hybrid_node", hybrid_node)
    graph.add_node("chat_node", chat_node)
    graph.add_node("answer_node", answer_node)

    # Entry point
    graph.set_entry_point("intent_node")

    # Conditional routing from intent_node
    graph.add_conditional_edges(
        "intent_node",
        router,
        {
            "sql_node": "sql_node",
            "vector_node": "vector_node",
            "hybrid_node": "hybrid_node",
            "chat_node": "chat_node",
        },
    )

    # After each branch, go to answer_node
    graph.add_edge("sql_node", "answer_node")
    graph.add_edge("vector_node", "answer_node")
    graph.add_edge("hybrid_node", "answer_node")
    graph.add_edge("chat_node", END)

    # Then finish
    graph.add_edge("answer_node", END)

    return graph.compile()


# Pre-compiled graph instance you can import elsewhere
ASSISTANT_GRAPH = create_graph()
