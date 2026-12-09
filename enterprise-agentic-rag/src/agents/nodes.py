from src.agents.router import QueryRouter

router = QueryRouter()


def router_node(state):
    """Classify the question and add its route and query to the state."""

    route = router.classify(state["question"])

    return {**state, "route": route, "query": state["question"]}


def search_node(state):
    """Answer the current query using the standard search tool."""

    result = state["tools"].search_tool(state["query"])

    return {
        **state,
        "answer": result["response"],
    }


def summary_node(state):
    """Answer the current query with a structured summary."""

    result = state["tools"].summary_tool(state["query"])

    return {
        **state,
        "answer": result["response"],
    }


def compare_node(state):
    """Answer the current query by comparing its requested entities."""

    result = state["tools"].compare_tool(state["query"])

    return {
        **state,
        "answer": result["response"],
    }


def multihop_node(state):
    """Answer the current query using multiple retrieved documents."""

    result = state["tools"].multi_hop_tool(state["query"])

    return {
        **state,
        "answer": result["response"],
    }
