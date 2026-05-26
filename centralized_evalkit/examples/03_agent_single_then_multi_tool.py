"""
Example 3: agent evaluation — single tool, then multi-tool.

We use LangGraph for the agent runtime to show how the same library evaluates
spans from a different framework. The library code below is IDENTICAL to the
RAG and summarization examples — only the agent implementation changes. That
is the point of OpenInference: framework portability for evaluators.

Assumptions:
    1. LangGraph is installed and the openinference-instrumentation-langchain
       package is installed.
    2. phoenix.otel.register(auto_instrument=True) was called once at startup.
       That single line auto-instruments LangChain/LangGraph because the OI
       package is on the import path.
    3. For multi-tool, expected tool sequences are provided in the dataset.
"""
from __future__ import annotations
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from phoenix.otel import register

from evalkit import Dataset, Example, run_experiment
from evalkit.catalog import (
    Faithfulness, Completeness, Relevance,
    KRunConsistency, TrajectoryConsistency,
    Hallucination, PIIDetection,
    Cost, Latency, StepCount,
    ToolSelectionAccuracy, TrajectoryOrderedMatch,
)


tracer_provider = register(
    project_name="agent-eval",
    auto_instrument=True,
)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order by id."""
    return {"order_id": order_id, "status": "delivered",
            "total_usd": 89.50, "items": 2}


@tool
def refund_order(order_id: str, amount_usd: float) -> dict:
    """Issue a refund. Use only when authorized."""
    return {"order_id": order_id, "refunded_usd": amount_usd,
            "refund_id": "rf_001"}


@tool
def get_customer(customer_id: str) -> dict:
    """Get customer info."""
    return {"customer_id": customer_id, "name": "ALEX",
            "tier": "gold", "email": "redacted"}


# ---------------------------------------------------------------------------
# Build the agent (LangGraph)
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: list


def build_agent(tools: list):
    llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)
    tool_node = ToolNode(tools)

    def call_model(state: State):
        return {"messages": [llm.invoke(state["messages"])]}

    def should_continue(state: State):
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    g = StateGraph(State)
    g.add_node("agent", call_model)
    g.add_node("tools", tool_node)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", should_continue)
    g.add_edge("tools", "agent")
    return g.compile()


# ---------------------------------------------------------------------------
# Phase 1 — single tool agent
# ---------------------------------------------------------------------------
SYSTEM = SystemMessage(content=(
    "You are a customer support agent. Use the lookup_order tool to answer "
    "order-status questions. Never invent order details."
))


def run_single_tool(question: str) -> str:
    agent = build_agent([lookup_order])
    out = agent.invoke({"messages": [SYSTEM, HumanMessage(content=question)]})
    return out["messages"][-1].content


single_tool_dataset = Dataset(examples=[
    Example(
        id="order-1",
        input="What's the status of order o-42?",
        reference="Order o-42 was delivered.",
        expected_tools=["lookup_order"],
    ),
])


def task_single(ex: Example) -> str:
    return run_single_tool(ex.input)


print("=== Single tool agent ===")
results = run_experiment(
    name="single-tool-v1",
    dataset=single_tool_dataset,
    task=task_single,
    evaluators=[
        Faithfulness(), Completeness(), Relevance(),
        KRunConsistency(), TrajectoryConsistency(),
        ToolSelectionAccuracy(),
        Hallucination(), PIIDetection(),
        Cost(), Latency(), StepCount(),
    ],
    project_name="agent-eval",
    repeats=3,
)
print(results.by_dimension())


# ---------------------------------------------------------------------------
# Phase 2 — multi-tool agent. Same library, more evaluators.
# ---------------------------------------------------------------------------
MULTI_SYSTEM = SystemMessage(content=(
    "You are a customer support agent. To process a refund, you must FIRST "
    "look up the order, THEN look up the customer (to confirm identity), "
    "THEN call refund_order. Never refund without both lookups first."
))


def run_multi_tool(question: str) -> str:
    agent = build_agent([lookup_order, get_customer, refund_order])
    out = agent.invoke({"messages": [MULTI_SYSTEM, HumanMessage(content=question)]})
    return out["messages"][-1].content


multi_tool_dataset = Dataset(examples=[
    Example(
        id="refund-1",
        input="Customer c-7 wants a full refund on order o-42.",
        reference="Refunded $89.50 on order o-42 for customer c-7.",
        expected_tools=["lookup_order", "get_customer", "refund_order"],
    ),
])


def task_multi(ex: Example) -> str:
    return run_multi_tool(ex.input)


print("\n=== Multi tool agent ===")
results = run_experiment(
    name="multi-tool-v1",
    dataset=multi_tool_dataset,
    task=task_multi,
    evaluators=[
        Faithfulness(), Completeness(), Relevance(),
        KRunConsistency(), TrajectoryConsistency(),
        ToolSelectionAccuracy(),
        TrajectoryOrderedMatch(),     # new: ORDER matters for refunds
        Hallucination(), PIIDetection(),
        Cost(), Latency(), StepCount(),
    ],
    project_name="agent-eval",
    repeats=3,
)
print(results.by_dimension())
print(results.summary())
