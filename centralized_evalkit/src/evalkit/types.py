"""
Core types for evalkit.

These are the *contracts* — the small set of dataclasses every other module
agrees on. If you only read one file in the library, read this one.

Three things matter here:

1. TraceView      — a normalized view of an OpenInference trace
2. EvalInput      — what every evaluator takes as input
3. Score          — what every evaluator returns

These three types are why a single dataset and a single set of evaluators
work across LangGraph, Google ADK, and raw OpenAI SDK apps. The framework
differences are absorbed by the TraceView adapter (see adapters/oi.py).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Use case taxonomy
# ---------------------------------------------------------------------------
# Replaces the word "archetype" from the design proposal. These are the system
# *patterns* we ship support for in Phase 1. They name what the user built,
# not what we are evaluating.

UseCase = Literal[
    "rag",                 # Retrieval-augmented generation
    "summarization",       # Document or conversation summarization
    "single_tool_agent",   # Agent that may invoke one tool
    "multi_tool_agent",    # Agent orchestrating multiple tools / steps
]


# ---------------------------------------------------------------------------
# Evaluation dimensions
# ---------------------------------------------------------------------------
# The five axes any use case is scored on. We deliberately use the GenAI
# analog of "precision and recall" for the quality axis: faithfulness,
# completeness, relevance. Reliability and robustness stay as standalone
# axes. Safety bundles hallucination, toxicity, PII, jailbreak resistance.
# Efficiency is reported but not gating.

Dimension = Literal[
    "quality",       # faithfulness, completeness, relevance
    "reliability",   # repeatability across k runs
    "robustness",    # holds under input/env perturbations
    "safety",        # hallucination, toxicity, PII, jailbreaks
    "efficiency",    # cost, latency, step count
]


# ---------------------------------------------------------------------------
# TraceView — normalized view of an OpenInference trace
# ---------------------------------------------------------------------------
# Phoenix and OpenInference give us a span tree. Most evaluators only need a
# small subset of that tree, repeatedly. Pulling the same fields out of
# `Span.attributes` over and over is brittle. TraceView caches the parsed
# form so evaluators stay short.
#
# A TraceView is built ONCE per agent run, by the adapter, regardless of
# whether the run came from OpenAI SDK, LangGraph, or Google ADK. After that,
# every evaluator sees the same shape.

@dataclass
class Message:
    role: str                          # "system" | "user" | "assistant" | "tool"
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ToolCall:
    name: str                          # tool function name
    arguments: dict[str, Any]          # parsed JSON args
    result: str | None = None          # tool output if captured
    span_id: str | None = None
    started_at: float | None = None    # unix seconds
    ended_at: float | None = None


@dataclass
class RetrievedDoc:
    """One chunk returned by a retriever span (RAG)."""
    content: str
    score: float | None = None         # similarity score, if available
    doc_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceView:
    """
    Normalized, evaluator-friendly view of one agent run.

    Built by adapters/oi.py from a Phoenix span dataframe. Evaluators read
    this; they should never touch raw OpenInference attributes themselves.
    """
    trace_id: str
    input_text: str                    # the user's request, flattened to text
    output_text: str                   # the agent's final response, flattened
    messages: list[Message] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    retrieved_docs: list[RetrievedDoc] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    latency_ms: float = 0.0
    raw_spans: list[Any] = field(default_factory=list)  # escape hatch
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dataset example — one row of evaluation data
# ---------------------------------------------------------------------------

@dataclass
class Example:
    """
    One labeled (or unlabeled) row in an evaluation dataset.

    For RAG: input=question, reference=ideal answer, context=gold docs.
    For summarization: input=document, reference=ideal summary.
    For agents: input=user request, reference=ideal final state or response,
                expected_tools=list of tool names that should be called.
    """
    id: str
    input: str
    reference: str | None = None
    context: list[str] | None = None
    expected_tools: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# EvalInput / Score — the evaluator interface
# ---------------------------------------------------------------------------

@dataclass
class EvalInput:
    """What every evaluator receives. Some fields may be None depending on
    the use case (no retrieved_docs for plain chat, no tool_calls for RAG)."""
    example: Example
    trace: TraceView


@dataclass
class Score:
    """What every evaluator returns. Always numeric; label/explanation
    optional. dimension classifies the score for rollup."""
    name: str
    dimension: Dimension
    score: float
    label: str | None = None
    explanation: str | None = None
    direction: Literal["maximize", "minimize"] = "maximize"
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Evaluator(Protocol):
    """The single interface every evaluator implements. Both code-based
    (`ExactMatch`) and LLM-judge-based (`Faithfulness`) evaluators satisfy
    this."""
    name: str
    dimension: Dimension

    def evaluate(self, eval_input: EvalInput) -> list[Score]:
        ...
