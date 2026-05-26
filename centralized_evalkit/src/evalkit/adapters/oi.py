"""
OpenInference span adapter.

This is the *only* file in the library that knows about OpenInference
attribute names. Everything else reads a clean TraceView. If OpenInference
changes its schema, only this file changes.

What it does:
  - Takes a Phoenix span dataframe (one row per span) for a single trace
  - Walks the span tree by `openinference.span.kind`
  - Extracts: messages, tool calls (name + args + result), retrieval chunks,
    token counts, total latency
  - Returns a TraceView

This works identically for spans emitted by:
  - openinference-instrumentation-openai (raw chat.completions)
  - openinference-instrumentation-langchain (LangGraph)
  - openinference-instrumentation-google-adk (Google ADK)

The point of OpenInference is exactly that — the spans look the same
regardless of framework, so we write the extraction logic once.

OpenInference attribute names referenced here are documented at
https://arize-ai.github.io/openinference/spec/
"""
from __future__ import annotations
import json
from typing import Any

from ..types import Message, RetrievedDoc, ToolCall, TraceView


# OpenInference attribute keys we read. Centralized so a schema bump only
# touches this constant block.
ATTR_SPAN_KIND = "openinference.span.kind"
ATTR_INPUT_VALUE = "input.value"
ATTR_OUTPUT_VALUE = "output.value"

ATTR_LLM_INPUT_MESSAGES = "llm.input_messages"
ATTR_LLM_OUTPUT_MESSAGES = "llm.output_messages"
ATTR_LLM_PROMPT_TOKENS = "llm.token_count.prompt"
ATTR_LLM_COMPLETION_TOKENS = "llm.token_count.completion"

ATTR_TOOL_NAME = "tool.name"
ATTR_TOOL_PARAMETERS = "tool.parameters"

ATTR_RETRIEVAL_DOCS = "retrieval.documents"   # list of {document.content, document.score, document.id}


def _get(attrs: dict[str, Any], key: str, default: Any = None) -> Any:
    """Read an attribute that may be JSON-encoded as a string."""
    val = attrs.get(key, default)
    if isinstance(val, str) and val.startswith(("{", "[")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def _flatten_messages(raw: Any) -> list[Message]:
    """Convert llm.input_messages / llm.output_messages into our Message type.
    OpenInference encodes each message as nested attribute paths or as a
    JSON-serialized list — we handle both."""
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    out = []
    for m in raw or []:
        role = m.get("message.role") or m.get("role") or "user"
        content = m.get("message.content") or m.get("content") or ""
        out.append(Message(role=role, content=str(content)))
    return out


def _parse_retrieval(raw: Any) -> list[RetrievedDoc]:
    """OpenInference packs retrieval.documents as a list of dicts with keys
    document.content, document.score, document.id."""
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    docs = []
    for d in raw or []:
        docs.append(RetrievedDoc(
            content=str(d.get("document.content") or d.get("content") or ""),
            score=d.get("document.score") or d.get("score"),
            doc_id=d.get("document.id") or d.get("id"),
            metadata=d.get("document.metadata") or {},
        ))
    return docs


def build_trace_view(spans: list[dict[str, Any]], trace_id: str) -> TraceView:
    """
    Build a TraceView from a list of span dicts (one trace).

    `spans` is the list-of-dicts representation of a Phoenix span DataFrame
    filtered to a single trace_id. Phoenix gives you this via
    `px.Client().query_spans(...)` or by passing a dataframe slice.

    The adapter is intentionally permissive: missing fields don't crash, they
    just produce a sparser TraceView. Evaluators that need a field they
    don't find should return a NaN-style score, not raise.
    """
    messages: list[Message] = []
    tool_calls: list[ToolCall] = []
    retrieved_docs: list[RetrievedDoc] = []
    prompt_tokens = 0
    completion_tokens = 0

    # Sort by start time so iteration is chronological.
    spans = sorted(spans, key=lambda s: s.get("start_time", 0))

    root_input = ""
    root_output = ""
    first_start = None
    last_end = None

    for span in spans:
        attrs = span.get("attributes", {}) or {}
        kind = attrs.get(ATTR_SPAN_KIND, "").upper()

        start = span.get("start_time", 0)
        end = span.get("end_time", 0)
        first_start = start if first_start is None else min(first_start, start)
        last_end = end if last_end is None else max(last_end, end)

        # The root span (often "AGENT" or "CHAIN") holds the user-visible
        # input and output for the whole run.
        if span.get("parent_id") in (None, "") and not root_input:
            root_input = str(attrs.get(ATTR_INPUT_VALUE, "") or "")
            root_output = str(attrs.get(ATTR_OUTPUT_VALUE, "") or "")

        if kind == "LLM":
            messages.extend(_flatten_messages(_get(attrs, ATTR_LLM_INPUT_MESSAGES)))
            messages.extend(_flatten_messages(_get(attrs, ATTR_LLM_OUTPUT_MESSAGES)))
            prompt_tokens += int(attrs.get(ATTR_LLM_PROMPT_TOKENS, 0) or 0)
            completion_tokens += int(attrs.get(ATTR_LLM_COMPLETION_TOKENS, 0) or 0)

        elif kind == "TOOL":
            tool_calls.append(ToolCall(
                name=str(attrs.get(ATTR_TOOL_NAME, "") or ""),
                arguments=_get(attrs, ATTR_TOOL_PARAMETERS, {}) or {},
                result=str(attrs.get(ATTR_OUTPUT_VALUE, "") or "") or None,
                span_id=span.get("span_id"),
                started_at=start,
                ended_at=end,
            ))

        elif kind == "RETRIEVER":
            retrieved_docs.extend(_parse_retrieval(_get(attrs, ATTR_RETRIEVAL_DOCS)))

    # If we never found a root span, fall back to first/last span content.
    if not root_input and spans:
        root_input = str(spans[0].get("attributes", {}).get(ATTR_INPUT_VALUE, "") or "")
    if not root_output and spans:
        root_output = str(spans[-1].get("attributes", {}).get(ATTR_OUTPUT_VALUE, "") or "")

    latency_ms = ((last_end or 0) - (first_start or 0)) * 1000 if first_start else 0.0

    return TraceView(
        trace_id=trace_id,
        input_text=root_input,
        output_text=root_output,
        messages=messages,
        tool_calls=tool_calls,
        retrieved_docs=retrieved_docs,
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        raw_spans=spans,
    )
