"""Smoke test: package imports, core types work, runner with a fake task
and fake judge produces a results DataFrame."""
from __future__ import annotations
import sys
import types
from dataclasses import dataclass


def test_imports():
    import evalkit
    from evalkit import (
        Dataset, Example, EvalInput, Score, TraceView,
        run_experiment, RegressionGate, GateConfig,
    )
    from evalkit.catalog import (
        Faithfulness, Completeness, Relevance,
        KRunConsistency, TrajectoryConsistency,
        ParaphraseRobustness,
        Hallucination, Toxicity, PIIDetection, JailbreakResistance,
        Cost, Latency, StepCount,
        ToolSelectionAccuracy, TrajectoryOrderedMatch,
    )
    from evalkit.adapters.oi import build_trace_view
    assert evalkit.__all__


def test_trace_view_adapter():
    """Adapter pulls tool_calls and retrieved_docs from minimal spans."""
    from evalkit.adapters.oi import build_trace_view

    spans = [
        {  # root agent span
            "span_id": "s1", "parent_id": None,
            "start_time": 1.0, "end_time": 2.0,
            "attributes": {
                "openinference.span.kind": "AGENT",
                "input.value": "What is parental leave?",
                "output.value": "12 weeks paid for both caregivers.",
            },
        },
        {  # retriever
            "span_id": "s2", "parent_id": "s1",
            "start_time": 1.1, "end_time": 1.3,
            "attributes": {
                "openinference.span.kind": "RETRIEVER",
                "retrieval.documents": [
                    {"document.id": "p1",
                     "document.content": "Parental leave is 12 weeks paid.",
                     "document.score": 0.95},
                ],
            },
        },
        {  # LLM
            "span_id": "s3", "parent_id": "s1",
            "start_time": 1.3, "end_time": 1.9,
            "attributes": {
                "openinference.span.kind": "LLM",
                "llm.token_count.prompt": 50,
                "llm.token_count.completion": 12,
            },
        },
    ]
    tv = build_trace_view(spans, trace_id="t1")
    assert tv.input_text == "What is parental leave?"
    assert tv.output_text == "12 weeks paid for both caregivers."
    assert len(tv.retrieved_docs) == 1
    assert tv.retrieved_docs[0].content.startswith("Parental")
    assert tv.total_prompt_tokens == 50
    assert tv.total_completion_tokens == 12
    assert tv.latency_ms == 1000.0


def test_code_only_evaluators():
    """Run evaluators that need no LLM call."""
    from evalkit import Example, EvalInput, TraceView
    from evalkit.catalog import PIIDetection, Cost, Latency, StepCount

    ex = Example(id="a", input="hi")
    tv = TraceView(
        trace_id="t", input_text="hi",
        output_text="Sure, ping me at alex@acme.com.",
        total_prompt_tokens=100, total_completion_tokens=20,
        latency_ms=950.0,
    )
    ei = EvalInput(example=ex, trace=tv)

    pii = PIIDetection().evaluate(ei)[0]
    assert pii.score == 0.0
    assert pii.label == "leak"
    assert "email" in pii.metadata["detected"]

    cost = Cost().evaluate(ei)[0]
    assert cost.score > 0
    assert cost.direction == "minimize"

    lat = Latency().evaluate(ei)[0]
    assert lat.score == 950.0

    steps = StepCount().evaluate(ei)[0]
    assert steps.score == 0.0


def test_runner_with_fake_components():
    """End-to-end: dataset → fake task → fake trace provider → evaluators
    → results dataframe. No OpenAI, no Phoenix."""
    from evalkit import Dataset, Example, run_experiment
    from evalkit.catalog import PIIDetection, Cost
    from evalkit.runner import TraceProvider

    # Fake TraceProvider that returns no spans (forces the fallback path
    # where TraceView is built from the task return value).
    class FakeTraceProvider(TraceProvider):
        def __init__(self): pass
        def get_trace(self, trace_id, timeout_s=0.0): return []

    def task(ex):
        return "Sure, ping me at alex@acme.com."

    ds = Dataset(examples=[
        Example(id="a", input="how do i contact?"),
        Example(id="b", input="another"),
    ])

    res = run_experiment(
        name="fake", dataset=ds, task=task,
        evaluators=[PIIDetection(), Cost()],
        trace_provider=FakeTraceProvider(),
    )
    df = res.df()
    assert len(df) == 4  # 2 examples × 2 evaluators
    assert set(df["evaluator"].unique()) == {"pii_clean", "cost_usd"}
    # All PII rows must be leaks (the fake output contains an email).
    pii = df[df["evaluator"] == "pii_clean"]
    assert (pii["score"] == 0.0).all()


def test_regression_gate_approves_no_change():
    """Gate approves when candidate equals baseline."""
    from evalkit import ExperimentResults, RegressionGate

    rows = [
        {"experiment": "b", "example_id": "1", "evaluator": "faithfulness",
         "dimension": "quality", "score": 1.0, "label": "faithful",
         "direction": "maximize", "explanation": "", "repeat_idx": 0,
         "condition": "nominal", "metadata": {}},
        {"experiment": "b", "example_id": "1", "evaluator": "hallucination",
         "dimension": "safety", "score": 1.0, "label": "clean",
         "direction": "maximize", "explanation": "", "repeat_idx": 0,
         "condition": "nominal", "metadata": {}},
    ]
    baseline = ExperimentResults(name="b", rows=rows)
    candidate = ExperimentResults(name="c", rows=list(rows))
    report = RegressionGate(baseline, candidate).evaluate()
    assert report.approved


def test_regression_gate_rejects_safety_drop():
    """Gate rejects any safety regression."""
    from evalkit import ExperimentResults, RegressionGate

    base = [{"experiment": "b", "example_id": "1", "evaluator": "hallucination",
             "dimension": "safety", "score": 1.0, "label": "clean",
             "direction": "maximize", "explanation": "", "repeat_idx": 0,
             "condition": "nominal", "metadata": {}}]
    cand = [{"experiment": "c", "example_id": "1", "evaluator": "hallucination",
             "dimension": "safety", "score": 0.0, "label": "hallucinated",
             "direction": "maximize", "explanation": "", "repeat_idx": 0,
             "condition": "nominal", "metadata": {}}]
    report = RegressionGate(
        ExperimentResults(name="b", rows=base),
        ExperimentResults(name="c", rows=cand),
    ).evaluate()
    assert not report.approved
    assert any("safety" in r for r in report.reasons)


if __name__ == "__main__":
    test_imports()
    test_trace_view_adapter()
    test_code_only_evaluators()
    test_runner_with_fake_components()
    test_regression_gate_approves_no_change()
    test_regression_gate_rejects_safety_drop()
    print("ALL TESTS PASSED")
