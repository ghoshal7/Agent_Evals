"""
Runner — orchestrates the full evaluation loop.

What it does:
  1. For each example in the dataset:
     a. Run the user's `task(example)` callable, which invokes their agent.
        Phoenix's instrumentation captures the trace automatically.
     b. Build a TraceView from the captured spans.
     c. If reliability or robustness evaluators are present, repeat or
        perturb the example and run again.
     d. Run every evaluator over the TraceView(s).
  2. Roll up into a results DataFrame and a summary by dimension.
  3. Optionally write scores back to Phoenix as span annotations.

The runner is the only place that touches Phoenix's span query API. The
adapter does the parsing; everything above the adapter is framework-free.
"""
from __future__ import annotations
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from .adapters.oi import build_trace_view
from .catalog.reliability import RepeatedEvaluator
from .synth.perturb import ParaphrasePerturbation
from .types import Evaluator, EvalInput, Example, Score, TraceView


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """List of Examples. Loaders ship as classmethods."""
    examples: list[Example]

    @classmethod
    def from_jsonl(cls, path: str) -> "Dataset":
        import json
        rows = []
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                rows.append(Example(
                    id=str(d.get("id") or len(rows)),
                    input=d["input"],
                    reference=d.get("reference"),
                    context=d.get("context"),
                    expected_tools=d.get("expected_tools"),
                    metadata=d.get("metadata", {}),
                ))
        return cls(examples=rows)


# ---------------------------------------------------------------------------
# TraceProvider — pluggable shim around Phoenix
# ---------------------------------------------------------------------------
# We isolate every call to Phoenix's client behind this interface so:
#   - Tests can swap in a fake (see tests/fakes.py)
#   - Users not running Phoenix Cloud can plug in a local span source
#   - The day Phoenix changes its query API, only this class breaks

class TraceProvider:
    """Default impl: queries Phoenix for spans by trace_id."""

    def __init__(self, project_name: str, client: Any | None = None):
        self.project_name = project_name
        if client is None:
            try:
                import phoenix as px
                client = px.Client()
            except ImportError as e:
                raise RuntimeError(
                    "Default TraceProvider requires `arize-phoenix`. "
                    "Install it or pass a custom `client`."
                ) from e
        self._client = client

    def get_trace(self, trace_id: str, timeout_s: float = 5.0) -> list[dict]:
        """Block briefly while Phoenix exports the spans we just produced.
        Returns a list-of-dicts representation of the span dataframe filtered
        to this trace_id."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            df = self._client.get_spans_dataframe(
                project_name=self.project_name
            )
            if df is not None and "context.trace_id" in df.columns:
                sub = df[df["context.trace_id"] == trace_id]
                if not sub.empty:
                    return sub.to_dict("records")
            time.sleep(0.5)
        return []


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResults:
    name: str
    rows: list[dict] = field(default_factory=list)

    def df(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> pd.DataFrame:
        """Mean score per (evaluator_name, dimension), excluding NaN."""
        df = self.df()
        if df.empty:
            return df
        return (
            df.groupby(["evaluator", "dimension"])["score"]
              .agg(["mean", "count"]).reset_index()
        )

    def by_dimension(self) -> pd.DataFrame:
        """Single number per dimension — the gating summary."""
        df = self.df()
        if df.empty:
            return df
        return df.groupby("dimension")["score"].mean().reset_index()


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _set_trace_id(span_kwargs: dict) -> str:
    """Generate a 32-char hex trace id we can correlate after the fact."""
    return uuid.uuid4().hex


def run_experiment(
    name: str,
    dataset: Dataset,
    task: Callable[[Example], Any],
    evaluators: list[Evaluator],
    *,
    trace_provider: TraceProvider | None = None,
    project_name: str = "default",
    repeats: int = 1,
    paraphrase_robustness: bool = False,
    paraphrase_perturbation: ParaphrasePerturbation | None = None,
) -> ExperimentResults:
    """
    Evaluate `task` against `dataset` with `evaluators`.

    The agent inside `task` MUST be instrumented with Phoenix
    (phoenix.otel.register(..., auto_instrument=True)). The runner does not
    instrument for you — it only collects.

    Parameters
    ----------
    repeats : int
        Number of times to run each example. Required for reliability
        evaluators. Default 1 (no reliability).
    paraphrase_robustness : bool
        If True, generate one paraphrased copy per example, run it through
        the agent, and feed the (nominal, perturbed) pair to any
        ParaphraseRobustness evaluator present in `evaluators`.
    """
    if trace_provider is None:
        trace_provider = TraceProvider(project_name=project_name)

    # Split evaluators by capability.
    per_run_evals = [e for e in evaluators if hasattr(e, "evaluate")
                     and not isinstance(e, RepeatedEvaluator)
                     and not hasattr(e, "evaluate_pair")]
    repeated_evals = [e for e in evaluators if isinstance(e, RepeatedEvaluator)]
    paired_evals   = [e for e in evaluators if hasattr(e, "evaluate_pair")]

    if paraphrase_robustness and paraphrase_perturbation is None:
        paraphrase_perturbation = ParaphrasePerturbation()

    rows: list[dict] = []

    for example in dataset.examples:

        # ---- (1) run nominal example, possibly k times ----
        traces: list[TraceView] = []
        for repeat_idx in range(repeats):
            trace = _run_one(example, task, trace_provider)
            traces.append(trace)

            # Per-run evaluators score every individual run.
            ei = EvalInput(example=example, trace=trace)
            for ev in per_run_evals:
                for s in ev.evaluate(ei):
                    rows.append(_row(name, example, s, repeat_idx, "nominal"))

        # Repeated evaluators look at all k traces together.
        for ev in repeated_evals:
            for s in ev.evaluate_repeats(example, traces):
                rows.append(_row(name, example, s, None, "nominal"))

        # ---- (2) optionally run a paraphrased copy ----
        if paraphrase_robustness and paired_evals:
            perturbed_example = paraphrase_perturbation.perturb(example)
            perturbed_trace = _run_one(perturbed_example, task, trace_provider)
            for ev in paired_evals:
                for s in ev.evaluate_pair(traces[0], perturbed_trace):
                    rows.append(_row(name, example, s, None, "paraphrase"))

    return ExperimentResults(name=name, rows=rows)


def _run_one(
    example: Example, task: Callable, trace_provider: TraceProvider
) -> TraceView:
    """Invoke the user's task, capture the trace, normalize it."""
    # Begin a Phoenix-traced root span so we have a known trace_id. The
    # user's task runs inside; their auto-instrumentation produces child
    # spans automatically.
    try:
        from opentelemetry import trace as ot_trace
    except ImportError:
        ot_trace = None

    if ot_trace is not None:
        tracer = ot_trace.get_tracer("evalkit")
        with tracer.start_as_current_span("evalkit.example") as span:
            ctx = span.get_span_context()
            trace_id_hex = f"{ctx.trace_id:032x}"
            try:
                output = task(example)
            except Exception as e:
                output = f"<task_error: {e!r}>"
    else:
        trace_id_hex = uuid.uuid4().hex
        output = task(example)

    spans = trace_provider.get_trace(trace_id_hex)
    if spans:
        return build_trace_view(spans, trace_id_hex)
    # Fallback: no spans found, build a minimal TraceView from the return value.
    return TraceView(
        trace_id=trace_id_hex,
        input_text=example.input,
        output_text=str(output) if output is not None else "",
    )


def _row(experiment, example: Example, score: Score, repeat_idx, condition):
    return {
        "experiment": experiment,
        "example_id": example.id,
        "evaluator": score.name,
        "dimension": score.dimension,
        "score": score.score,
        "label": score.label,
        "direction": score.direction,
        "explanation": score.explanation,
        "repeat_idx": repeat_idx,
        "condition": condition,
        "metadata": score.metadata,
    }
