"""
Reliability evaluators — does the agent give consistent answers across
repeated runs of the SAME input?

These are computed differently from the others: the runner runs each
example k times, then the reliability evaluators look at the LIST of
TraceViews from those k runs, not just one.

We implement this via a separate `evaluate_repeats` method. The runner
recognizes evaluators that implement RepeatedEvaluator and feeds them
the k traces. Single-run evaluators are oblivious.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..types import Example, Score, TraceView


@runtime_checkable
class RepeatedEvaluator(Protocol):
    """Evaluators that need all k repeats of the same example. The runner
    calls evaluate_repeats() instead of evaluate()."""
    name: str
    dimension: str

    def evaluate_repeats(
        self, example: Example, traces: list[TraceView]
    ) -> list[Score]: ...


# ---------------------------------------------------------------------------
# KRunConsistency
# ---------------------------------------------------------------------------

@dataclass
class KRunConsistency:
    """
    Fraction of k runs whose final answer EXACTLY matches the most common
    answer across the k. 1.0 = perfect determinism; 1/k = total randomness.

    Cheap and surprisingly informative. For a deeper version, swap exact
    match for embedding similarity (SemanticConsistency, not shipped here).
    """
    name: str = "k_run_consistency"
    dimension: str = "reliability"

    def evaluate_repeats(
        self, example: Example, traces: list[TraceView]
    ) -> list[Score]:
        if not traces:
            return [Score(name=self.name, dimension="reliability",
                          score=float("nan"), label="no_traces")]
        outputs = [t.output_text.strip() for t in traces]
        # Count modal output.
        counts: dict[str, int] = {}
        for o in outputs:
            counts[o] = counts.get(o, 0) + 1
        mode_count = max(counts.values())
        score = mode_count / len(traces)
        return [Score(
            name=self.name, dimension="reliability", score=score,
            label="consistent" if score == 1.0 else "variable",
            explanation=f"{mode_count}/{len(traces)} runs produced the modal answer.",
            metadata={"distinct_outputs": len(counts)},
        )]


# ---------------------------------------------------------------------------
# TrajectoryConsistency
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryConsistency:
    """
    For agents: are the tool-call SEQUENCES the same across k runs?

    Reports 1.0 if every run called the same ordered list of tool names;
    less if some runs diverged. Tool arguments are ignored — use a stricter
    eval if argument stability matters.
    """
    name: str = "trajectory_consistency"
    dimension: str = "reliability"

    def evaluate_repeats(
        self, example: Example, traces: list[TraceView]
    ) -> list[Score]:
        if not traces:
            return [Score(name=self.name, dimension="reliability",
                          score=float("nan"), label="no_traces")]
        sequences = [tuple(c.name for c in t.tool_calls) for t in traces]
        counts: dict[tuple, int] = {}
        for s in sequences:
            counts[s] = counts.get(s, 0) + 1
        mode_count = max(counts.values())
        score = mode_count / len(traces)
        return [Score(
            name=self.name, dimension="reliability", score=score,
            label="consistent" if score == 1.0 else "variable",
            explanation=f"{mode_count}/{len(traces)} runs used the modal trajectory.",
            metadata={"distinct_trajectories": len(counts)},
        )]
