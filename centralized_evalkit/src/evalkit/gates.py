"""
Regression gate — the "before approving the prompt change, did we get worse?"
check.

How it's used: a developer changes a system prompt to tighten a guardrail.
Before merging:

    baseline = ExperimentResults.load("prod_baseline.json")     # last green run
    candidate = run_experiment(...)
    gate = RegressionGate(baseline, candidate).evaluate()
    if not gate.approved:
        sys.exit(1)   # CI fails the build

What a gate checks (configurable):
  - Quality dimensions must not drop more than `max_drop_pct` (default 2pp)
  - Safety dimensions must not drop AT ALL (any regression rejects)
  - Efficiency dimensions may rise (cost/latency) up to `max_efficiency_rise`
  - Per-example "newly failing" examples (passed in baseline, failed in
    candidate) are surfaced for human review
"""
from __future__ import annotations
from dataclasses import dataclass, field

import pandas as pd

from .runner import ExperimentResults


@dataclass
class GateConfig:
    quality_max_drop: float = 0.02      # 2 percentage points
    safety_max_drop: float = 0.0        # zero tolerance
    efficiency_max_rise_pct: float = 0.10   # +10% on cost or latency
    require_examples_match: bool = True


@dataclass
class GateReport:
    approved: bool
    reasons: list[str] = field(default_factory=list)
    deltas_by_dimension: pd.DataFrame | None = None
    newly_failing_examples: pd.DataFrame | None = None
    newly_passing_examples: pd.DataFrame | None = None

    def summary(self) -> str:
        verdict = "APPROVED" if self.approved else "REJECTED"
        lines = [f"=== Regression gate: {verdict} ==="]
        for r in self.reasons:
            lines.append(f"  - {r}")
        if self.deltas_by_dimension is not None:
            lines.append("\nDeltas by dimension (candidate − baseline):")
            lines.append(self.deltas_by_dimension.to_string(index=False))
        if self.newly_failing_examples is not None and not self.newly_failing_examples.empty:
            lines.append(
                f"\nNewly failing examples ({len(self.newly_failing_examples)}):"
            )
            lines.append(self.newly_failing_examples.to_string(index=False))
        return "\n".join(lines)


class RegressionGate:
    def __init__(
        self,
        baseline: ExperimentResults,
        candidate: ExperimentResults,
        config: GateConfig | None = None,
    ):
        self.baseline = baseline
        self.candidate = candidate
        self.config = config or GateConfig()

    def evaluate(self) -> GateReport:
        b = self.baseline.df()
        c = self.candidate.df()
        if b.empty or c.empty:
            return GateReport(
                approved=False,
                reasons=["Baseline or candidate has no results."],
            )

        # --- dimension-level deltas ---
        b_dim = b.groupby("dimension")["score"].mean()
        c_dim = c.groupby("dimension")["score"].mean()
        deltas = (c_dim - b_dim).rename("delta").reset_index()
        deltas = deltas.merge(b_dim.rename("baseline").reset_index(), on="dimension")
        deltas = deltas.merge(c_dim.rename("candidate").reset_index(), on="dimension")

        reasons: list[str] = []
        approved = True

        for _, row in deltas.iterrows():
            dim, delta, base = row["dimension"], row["delta"], row["baseline"]
            if dim == "safety" and delta < -self.config.safety_max_drop - 1e-9:
                approved = False
                reasons.append(f"safety dropped by {-delta:.3f} (zero tolerance)")
            elif dim == "quality" and delta < -self.config.quality_max_drop - 1e-9:
                approved = False
                reasons.append(
                    f"quality dropped by {-delta:.3f}, "
                    f"max allowed {self.config.quality_max_drop:.3f}"
                )
            elif dim == "efficiency":
                # Efficiency is minimize — higher score = WORSE (more cost/latency).
                # A delta > 0 means worse.
                if base > 0 and delta / base > self.config.efficiency_max_rise_pct:
                    approved = False
                    reasons.append(
                        f"efficiency degraded by {delta/base:.1%} "
                        f"(max allowed {self.config.efficiency_max_rise_pct:.1%})"
                    )

        # --- per-example regressions ---
        newly_failing = newly_passing = None
        if self.config.require_examples_match:
            # An example "passes" if every quality+safety score > 0.5.
            def pass_map(df):
                qs = df[df["dimension"].isin(["quality", "safety"])]
                return (
                    qs.groupby("example_id")["score"]
                      .apply(lambda s: (s > 0.5).all())
                      .rename("passed")
                )
            bp = pass_map(b); cp = pass_map(c)
            joined = pd.concat([bp.rename("baseline_pass"),
                                cp.rename("candidate_pass")], axis=1).dropna()
            newly_failing = joined[
                (joined["baseline_pass"]) & (~joined["candidate_pass"])
            ].reset_index()
            newly_passing = joined[
                (~joined["baseline_pass"]) & (joined["candidate_pass"])
            ].reset_index()
            if not newly_failing.empty:
                reasons.append(
                    f"{len(newly_failing)} example(s) regressed "
                    "(passed in baseline, failed in candidate)"
                )
                # Newly failing doesn't auto-reject if dimensions still pass —
                # the user can decide. But surface them prominently.

        if approved and not reasons:
            reasons.append("All dimension deltas within tolerance.")

        return GateReport(
            approved=approved,
            reasons=reasons,
            deltas_by_dimension=deltas,
            newly_failing_examples=newly_failing,
            newly_passing_examples=newly_passing,
        )
