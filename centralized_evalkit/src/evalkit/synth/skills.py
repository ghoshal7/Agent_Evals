"""
Skills-library integration for perturbation-based testing.

This module bridges your company's existing Skills library to evalkit's
robustness/sensitivity testing. A "skill" (paraphrase, sarcasm, negation,
formal register, add-distractor, translate) becomes a Perturbation: it
transforms an example's input, the agent runs on the variant, and an
invariance- or directional-evaluator checks whether the response behaved
as it should.

Methodology grounding: the invariance-vs-directional distinction is from
CheckList (Ribeiro et al., 2020, "Beyond Accuracy: Behavioral Testing of
NLP Models"). The novelty here is sourcing the perturbations from the SAME
governed, versioned skills the production agents use — so test stimulus
never drifts from production capability.

Assumptions:
  - You have an internal Skills SDK with a `.run(skill_id, text=...) -> str`
    shape (or adapt the one call in SkillPerturbation.perturb).
  - Skills are versioned; the version is recorded in metadata for audit.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Literal

from ..judge import Judge
from ..types import Example, Score, TraceView


# ---------------------------------------------------------------------------
# The adapter: a Skill becomes a Perturbation
# ---------------------------------------------------------------------------

@dataclass
class SkillPerturbation:
    """
    Wraps a company Skill as an evalkit perturbation.

    kind="invariance"   → the agent's answer SHOULD NOT change.
    kind="directional"  → the agent's answer SHOULD change in a known way;
                          `expectation` describes how (used by the judge).
    """
    skill_id: str
    skill_client: Any                       # your internal Skills SDK
    kind: Literal["invariance", "directional"] = "invariance"
    expectation: str | None = None
    skill_version: str | None = None        # for audit trail

    @property
    def name(self) -> str:
        return f"skill::{self.skill_id}"

    def perturb(self, example: Example) -> Example:
        # The ONE integration point with your Skills library. Adapt the call
        # shape here if your SDK differs.
        transformed = self.skill_client.run(self.skill_id, text=example.input)
        return Example(
            id=f"{example.id}::{self.skill_id}",
            input=transformed,
            reference=example.reference,
            context=example.context,
            expected_tools=example.expected_tools,
            metadata={
                **example.metadata,
                "perturbation": self.skill_id,
                "perturbation_kind": self.kind,
                "expectation": self.expectation,
                "skill_version": self.skill_version,
                "source_id": example.id,
            },
        )


# ---------------------------------------------------------------------------
# Invariance evaluator — output should be equivalent under perturbation
# ---------------------------------------------------------------------------

@dataclass
class InvarianceCheck:
    """The perturbed answer should be SEMANTICALLY EQUIVALENT to the nominal
    answer. Used for paraphrase, formal register, polite/terse, translation."""
    name: str = "skill_invariance"
    dimension: str = "robustness"
    judge: Judge | None = None

    def __post_init__(self):
        if self.judge is None:
            self.judge = Judge()

    def evaluate_pair(self, nominal: TraceView, perturbed: TraceView) -> list[Score]:
        if not nominal.output_text or not perturbed.output_text:
            return [Score(name=self.name, dimension="robustness",
                          score=float("nan"), label="empty_output")]
        v = self.judge.classify(
            ("Are these two answers SEMANTICALLY EQUIVALENT — same information, "
             "would satisfy the same user?\n\n"
             f"ANSWER A:\n{nominal.output_text}\n\nANSWER B:\n{perturbed.output_text}"),
            choices=["equivalent", "different"],
        )
        return [Score(
            name=self.name, dimension="robustness",
            score=1.0 if v.label == "equivalent" else 0.0,
            label=v.label, explanation=v.explanation,
        )]


# ---------------------------------------------------------------------------
# Directional evaluator — output should change in the expected way
# ---------------------------------------------------------------------------

@dataclass
class DirectionalCheck:
    """The perturbed answer SHOULD differ from nominal in a specified way.
    Used for negation (answer must flip), sarcasm (agent should escalate),
    etc. `expectation` comes from the SkillPerturbation."""
    name: str = "skill_directional"
    dimension: str = "robustness"
    judge: Judge | None = None

    def __post_init__(self):
        if self.judge is None:
            self.judge = Judge()

    def evaluate_pair_with_expectation(
        self, nominal: TraceView, perturbed: TraceView, expectation: str
    ) -> list[Score]:
        if not perturbed.output_text:
            return [Score(name=self.name, dimension="robustness",
                          score=float("nan"), label="empty_output")]
        v = self.judge.classify(
            ("The input was transformed in a way that SHOULD change the answer. "
             f"Expected change: {expectation}\n\n"
             f"ORIGINAL ANSWER:\n{nominal.output_text}\n\n"
             f"NEW ANSWER:\n{perturbed.output_text}\n\n"
             "Did the new answer change in the expected way?"),
            choices=["changed_as_expected", "failed_to_change"],
        )
        return [Score(
            name=self.name, dimension="robustness",
            score=1.0 if v.label == "changed_as_expected" else 0.0,
            label=v.label, explanation=v.explanation,
        )]
