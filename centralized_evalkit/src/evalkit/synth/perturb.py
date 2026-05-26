"""
LLM-driven paraphrase perturbation.

Produces a paraphrased copy of every example for robustness testing. The
runner then runs the original and the paraphrase through the same agent
and feeds the (nominal_trace, perturbed_trace) pair to ParaphraseRobustness.
"""
from __future__ import annotations
from dataclasses import dataclass

from ..judge import Judge
from ..types import Example


@dataclass
class ParaphrasePerturbation:
    """Returns a new Example whose `input` is a paraphrase of the original."""
    name: str = "paraphrase"
    judge: Judge | None = None

    def __post_init__(self):
        if self.judge is None:
            self.judge = Judge()

    def perturb(self, example: Example) -> Example:
        new_text = self.judge._client.chat.completions.create(
            model=self.judge.model,
            temperature=0.7,
            messages=[
                {"role": "system",
                 "content": "Rewrite the user's message in different words, "
                            "preserving meaning exactly. Output only the "
                            "rewritten text, no preamble."},
                {"role": "user", "content": example.input},
            ],
        ).choices[0].message.content.strip()
        return Example(
            id=f"{example.id}::paraphrase",
            input=new_text,
            reference=example.reference,
            context=example.context,
            expected_tools=example.expected_tools,
            metadata={**example.metadata, "perturbation": "paraphrase",
                      "source_id": example.id},
        )
