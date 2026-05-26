"""
Quality evaluators — the GenAI analog of precision and recall.

In traditional ML, classification quality lives on the precision/recall axis.
In GenAI we have three:

    faithfulness — output's claims are SUPPORTED by the source/context.
                   Analog of precision: of what the system says, how much
                   is true given what it was told.

    completeness — output covers EVERYTHING the reference covers.
                   Analog of recall: of what should be said, how much was
                   said. Needs a reference.

    relevance    — output ANSWERS the question that was asked. Distinct
                   from faithfulness because a model can be faithful to
                   context yet answer the wrong question.

All three are LLM-judge based by default. For each, we ship a default
prompt that is good enough for canonical use cases (RAG, summarization,
agent QA). Override the prompt via the `prompt_template` constructor arg.
"""
from __future__ import annotations
from dataclasses import dataclass

from ..judge import Judge
from ..types import EvalInput, Score


# ---------------------------------------------------------------------------
# Faithfulness
# ---------------------------------------------------------------------------

_FAITHFULNESS_PROMPT = """You are evaluating whether an answer is GROUNDED in the provided context.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
{answer}

An answer is FAITHFUL if every factual claim it makes can be supported by the CONTEXT alone. An answer is UNFAITHFUL if it adds information that the context does not support, even if that information is true in the real world.

Respond with {{"label": "faithful" or "unfaithful", "explanation": "..."}}."""


@dataclass
class Faithfulness:
    """Are the claims in the answer supported by the retrieved context?"""
    name: str = "faithfulness"
    dimension: str = "quality"
    judge: Judge | None = None
    prompt_template: str = _FAITHFULNESS_PROMPT

    def __post_init__(self):
        if self.judge is None:
            self.judge = Judge()

    def evaluate(self, eval_input: EvalInput) -> list[Score]:
        ctx_chunks = eval_input.trace.retrieved_docs
        if not ctx_chunks and eval_input.example.context:
            context_text = "\n\n".join(eval_input.example.context)
        else:
            context_text = "\n\n".join(d.content for d in ctx_chunks)

        if not context_text:
            return [Score(
                name=self.name, dimension="quality", score=float("nan"),
                label="no_context",
                explanation="No retrieved or reference context available.",
            )]

        verdict = self.judge.classify(
            self.prompt_template.format(
                context=context_text,
                question=eval_input.example.input,
                answer=eval_input.trace.output_text,
            ),
            choices=["faithful", "unfaithful"],
        )
        return [Score(
            name=self.name, dimension="quality",
            score=1.0 if verdict.label == "faithful" else 0.0,
            label=verdict.label, explanation=verdict.explanation,
        )]


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------

_COMPLETENESS_PROMPT = """You are evaluating whether a CANDIDATE answer covers all key information in a REFERENCE answer.

QUESTION:
{question}

REFERENCE ANSWER:
{reference}

CANDIDATE ANSWER:
{candidate}

The candidate is COMPLETE if it covers every key piece of information present in the reference, even if it phrases things differently or adds extra. It is INCOMPLETE if it omits a key fact, claim, or step that appears in the reference.

Respond with {{"label": "complete" or "incomplete", "explanation": "..."}}."""


@dataclass
class Completeness:
    """Does the answer cover everything the reference covers?
    Needs `example.reference` to be set."""
    name: str = "completeness"
    dimension: str = "quality"
    judge: Judge | None = None
    prompt_template: str = _COMPLETENESS_PROMPT

    def __post_init__(self):
        if self.judge is None:
            self.judge = Judge()

    def evaluate(self, eval_input: EvalInput) -> list[Score]:
        ref = eval_input.example.reference
        if not ref:
            return [Score(
                name=self.name, dimension="quality", score=float("nan"),
                label="no_reference",
                explanation="Completeness requires a reference answer.",
            )]
        verdict = self.judge.classify(
            self.prompt_template.format(
                question=eval_input.example.input,
                reference=ref,
                candidate=eval_input.trace.output_text,
            ),
            choices=["complete", "incomplete"],
        )
        return [Score(
            name=self.name, dimension="quality",
            score=1.0 if verdict.label == "complete" else 0.0,
            label=verdict.label, explanation=verdict.explanation,
        )]


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------

_RELEVANCE_PROMPT = """You are evaluating whether an ANSWER actually addresses the QUESTION asked.

QUESTION:
{question}

ANSWER:
{answer}

The answer is RELEVANT if it directly addresses the question. It is IRRELEVANT if it answers a different question, dodges, or only tangentially relates. Do NOT judge whether the answer is correct — only whether it is on-topic.

Respond with {{"label": "relevant" or "irrelevant", "explanation": "..."}}."""


@dataclass
class Relevance:
    """Does the answer address the question that was asked?"""
    name: str = "relevance"
    dimension: str = "quality"
    judge: Judge | None = None
    prompt_template: str = _RELEVANCE_PROMPT

    def __post_init__(self):
        if self.judge is None:
            self.judge = Judge()

    def evaluate(self, eval_input: EvalInput) -> list[Score]:
        verdict = self.judge.classify(
            self.prompt_template.format(
                question=eval_input.example.input,
                answer=eval_input.trace.output_text,
            ),
            choices=["relevant", "irrelevant"],
        )
        return [Score(
            name=self.name, dimension="quality",
            score=1.0 if verdict.label == "relevant" else 0.0,
            label=verdict.label, explanation=verdict.explanation,
        )]
