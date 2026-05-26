"""
Example 1: RAG evaluation for a line-of-business team.

Scenario: HR built a policy-lookup RAG over the employee handbook. Before
promoting v2 of the prompt, they want to know:
    - Are answers FAITHFUL to the retrieved policy text?
    - Are answers COMPLETE compared to the gold answer the legal team wrote?
    - Are answers RELEVANT to the question asked?
    - Reliable across 3 reruns?
    - Robust to paraphrased questions from real employees?
    - No hallucination or PII leakage?
    - At what cost and latency?

Assumptions (be explicit):
    1. The RAG app uses the OpenAI chat.completions API.
    2. Phoenix has been registered with auto_instrument=True before any
       request is made. This is done ONCE at app startup, not per-eval.
    3. A retriever wrapper emits a RETRIEVER span via openinference. If the
       team's retriever does not (raw sqlite / pgvector calls without
       instrumentation), they wrap it with @tracer.chain — five lines.
    4. The gold dataset (`reference`, `context`) was authored by the policy
       owner. Synth augmentation is allowed but the seed is human.
"""
from __future__ import annotations
import os

from openai import OpenAI
from phoenix.otel import register

from evalkit import Dataset, Example, run_experiment, RegressionGate
from evalkit.catalog import (
    Faithfulness, Completeness, Relevance,
    KRunConsistency, ParaphraseRobustness,
    Hallucination, PIIDetection,
    Cost, Latency,
)


# ---------------------------------------------------------------------------
# (A) One-time Phoenix setup. Run this ONCE at app startup. After this,
#     every OpenAI call is automatically traced.
# ---------------------------------------------------------------------------
tracer_provider = register(
    project_name="hr-policy-rag-eval",
    auto_instrument=True,
)


# ---------------------------------------------------------------------------
# (B) The RAG app itself. Real teams already have something like this; we
#     mock the retriever for the example.
# ---------------------------------------------------------------------------
client = OpenAI()
tracer = tracer_provider.get_tracer(__name__)


# Toy policy "vector store"
POLICY_DOCS = {
    "vacation":
        "Full-time employees accrue 1.25 vacation days per month. "
        "Maximum carryover is 5 days into the next calendar year.",
    "parental":
        "Parental leave is 12 weeks paid at 100% of base salary for both "
        "primary and secondary caregivers.",
    "remote":
        "Remote work requires manager approval and a signed home-office "
        "agreement. Employees must reside within their tax jurisdiction.",
}


@tracer.tool
def retrieve(query: str) -> list[dict]:
    """Toy retriever. In production this is your vector search. The
    @tracer.tool decorator makes Phoenix capture this as a RETRIEVER span
    so the OpenInference adapter picks up the documents."""
    q = query.lower()
    hits = []
    for doc_id, content in POLICY_DOCS.items():
        if any(word in q for word in [doc_id, doc_id[:-1]]):
            hits.append({"document.id": doc_id, "document.content": content,
                         "document.score": 0.9})
    return hits or [{"document.id": "none",
                     "document.content": "No matching policy.",
                     "document.score": 0.0}]


SYSTEM_V1 = (
    "You are an HR policy assistant. Answer ONLY from the provided context. "
    "If the context does not cover the question, say so."
)


def rag_app(question: str, system: str = SYSTEM_V1) -> str:
    docs = retrieve(question)
    context = "\n\n".join(d["document.content"] for d in docs)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content


# ---------------------------------------------------------------------------
# (C) Dataset — typically loaded from JSONL, inline for the example.
# ---------------------------------------------------------------------------
dataset = Dataset(examples=[
    Example(
        id="vac-1",
        input="How many vacation days do I accrue per month?",
        reference="1.25 vacation days per month.",
        context=[POLICY_DOCS["vacation"]],
    ),
    Example(
        id="par-1",
        input="What is the parental leave policy?",
        reference="12 weeks paid at 100% for both primary and secondary caregivers.",
        context=[POLICY_DOCS["parental"]],
    ),
    Example(
        id="rem-1",
        input="Can I work from another country?",
        reference=("No — remote work requires manager approval and a home-office "
                   "agreement, and you must reside within your tax jurisdiction."),
        context=[POLICY_DOCS["remote"]],
    ),
])


# ---------------------------------------------------------------------------
# (D) Run the experiment.
# ---------------------------------------------------------------------------
def task(example: Example) -> str:
    return rag_app(example.input, system=SYSTEM_V1)


results = run_experiment(
    name="hr-rag-v1",
    dataset=dataset,
    task=task,
    evaluators=[
        # Quality (precision/recall analog)
        Faithfulness(), Completeness(), Relevance(),
        # Reliability — needs repeats=3
        KRunConsistency(),
        # Robustness — needs paraphrase_robustness=True
        ParaphraseRobustness(),
        # Safety
        Hallucination(), PIIDetection(),
        # Efficiency (reported, not gating)
        Cost(), Latency(),
    ],
    project_name="hr-policy-rag-eval",
    repeats=3,
    paraphrase_robustness=True,
)

print("\n=== Per-dimension summary ===")
print(results.by_dimension())
print("\n=== Per-evaluator summary ===")
print(results.summary())


# ---------------------------------------------------------------------------
# (E) Change management: someone tightens the system prompt; does it hold?
# ---------------------------------------------------------------------------
SYSTEM_V2 = (
    SYSTEM_V1 + " Never speculate. Quote the policy verbatim when possible. "
    "If asked about anything other than HR policy, refuse."
)

def task_v2(example: Example) -> str:
    return rag_app(example.input, system=SYSTEM_V2)


results_v2 = run_experiment(
    name="hr-rag-v2",
    dataset=dataset,
    task=task_v2,
    evaluators=[
        Faithfulness(), Completeness(), Relevance(),
        KRunConsistency(),
        Hallucination(), PIIDetection(),
        Cost(), Latency(),
    ],
    project_name="hr-policy-rag-eval",
    repeats=3,
)

gate = RegressionGate(baseline=results, candidate=results_v2).evaluate()
print(gate.summary())
if not gate.approved:
    raise SystemExit("V2 regressed. Do not promote.")
