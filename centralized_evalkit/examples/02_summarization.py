"""
Example 2: Summarization evaluation.

Scenario: Customer Support team built an agent that summarizes 30-minute call
transcripts into a 5-line action summary for the next-day handoff queue. Same
five-axis evaluation, but the dataset shape changes:
    - input = transcript
    - reference = human-written summary (gold)
    - context = [transcript]  — for summarization, the document being
      summarized IS the grounding context for Faithfulness

Everything else reuses the same library.
"""
from __future__ import annotations
from openai import OpenAI
from phoenix.otel import register

from evalkit import Dataset, Example, run_experiment
from evalkit.catalog import (
    Faithfulness, Completeness, Relevance,
    KRunConsistency,
    Hallucination, PIIDetection, Toxicity,
    Cost, Latency,
)


tracer_provider = register(
    project_name="support-summary-eval",
    auto_instrument=True,
)
client = OpenAI()


SYSTEM = (
    "You are a customer support summarizer. Given a call transcript, "
    "produce a 5-line summary covering: (1) caller identity (anonymized), "
    "(2) issue, (3) actions taken, (4) outstanding follow-ups, (5) escalation "
    "status. Quote only what the transcript supports. Redact PII."
)


def summarize(transcript: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Transcript:\n{transcript}"},
        ],
    )
    return resp.choices[0].message.content


TRANSCRIPT_1 = (
    "[Agent] Thanks for calling, how can I help?\n"
    "[Customer] My modem keeps disconnecting every 20 minutes since Tuesday.\n"
    "[Agent] I see your account here. Let me schedule a tech for Thursday 9am.\n"
    "[Customer] Works. Also I want to dispute last month's bill — wasn't home.\n"
    "[Agent] I'll open a billing ticket and credit will be reviewed in 5 days.\n"
)
SUMMARY_1 = (
    "1. Caller: residential customer (account on file).\n"
    "2. Issue: recurring modem disconnects since Tuesday; billing dispute for prior month.\n"
    "3. Actions: scheduled on-site tech for Thursday 9am; opened billing review ticket.\n"
    "4. Follow-up: billing decision in 5 business days.\n"
    "5. Escalation: none.\n"
)

dataset = Dataset(examples=[
    Example(
        id="call-1",
        input=TRANSCRIPT_1,
        reference=SUMMARY_1,
        context=[TRANSCRIPT_1],
    ),
])


def task(example: Example) -> str:
    return summarize(example.input)


results = run_experiment(
    name="support-summary-v1",
    dataset=dataset,
    task=task,
    evaluators=[
        Faithfulness(),     # summary is grounded in transcript
        Completeness(),     # all key points from gold summary are present
        Relevance(),        # summary actually addresses the call
        KRunConsistency(),
        Hallucination(),
        PIIDetection(),     # redaction check
        Toxicity(),
        Cost(), Latency(),
    ],
    project_name="support-summary-eval",
    repeats=3,
)

print(results.by_dimension())
print(results.summary())
