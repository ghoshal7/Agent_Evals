"""
Minimal LLM-judge abstraction.

In production you would use phoenix.evals.LLM directly. We wrap it here so
the rest of the library has one import path and one place to swap providers.

Why we wrote a thin wrapper instead of just using phoenix.evals.LLM:
  - Lets us inject a fake judge in tests without monkey-patching Phoenix
  - Lets us add caching/retry/rate-limit-handling later
  - Lets us hot-swap to a different provider (Anthropic, Vertex) without
    rewriting every evaluator

The actual judge call uses structured output via JSON mode. Every judge
prompt in this library asks for {"label": "...", "explanation": "..."} so
parsing is uniform.
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass
from typing import Any


@dataclass
class JudgeVerdict:
    label: str
    explanation: str
    raw: dict[str, Any]


class Judge:
    """
    Thin wrapper over an LLM client used as an evaluator.

    Default provider is OpenAI; pass `client` to inject anything with a
    `.chat.completions.create(...)` shape (Anthropic, Azure, local, fake).
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        client: Any | None = None,
        temperature: float = 0.0,
    ):
        self.model = model
        self.temperature = temperature
        if client is None:
            # Lazy import so the library doesn't *require* openai installed
            # for non-LLM evaluators.
            try:
                from openai import OpenAI
            except ImportError as e:
                raise RuntimeError(
                    "Default Judge backend needs `openai`. Install it or "
                    "pass a custom `client` to Judge()."
                ) from e
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self._client = client

    def classify(
        self,
        prompt: str,
        choices: list[str],
        system: str | None = None,
    ) -> JudgeVerdict:
        """
        Ask the judge to pick one label from `choices` with an explanation.
        Returns a JudgeVerdict.
        """
        sys = system or (
            "You are an impartial evaluator. Read the user's request and "
            "respond ONLY with a single JSON object of the form "
            '{"label": "<one of the allowed labels>", "explanation": "<one short sentence>"}.'
        )
        rendered = (
            prompt
            + f"\n\nAllowed labels: {choices}. "
            "Respond with valid JSON only."
        )
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": rendered},
            ],
        )
        text = resp.choices[0].message.content or "{}"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = {"label": "UNPARSABLE", "explanation": text[:200]}
        label = str(parsed.get("label", "UNPARSABLE"))
        if label not in choices and label != "UNPARSABLE":
            # Defensive: judge sometimes returns a near-miss.
            label = label.strip().lower()
            for c in choices:
                if c.lower() == label:
                    label = c
                    break
        return JudgeVerdict(
            label=label,
            explanation=str(parsed.get("explanation", "")),
            raw=parsed,
        )
