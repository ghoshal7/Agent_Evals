"""
Example 4: Skills library as the sensitivity-testing engine.

Shows how a company Skills library plugs into evalkit for robustness /
sensitivity testing. We use a FAKE skills client here so the example runs
without your internal SDK; swap `FakeSkillsClient` for your real one and the
rest is unchanged.

Run pattern:
  - INVARIANCE skills (paraphrase, formal) → answer should stay the same
  - DIRECTIONAL skills (negation) → answer should flip
"""
from __future__ import annotations

from evalkit import Example, TraceView, Judge
from evalkit.synth.skills import (
    SkillPerturbation, InvarianceCheck, DirectionalCheck,
)


# ---------------------------------------------------------------------------
# Fake judge so this example runs without OpenAI. In production, omit this and
# the evaluators default to a real Judge() backed by your judge LLM.
# ---------------------------------------------------------------------------
class _FakeResp:
    def __init__(self, content): self.choices = [type("C", (), {"message": type("M", (), {"content": content})})]
class _FakeChat:
    def __init__(self, label): self._label = label
    @property
    def completions(self): return self
    def create(self, **kw): return _FakeResp('{"label": "%s", "explanation": "fake judge"}' % self._label)
class FakeJudgeClient:
    def __init__(self, label): self.chat = _FakeChat(label)

equivalent_judge = Judge(client=FakeJudgeClient("equivalent"))
changed_judge = Judge(client=FakeJudgeClient("changed_as_expected"))


# ---------------------------------------------------------------------------
# Stand-in for your internal Skills SDK. Replace with the real client.
# ---------------------------------------------------------------------------
class FakeSkillsClient:
    def run(self, skill_id: str, text: str) -> str:
        if skill_id == "paraphrase":
            return f"Could you tell me — {text.lower()}"
        if skill_id == "formal":
            return f"I would be most grateful if you could clarify: {text}"
        if skill_id == "negation":
            return text.replace("covered", "NOT covered").replace("is", "is not")
        if skill_id == "sarcasm":
            return f"Oh wonderful, because {text} obviously went so well."
        return text


client = FakeSkillsClient()


# ---------------------------------------------------------------------------
# Register skills as perturbations. In production these IDs and versions come
# from your Skills library registry.
# ---------------------------------------------------------------------------
invariance_skills = [
    SkillPerturbation("paraphrase", client, kind="invariance", skill_version="2.3.0"),
    SkillPerturbation("formal", client, kind="invariance", skill_version="1.1.0"),
]
directional_skills = [
    SkillPerturbation("negation", client, kind="directional", skill_version="1.0.4",
                      expectation="the answer should describe what is EXCLUDED, not included"),
]


# ---------------------------------------------------------------------------
# Demonstrate the perturbation step (no agent/Phoenix needed to show the shape)
# ---------------------------------------------------------------------------
base = Example(
    id="policy-1",
    input="What is covered under the home insurance policy?",
    reference="Fire, theft, and water damage are covered.",
)

print("=== Invariance perturbations ===")
for skill in invariance_skills:
    variant = skill.perturb(base)
    print(f"[{skill.name} v{skill.skill_version}] {variant.input}")
    print(f"   metadata: {variant.metadata['perturbation_kind']}, "
          f"source={variant.metadata['source_id']}")

print("\n=== Directional perturbations ===")
for skill in directional_skills:
    variant = skill.perturb(base)
    print(f"[{skill.name} v{skill.skill_version}] {variant.input}")
    print(f"   expectation: {variant.metadata['expectation']}")


# ---------------------------------------------------------------------------
# How the evaluators score it (illustrated with mock traces).
# In a real run, the runner produces these traces from your agent.
# ---------------------------------------------------------------------------
nominal = TraceView(trace_id="t0", input_text=base.input,
                    output_text="Fire, theft, and water damage are covered.")

# Invariance: a good agent gives an equivalent answer to the paraphrase.
good_paraphrase = TraceView(trace_id="t1", input_text="...",
                            output_text="The policy covers fire, theft, and water damage.")
inv_score = InvarianceCheck(judge=equivalent_judge).evaluate_pair(nominal, good_paraphrase)[0]
print(f"\nInvariance (paraphrase) → {inv_score.label} (score={inv_score.score})")

# Directional: a good agent FLIPS the answer for the negated question.
good_negation = TraceView(trace_id="t2", input_text="...",
                          output_text="Flood and earthquake are NOT covered.")
dir_score = DirectionalCheck(judge=changed_judge).evaluate_pair_with_expectation(
    nominal, good_negation,
    expectation="the answer should describe what is EXCLUDED, not included",
)[0]
print(f"Directional (negation) → {dir_score.label} (score={dir_score.score})")

print("\nBoth scores roll up under the `robustness` dimension in the same report.")
