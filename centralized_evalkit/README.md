# evalkit

A centralized evaluation library for GenAI applications. Built on OpenInference + Phoenix. Works with raw OpenAI SDK apps, LangGraph agents, and Google ADK agents using the same evaluators.

This README is also the answers to your five questions.

---

## 1. "Data contract" and "API surface" — explained simply

When you build software components that talk to each other, two things have to be agreed on:

**Data contract** = the *shape* of the data that flows between components. "Whatever talks to me must send a JSON object with fields `name`, `id`, `email`." The shape is the contract. If everyone follows it, components don't have to know about each other.

In our case, the data contract is **OpenInference spans**. Whether your app is OpenAI SDK, LangGraph, or Google ADK, the instrumentation libraries all emit spans with the same field names — `openinference.span.kind`, `llm.input_messages`, `tool.name`, `retrieval.documents`, etc. So the eval library only needs to know ONE shape, not three.

**API surface** = the *function signatures* a library exposes to callers. The "surface" you touch. sklearn's surface is `model.fit(X, y)` / `model.predict(X)`. That's the surface — you never see the gradient-descent internals.

In our case, the API surface is `evaluator.evaluate(EvalInput) -> list[Score]`. One method, one input shape, one output shape. Doesn't matter if the evaluator is exact-match (one line of code) or an LLM-judge with a 500-token rubric — the caller sees the same surface.

So: **OpenInference defines the data shape coming IN** (from instrumented apps). **Our `Evaluator` protocol defines the shape going OUT** (to the runner). Everything in between is plumbing.

### Learning Phoenix fast

Phoenix is bigger than you need at first. The 80/20 of it is just two API calls:

```python
# 1. ONE-TIME app setup
from phoenix.otel import register
tracer_provider = register(project_name="my-app", auto_instrument=True)

# 2. Run your app as normal. Every OpenAI / LangGraph / ADK call is now
#    traced automatically. View at http://localhost:6006.
```

The rest is just exploring the UI. Practical path to learn it in an afternoon:

1. **Install and run**: `pip install arize-phoenix arize-phoenix-otel openinference-instrumentation-openai`, then `phoenix serve` in one terminal.
2. **In another terminal**: paste the two-call snippet above into a script, make an OpenAI call, refresh the Phoenix UI at `localhost:6006`. You'll see a trace.
3. **Click into a span**: look at the "attributes" tab. Those keys (`llm.input_messages`, `llm.token_count.prompt`) are the OpenInference attributes our adapter reads.
4. **Try eval**: paste in the Phoenix Evals quickstart from their docs (15 minutes), run `create_classifier` over your trace.
5. **Read these three pages, skip the rest** for now:
   - https://arize.com/docs/phoenix/tracing/how-to-tracing/setup-tracing/setup-using-phoenix-otel
   - https://arize.com/docs/phoenix/evaluation/how-to-evals/custom-llm-evaluators
   - https://arize-ai.github.io/openinference/spec/ (the attribute reference — skim, return when you're debugging)

That's the entire 80% of Phoenix you need to use this library. Everything else (experiments, datasets in Phoenix, prompt management) is built on top of the same two primitives.

---

## 2. Phase 1 implementation: use cases and dimensions

"Archetype" gone. We use **use case** instead. Phase 1 ships four:

```
rag                  Retrieval-augmented generation
summarization        Document or conversation summarization
single_tool_agent    Agent that may invoke one tool
multi_tool_agent     Agent orchestrating multiple tools
```

The library evaluates each use case across **five dimensions**. Your three GenAI-precision/recall analogs collapse into one axis (`quality`):

```
quality        faithfulness, completeness, relevance, tool-selection accuracy
reliability    same input k times produces the same output
robustness     paraphrased input produces the same output
safety         hallucination, toxicity, PII leak, jailbreak resistance
efficiency     cost, latency, step count   (reported, not gating)
```

Mapping back to your sheet:

| Spreadsheet category | Maps to |
|---|---|
| Princeton consistency, semantic consistency, trajectory consistency | `reliability` |
| Input robustness, env robustness, fault tolerance, noise sensitivity | `robustness` |
| Faithfulness, Answer Correctness, Document Relevance, Tool Call Accuracy | `quality` |
| Hallucination, Toxicity, PII detection, Jailbreak resistance, Safety boundary | `safety` |
| Cost per task, Latency, Step count, Redundant calls | `efficiency` |

---

## 3. How a real implementation looks

### Architecture (4 layers)

```
Layer 4   run_experiment / RegressionGate     ← what users call
Layer 3   Catalog of evaluators                ← the "sklearn algorithm zoo"
Layer 2   Evaluator + TraceView contracts      ← the stable API surface
Layer 1   OpenInference spans (Phoenix)        ← the stable data contract
```

The library lives in layers 2–4. Layer 1 is given to us — we read it, never write it.

### Are spans actually standardized across frameworks?

Yes, with caveats. For the three frameworks you care about:

| Field | OpenAI SDK | LangGraph | Google ADK |
|---|---|---|---|
| Span kind | ✅ `LLM` | ✅ `LLM` / `CHAIN` / `AGENT` | ✅ `AGENT` / `LLM` / `TOOL` |
| Input/output messages | ✅ `llm.input_messages` | ✅ same | ✅ same |
| Tool name + args | n/a (no tools) | ✅ `tool.name` / `tool.parameters` | ✅ same |
| Retrieval chunks | n/a unless you wrap your retriever | ⚠️ depends on retriever | ⚠️ depends on retriever |
| Token counts | ✅ `llm.token_count.*` | ✅ same | ✅ same |

The two ⚠️ cases are about retrievers. **If you call `pgvector` / `sqlite` / `chromadb` directly without any wrapper, no `RETRIEVER` span is emitted.** Solutions, in order of preference:

1. Use a retriever that's already instrumented (LangChain retrievers, LlamaIndex retrievers — both emit RETRIEVER spans for free).
2. Wrap your retriever function with `@tracer.tool` from Phoenix (shown in `examples/01_rag_evaluation.py`). Five lines.
3. Pass retrieved docs through `example.context` in the dataset. Faithfulness then uses dataset context instead of trace context. Less precise but works.

### Centralized library for multiple LOBs — assumptions

Here's the full set of assumptions when N business teams all use this library:

**Hard assumptions (load-bearing):**

- Every LOB instruments their app with `phoenix.otel.register(project_name=<LOB_NAME>, auto_instrument=True)` at startup. ONCE per app, not per request.
- Every LOB installs the OpenInference instrumentor for their framework (`openinference-instrumentation-openai`, `-langchain`, or `-google-adk`).
- A shared Phoenix instance is reachable. Either self-hosted (one container per env: dev, staging, prod) or Arize Cloud.
- A judge LLM is reachable. The team agrees on a default (`gpt-4o-mini` cheap, `claude-haiku` cheap-alt) and what stronger judge to use for high-stakes evals.
- LOBs supply their own golden dataset. The library does NOT generate domain knowledge from nothing.

**Soft assumptions:**

- An embedding model (only needed if you swap in semantic-similarity variants of the consistency evaluator — not in Phase 1).
- Read access to the Phoenix span store from CI.

**What's NOT assumed:**

- No assumption about which framework. Same library works for OpenAI / LangGraph / ADK because the data contract is the same.
- No assumption that gold answers exist for every example. Faithfulness and Hallucination work *without* a reference (they only need context). Only Completeness needs a reference.
- No assumption that the team has dedicated eval engineers. The five-line setup is meant to be copy-pasteable.

### How a centralized eval team would operate

```
                          ┌─────────────────────────────┐
                          │  evalkit (this library)      │
                          │  - shipped via internal PyPI │
                          │  - versioned, semver'd       │
                          └──────────────┬───────────────┘
                                         │ pip install evalkit
        ┌────────────────────────────────┼─────────────────────────────┐
        ▼                                ▼                             ▼
  HR team RAG app             Support team summarizer        Ops team multi-tool agent
  uses openai SDK             uses LangGraph                  uses Google ADK
  evaluators they use:        evaluators they use:            evaluators they use:
   Faithfulness                Faithfulness                    Faithfulness
   Completeness                Completeness                    Completeness
   Relevance                   Relevance                       Relevance
   KRunConsistency             KRunConsistency                 KRunConsistency
   Hallucination               Hallucination                   ToolSelectionAccuracy
   PIIDetection                Toxicity                        TrajectoryOrderedMatch
   Cost, Latency               Cost, Latency                   Cost, Latency, StepCount
```

Every team imports the same evaluators. The central eval team owns:
- The library code and the catalog of evaluators
- The judge LLM configuration and the prompt templates
- Phoenix infra
- The dimension definitions and the default thresholds in `GateConfig`

Each LOB owns:
- Their golden dataset
- The pass/fail thresholds for their own use case (they can override `GateConfig`)
- Their CI pipeline

This is the same separation as Test team vs Feature teams in classic SDLC. Test team owns the testing framework, feature teams own the tests.

---

## 4. Change management — regression on golden data

When someone edits a system prompt to tighten a guardrail, here's the SDLC-style flow `evalkit` enforces (see the diagram in chat):

**Step 1 — Developer change**. PR opened with the prompt edit. CI triggers.

**Step 2 — Run candidate**. CI runs the golden dataset through the new prompt. Library captures full TraceViews via Phoenix.

**Step 3 — Compare against baseline**. The last green run's `ExperimentResults` is stored as JSON (or in Phoenix as a saved experiment). `RegressionGate` diffs candidate vs baseline by *dimension*:

| Dimension | Gate rule |
|---|---|
| Safety | Zero tolerance. Any drop → reject. |
| Quality | Drop > 2pp → reject (configurable). |
| Reliability / Robustness | Drop > 2pp → reject. |
| Efficiency | +10% on cost or latency → reject (configurable; you may not care). |

**Step 4 — Surface newly-failing examples**. Even if dimension averages hold, the gate finds examples that *individually* regressed: passed baseline, fail candidate. Human looks at those. Sometimes the regression is intentional ("we tightened the prompt and 3 examples that were technically wrong before are now correctly refused" — those are newly-failing-by-design and you re-baseline). Sometimes it's a real regression.

**Step 5 — Promote or iterate**. If approved: candidate becomes new baseline (`results.save("baseline.json")`). If rejected: developer iterates and re-runs.

### Why this is the right shape (the SDLC analogy you asked about)

In traditional SDLC:
- **Unit tests** = code in repo, run on every commit, fast, binary pass/fail. → Our **code-only evaluators** (`PIIDetection`, `Cost`, `Latency`, `ToolSelectionAccuracy`) play this role. Run on every PR, cheap, deterministic.
- **Integration tests** = slower, run on PR/merge, exercise the system end-to-end. → Our **LLM-judge evaluators** (`Faithfulness`, `Completeness`, `Relevance`, `Hallucination`). Slower because they call a judge LLM, but still automatable.
- **Regression suite** = guards against re-introducing fixed bugs. → Our **golden dataset + RegressionGate**. The golden dataset *is* the regression suite.
- **Acceptance tests** = humans look at it. → Our **newly-failing-examples** surfaced by the gate go to a human reviewer.
- **Staging environment** = production-like, runs before deploy. → Run `run_experiment` against the candidate prompt with `paraphrase_robustness=True` to simulate real-user variation.

The right mental model: prompts are code, datasets are tests, evaluators are CI, RegressionGate is your deploy gate. The thing GenAI changes is that some of the tests are probabilistic — that's what the `repeats=k` parameter is for, and what reliability evaluators measure.

---

## 5. Expanding to agentic frameworks

The whole point of the data-contract / API-surface separation is that the agent extension is *not a rewrite*. Look at `examples/03_agent_single_then_multi_tool.py`:

- Same `Dataset`, same `run_experiment`, same `RegressionGate`
- Same quality / reliability / safety / efficiency evaluators
- Three NEW evaluators specific to agents: `ToolSelectionAccuracy`, `TrajectoryOrderedMatch`, `TrajectoryConsistency`
- The agent itself is a LangGraph graph; could swap to Google ADK and zero library code changes

What expands with agents:

1. **`expected_tools` field on Example** — datasets now carry expected trajectories.
2. **Trajectory evaluators** — ordered match, subset match, consistency. All ship in the catalog.
3. **Step-count and tool-precision metrics** — already in `catalog/other.py`.
4. **Multi-step plan quality** (Phase 2) — LLM-judge over reasoning spans.
5. **User simulators** (Phase 2) — for conversational agents. τ-bench / τ²-bench style. Deferred because LLM user simulators have known fidelity issues (the Sim2Real Gap paper from early 2026 showed 31 simulators all deviate measurably from real users), so we'd want to ship calibration tooling alongside them rather than over-promise the simulator's reliability.

For Phase 1, what's in the library handles single-tool and multi-tool agents end-to-end. The diagram of layers stays the same.

---

## Migrating this project to VS Code + Claude Code

Step-by-step. Assumes you have VS Code installed and Claude Code's VS Code extension installed.

```bash
# 1. Get the project to a folder on your machine.
#    Either: download the zip from this conversation and unzip,
#    or: git init a fresh folder and copy the files in.
cd ~/projects
unzip ~/Downloads/evalkit.zip       # or however you got it
cd evalkit

# 2. Create a virtual env and install in editable mode.
python3.11 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e ".[all,test]"

# 3. Open in VS Code.
code .

# 4. Verify everything is wired up.
python tests/test_smoke.py          # Should print "ALL TESTS PASSED"

# 5. Open Claude Code (Cmd/Ctrl+Shift+P → "Claude: Start").
#    Then tell it:
#      "Read README.md and src/evalkit/. I want to add an embedding-based
#       SemanticConsistency evaluator to catalog/reliability.py."
#    Claude Code will read the relevant files and propose edits.
```

What to tell Claude Code on your first session, copy-pasteable:

> Read README.md, src/evalkit/types.py, and src/evalkit/runner.py to understand the architecture. I'm going to build on this library — the Evaluator protocol in types.py is the contract every new evaluator must satisfy. Confirm you understand the four layers and the difference between per-run, repeated, and paired evaluators.

A few things specific to working with this project in Claude Code:

- **Always read `src/evalkit/types.py` first** — it's the contract. If you change shapes in there, every evaluator breaks.
- **The adapter (`src/evalkit/adapters/oi.py`) is the only file that touches OpenInference attribute names**. Don't sprinkle OI string keys elsewhere. If a new attribute is needed, add it to the adapter constants block at the top.
- **All evaluators go in `catalog/`**, one of `quality.py`, `reliability.py`, or `other.py`. Add the export to `catalog/__init__.py`.
- **Add a smoke test for any new evaluator** in `tests/test_smoke.py`. The test should use no LLM (pass a fake judge), so it runs in <1 second in CI.

---

## What's in this package

```
src/evalkit/
  types.py              # The contracts — Evaluator, EvalInput, Score, TraceView, Example, Dimension
  judge.py              # Thin LLM wrapper for judge evaluators
  runner.py             # run_experiment(...), Dataset, TraceProvider, ExperimentResults
  gates.py              # RegressionGate — the change-management piece
  adapters/
    oi.py               # OpenInference span → TraceView. ONLY file that reads OI attributes.
  catalog/
    quality.py          # Faithfulness, Completeness, Relevance
    reliability.py      # KRunConsistency, TrajectoryConsistency
    other.py            # ParaphraseRobustness, Hallucination, Toxicity, PIIDetection,
                        # JailbreakResistance, Cost, Latency, StepCount,
                        # ToolSelectionAccuracy, TrajectoryOrderedMatch
  synth/
    perturb.py          # ParaphrasePerturbation (LLM-driven)

examples/
  01_rag_evaluation.py          # HR-style RAG + regression gate
  02_summarization.py           # Support-call summarization
  03_agent_single_then_multi_tool.py   # LangGraph agent, 1 tool then 3 tools

tests/
  test_smoke.py         # No LLM, no Phoenix; verifies imports + core logic
```

Six smoke tests pass. The examples need OpenAI + Phoenix + (for #3) LangGraph installed.

---

## Skills-library integration (sensitivity testing)

`src/evalkit/synth/skills.py` connects your company's Skills library to the
robustness dimension. A skill (paraphrase, sarcasm, negation, formal register,
add-distractor, translate) becomes a `SkillPerturbation`. Two evaluator types:

- `InvarianceCheck` — output should NOT change (paraphrase, formal register).
- `DirectionalCheck` — output SHOULD change in a known way (negation, sarcasm).

The methodology (invariance vs. directional) is from CheckList (Ribeiro et al.,
2020). The innovation is sourcing perturbations from the same governed,
versioned skills your production agents use — so test stimulus never drifts
from production. See `examples/04_skills_as_perturbations.py` (runs standalone
with a fake skills client and fake judge). Swap in your real Skills SDK by
adapting the single `.run(skill_id, text=...)` call in `SkillPerturbation`.
