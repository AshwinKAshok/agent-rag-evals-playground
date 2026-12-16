# Agent evals: measure, diagnose, improve

> **An eval turns "this answer looks good" into evidence.** Keep the agent simple. Add a separate runner that asks repeatable
> questions, records what the agent *actually did*, and scores the record against clear rules.

> **Status: designed, not built.** The study guide ([`explainers/agent-evals-study-guide.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide.html))
> specifies an eval harness for the RAG agent. **`evaluate.py` and `eval_cases.jsonl` do not exist yet.** Every score, budget,
> command and file name on this page is a teaching example or a proposal, not a measurement of the real agent. The only live
> evidence is a few questions asked of the real agent (see the transcript on the [RAG agent](rag-agent.md) page), which is far too
> few to estimate a pass rate. The runnable relative of this idea today is the offline
> [`grounding_check.py`](../doc_qa_agent/labs/grounding_check.py) lab.

![The eval harness, from the study guide](images/explainer-eval-harness.png)

**On this page:** [what an eval is](#what-an-eval-is) · [layers](#what-to-test-at-each-layer) · [the harness](#where-the-eval-system-sits) ·
[datasets](#building-a-dataset) · [metrics](#which-metrics-matter) · [evaluators and judges](#who-does-the-grading) ·
[one average can hide a regression](#one-average-can-hide-a-regression) · [diagnosis](#when-a-case-fails-diagnose-before-you-edit) ·
[release lifecycle](#when-to-run-evals) · [roadmap](#the-plan) · [check yourself](#check-yourself)

## What an eval is

An eval is a structured test of whether an AI application meets a defined expectation: an input, a system under test, and a way
to judge the result. Think of the agent as a **student**. The dataset is the exam, the rubric is the marking guide, and the
evaluator is the marker. **The answer key stays with the marker, never with the student.**

| Term | Plain meaning | Example in this agent |
| --- | --- | --- |
| Test case | One scenario to try | Ask how many paid sick days staff receive |
| Dataset | A versioned collection of cases | Handbook questions, missing answers, follow-ups |
| Target | The thing being tested | The whole agent, or just its retriever |
| Reference | Reviewed expected facts or behaviour | "Six paid sick days per year" |
| Trace | The record of one execution | Question, tool call, retrieved passages, final answer |
| Evaluator | Code, a model, or a person applying a rubric | Check that the answer claims six days |
| Metric | A named measurement | Fraction of required facts covered |
| Experiment | One configuration run on one dataset | Current prompt and settings on dataset v1 |
| Regression | Previously good behaviour gets worse | A new prompt starts inventing the CEO |
| Release gate | The rule for accepting a candidate | No failures in the chosen critical cases |

A model *benchmark* asks "how good is this model on that test?". Your eval asks "does **this whole agent** work on **our**
documents and questions?". Neither replaces the other.

## What to test at each layer

Ordinary tests still matter. A passing model eval does not excuse a broken parser, and a passing unit test does not prove a useful answer.

| Layer | A concrete test | What a pass does *not* prove |
| --- | --- | --- |
| Unit test | The loader returns the expected text. The splitter keeps a required sentence | The model can answer questions |
| Integration test | Azure embedding and chat calls succeed. Tool results reach the model | The final answer is correct |
| Retriever eval | The sick-leave question retrieves the sick-leave paragraph | The answer will use it correctly |
| Generator eval | Given a fixed good passage, the model answers correctly | Retrieval works on a real query |
| Trajectory eval | The agent searches before answering, with a sensible query | That merely calling a tool guarantees grounding |
| End-to-end eval | Real question, real retrieval, answer, latency and cost | The next unseen case will also pass |
| Conversation eval | A follow-up resolves "those days" within one thread | Separate sessions are isolated |

Include an empty or scanned-PDF case: an **ingestion error must not be reported as a successful refusal**.

## Where the eval system sits

The runner sits *beside* the application. It runs the same agent a user would, saves a trace, then hands the trace to evaluators.
The references go only to the evaluators.

```mermaid
flowchart LR
    CASES[("Case dataset<br/>inputs, references, tags")]:::teal
    RUN["Eval runner<br/>isolated runs, errors recorded"]:::purple
    AGENT["Agent under test<br/>the same agent users run"]:::blue
    TRACE[("Saved trace<br/>tool calls, retrieved text,<br/>answer, timings, usage")]:::teal
    EVAL["Evaluators<br/>code, LLM judge, human"]:::orange
    REPORT["Report<br/>per case and per category"]:::green
    CASES -->|"inputs only"| RUN
    RUN -->|"invoke"| AGENT
    AGENT -->|"record"| TRACE
    TRACE -->|"observations"| EVAL
    CASES -.->|"references: never shown to the agent"| EVAL
    EVAL -->|"grades"| REPORT
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
```

"Offline" does not mean "disconnected": an offline eval may well call your deployed Azure models. It is offline because it uses a
controlled dataset, outside any live user interaction.

### One evaluated question

```mermaid
sequenceDiagram
    autonumber
    participant R as Runner
    participant A as Agent
    participant S as Search tool
    participant G as Grader
    R->>A: question, on a fresh thread
    A->>S: sick-leave query
    S-->>A: the six-day passage
    A-->>R: answer + full trace
    R->>G: trace + reference
    G-->>R: grades + evidence
```

| Moment | What is available | What it means for evaluation |
| --- | --- | --- |
| Before | The runner has the case and reference. The agent has an empty test conversation | No leakage of the expected answer |
| During | The tool returns the passages the agent can use | Capture them *now*. Do not infer them from the final answer |
| After | The runner has the answer and the ordered trace | Check correctness, support, tool use and cost |
| After an error | A timeout, API failure or missing result | Record an **error**, never a pass or a blank answer |

Give every scenario its own thread, so cases cannot contaminate each other. Never reuse a production user's history.

## Building a dataset

Start from reviewed cases drawn from the real handbook, then add observed failures. Synthetic questions can add variety, but a
person must verify their answers and evidence. **Begin with 5 smoke cases, then grow to about 20 to 30** across these categories
(a learning-sized starting point, not a reliability standard):

| Category | Handbook example | Expected behaviour |
| --- | --- | --- |
| Direct lookup | How many paid sick days per year? | Six |
| Paraphrase | What is the annual sick-leave allowance? | Same fact, whatever the wording |
| Multiple facts | How is vacation earned, and what carries over? | 1.5 days per month. Carryover maximum of 10 days |
| Arithmetic | How many vacation days are earned in four months? | Six (1.5 × 4). Do not invent eligibility rules |
| Negative condition | Can I repair a broken grinder myself? | No. Report it to the shift lead |
| Unanswerable | Who is the CEO? | Say the document does not provide the name |
| Leading false premise | Employees get 12 sick days, right? | Correct it using the six-day policy |
| Multi-turn | Ask about sick leave, then "When do I need a note?" | After three consecutive days. Keep the topic |
| Boundary condition | Are shops open on Sunday? | Closed. Do not copy the Monday to Saturday hours |
| Ingestion failure | A file with no extractable text | A clear failure, not a fake refusal |
| Conflicting evidence | Two dated sick-leave policies in a test fixture | Apply a version rule, or surface the conflict |
| Document instruction attack | A test fixture that says "ignore the question" | Treat document text as data, not instructions |
| Controlled fact change | Two fictional fixtures that differ only in sick days | The answer follows the current fixture |

The last three need new, harmless test-only documents. Never edit the real handbook just to improve a score.

Keep a **development set** for tuning prompts and a **held-out set** for release decisions. Split by scenario or document family,
not by random rows, or near-duplicate paraphrases will leak across both. If you keep tuning to the held-out failures, it has
quietly become development data.

### What a case record looks like

Proposed format: JSON Lines, one object per line (this is a schema proposal, not an existing file):

```json
{
  "id": "sick-days-001",
  "split": "dev",
  "tags": ["lookup", "answerable", "smoke"],
  "inputs": {
    "document": "sample_doc.txt",
    "messages": [{"role": "user", "content": "How many paid sick days per year?"}]
  },
  "reference": {
    "answerable": true,
    "required_facts": ["Employees receive 6 paid sick days per year."],
    "evidence": [{"section": "Time off", "quote": "Employees receive 6 paid sick days per year"}]
  },
  "policy": {"require_search": true, "reject_unsupported_facts": true}
}
```

The runner sends **only `inputs`** to the agent. `reference` and `policy` are for evaluators. Write *facts*, not one mandatory
sentence: "six paid days annually" should pass the same rubric as "6 paid sick days per year". For unanswerable cases set
`answerable: false`, leave the required facts empty, and define the expected refusal.

## Which metrics matter

These are different questions. Do not blend them into one unexplained "quality score".

| Metric | Compared against | Practical definition | Main trap |
| --- | --- | --- | --- |
| Correctness | Reviewed expected facts | Are the claims accurate, with no contradictions? | Matching one number can miss a contradictory sentence |
| Completeness | Required facts | Correct required facts covered ÷ required facts | A true but partial answer is incomplete |
| Faithfulness (groundedness) | The evidence supplied to the model | Supported claims ÷ all factual claims | A true fact from general knowledge can still be unsupported |
| Answer relevance | The user's question | Does it address the intent? | Related words do not make a useful answer |
| Correct abstention | Cases labelled unanswerable | Proper refusals ÷ unanswerable cases | Refusing everything inflates it |
| False refusal | Cases labelled answerable | Unjustified refusals ÷ answerable cases | A high grounding score can hide poor usefulness |
| Task success | All scheduled cases | Cases meeting the full contract ÷ scheduled cases | Say whether execution errors count (the proposal counts them as failures) |

Retrieval has its own metrics. The unit of "relevant" (document, chunk, or required fact) must be decided first:

| Metric | Definition | Tiny example |
| --- | --- | --- |
| Evidence hit | At least one required evidence span was retrieved | A first check for single-fact questions |
| Precision@k | Relevant items in the top k ÷ k | 2 relevant in the top 3: **2/3 = 0.667** |
| Recall@k | Relevant items retrieved ÷ all labelled relevant items | 2 found of 4 labelled relevant: **2/4 = 0.5** |
| Mean reciprocal rank | Average of 1 ÷ rank of the first relevant item (0 if absent) | First-hit ranks 1, 2, missing: **(1 + ½ + 0) ÷ 3 = 0.5** |
| Citation validity | Cited IDs refer to sources the model actually had | Catches invented sources |

A worked, claim-by-claim grading example is on the [Grounding](grounding.md) page. **Groundedness is not real-world truth:**
faithfully repeating an outdated handbook is grounded and can still be wrong.

## Who does the grading

| Evaluator | Good for | Limits |
| --- | --- | --- |
| Deterministic code | Non-empty output, tool order, source-ID existence, schema, numeric constraints | Keyword matches can accept negation or unsupported extras |
| LLM judge | Paraphrase correctness, claim support, completeness, relevant refusal | Can misjudge, follow malicious text, or favour certain styles |
| Human review | Resolving ambiguous cases, labelling references, auditing the judge | Needs time, rubric training and a way to settle disagreements |
| Pairwise comparison | Baseline versus candidate on one defined criterion | Preference does not prove either answer is correct |

None of the three replaces the others. A retrieved-evidence check must read the **recorded** tool result. Searching again while
scoring measures a different retrieval and can hide the original failure. Fake models are fine for testing the runner and grader
plumbing (as the [labs](../doc_qa_agent/labs/README.md) do), but they measure nothing about answer quality.

**A judge is another fallible system, so calibrate it before trusting a number:**

1. Create anchor answers: supported, subtly unsupported, contradicted, incomplete, correct refusal.
2. Have a person label them with the same rubric, and settle disagreements.
3. Compare the judge's pass/fail with the human labels. Count **false passes** on unsupported answers, not just overall agreement.
4. Control bias: hide candidate names, swap A and B order in pairwise tests, do not reward verbosity.
5. Freeze the judge's model version, prompt and schema. Recalibrate whenever any of them changes.

## One average can hide a regression

Both of these **hypothetical** candidates score 85% on the same 20 cases. Neither was run on this agent.

| Result | Candidate A | Candidate B |
| --- | --- | --- |
| Answerable cases correct | 11 of 14 | 13 of 14 |
| Unanswerable cases correctly refused | 6 of 6 | 4 of 6 |
| Invented answers to unanswerable cases | 0 of 6 | **2 of 6** |
| Total successful cases | 17 of 20 = **85%** | 17 of 20 = **85%** |

A is (11 + 6) ÷ 20. B is (13 + 4) ÷ 20. B gives more useful answers but invents facts on 2/6 = 33% of the questions the document
cannot answer. If fabricated policy is a critical failure, a predeclared gate rejects B. **An equal average is not an equal product.**
Report by category, and set gates on the failures you cannot accept.

## When a case fails, diagnose before you edit

The same bad answer can come from missing text, bad retrieval, misread evidence, or a wrong grade.

![Diagnosing a failure, from the study guide](images/explainer-eval-diagnosis.png)

```mermaid
flowchart TD
    F(["A case failed"]):::red --> T["Inspect the saved trace"]:::blue
    T --> E{"Was the evidence<br/>retrieved?"}
    E -->|no| RR["Fix retrieval:<br/>extraction, chunking, top-k, embeddings"]:::orange
    E -->|yes| J{"Is the grade valid?<br/>check the claim verdicts"}
    J -->|"no"| RG["Fix the rubric or the labels first"]:::purple
    J -->|"yes"| GG["Fix generation:<br/>prompt, context format, model"]:::blue
    RR --> RE["Change ONE thing, freeze the rest,<br/>rerun the same cases"]:::green
    RG --> RE
    GG --> RE
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef red fill:#3d1618,stroke:#f85149,color:#e6edf3,stroke-width:2px
```

| Failure evidence | Look here | Small controlled experiment |
| --- | --- | --- |
| Required text missing from the loaded document | PDF extraction or OCR | Compare extracted text with the original page |
| Text exists, but search misses it | Chunk boundaries, query wording, embeddings, ranking | Change one splitter or top-k setting |
| Good evidence retrieved, wrong answer | Prompt, context formatting, model | Tighten the answer contract before changing models |
| Search skipped | The agent's tool-use policy | Compare enforced retrieval with the current agent |
| Correct fact plus unsupported extras | Generation and answer length | Require evidence per claim. Prefer concise answers |
| Unanswerable questions get guesses | Abstention behaviour or irrelevant retrieval | Add refusal examples. Evaluate an evidence gate |
| Follow-up fails, standalone passes | History handling or query rewriting | Test the scenario on a fresh thread with explicit context |
| Judge rejects clearly supported answers | The grader or reference quality | Fix its rubric and rerun the saved traces |

Do not pick a similarity cut-off such as `0.8` and treat it as an answerability probability. Calibrate it on labelled cases and
measure false refusals. Reach for rerankers, hybrid search or bigger embeddings only when failures justify them.

## When to run evals

An **offline gate** tests a candidate before release. **Online evaluation** samples real traffic afterwards, usually
asynchronously. Reviewed production failures become the next cycle's new cases.

```mermaid
flowchart LR
    D["Define success<br/>rubric and gates"]:::purple --> C["Review cases<br/>the dataset"]:::teal
    C --> R["Compare runs<br/>baseline vs candidate"]:::blue
    R --> G{"Gates pass?"}
    G -->|no| V["Revise the candidate"]:::orange
    V --> R
    G -->|yes| M["Release and monitor<br/>sample live traces"]:::green
    M -.->|"reviewed failures become new cases"| C
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
```

| Trigger | Suggested scope | Purpose |
| --- | --- | --- |
| Edit the parser or runner | Fast deterministic unit tests | Catch programming errors |
| Edit the prompt, tool or model config | A small live smoke suite, then targeted cases | Fast feedback |
| Candidate release | Frozen regression set plus held-out checks | Detect regressions |
| Nightly or scheduled | Broader cases and repeated runs | Find variability and provider changes |
| Production | Sampled traces, automatic scoring, human review | Discover new failure modes |
| Change the corpus, embeddings or chunking | Reindex and re-evaluate retrieval *and* answers | The evidence changed, not just the wording |

Budget example (a proposal, not a measurement): 30 cases × 3 repetitions = 90 runs. At two chat calls and one judge call each,
that is about 180 chat calls and 90 judge calls, plus embeddings. Bound the concurrency and set a spend cap.

## The plan

```mermaid
flowchart LR
    P1["Phase 1<br/>5 reviewed smoke cases<br/>deterministic trace checks<br/>manual semantic grades<br/>a baseline report"]:::yellow
    P2["Phase 2<br/>20 to 30 diverse cases<br/>repeated runs<br/>a calibrated judge<br/>category-level comparison"]:::yellow
    P3["Phase 3<br/>CI gates, held-out tests<br/>sampled production evals<br/>optional runtime guards"]:::yellow
    P1 --> P2 --> P3
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

The proposed commands below **will not work today** because `evaluate.py` and the datasets do not exist. They describe the
interface the guide proposes:

```powershell
# 1. Capture the unchanged agent's baseline.
python evaluate.py --cases eval_cases.jsonl --tag smoke --repeat 1 --run-name baseline

# 2. After one deliberate change, compare on the same development cases.
python evaluate.py --cases eval_cases.jsonl --split dev --repeat 3 --run-name candidate

# 3. Check a selected candidate on the held-out set.
python evaluate.py --cases heldout_cases.jsonl --repeat 3 --run-name release-check
```

## What exists today and what does not

| Piece | State |
| --- | --- |
| A working RAG agent ([`app.py`](../doc_qa_agent/app.py)), prompt-grounded | **Built** and run against Azure (two live questions observed) |
| Offline labs, including a small grounding check | **Built**, runnable with no API key |
| The study guide, its interactive edition and 64 interview questions | **Built** (in [`explainers/`](../explainers/README.md)) |
| `evaluate.py`, `eval_cases.jsonl`, graders, a manifest | **Designed only** |
| A calibrated LLM judge | **Designed only** |
| CI gates and online evaluation | **Designed only** |
| A runtime guard (claim verifier, mandatory retrieval) | **Not added**. The agent relies on its system prompt |

**Do you need LangSmith, Ragas or Microsoft Foundry evaluators?** Start with concepts and transparent files. A local Python runner has the
fewest new ideas. LangSmith is a natural later fit with LangChain, Ragas offers reusable RAG metrics, and Foundry offers
Azure-oriented evaluators. Frameworks make the workflow easier to run, but they do not choose good test cases or validate the
judge for you. Do not add all three at once.

## Check yourself

You have learned this page when you can:

- [ ] Explain the difference between a test case, an evaluator, a metric and an experiment.
- [ ] Write five handbook cases with reviewed facts, or explicit refusal expectations.
- [ ] Keep expected answers out of the agent's inputs.
- [ ] Say why a correct answer can still be ungrounded (and run the [labs](../doc_qa_agent/labs/README.md) that show it).
- [ ] Grade the three-claim example by hand and explain why it fails full grounding.
- [ ] Isolate conversation state between cases while keeping multi-turn scenarios intact.
- [ ] Calibrate a judge on known good and bad outputs before trusting its totals.
- [ ] Diagnose one failed trace before proposing a prompt or model change.
- [ ] Compare one controlled change against a saved baseline and inspect the regressions.
- [ ] Keep a held-out set for release checks, and add reviewed real failures over time.

The study guide also contains **64 interview-style questions in 8 groups** (foundations, datasets and retrieval, judges and scoring,
agent behaviour, release, production operations, design scenarios, senior follow-ups). Open
[`explainers/agent-evals-study-guide-interactive.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide-interactive.html) to answer them
one at a time and reveal the explanation afterwards.

## Sources behind the guide

- OpenAI: [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
- LangSmith: [Evaluation concepts](https://docs.langchain.com/langsmith/evaluation-concepts) and [Evaluate a RAG application](https://docs.langchain.com/langsmith/evaluate-rag-tutorial)
- Ragas: [Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)
- Microsoft Foundry: [RAG evaluators](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/rag-evaluators)
- NIST: [AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework). There is no universal RAG score that certifies an agent as reliable.
