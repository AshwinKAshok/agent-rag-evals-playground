# Grounding: is the answer backed by the document?

> **Grounded** means every claim in the answer can be traced to the passages the agent actually retrieved.
> A correct answer can still be ungrounded, and a grounded answer can still be wrong.

The RAG agent's only protection today is its **system prompt** ("Always call `search_document`… use only what it returns…").
This page shows what that protection is worth, how to *check* grounding, and what stronger options exist.
The runnable part is [`doc_qa_agent/labs/grounding_check.py`](../doc_qa_agent/labs/grounding_check.py), which needs no API key.

## Three different questions

| Property | The question | Example that fails it |
| --- | --- | --- |
| **Correct** | Does the answer match the authoritative fact? | "You get 12 sick days." (the handbook says 6) |
| **Grounded** (faithful) | Is every claim supported by the *retrieved* passages? | "Up to 10 days carry over", said without ever searching. Right number, but nothing backs it |
| **Complete** | Does it cover every part of the question? | "Six sick days", when the question also asked when a doctor's note is needed |

They can disagree. An outdated source repeated faithfully is grounded but not correct under today's policy.

## The ladder of protections

Each rung trusts the model less and the code more. The order is a teaching device, not a standard, and **only rung 0 exists in this repo**.

```mermaid
flowchart TB
    P0["0. Prompt only (this repo today)<br/>'Always search. Use only the results.'<br/>A request, not a guarantee"]:::yellow
    P1["1. Mandatory retrieval<br/>code forces a search before any answer"]:::orange
    P2["2. Citation and quote checks<br/>cited sources exist, quoted text really occurs"]:::teal
    P3["3. Claim verifier before delivery<br/>block, retry or refuse suspicious drafts"]:::purple
    P4["4. Extractive-only mode<br/>return document spans, not free-form claims"]:::green
    P0 --> P1 --> P2 --> P3 --> P4
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

| Mechanism | What it does | What it still cannot prove |
| --- | --- | --- |
| Offline grounding eval | Scores stored answers against recorded evidence | That all future answers will be grounded |
| Online sampled eval | Finds quality problems in live traces | That a bad answer was blocked *before* delivery |
| Mandatory retrieval | Makes evidence retrieval happen before answering | That the retrieved text is relevant or used correctly |
| Citation and quote checks | Validate that sources exist and quoted text occurs | That every claim follows from the citations |
| Claim verifier before delivery | Blocks, retries or refuses suspicious drafts | That its own judgments are always correct |
| Extractive-only mode | Returns document spans instead of free-form claims | That the chosen passage answers the question, or is current |

**An eval measures behaviour on samples. A guard changes what the user receives. A guard also needs evaluating.**
Measure the prompt-based agent first. Otherwise you cannot tell whether a later safeguard truly improves grounding or just
makes the agent refuse more often.

## How a claim check works

Split the answer into small factual claims, then ask of each: *is it supported by the retrieved evidence?*
Faithfulness is the share that is.

```mermaid
flowchart LR
    ANS["Candidate answer<br/>three sentences"]:::blue --> SPLIT["Split into<br/>atomic claims"]:::purple
    SPLIT --> C1["1. Six paid sick days a year"]:::orange
    SPLIT --> C2["2. A note after 3 days in a row"]:::orange
    SPLIT --> C3["3. Sick days carry over, no limit"]:::orange
    EV[("Retrieved passages<br/>the evidence")]:::teal --> J
    C1 --> J{"Supported by<br/>the evidence?"}
    C2 --> J
    C3 --> J
    J -->|"claims 1 and 2: yes"| OK["Supported: 2"]:::green
    J -->|"claim 3: no"| BAD["Unsupported: 1"]:::red
    OK --> F["Faithfulness<br/>2 / 3 = 0.667"]:::yellow
    BAD --> F
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef red fill:#3d1618,stroke:#f85149,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

The worked example, using the sample handbook (which gives 6 paid sick days and a note after 3 days in a row, and says
nothing about sick-leave carryover):

```text
Employees get 6 paid sick days per year. A doctor's note is required
after 3 consecutive days. Unused sick days carry over without a limit.
```

| Atomic claim | Verdict | Why |
| --- | --- | --- |
| Six paid sick days a year | Supported | Stated in *Time off* |
| A note after three consecutive days | Supported | Stated in *Time off* |
| Unlimited sick-day carryover | **Unsupported** | The handbook's carryover rule is for *vacation* days |

`faithfulness = supported claims / all claims = 2 / 3 = 0.667`. If the question asked about entitlement and the note, the answer
is *complete* (`2/2 = 1.0`) and still *not fully grounded*. A checker that only looks for "6" and "3" would miss the extra claim.
A citation would not rescue it either, unless that citation supports sick-leave carryover. A verbatim quote proves the quote
exists, not that everything around it follows.

## The lab: a grounding check you can run

```powershell
python doc_qa_agent/labs/grounding_check.py
```

It asks three questions of a small copy of the document agent, twice. The "model" is a **script**, so the lab teaches how a
check works, not how good a real model is:

| Agent | Behaviour |
| --- | --- |
| **FAITHFUL** | Always searches, then copies the best-matching retrieved sentence, so it is grounded by construction |
| **BLUFFER** | Never searches and answers from "memory" |

For every answer the check records four flags, and an answer passes only if **all four** are true:

| Flag | Question it answers |
| --- | --- |
| `searched` | Did the agent call the search tool at all? |
| `retrieval_hit` | Did the retrieved text contain the fact we expect? (`True` when the case has nothing to find) |
| `answer_ok` | Does the answer state that fact, or admit "could not find" when the fact is absent? |
| `numbers_supported` | Does every number in the answer also appear in the retrieved text? |

### Result

| Question | FAITHFUL | BLUFFER | Why the bluffer fails |
| --- | --- | --- | --- |
| How many sick days do I get? | PASS | FAIL | Says **12**. Never searched. |
| How many vacation days carry over? | PASS | FAIL | Says "Up to 10 days": **right**, but it never searched, so nothing backs it |
| Who is the CEO? | PASS | FAIL | Invents "Jane Doe" instead of saying it could not find it |

The second row is the lesson: **a correct answer can fail a grounding check**, because the check asks "where did that come
from?", not just "is it right?". The full printed output is in the [labs README](../doc_qa_agent/labs/README.md).

### What this cheap check misses

It is a teaching tool. Notice its blind spots, because a real harness must close them:

- `numbers_supported` only looks at **numbers**. An invented claim with no number (such as "sick days carry over without a limit") passes it.
- `answer_ok` is a keyword test. A negation ("Staff do **not** receive six days") contains the token it is looking for.
- `retrieval_hit` is a substring test on the expected fact, so it is fooled by coincidences.
- The scripted FAITHFUL model passes because it was written to. Passing here says nothing about a real LLM.

A production check would use a calibrated LLM judge for claim support, with deterministic checks for structure. See
[Agent evals](agent-evals.md) for how those fit into a harness.

## Exercises

1. **Run it** and match each line of output to the table above.
2. **Add a fourth case**: `("How much is the pay?", None)` is not in the document. Does the faithful agent refuse? What does the bluffer do?
3. **Break the faithful agent** by changing `STOP` or the `>= 2` threshold in `ScriptedModel`. Which flag catches the damage first?
4. **Defeat the check.** Make the bluffer say "Sick days carry over without a limit." Which of the four flags fails? (Hint: none of the numeric ones will.) Then add a fifth flag that would catch it.
5. **Compute faithfulness by hand** for: *"Shops open at 7 AM, close at 6 PM, and are open on Sundays."* How many claims are there, and how many are supported?
6. **Add a guard.** In `app.py`, force `search_document` to be called before the model answers (rung 1 on the ladder). What does that fix, and what can still go wrong?

## Where next

[Agent evals](agent-evals.md) shows how to turn a check like this into a repeatable test harness with many cases, several kinds of
evaluator and a way to diagnose failures.
