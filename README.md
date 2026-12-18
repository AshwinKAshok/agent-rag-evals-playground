# Agent · RAG · Evals Playground

**Learn how LLM agents, retrieval (RAG), memory, grounding and evaluation fit together, visually.**
Diagrams you can read in two minutes, a 4-minute video, labs that run with no API key, and one real document-QA agent.

![A 19-second preview of the overview video](docs/images/video-preview.gif)

<sub>▲ A 19-second preview (it loops). The full video is about 4 minutes, with no audio and the captions burned in.
**[Watch it in your browser](https://ashwinkashok.github.io/agent-rag-evals-playground/)** on the project website, with clickable
chapters, or [download the mp4 (7 MB)](video/agent-rag-evals-overview.mp4?raw=true). GitHub's file view can't play a file this large.
Also: [captions (`.srt`)](video/agent-rag-evals-overview.srt) · [chapter guide](video/README.md).</sub>

---

## What is this?

A learning playground built around one small question: **can an agent answer from *my* document, and how do I prove it?**

It follows that question through five ideas, each with a short illustrated page, a runnable lab and an interactive explainer:

```mermaid
flowchart LR
    S1["1 · LangChain vs LangGraph<br/>pick the right tool"]:::purple
    S2["2 · A RAG agent<br/>answer from a document"]:::orange
    S3["3 · Memory<br/>a checkpointer and a thread_id"]:::teal
    S4["4 · Grounding<br/>is the answer backed by the text?"]:::green
    S5["5 · Evals<br/>measure, diagnose, improve"]:::yellow
    S1 --> S2 --> S3 --> S4 --> S5
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

![The video, chapter by chapter](docs/images/video-storyboard.png)

## Start here: pick your path

| You want to… | Do this | Time | Needs |
| --- | --- | --- | --- |
| **See the whole idea fast** | [Watch the overview video](https://ashwinkashok.github.io/agent-rag-evals-playground/) in your browser, or read its [chapter guide](video/README.md) | 4 min | A browser |
| **Read it with diagrams** | Start at [Getting started](docs/getting-started.md), then the pages in the table below | 30 min | Nothing |
| **See it run, without a key** | Run the [offline labs](doc_qa_agent/labs/README.md) | 10 min | Python 3.10+ |
| **Chat with a real document** | Run the [RAG agent](docs/rag-agent.md) on the sample handbook or your own PDF | 20 min | An Azure OpenAI deployment |
| **Understand retrieval deeply** | Read [Under the hood](docs/retrieval-deep-dive.md) and run its lab: parsing, chunking, embeddings, vector databases, BM25, hybrid search, reranking | 45 min | Python 3.10+ |
| **Go deep, interactively** | Open the [explainers](explainers/README.md), including 64 interview questions | 1 h+ | A browser |

### Quick start (no API key needed)

```powershell
git clone https://github.com/AshwinKAshok/agent-rag-evals-playground.git
cd agent-rag-evals-playground
python -m venv .venv; .venv\Scripts\Activate.ps1       # macOS/Linux: python3 -m venv .venv && source .venv/bin/activate
pip install -r doc_qa_agent/labs/requirements.txt
python doc_qa_agent/labs/langgraph_basics.py            # prints sections A to G: state, Send, interrupt, middleware…
```

On Windows, set `$env:PYTHONUTF8 = "1"` first so the output prints cleanly. Every lab and its expected output is in
[`doc_qa_agent/labs/README.md`](doc_qa_agent/labs/README.md).

## The map of this repo

```mermaid
flowchart TB
    subgraph LEARN["Learn visually"]
        V["Overview video<br/>4 min, captions"]:::purple
        X["4 HTML explainers<br/>3 guides, 1 interactive"]:::purple
        D["7 short docs<br/>diagrams, tables, exercises"]:::purple
    end
    subgraph RUN["Run it"]
        L["5 offline labs<br/>fake models, no API key"]:::green
        A["The RAG agent<br/>doc_qa_agent/app.py<br/>needs an Azure key"]:::orange
    end
    subgraph NEXT["Designed, not built yet"]
        E["Eval runner<br/>evaluate.py + eval_cases.jsonl"]:::yellow
    end
    LEARN --> RUN --> NEXT
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px,stroke-dasharray: 6 4
```

| Topic | Read | Run | Explore |
| --- | --- | --- | --- |
| LangChain vs LangGraph | [docs/langchain-vs-langgraph.md](docs/langchain-vs-langgraph.md) | `labs/langgraph_basics.py`, `labs/langgraph_agents.py` | [LangChain and LangGraph guide](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/langchain-langgraph-guide.html) |
| The RAG agent | [docs/rag-agent.md](docs/rag-agent.md) | `doc_qa_agent/app.py` (Azure key) | [Document-QA report](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/doc-qa-agent-report.html) |
| Retrieval under the hood | [docs/retrieval-deep-dive.md](docs/retrieval-deep-dive.md) | `labs/retrieval_lab.py` | [The lab's output, explained](doc_qa_agent/labs/README.md#retrieval_labpy) |
| Memory and persistence | [docs/memory-and-persistence.md](docs/memory-and-persistence.md) | `labs/persist_demo.py` | in the two guides above |
| Grounding | [docs/grounding.md](docs/grounding.md) | `labs/grounding_check.py` | [Evals study guide](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide.html) |
| Agent evals | [docs/agent-evals.md](docs/agent-evals.md) | *(the runner is designed, not built)* | [Interactive evals guide](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide-interactive.html) |

## 1 · LangChain vs LangGraph

> **LangChain builds an agent fast. LangGraph lets you draw the exact workflow.** Start with `create_agent`. Move to LangGraph
> the first time you want to draw the flow, add a pause, or run steps in parallel.

```mermaid
flowchart TB
    DA["Deep Agents<br/>harness: planning, subagents, files"]:::purple
    LC["LangChain<br/>framework: models, tools, create_agent, middleware"]:::blue
    LG["LangGraph<br/>runtime: state, checkpoints, streaming, human pauses"]:::purple
    MT["Models and tools<br/>OpenAI, Azure, Anthropic, your APIs"]:::orange
    LS["LangSmith<br/>traces and evals"]:::green
    DA -->|built on| LC
    LC -->|built on| LG
    LC -->|calls| MT
    LS -.->|watches| LC
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
```

Two shapes of workflow: in **LangChain** the *model* decides the next step inside one loop. In **LangGraph** *you* draw the
edges, and every node reads and writes one shared state. The labs build both, including a support desk that pauses for a human.
Details, the decision flow and common mistakes: [docs/langchain-vs-langgraph.md](docs/langchain-vs-langgraph.md).

## 2 · The RAG agent

[`doc_qa_agent/app.py`](doc_qa_agent/app.py) answers questions about one PDF or text file in about 90 lines. Retrieval is a
**tool the model chooses to call**, which makes it *agentic RAG*.

```mermaid
flowchart TB
    subgraph INGEST["1 · Start-up, once"]
        direction LR
        F["PDF or TXT"]:::yellow --> LD["Load"]:::orange --> SP["Split<br/>500 chars, 100 overlap"]:::orange --> EM["Embed"]:::blue --> VS[("Vector store<br/>in RAM")]:::teal
    end
    subgraph QUERY["2 · Every question"]
        direction LR
        U(["You"]):::yellow --> AG["Agent loop<br/>create_agent"]:::blue
        AG <-->|"decides to search"| TL["search_document tool<br/>asks the vector store for 3 chunks"]:::orange
        AG <-->|"writes the answer"| LLM["Chat model<br/>Azure OpenAI"]:::blue
        AG <-->|"remembers"| CP[("Checkpointer<br/>thread chat-1")]:::teal
    end
    INGEST -->|"the tool searches this index"| QUERY
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

A real run (the model's wording varies from run to run):

```text
Loaded 1 page(s) as 4 chunks. Type a question, or 'quit'.

You: How many paid sick days do employees receive per year?
  (searching for: number of paid sick days employees receive per year)
Agent: Employees receive **6 paid sick days per year**.

You: Who is the CEO of Harbor Coffee Co.?
  (searching for: CEO of Harbor Coffee Co. name)
Agent: I couldn't find the CEO's name in the document.
```

Step-by-step sequence, chunking on the sample file and the known limits: [docs/rag-agent.md](docs/rag-agent.md).
To run it you need an Azure OpenAI chat and embedding deployment: [docs/getting-started.md](docs/getting-started.md).

### Under the hood: what happens to your document

**Who parses, who chunks, and where does it go?** Parsing (`pypdf`, or `open()` for a text file) and chunking (LangChain's
`RecursiveCharacterTextSplitter`) run **on your machine**, with no model involved. Only the chunk text goes to Azure, where the
embedding model turns each chunk into a **vector** of 1,536 numbers. The vectors stay in your program's RAM, and each search
compares the question's vector with all of them.

```mermaid
flowchart LR
    F["Your file"]:::yellow --> P["Parse<br/>pypdf or open()<br/>your machine"]:::orange --> C["Chunk<br/>text splitter<br/>your machine"]:::orange --> E["Embed<br/>Azure OpenAI<br/>1,536 numbers per chunk"]:::blue --> S[("Store<br/>InMemoryVectorStore<br/>your RAM")]:::teal
    Q(["Each search"]):::yellow --> R["Rank every chunk<br/>by cosine similarity<br/>your machine"]:::teal
    S --> R --> M["Top 3 chunks to the<br/>chat model, in Azure"]:::blue
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

There is more than one way to search. The [retrieval lab](doc_qa_agent/labs/retrieval_lab.py) (no key needed) asks the sample
handbook six questions three ways, then **reranks** the hybrid results:

| Search | Finds | Right chunk first |
| --- | --- | --- |
| Keyword, ranked with **BM25** | The same words | 3 of 6. "I feel **ill**…" finds nothing, because the handbook says "sick" |
| **Vector** (embeddings) | The same meaning | 6 of 6 |
| **Hybrid** (both, fused with RRF) | Both | 5 of 6, plus one exact tie |
| Hybrid, then a **reranker** that reads the question with each of the top 3 chunks | The best of the shortlist | 6 of 6. It breaks the tie, and grades every chunk 0 for "Who is the CEO?" |

That is 4 tiny chunks and paraphrased questions; for exact codes, names and IDs, BM25 is the stronger tool. And retrieval does not
have to mean a vector database: a SQL lookup, a keyword index or an API call is retrieval too. Embeddings, vector databases and
HNSW, BM25 step by step, "semantic" vs hybrid search, [how rerankers work](docs/retrieval-deep-dive.md#12-reranking-a-second-closer-look)
and the strategies used in industry are all in [docs/retrieval-deep-dive.md](docs/retrieval-deep-dive.md).

## 3 · Memory: why the agent forgets

A checkpointer saves the conversation and the `thread_id` finds it. `InMemorySaver` keeps it in RAM, so **a restart wipes it**.
`SqliteSaver` keeps it in a file, so it survives. The lab proves it with a fake model that counts the questions it can see:

```mermaid
sequenceDiagram
    autonumber
    participant P1 as App run 1
    participant P2 as App run 2 (after a restart)
    participant RAM as InMemorySaver
    participant DB as SqliteSaver (file)
    P1->>RAM: thread A: "first", "second"
    RAM-->>P1: sees 1, then 2
    P1->>DB: thread A: "first", "second"
    DB-->>P1: sees 1, then 2
    Note over P1,P2: the program exits and starts again
    P2->>RAM: thread A: "third"
    RAM-->>P2: sees 1 (RAM was wiped)
    P2->>DB: thread A: "third"
    DB-->>P2: sees 3 (read from the file)
```

More, including the one-line change for `app.py`: [docs/memory-and-persistence.md](docs/memory-and-persistence.md).

## 4 · Grounding: is the answer backed by the document?

A correct answer can still be ungrounded (a right number, said without ever searching). The grounding lab runs a faithful agent
and a bluffer through four checks and shows the bluffer failing, **even when its number is right**. The agent's only protection
today is its system prompt, which is the first rung of a ladder:

```mermaid
flowchart LR
    P0["0 · Prompt only<br/>(this repo today)"]:::yellow --> P1["1 · Mandatory retrieval"]:::orange --> P2["2 · Citation and quote checks"]:::teal --> P3["3 · Claim verifier"]:::purple --> P4["4 · Extractive-only"]:::green
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

Faithfulness is *supported claims ÷ all claims*: an answer with three claims, two supported, scores 2/3 = 0.667.
The worked example, the lab's blind spots and exercises: [docs/grounding.md](docs/grounding.md).

## 5 · Evals: measure, diagnose, improve

An eval runs repeatable cases against the agent, records a trace of what it actually did, and scores the trace. The answer key
goes to the graders only, never to the agent.

```mermaid
flowchart LR
    CASES[("Cases<br/>inputs + references")]:::teal -->|"inputs only"| RUN["Runner"]:::purple
    RUN --> AGENT["Agent under test"]:::blue --> TRACE[("Trace<br/>tool calls, retrieved text, answer")]:::teal
    TRACE --> EVAL["Evaluators<br/>code, LLM judge, human"]:::orange --> REPORT["Report<br/>per case and per category"]:::green
    CASES -.->|"references: graders only"| EVAL
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
```

The headline lesson: **one average hides regressions**. Two hypothetical candidates can both pass 17 of 20 cases (85%) while one
invents answers on 2 of the 6 questions the document cannot answer. Break the score down by category, and diagnose a failed
case from its trace before you change anything. The page covers dataset categories, metrics, judges, the release lifecycle and a
three-phase plan: [docs/agent-evals.md](docs/agent-evals.md).

> **Honest status:** the eval harness is a **design**. `evaluate.py` and `eval_cases.jsonl` do **not** exist yet. What does exist:
> the study guide, 64 interview questions, and the offline grounding lab.

## What is built and what is not

| Piece | Status |
| --- | --- |
| RAG agent on Azure OpenAI with memory (`doc_qa_agent/app.py`) | **Built**, run against a real deployment |
| Five offline labs (LangGraph basics and agents, persistence, grounding check, retrieval) | **Built**, verified in a fresh virtual environment |
| Four HTML explainers and seven docs pages | **Built** |
| Overview video (Manim) | **Built** |
| Eval runner, case dataset, calibrated judge, CI gates | **Designed only** |
| Runtime grounding guard (claim verifier, mandatory retrieval) | **Not added**. The agent relies on its prompt |

Known limits worth knowing: the sample handbook is tiny (4 chunks, and the search returns 3), so it proves the plumbing rather
than retrieval quality. The labs use scripted fake models, so they show how things work, not how good a real model is. The
vector index is rebuilt on every start.

## Repository layout

```text
agent-rag-evals-playground/
├── README.md                      you are here
├── LICENSE                        MIT
├── index.html                     the project website's home page (plays the video, links the explainers)
├── docs/
│   ├── getting-started.md         setup, the four ways in, troubleshooting
│   ├── langchain-vs-langgraph.md  choosing the tool
│   ├── rag-agent.md               how the agent works
│   ├── retrieval-deep-dive.md     parsing, chunking, embeddings, vector DBs, BM25, hybrid search, reranking
│   ├── memory-and-persistence.md  checkpointers and thread ids
│   ├── grounding.md               grounded vs correct, claim checks
│   ├── agent-evals.md             the eval design
│   └── images/                    screenshots, video preview, storyboard and poster
├── doc_qa_agent/
│   ├── app.py                     the RAG agent (Azure OpenAI)
│   ├── sample_doc.txt             a made-up employee handbook
│   ├── .env.example               copy to .env and fill in (never commit .env)
│   ├── requirements.txt
│   └── labs/                      five offline labs, no API key
├── explainers/                    four self-contained HTML guides
└── video/                         the Manim source and the rendered overview
```

## Things to try

1. Run the five [labs](doc_qa_agent/labs/README.md) and match each printed line to its explanation.
2. Ask the agent a question, then a follow-up that only makes sense if it remembers ("Do I need a note for those?").
3. Provoke a refusal, then a near-miss, and compare ([RAG agent exercises](docs/rag-agent.md#exercises)).
4. Teach BM25 that "ill" means "sick", and watch its score in the retrieval lab change ([retrieval exercises](docs/retrieval-deep-dive.md#exercises)).
5. Break the grounding check on purpose ([grounding exercises](docs/grounding.md#exercises)).
6. Write five eval cases for your own document, with the answer key kept out of the agent's inputs ([check yourself](docs/agent-evals.md#check-yourself)).
7. Re-render the video with a caption changed ([video guide](video/README.md)).

## Lessons this playground teaches

| Lesson | Where you see it |
| --- | --- |
| Start with `create_agent`. Reach for LangGraph when you need to draw the flow | [LangChain vs LangGraph](docs/langchain-vs-langgraph.md) |
| Retrieval as a tool is flexible, but a prompt is not a guarantee | [RAG agent](docs/rag-agent.md), [Grounding](docs/grounding.md) |
| Vectors match meaning, BM25 matches exact words. Hybrid search gets both | [Under the hood](docs/retrieval-deep-dive.md), `labs/retrieval_lab.py` |
| A similarity score is relative: a wrong match can outscore a right one | [Under the hood](docs/retrieval-deep-dive.md#real-scores-on-the-handbook) |
| Retrieve wide and cheap, then rerank narrow and careful. A reranker re-orders; it cannot find what search missed | [Reranking](docs/retrieval-deep-dive.md#12-reranking-a-second-closer-look), lab step 6 |
| Every retrieval upgrade has a price. Measure first, then pay only for the fix your numbers point to | [Five upgrades and their price](docs/retrieval-deep-dive.md#five-popular-upgrades-and-the-price-of-each) |
| `InMemorySaver` forgets on restart. Use a database in production | [Memory](docs/memory-and-persistence.md) |
| A correct answer can be ungrounded | `labs/grounding_check.py` |
| An average hides regressions. Report by category | [Agent evals](docs/agent-evals.md) |
| Fake models test plumbing, not quality | [Labs README](doc_qa_agent/labs/README.md) |
| Diagnose from the trace first. Change one thing at a time | [Agent evals](docs/agent-evals.md#when-a-case-fails-diagnose-before-you-edit) |

## The project website

This repo is also published as a website with GitHub Pages: **https://ashwinkashok.github.io/agent-rag-evals-playground/**.
GitHub's file view shows Markdown, diagrams and images, but it can't play the 7 MB video or render the HTML explainers. The
website does both: its home page, [`index.html`](index.html), plays the video with clickable chapters and opens each explainer as
a web page. You can also double-click `index.html` in a clone.

To publish your own fork the same way:

1. On GitHub, open **Settings → Pages**.
2. Under **Build and deployment**, choose **Deploy from a branch**, pick branch **main** and folder **/ (root)**, then **Save**.
3. After a minute the site is live at `https://<your-user>.github.io/<repo>/`.

The empty `.nojekyll` file tells Pages to serve the files exactly as they are, without running the Jekyll site builder.

## Credits and further reading

- The video is rendered with [Manim Community Edition](https://www.manim.community/). Diagrams are [Mermaid](https://mermaid.js.org/), which GitHub renders in place.
- Official docs: [LangChain](https://docs.langchain.com/oss/python/langchain/overview), [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview), [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation-concepts), [OpenAI evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices).
- The sample handbook is fictional.

## License

[MIT](LICENSE) © 2026 Ashwin Ashok. You may reuse the code, docs, diagrams and video, including in your own projects, as long as
you keep the copyright notice.

Bundled third-party code keeps its own license: each page in [`explainers/`](explainers/) embeds the runtime of
[Archify](https://github.com/tt-a1i/archify), the tool that generated it, which stays under the Apache License 2.0. Its full
notice is included inside each of those files.
