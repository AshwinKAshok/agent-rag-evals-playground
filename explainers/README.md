# Explainers: the illustrated guides

Four self-contained, interactive HTML pages. Each is **one file with its own styles, scripts and diagrams**: no internet, server
or install needed. They are the visual companions to the short pages in [`docs/`](../docs/).

| Guide | Open it to learn | Size |
| --- | --- | --- |
| [`langchain-langgraph-guide.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/langchain-langgraph-guide.html) | What LangChain, LangGraph and Deep Agents are, how each works, and when to use which. Includes 15 project ideas and a 6-stage learning path | 1.9 MB |
| [`doc-qa-agent-report.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/doc-qa-agent-report.html) | How the RAG agent in [`doc_qa_agent/`](../doc_qa_agent/) works: load, split, embed, store, search, answer | 1.3 MB |
| [`agent-evals-study-guide.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide.html) | How to measure, diagnose and improve an agent: eval layers, datasets, metrics, judges, release gates | 2.2 MB |
| [`agent-evals-study-guide-interactive.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide-interactive.html) | The same evals guide, plus a guide navigation bar and **64 interview questions** you can answer, then reveal | 2.3 MB |

## How to open them

**Online:** open them from the [project website](https://ashwinkashok.github.io/agent-rag-evals-playground/), or go straight to the
[LangChain and LangGraph guide](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/langchain-langgraph-guide.html),
the [document-QA report](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/doc-qa-agent-report.html),
the [evals study guide](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide.html) or its
[interactive edition](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide-interactive.html).

**Offline:** GitHub's file view can't render `.html` files (it only shows the source), so open them from a local copy:

```powershell
git clone https://github.com/AshwinKAshok/agent-rag-evals-playground.git
cd agent-rag-evals-playground

Start-Process explainers\langchain-langgraph-guide.html     # Windows
# open explainers/langchain-langgraph-guide.html           # macOS
# xdg-open explainers/langchain-langgraph-guide.html       # Linux
```

Or just double-click a file in your file manager. Any modern browser works.

## A peek inside

| LangChain family | The agent loop |
| --- | --- |
| ![LangChain family](../docs/images/explainer-langchain-family.png) | ![Agent loop](../docs/images/explainer-agent-loop.png) |

| RAG components | One question, step by step |
| --- | --- |
| ![RAG components](../docs/images/explainer-rag-components.png) | ![RAG sequence](../docs/images/explainer-rag-sequence.png) |

| Eval harness | Why one average is not enough |
| --- | --- |
| ![Eval harness](../docs/images/explainer-eval-harness.png) | ![Average hides a regression](../docs/images/explainer-eval-average.png) |

## Good to know

- **A snapshot in time.** The guides were written while the project was evolving. The RAG report
  ([`doc-qa-agent-report.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/doc-qa-agent-report.html)) describes the first version of the app, which called OpenAI directly. The app
  has since moved to an Azure OpenAI deployment (Microsoft Foundry) through the v1 endpoint. The ideas are identical; for the
  current setup read [Getting started](../docs/getting-started.md).
- **The evals guide is a design, not a product.** It specifies an eval harness that has not been built yet. The
  [agent evals page](../docs/agent-evals.md) states exactly what exists and what does not.
- **Example numbers are teaching examples.** Scores such as "17 of 20" are hypothetical and are labelled that way in the guides.
- **Code samples may show the author's Windows paths** (for example `D:\localwork\...`). They are only examples. Substitute your own.
- **External links** inside the guides point to the official LangChain, LangGraph, OpenAI, Ragas, NIST and Microsoft documentation.
  The pages do not load anything from the network.
