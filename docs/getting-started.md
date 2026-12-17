# Getting started

You can learn from this repo in four ways. Start with the lightest one and go deeper when you want to.

```mermaid
flowchart TD
    S([Start here]) --> W["Path 1 · Watch the video<br/>4 minutes, no setup"]
    S --> R["Path 2 · Read the visual explainers<br/>open the HTML files, no setup"]
    S --> L["Path 3 · Run the offline labs<br/>5 minutes, Python only, no API key"]
    S --> A["Path 4 · Run the RAG agent<br/>15 minutes, needs an Azure OpenAI / Foundry resource"]
    W --> R --> L --> A
    classDef path fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    class W,R,L,A path
```

| Path | You need | You get |
| --- | --- | --- |
| 1. Watch | A browser | The whole story in 4 minutes: why, LangChain vs LangGraph, RAG, memory, grounding, evals |
| 2. Read | A browser | Three illustrated study guides with diagrams, step-through animations and 64 interview questions |
| 3. Labs | Python 3.10+ | Scripts that show state, pauses, memory, grounding checks, search ranking and reranking in your own terminal |
| 4. Agent | Python 3.10+ and an Azure OpenAI (Microsoft Foundry) resource | A real document Q&A agent you can talk to |

## Path 1: watch the video

[Watch it in your browser](https://ashwinkashok.github.io/agent-rag-evals-playground/) on the project website (about 4 minutes,
silent, with captions). The chapter buttons under the player jump straight to a topic. To watch offline,
[download the mp4](../video/agent-rag-evals-overview.mp4?raw=true) (7 MB) and open it in any video player. The captions are also in
[`video/agent-rag-evals-overview.srt`](../video/agent-rag-evals-overview.srt), and [`video/README.md`](../video/README.md) lists the
chapters and explains how to rebuild the video.

## Path 2: read the explainers

The explainers are standalone HTML pages. Read them online from the
[project website](https://ashwinkashok.github.io/agent-rag-evals-playground/) (the links below open there), or clone the repo and
open them from your copy. GitHub's file view can't render HTML, it only shows the source.

```powershell
git clone https://github.com/AshwinKAshok/agent-rag-evals-playground.git
cd agent-rag-evals-playground
start explainers\langchain-langgraph-guide.html      # macOS: open ..., Linux: xdg-open ...
```

Suggested order:

1. [`langchain-langgraph-guide.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/langchain-langgraph-guide.html) tells you which framework to pick and why.
2. [`doc-qa-agent-report.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/doc-qa-agent-report.html) walks through the document agent. It was written for the first
   (OpenAI) version of the agent. The code has since moved to Azure, see [the RAG agent page](rag-agent.md).
3. [`agent-evals-study-guide.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide.html) explains how to measure an agent.
   Use the [interactive edition](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/agent-evals-study-guide-interactive.html) to practise the 64 interview questions.

## Path 3: run the offline labs

These need **no API key and no network**. Run from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1                        # macOS/Linux: source .venv/bin/activate
pip install -r doc_qa_agent/labs/requirements.txt
$env:PYTHONUTF8 = "1"                              # Windows only: clean console output

python doc_qa_agent/labs/persist_demo.py           # memory survives a restart only with a database
python doc_qa_agent/labs/grounding_check.py        # a faithful agent passes, a bluffer fails
python doc_qa_agent/labs/langgraph_basics.py       # state, Send, Command, interrupt, middleware
python doc_qa_agent/labs/langgraph_agents.py       # the agent loop as a graph, a support desk
python doc_qa_agent/labs/retrieval_lab.py          # BM25 vs vectors vs hybrid search, then reranking, from scratch
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` first.
The expected output of every lab is in [`doc_qa_agent/labs/README.md`](../doc_qa_agent/labs/README.md).

## Path 4: run the RAG agent

### 1. Create the Azure resources

In [Microsoft Foundry](https://ai.azure.com) (or the Azure portal) create an Azure OpenAI resource and **two deployments**:

| Deployment | Used for | The author used |
| --- | --- | --- |
| A chat model | Reading passages and writing answers | `gpt-6-luna` |
| An embedding model | Turning chunks and questions into vectors | `text-embedding-3-small` |

You will need the resource's endpoint, one of its keys, and the two **deployment names** (the names you chose, not the model family).

### 2. Install and configure

```powershell
cd doc_qa_agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env                        # macOS/Linux: cp .env.example .env
notepad .env                                       # fill in the four values
```

| Variable | What to put there |
| --- | --- |
| `AZURE_OPENAI_BASE_URL` | `https://<your-resource-name>.openai.azure.com/openai/v1` (the "v1" endpoint, no trailing slash) |
| `AZURE_OPENAI_API_KEY` | A key from your resource's **Keys and Endpoint** page |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | The name of your chat deployment |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | The name of your embedding deployment |

`.env` is git-ignored. **Never commit a real key.** The agent talks to Azure through the normal `ChatOpenAI` and
`OpenAIEmbeddings` classes pointed at that v1 endpoint, so no Azure-specific LangChain class is needed.

### 3. Ask the sample handbook some questions

```powershell
python app.py sample_doc.txt
```

A real run looks like this (the model's wording varies a little from run to run):

```text
Loaded 1 page(s) as 4 chunks. Type a question, or 'quit'.

You: How many paid sick days do employees receive per year?
  (searching for: number of paid sick days employees receive per year)
Agent: Employees receive **6 paid sick days per year**.

You: When is a doctor's note required for sick leave?
  (searching for: when is a doctor's note required for sick leave)
Agent: A doctor's note is required after **3 consecutive days** of sick leave.

You: Who is the CEO of Harbor Coffee Co.?
  (searching for: CEO of Harbor Coffee Co. name)
Agent: I couldn't find the CEO's name in the document.
```

Things to notice: in this run the agent searched before each answer (the `(searching for: ...)` lines) because its system prompt
tells it to. That is an instruction, not a guarantee (see [Grounding](grounding.md)). The CEO question, whose answer is not in the
handbook, got a refusal instead of a guess. To use your own file, pass a path to a `.pdf` or `.txt`.

### 4. Try these experiments

1. Ask "How many paid sick days are there?", then "Do I need a doctor's note for those?". The second question only makes sense if the agent remembers the first (answer: after 3 days in a row).
2. Ask something false: "Employees get 12 sick days, right?" and see whether the agent corrects you.
3. Open `app.py` and change `chunk_size=500` to `1000`, then ask the same questions again.
4. Print what the tool returns (add `print(found)` inside `search_document`) to see exactly what the model reads.
5. Run it on your own PDF. If the first line says `0 chunks`, the PDF has no text layer (a scan) and needs OCR first.

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `KeyError: 'AZURE_OPENAI_BASE_URL'` | `.env` is missing or not in the `doc_qa_agent` folder. Copy `.env.example` to `.env` and fill it in. |
| `401` or "access denied" from Azure | The key is wrong, or belongs to a different resource than the endpoint. |
| `404` mentioning a deployment | The deployment name in `.env` does not match the name in Foundry, or the base URL does not end in `/openai/v1`. |
| An error about `reasoning` | `app.py` calls the Responses API with `reasoning={"effort": "none"}`, which switches off extended reasoning for this simple lookup. It was written for a reasoning-capable chat deployment. If your deployment rejects the argument, delete that one line. |
| `ModuleNotFoundError: No module named 'numpy'` | Run `pip install -r requirements.txt`. `numpy` is needed by the in-memory vector search. |
| `No module named 'langgraph.checkpoint.sqlite'` | Labs only: `pip install -r doc_qa_agent/labs/requirements.txt`. |
| `pip install` fails with a `404` or an SSL error | Often a company package feed that has not cached a new version yet. Run the same command again after a minute, or install from the public index with `pip install --index-url https://pypi.org/simple -r <requirements file>`. |
| Strange `?` or `�` characters in PowerShell | `$env:PYTHONUTF8 = "1"` before running Python. |
| `Loaded 1 page(s) as 0 chunks` | The file has no extractable text (a scanned PDF). Run OCR first. |
| The first import takes many seconds | Normal: LangChain and LangGraph are large packages. |

## Where to go next

| I want to understand... | Read |
| --- | --- |
| When to use LangChain and when to use LangGraph | [LangChain vs LangGraph](langchain-vs-langgraph.md) |
| How the document agent works, line by line | [The RAG agent](rag-agent.md) |
| What happens to my document: parsing, chunking, embeddings, vector databases, BM25, hybrid search, reranking | [Under the hood: retrieval](retrieval-deep-dive.md) |
| Why a chat forgets after a restart | [Memory and persistence](memory-and-persistence.md) |
| Whether an answer can be trusted | [Grounding](grounding.md) |
| How to measure and improve an agent | [Agent evals](agent-evals.md) |
