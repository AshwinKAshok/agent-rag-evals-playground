# The RAG agent: ask questions about a document

> **RAG = Retrieval-Augmented Generation.** Instead of hoping the model remembers your document, you *look up* the relevant
> passages first and hand them to the model along with the question.

[`doc_qa_agent/app.py`](../doc_qa_agent/app.py) is a ~90-line command-line app that does exactly this for one `.pdf` or `.txt`
file. It is deliberately small so you can read every line. The matching illustrated report is
[`explainers/doc-qa-agent-report.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/doc-qa-agent-report.html)
(opens on the project website; see the [explainers page](../explainers/README.md) for other ways to open it).

![The RAG agent's parts, from the illustrated report](images/explainer-rag-components.png)

## Phase 1: build the index (once, at start-up)

The index is built when you run `python app.py my_file.pdf`, before the first question.

```mermaid
flowchart LR
    F["Your file<br/>.pdf or .txt"]:::yellow -->|"load_file()"| D["Documents<br/>one per PDF page,<br/>one for a .txt"]:::orange
    D -->|"RecursiveCharacterTextSplitter<br/>chunk_size=500, overlap=100"| C["Chunks<br/>small overlapping pieces"]:::orange
    C -->|"OpenAIEmbeddings"| V["Vectors<br/>one list of numbers per chunk"]:::blue
    V -->|"store.add_documents()"| S[("InMemoryVectorStore<br/>lives in RAM")]:::teal
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

| Step | Code in `app.py` | What it does | Setting worth changing |
| --- | --- | --- | --- |
| **Load** | `load_file(path)` | Reads the file. A PDF becomes one `Document` per page, with a `page` number in its metadata. A `.txt` becomes one `Document`. | PDFs with no text layer (scans) give empty pages. Run OCR first. |
| **Split** | `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` | Cuts text into pieces of at most 500 characters. It prefers to cut at paragraph breaks, then lines, then spaces. | Try `1000` / `200` for long documents. |
| **Embed** | `OpenAIEmbeddings(...)` | Turns each chunk into a vector, so that chunks with similar *meaning* end up close together. | The embedding deployment in `.env`. |
| **Store** | `InMemoryVectorStore` | Keeps the vectors in RAM and answers "which chunks are closest to this query?". | Swap for a real vector database when you outgrow RAM. |

### What chunking did to the sample handbook

The sample file is 1,285 characters. With `500/100` the splitter produced exactly the 4 chunks you see in the start-up line
`Loaded 1 page(s) as 4 chunks` (run on the real splitter, no API needed):

| Chunk | Characters | Contains |
| --- | --- | --- |
| 1 | 262 | Title and **Working hours** |
| 2 | 462 | **Time off** and **Dress code** |
| 3 | 433 | **Tips and pay** and **Equipment and safety** |
| 4 | 121 | **Contact** |

Two things to notice. First, whole paragraphs stay together, because the splitter prefers paragraph breaks. Second, you do not
see any overlap here: the overlap only appears when a long passage has to be cut in the *middle*. A question about sick days
retrieves chunk 2, which also carries the dress code, so retrieval returns more than the answer. That is normal.

> **Honest caveat:** with only 4 chunks and `k=3`, every search returns three quarters of the whole document.
> This sample proves the *plumbing* works, not that retrieval is good. To feel retrieval quality, run the agent on a long PDF.

**Going deeper:** who parses, chunks and embeds, where your text goes, how vector databases store and search vectors, and how
keyword (BM25), vector and hybrid search compare on this same handbook: [Under the hood: retrieval](retrieval-deep-dive.md).

## Phase 2: answer a question (every turn)

Retrieval is a **tool** the model chooses to call. That is what makes this *agentic* RAG.

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant A as Agent loop<br/>(create_agent)
    participant M as Chat model
    participant T as search_document<br/>(the tool)
    participant S as Vector store<br/>+ embeddings
    participant C as InMemorySaver<br/>(thread chat-1)
    U->>A: "How many paid sick days are there?"
    A->>M: system prompt + history + question + tool description
    M-->>A: call search_document("paid sick days per year")
    A->>T: run the tool
    T->>S: embed the query, find the 3 closest chunks (k=3)
    S-->>T: 3 chunks
    T-->>A: chunks, with [page N] prefixes if a PDF
    A->>M: the chunks, as a tool result
    M-->>A: "Employees receive 6 paid sick days per year."
    A->>C: save the whole conversation
    A-->>U: answer
```

The model is called **twice** per question: once to decide *what to search for*, and once to *write the answer* from the
passages. The `(searching for: ...)` line is printed by the tool and shows the search text the model chose in the first call.

| Piece | In the code | Why it matters |
| --- | --- | --- |
| The tool | `@tool def search_document(query)` returns `store.similarity_search(query, k=3)` | The docstring is what the model reads to decide when to call it. |
| The instructions | `system_prompt=` "Always call `search_document` before answering. Use only what it returns… If the answer is not in the results, say you could not find it." | This is the *only* thing keeping answers grounded. A prompt is a request, not a guarantee. See [Grounding](grounding.md). |
| The memory | `checkpointer=InMemorySaver()` with `thread_id="chat-1"` | Follow-up questions work. The memory dies when the program exits. See [Memory](memory-and-persistence.md). |
| The model | `ChatOpenAI(..., use_responses_api=True, reasoning={"effort": "none"})` | Calls your Azure deployment through the OpenAI-compatible v1 endpoint. |

## Three styles of RAG

```mermaid
flowchart TB
    subgraph TWO["2-step RAG: always retrieve, then answer"]
        direction LR
        q1(["Question"]):::yellow --> r1["Retrieve"]:::orange --> g1["Model answers"]:::blue
    end
    subgraph AGT["Agentic RAG: the model decides (this repo)"]
        direction LR
        q2(["Question"]):::yellow --> m2["Model"]:::blue
        m2 -->|"search?"| t2["Search tool"]:::orange
        t2 --> m2
        m2 --> a2(["Answer"]):::green
    end
    subgraph HYB["Hybrid RAG: a LangGraph flow you draw (a future step)"]
        direction LR
        q3(["Question"]):::yellow --> w3["Rewrite query"]:::purple --> r3["Retrieve"]:::orange --> gr3{"Good enough?"}
        gr3 -->|no| w3
        gr3 -->|yes| g3["Answer"]:::blue
    end
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

| Style | Model calls | Strength | Weakness |
| --- | --- | --- | --- |
| 2-step | 1 | Predictable and cheap. Always grounded in retrieved text. | Retrieves even for "hello". Cannot refine a bad search. |
| Agentic (this repo) | 2 or more | Flexible. The model can search again, or skip searching. | Less predictable. Relies on the model obeying the prompt. |
| Hybrid | varies | You choose the steps: rewrite, grade, retry, escalate. | More to build and to test. |

## A real conversation

From a run of `python app.py sample_doc.txt` against an Azure deployment (wording varies run to run):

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

## Known limits

| Limit | Why | What you would do |
| --- | --- | --- |
| The index disappears when the program exits | `InMemoryVectorStore` lives in RAM, and it is rebuilt (and re-embedded) on every start | Persist the vectors in a vector database |
| A scanned PDF gives `0 chunks` | `pypdf` reads text layers, not images | Run OCR first |
| Two model calls per question | The agent first decides what to search, then answers | Accept it, or move to 2-step RAG for simple lookups |
| Chunk size changes answers | Too small loses context. Too large dilutes the match | Test `500/100` against `1000/200` on your own questions |
| It can only be as good as retrieval | If the right chunk is not retrieved, no prompt can save it | Measure retrieval separately. See [Agent evals](agent-evals.md) |

## Exercises

Do these in order. Each one teaches one idea.

1. **See the search.** Ask a question and read the `(searching for: ...)` line. Is it your wording, or the model's rewrite?
2. **Test memory.** Ask "How many paid sick days are there?", then "Do I need a doctor's note for those?". Restart the program and ask the second question again: what changes, and why?
3. **Provoke a refusal.** Ask for something that is not in the file, such as the CEO. Then ask something *nearly* in the file, such as "How many *personal* days do I get?". Which one is riskier?
4. **Make it fail on purpose.** Remove "Always call `search_document` before answering" from the system prompt. Ask a question the model might answer from general knowledge. Did it search?
5. **Change the chunking.** Set `chunk_size=200, chunk_overlap=50`, add `print(len(chunks))`, and watch the count change. Do the answers change?
6. **Look at what the model sees.** Add `print(found)` inside `search_document`. Is the answer in the passages you expected?
7. **Bring your own PDF.** Pick a 20-page document. Ask five questions you already know the answers to, and count how many it gets right. You have just done your first manual evaluation. Now read [Agent evals](agent-evals.md) to learn how to make that systematic.

## Where next

- What happens to the document, and how does search really work? [Under the hood: retrieval](retrieval-deep-dive.md)
- Why does it forget on restart, and how do you fix it? [Memory and persistence](memory-and-persistence.md)
- How do you know the answer came from the document? [Grounding](grounding.md)
- How do you *measure* all of this? [Agent evals](agent-evals.md)
