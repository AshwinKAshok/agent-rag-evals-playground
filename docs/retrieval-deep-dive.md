# Under the hood: documents, embeddings, vector databases and search

> **In one sentence:** before the agent can answer from your file, the file is **parsed** into text, **chunked** into small
> pieces, **embedded** into lists of numbers and **stored**, so that a **search** can later find the few pieces that matter.

This page follows one real file, [`sample_doc.txt`](../doc_qa_agent/sample_doc.txt), through
[`app.py`](../doc_qa_agent/app.py). Then it zooms out to how production systems do each step. Every number here comes from a
real run, either of the offline [`retrieval_lab.py`](../doc_qa_agent/labs/retrieval_lab.py) or of the Azure OpenAI
deployments (`text-embedding-3-small` for embeddings, `gpt-6-luna` as a reranker). Read [The RAG agent](rag-agent.md) first if
you have not.

**Contents**

1. [What happens the first time you give it a document](#1-what-happens-the-first-time-you-give-it-a-document)
2. [Parsing: turning a file into text](#2-parsing-turning-a-file-into-text)
3. [Chunking: cutting the text into pieces](#3-chunking-cutting-the-text-into-pieces)
4. [Embeddings: meaning as a list of numbers](#4-embeddings-meaning-as-a-list-of-numbers)
5. [Vectorization: dense and sparse vectors](#5-vectorization-dense-and-sparse-vectors)
6. [Vector databases: how they store and search](#6-vector-databases-how-they-store-and-search)
7. [Vector databases used in production](#7-vector-databases-used-in-production)
8. [Retrieval is any lookup, not only a vector database](#8-retrieval-is-any-lookup-not-only-a-vector-database)
9. [Keyword vs vector vs semantic vs hybrid search](#9-keyword-vs-vector-vs-semantic-vs-hybrid-search)
10. [BM25 from scratch](#10-bm25-from-scratch)
11. [BM25's relatives, from TF-IDF to rerankers](#11-bm25s-relatives-from-tf-idf-to-rerankers)
12. [Reranking: a second, closer look](#12-reranking-a-second-closer-look)
13. [Retrieval strategies used in industry](#13-retrieval-strategies-used-in-industry)
14. [Measuring retrieval](#14-measuring-retrieval)
15. [Glossary](#glossary), [Exercises](#exercises), [Sources](#sources)

Run the lab alongside this page. It needs no API key:

```powershell
python doc_qa_agent/labs/retrieval_lab.py            # offline
python doc_qa_agent/labs/retrieval_lab.py --azure    # optional: recompute the vector scores and reranker grades live
```

## The whole journey in one picture

```mermaid
flowchart LR
    subgraph ING["Once, when the app starts: indexing"]
        direction LR
        F["sample_doc.txt<br/>1,285 characters"]:::yellow --> P["Parse<br/>open().read()<br/>or pypdf"]:::orange --> C["Chunk<br/>500 chars, 100 overlap<br/>= 4 chunks"]:::orange --> E["Embed<br/>Azure OpenAI<br/>1,536 numbers each"]:::blue --> S[("Store<br/>InMemoryVectorStore<br/>in RAM")]:::teal
    end
    subgraph QRY["Every question: retrieval"]
        direction LR
        Q(["Search text<br/>written by the model"]):::yellow --> QE["Embed it<br/>Azure OpenAI"]:::blue --> K["Compare with every<br/>stored vector<br/>cosine, in your process"]:::teal --> T["Top 3 chunks"]:::orange --> A["Chat model<br/>writes the answer"]:::blue
    end
    ING -->|"the search reads this index"| QRY
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

## 1. What happens the first time you give it a document

You run `python app.py sample_doc.txt`. Before you can type a question, five things happen; two more happen on every question.
Most of them run **on your machine**. Only embedding and answering call Azure.

| # | Step | Who does it (the code) | Where it runs | What comes out | Leaves your machine? |
| --- | --- | --- | --- | --- | --- |
| 1 | **Read and parse** | `load_file()`: `open().read()` for a `.txt`, `pypdf.PdfReader(...)` and `page.extract_text()` for a PDF | Your Python process | 1 `Document` for a `.txt`, or 1 per PDF page with `metadata={"page": i}` | No |
| 2 | **Chunk** | LangChain's `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` | Your Python process | 4 chunks of 262, 462, 433 and 121 characters | No |
| 3 | **Tokenize** | `OpenAIEmbeddings`, using `tiktoken` (encoding `cl100k_base`) | Your Python process | Token ids: 63, 109, 88 and 24 tokens | No |
| 4 | **Embed** | The embedding deployment named in `.env` (here `text-embedding-3-small`) | Azure OpenAI, in your Microsoft Foundry resource | One vector of 1,536 numbers per chunk | **Yes.** The chunk text goes to Azure (as token ids, which are just text in another form) |
| 5 | **Store** | `InMemoryVectorStore.add_documents(chunks)` | The RAM of your Python process | A Python dict: `id -> {id, vector, text, metadata}` | No. Nothing is written to disk |
| 6 | **Search** (every question) | `store.similarity_search(query, k=3)` | The query is embedded in Azure. The comparison runs in your process | The 3 closest chunks | The search text goes to Azure |
| 7 | **Answer** (every question) | The chat deployment, through `create_agent` | Azure OpenAI | The answer | The instructions, the chat history, the question and the 3 chunks go to Azure |

So, to answer "who does what": **pypdf parses** (or plain `open()` for text), **LangChain's text splitter chunks**, and **the
Azure embedding model embeds**. Then the chunks and their vectors **sit in a Python dictionary in RAM** until the program exits.
No model is involved in parsing or chunking.

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant APP as app.py<br/>(your Python process)
    participant PR as pypdf or open()
    participant SP as RecursiveCharacter<br/>TextSplitter
    participant EM as OpenAIEmbeddings<br/>(client + tiktoken)
    participant AZ as Azure OpenAI<br/>embedding deployment
    participant VS as InMemoryVectorStore<br/>(a dict in RAM)
    U->>APP: python app.py sample_doc.txt
    APP->>PR: load_file(path)
    PR-->>APP: 1 Document (a PDF gives one per page)
    APP->>SP: split_documents(pages)
    SP-->>APP: 4 chunks: 262, 462, 433, 121 characters
    APP->>VS: add_documents(chunks)
    VS->>EM: embed_documents(4 texts)
    EM->>EM: tokenize locally: 63, 109, 88, 24 tokens
    EM->>AZ: POST embeddings (token ids, up to 1,000 inputs per request)
    AZ-->>EM: 4 vectors of 1,536 numbers
    EM-->>VS: the vectors
    VS->>VS: store id -> {id, vector, text, metadata}
    APP-->>U: Loaded 1 page(s) as 4 chunks
```

What one stored chunk looks like inside `InMemoryVectorStore` (the keys come from the lab, step 1; the first numbers are from
the real embedding of chunk 2):

```python
store.store["3f6c…"] == {
    "id": "3f6c…",                     # app.py lets LangChain pick a random uuid4
    "vector": [-0.03400, 0.05911, 0.02840, 0.01279, 0.00878, …],   # 1,536 numbers in total
    "text": "Time off\nFull-time employees earn 1.5 vacation days for every month worked. …",
    "metadata": {},                     # a PDF chunk would carry {"page": 0}, shown to the model as [page 1]
}
```

Five details that are easy to miss, each checked in the installed library code:

| Detail | What it means for you |
| --- | --- |
| The index is rebuilt on every start | `app.py` parses, chunks and embeds again each time. The sample costs 284 tokens; a 300-page PDF costs real money and time. `InMemoryVectorStore` can `dump(path)` to a JSON file and `load(path, embedding)` it back. That is the smallest step towards persistence |
| Two different `chunk_size` settings | The splitter's `chunk_size=500` is **characters per chunk**. `OpenAIEmbeddings.chunk_size` defaults to `1000` and means **texts per API request**. Same name, different thing |
| Long texts are split again | `OpenAIEmbeddings` checks each text against `embedding_ctx_length=8191` tokens. A longer text is cut into 8,191-token windows, each window is embedded, and the vectors are averaged (weighted by tokens). With 500-character chunks this never happens |
| Documents and questions must use the same model | A vector only means something next to vectors from the **same** model. Change the embedding deployment and you must re-embed everything |
| Search is exact, not approximate | `InMemoryVectorStore` compares the query with **every** stored vector using numpy, sorts, and returns the top `k`. Fine for 4 chunks; see [section 6](#6-vector-databases-how-they-store-and-search) for millions |

## 2. Parsing: turning a file into text

**Parsing** turns a file format (PDF, Word, HTML…) into plain text plus **metadata** such as page number, title and section. It
is the least glamorous step, and the one that most often breaks RAG in practice: if the text is wrong here, nothing later can fix
it.

In this repo, a `.txt` file is read as it is. A PDF goes through `pypdf`, which reads the PDF's **text layer**, page by page.

| What you give it | What `pypdf` returns | What production systems do |
| --- | --- | --- |
| A digital PDF (exported from Word, a browser…) | Good text, one `Document` per page | Fine as it is |
| A scanned PDF or a photo | An empty string, so `0 chunks` | **OCR** (optical character recognition): [Azure AI Document Intelligence](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/overview), Tesseract |
| Two columns, tables, forms | Columns can interleave; table cells become loose words | A **layout-aware** parser that keeps reading order and tables (Document Intelligence's layout model, for example) |
| Headers, footers, page numbers | Repeated on every page, so they pollute chunks | Strip them, or parse to Markdown first |
| Word, PowerPoint, Excel, HTML, email | Not supported by `app.py` | Convert to Markdown first, for example with [MarkItDown](https://github.com/microsoft/markitdown) |

> **Production habit:** keep the metadata. Source file, page, section heading, date, and *who is allowed to read it*. You will
> need it to filter searches, to cite sources, and to stop one user from retrieving another user's documents.

## 3. Chunking: cutting the text into pieces

**Why not embed the whole document as one vector?** Three reasons:

1. **Input limits.** The `text-embedding-3` models accept up to 8,192 tokens per input.
2. **One vector per text.** A vector for a long text is a blur of every topic in it, so it matches nothing sharply.
3. **The prompt budget.** You can only hand the model a few passages, and small passages make precise citations.

### How `RecursiveCharacterTextSplitter` cuts

Its separators are `["\n\n", "\n", " ", ""]`, and it measures length with Python's `len()`, so **500 means characters, not
tokens**. It tries the biggest separator first and only falls back to a smaller one when a piece is still too long:

```mermaid
flowchart TD
    T["Text"]:::yellow --> F{"Fits in 500<br/>characters?"}:::yellow
    F -->|yes| K["Keep it as a piece"]:::green
    F -->|no| S1["Split at blank lines<br/>(paragraphs)"]:::orange
    S1 --> F2{"Each piece fits?"}:::yellow
    F2 -->|no| S2["Split that piece at line breaks,<br/>then spaces, then characters"]:::orange
    F2 -->|yes| K
    S2 --> K
    K --> M["Merge neighbouring pieces<br/>while the total stays at or under 500"]:::blue
    M --> O["When it has to cut mid-passage, the next chunk<br/>starts with up to 100 characters of the previous one"]:::purple
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

On the sample handbook (lab step 1, with token counts from `tiktoken`):

| Chunk | Characters | Words | Tokens | Sections |
| --- | --- | --- | --- | --- |
| 1 | 262 | 47 | 63 | Title, Working hours |
| 2 | 462 | 88 | 109 | Time off, Dress code |
| 3 | 433 | 78 | 88 | Tips and pay, Equipment and safety |
| 4 | 121 | 17 | 24 | Contact |

Every cut landed on a paragraph break, so no overlap was needed. Note that chunk 2 mixes two topics: a question about shoes and
a question about sick days both land on it.

### Chunking strategies

| Strategy | How it cuts | Good for | Watch out for |
| --- | --- | --- | --- |
| Fixed size | Every N characters or tokens | Logs, uniform text | Cuts sentences in half |
| **Recursive** (this repo) | Biggest separator first: paragraphs, lines, words | General prose | Counts characters, not tokens (`RecursiveCharacterTextSplitter.from_tiktoken_encoder(...)` counts tokens) |
| Structure-aware | By headings in Markdown or HTML (`MarkdownHeaderTextSplitter`), keeping the heading as metadata | Manuals, wikis, docs | Needs clean parsing first |
| Sentence-based | At sentence ends, grouping sentences | Prose Q&A | Very short sentences lose context |
| Semantic | Embed each sentence; cut where the meaning shifts | Mixed-topic text | Costs embeddings at index time |
| Parent-child ("small-to-big") | Search small chunks, return their larger parent section | Precise matching with enough context | Two stores to keep in sync |
| Contextual | Prepend a short note to each chunk: "From the Time off section of the Harbor Coffee handbook…" | Chunks that make no sense alone ("It rises to 8 days") | One LLM call per chunk at index time |

| | Small chunks | Large chunks |
| --- | --- | --- |
| Match | Sharp: one idea per vector | Blurred: many ideas averaged |
| Context | May lose the sentence that explains it | Keeps it |
| Prompt cost | Low | High |
| Count | More vectors to store | Fewer |

### How big should a chunk be? What the evidence says

- **It depends on how long the answers are.** Bhat et al. (2025) compared fixed chunk sizes from 64 to 1,024 tokens on six
  question-answering datasets. On SQuAD, whose answers average 3.9 tokens, 64-token chunks scored best (the right chunk came
  first for 64.1% of questions), and recall fell by 10 to 15% at 512 tokens. On TechQA, whose answers average 46.9 tokens, the
  same measure rose from 4.8% at 64 tokens to 71.5% at 1,024. The best size also depended on the embedding model.
- **This repo is already at the small end.** `app.py`'s 500-character chunks are 24 to 109 tokens, which suits a handbook of
  short facts.
- **"Split where the meaning breaks" is a separate claim.** Semantic chunking embeds every sentence to find topic shifts. Qu et
  al. (2024) found that its extra computation was "not justified by consistent performance gains" over fixed-size chunks.
  Headings and paragraphs are the cheap way to cut where the meaning breaks.
- **Shrinking a character splitter is not the same thing.** Halving `app.py`'s setting to 250/50 gives 9 chunks, and two of
  them are broken (chunk 4 shortened here):

```text
chunk 3:  2 tokens | 'Time off'
chunk 4: 56 tokens | 'Full-time employees earn 1.5 vacation days ... Employees receive 6 paid sick days per year, and a doctor's note'
chunk 5: 22 tokens | '6 paid sick days per year, and a doctor's note is required after 3 days in a row.'
```

The heading is cut off from its section, and the sick-day rule is cut mid-sentence (the 50-character overlap repeats the start
of that sentence). A structure-aware splitter that keeps each heading with its paragraph avoids both.

> **Measure, do not guess.** Run the same questions at two sizes (for example `500/100` and `1000/200`) and count how often the
> right passage comes back. [Section 14](#14-measuring-retrieval) shows how.

## 4. Embeddings: meaning as a list of numbers

An **embedding model** is a neural network that reads a piece of text and returns a fixed-length list of numbers, a **vector**.
It is trained so that texts with similar *meaning* get vectors that point in similar *directions*.

- `text-embedding-3-small` returns **1,536** numbers (measured). `text-embedding-3-large` returns 3,072.
- No single number means anything you could read. The meaning is in the direction of the whole list.
- The real vector for chunk 2 starts `-0.03400, 0.05911, 0.02840, 0.01279, 0.00878, …`.
- The vectors come back with length 1: the four chunks measured 1.0004, 1.0001, 1.0003 and 0.9996.

To compare two vectors, use **cosine similarity**: the cosine of the angle between them.

```math
\cos(\mathbf{q},\mathbf{d}) \;=\; \frac{\mathbf{q}\cdot\mathbf{d}}{\lVert\mathbf{q}\rVert\,\lVert\mathbf{d}\rVert}
\;=\; \frac{\sum_i q_i d_i}{\sqrt{\sum_i q_i^2}\,\sqrt{\sum_i d_i^2}}
```

In words: multiply the two lists position by position, add it all up, and divide by both lengths. 1 means the same direction,
0 means unrelated. Because these vectors already have length 1, cosine and the plain dot product give the same ranking.

### Real scores on the handbook

Cosine similarity between seven questions and the four chunks, from `text-embedding-3-small` (lab step 5). The best chunk for
each question is in bold.

| Question | 1 · hours | 2 · time off, dress | 3 · pay, safety | 4 · contact |
| --- | --- | --- | --- | --- |
| How many paid sick days do employees get? | 0.237 | **0.487** | 0.276 | 0.150 |
| I feel ill, can I stay home? | 0.141 | **0.243** | 0.152 | 0.131 |
| When is payday? | 0.249 | 0.260 | **0.330** | 0.291 |
| Who do I email about payroll? | 0.238 | 0.233 | 0.330 | **0.563** |
| Can I wear sneakers at work? | 0.221 | **0.329** | 0.222 | 0.211 |
| What should I do if the espresso machine breaks? | 0.244 | 0.176 | **0.441** | 0.256 |
| Who is the CEO? *(not in the document)* | 0.169 | 0.220 | 0.159 | **0.317** |

Three lessons hide in this table:

1. **Meaning, not words.** "ill" found *sick leave*, "sneakers" found *shoes*, and "payday" found *Pay is issued every second
   Friday*. None of them shares the key word.
2. **Scores are relative, not absolute.** The right answer for "ill" scored 0.243. The *wrong* answer for "CEO" scored 0.317.
   A fixed rule such as "relevant if above 0.3" would reject the right one and accept the wrong one. Vector search **always**
   returns `k` results, so deciding "this is not in the document" is a job for the prompt and the
   [grounding check](grounding.md), not for the score.
3. **Vague questions have thin margins.** "When is payday?" won by 0.330 to 0.291.

**Choosing a model:** compare candidates on the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard), then on
*your own* questions. The `text-embedding-3` models can also return shorter vectors (`OpenAIEmbeddings(dimensions=...)`), which
trades a little quality for less storage.

## 5. Vectorization: dense and sparse vectors

**Vectorization** is the umbrella word for turning anything (text, images, audio, a row of user data) into vectors, so that maths
can compare them. An embedding is one kind. There are two big families:

| | **Dense** vector (an embedding) | **Sparse** vector (a bag of words) |
| --- | --- | --- |
| Length | Fixed, for example 1,536 | The size of the vocabulary (the handbook alone has 160 distinct words) |
| Values | Almost all non-zero | Almost all zero: one slot per word |
| Readable? | No | Yes: slot "days" = 5 |
| Made by | A neural model | Counting words (TF-IDF, BM25), or a model (SPLADE) |
| Finds | Same meaning, different words | Same words |
| Searched with | A nearest-neighbour index (HNSW…) | An inverted index |

Chunk 2 as a sparse vector is just its word counts: `days: 5, a: 4, vacation: 3, the: 3, time: 2, employees: 2, to: 2,
year: 2, …` (68 distinct words, every other slot zero).

> The [grounding lab](../doc_qa_agent/labs/grounding_check.py) has a toy `WordEmbeddings` class. It hashes each word into one
> of 512 slots and counts. It is called an "embedding", but it is really a **sparse, lexical** vector: it finds the same
> *words*, not the same *meaning*.

## 6. Vector databases: how they store and search

A **vector database** is a database whose main question is *"which k stored vectors are closest to this one?"*. It also does
what any database does: saves to disk, updates and deletes by id, keeps the text and metadata next to each vector, filters,
scales across machines, controls access, and backs up.

### What the in-memory store in this repo does

```mermaid
flowchart LR
    Q["Query vector<br/>1,536 numbers"]:::yellow --> ALL["Cosine with EVERY stored vector<br/>numpy, in your process"]:::teal
    ALL --> SORT["Sort all scores<br/>argsort, highest first"]:::orange --> K["Keep the top k=3"]:::green
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

This is **exact** (brute-force) nearest-neighbour search. It never misses, but the work grows with every chunk you add: 1 million
chunks × 1,536 numbers is about 1.5 billion multiply-adds *per question*.

### How real vector databases go faster: approximate nearest neighbours (ANN)

An ANN index looks at a small fraction of the vectors and accepts that it will occasionally miss the true best match. That is
the "approximate". You tune the trade between speed and **recall** (how often the true neighbours are found).

| Index | The idea | An analogy | Where you meet it |
| --- | --- | --- | --- |
| Flat (brute force) | Compare with everything | Read every page | `InMemoryVectorStore`, small collections, exact re-scoring |
| **HNSW** | A layered graph of neighbours. Start at the sparse top layer, walk greedily towards the query, drop a layer, repeat | Fly to a hub, take a regional train, then walk | The most common default: Azure AI Search, pgvector, Elasticsearch, Qdrant, Weaviate, Milvus |
| IVF | Cluster the vectors (k-means), then search only the few clusters closest to the query | Only walk the right aisles of a library | FAISS, Milvus, pgvector (`ivfflat`) |
| PQ and quantization | Compress each vector into short codes | Keep a thumbnail, not the full photo | FAISS, Milvus and many others |
| DiskANN | A graph index designed to live on SSD instead of RAM | — | [Microsoft DiskANN](https://github.com/microsoft/DiskANN) |

```mermaid
flowchart TB
    subgraph L2["Layer 2: a few vectors, long jumps"]
        direction LR
        a2(("A")) --- e2(("E"))
    end
    subgraph L1["Layer 1: more vectors, medium jumps"]
        direction LR
        a1(("A")) --- c1(("C")) --- e1(("E")) --- g1(("G"))
    end
    subgraph L0["Layer 0: every vector, linked to its closest neighbours"]
        direction LR
        a0(("A")) --- b0(("B")) --- c0(("C")) --- d0(("D")) --- e0(("E")) --- f0(("F")) --- g0(("G"))
    end
    L2 -->|"walk towards the query, then go down"| L1
    L1 -->|"walk again, go down"| L0
    L0 --> R["Return the closest k found"]
```

### How vectors are stored

A vector is usually stored as 32-bit floats: **4 bytes per number**.

| | Per chunk | 1 million chunks (raw vectors only) |
| --- | --- | --- |
| `text-embedding-3-small`, 1,536 numbers | 6,144 bytes | about 6.1 GB |
| `text-embedding-3-large`, 3,072 numbers | 12,288 bytes | about 12.3 GB |

That is before the index itself, the text and the metadata. Common ways to shrink it: half-precision floats (2 bytes),
**scalar quantization** to 1-byte integers, **binary quantization** to 1 bit per number, product quantization, or asking the
model for fewer dimensions. A common pattern is to search the compressed vectors first, then re-score the top candidates with
the full ones. Limits matter too: [pgvector](https://github.com/pgvector/pgvector) can index a `vector` column of up to 2,000
dimensions, so a 3,072-number vector needs its `halfvec` type (up to 4,000) or fewer dimensions.

### Distance, filters, and the two paths

- **Distance metrics:** cosine (direction only), dot product (direction and length), Euclidean or L2 (straight-line distance).
  For length-1 vectors like OpenAI's, all three give the same ranking. In pgvector they are the operators `<=>`, `<#>` and `<->`.
- **Metadata filters:** "only chunks where `department = 'HR'` and `year >= 2024`". **Pre-filtering** (filter, then search) is
  exact but can be slow. **Post-filtering** (search, then filter) is fast but may return fewer than `k`. Filtering by who may
  read a document is called **security trimming**.

```mermaid
flowchart LR
    subgraph W["Write path: add or update a chunk"]
        direction TB
        w1["upsert(id, vector,<br/>text, metadata)"]:::yellow --> w2[("Durable storage<br/>on disk")]:::teal --> w3["Insert into the<br/>ANN index"]:::orange
    end
    subgraph R["Read path: a question"]
        direction TB
        r1["Query vector<br/>+ filter"]:::yellow --> r2["ANN index finds<br/>candidates"]:::orange --> r3["Re-score exactly,<br/>apply the filter"]:::blue --> r4["Top k with<br/>text and metadata"]:::green
    end
    W --> R
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

## 7. Vector databases used in production

| Kind | Examples | Pick it when |
| --- | --- | --- |
| Vector-first managed services | Pinecone, Zilliz Cloud (managed Milvus), Qdrant Cloud, Weaviate Cloud | You want an API and no servers to run |
| Vector-first, open source | Milvus, Qdrant, Weaviate, Chroma (a common choice for local prototypes) | You want control, or a local setup |
| Search engines with both BM25 and vectors | **Azure AI Search**, Elasticsearch, OpenSearch | You need hybrid search, filters and text analyzers in one place |
| Vector search inside a database you already run | PostgreSQL + pgvector, MongoDB Atlas Vector Search, Azure Cosmos DB, Redis | Your data already lives there and you want one system |
| Libraries, not databases | [FAISS](https://github.com/facebookresearch/faiss), hnswlib | You build the index into your own service |

How to choose: how many chunks, whether you need hybrid search, how rich your filters and permissions are, where your data
already lives, who will operate it, latency, cost, and where the data is allowed to be stored.

**Swapping it into this repo** touches two lines. Every LangChain vector store implements the same `VectorStore` interface
(`add_documents`, `similarity_search`, `as_retriever`), so the `search_document` tool does not change. Each database has its own
integration package, such as `langchain-postgres`, `langchain-chroma`, `langchain-qdrant`, `langchain-pinecone`,
`langchain-elasticsearch` or `langchain-azure-ai`.

## 8. Retrieval is any lookup, not only a vector database

**Does retrieval always mean fetching from a vector database? No.** *Retrieval* just means fetching outside information and
putting it into the prompt. The "R" in RAG does not care where it comes from. Fetching one sentence from a SQL table is
retrieval.

Lab step 4 does exactly that, with no model and no vectors at all:

```text
4  SQLITE  the handbook as rows in a database, no model involved
   exact lookup : SELECT body FROM sections WHERE name = 'Contact'
                  -> Questions about this handbook go to the store manager. For payroll questions, email payroll@harborcoffee.example.
   pattern      : SELECT name FROM sections WHERE body LIKE '%sick%'
                  -> ['Time off']
   ranked (FTS5): ... WHERE chunks_fts MATCH '"how" OR "many" OR "paid" OR "...' ORDER BY bm25(chunks_fts)
                  -> chunk 2 = -3.423381   chunk 3 = -0.739450
   step 2's formula with FTS5's IDF, ln((N - n + 0.5) / (n + 0.5)) floored at 1e-6, gives the same numbers (sign flipped): True
```

| Where the knowledge lives | How you retrieve it | Example question |
| --- | --- | --- |
| A SQL table | `SELECT … WHERE name = 'Contact'` | "Who do I contact?" |
| Text, by pattern | `LIKE '%sick%'`, `grep`, a regex | "Show every line that mentions sick" |
| A keyword index | BM25 in Elasticsearch, Azure AI Search or SQLite FTS5 | "espresso machine broken" |
| A vector index | Embeddings and nearest neighbours | "I feel ill, can I stay home?" |
| An API | `get_order_status(42)` | "Where is my order?" |
| A knowledge graph | Follow the edges | "Which teams report to Dana?" |
| The web | A search API | "What changed this week?" |
| Nowhere: paste it all | Put the whole document in the prompt | The sample handbook is only 284 tokens |

Simpler often wins: SQL is **exact** for prices, dates and counts, where vectors are only *similar*. An exact lookup beats both
for IDs. And for a document as small as the sample, retrieval is optional.

In an agent, the model already chooses tools, so giving it several retrieval tools *is* routing:

```mermaid
flowchart LR
    Q(["Question"]):::yellow --> R{"The agent picks a tool<br/>by reading each docstring"}:::blue
    R -->|"exact facts, IDs, numbers"| SQL[("SQL table")]:::teal
    R -->|"exact words and codes"| KW["Keyword index<br/>BM25"]:::orange
    R -->|"questions in other words"| VEC[("Vector index")]:::teal
    R -->|"live data"| API["An API<br/>orders, weather"]:::purple
    SQL --> CTX["Retrieved context"]:::orange
    KW --> CTX
    VEC --> CTX
    API --> CTX
    CTX --> M["The chat model answers"]:::blue
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

## 9. Keyword vs vector vs semantic vs hybrid search

| Name | What it does | Finds | Misses |
| --- | --- | --- | --- |
| **Keyword** search (also *lexical* or *full-text*) | Matches the query's words in an inverted index and ranks with **BM25** | Exact words, names, codes, rare terms | Synonyms and paraphrases ("ill" vs "sick") |
| **Vector** search (also *dense* retrieval) | Embeds the query and finds the nearest stored vectors | Same meaning in different words | Exact tokens it never learned (part numbers, new jargon); it always returns `k` results |
| **Semantic** search | Two different meanings, see below | | |
| **Hybrid** search | Runs keyword and vector search in parallel and **fuses** the two ranked lists, usually with RRF | Both kinds of match | Costs two searches; fusion can still be fooled |

**"Semantic search" means two different things,** and people mix them up:

1. **In general writing,** it means "search by meaning instead of exact words". In practice that is usually **vector search**.
2. **In Azure AI Search,** the **semantic ranker** is a *second stage*. It takes the top results of a BM25 or hybrid query and
   re-orders them with Microsoft language models adapted from Bing. It reports a separate `@search.rerankerScore` from 0 to 4,
   can return captions and answers, and can optionally (in preview) rewrite the query into up to 10 variants. It does not find
   documents on its own; it re-ranks what keyword or hybrid search already found. [Section 12](#12-reranking-a-second-closer-look)
   explains how rerankers work.

### How hybrid fusion works: Reciprocal Rank Fusion (RRF)

BM25 scores have no upper limit (5.43 here), and cosine scores sit around 0.1 to 0.6. You cannot add them. RRF ignores the
scores and adds up **ranks** instead:

```math
\text{RRF}(d) \;=\; \sum_{\text{each result list}} \frac{1}{k + \text{rank}(d)}, \qquad k = 60
```

A chunk that ranks high in *both* lists wins. `k = 60` is the value from the original paper (Cormack et al., 2009) and the one
Azure AI Search's documentation describes. Worked example from the lab, "Can I wear sneakers at work?":

| Chunk | BM25 rank | Vector rank | RRF |
| --- | --- | --- | --- |
| 2 (the answer) | 2 | 1 | 1/62 + 1/61 = **0.0325** |
| 1 | 1 | 3 | 1/61 + 1/63 = 0.0323 |
| 3 | not matched | 2 | 1/62 = 0.0161 |

BM25 was wrong, but hybrid still put the right chunk first, because vector search ranked it first and BM25 ranked it second.

### The lab's scoreboard

Lab step 5 asks six answerable questions (plus one that is not in the document) of all three methods. An excerpt, with the full
output in the [labs README](../doc_qa_agent/labs/README.md#retrieval_labpy):

```text
   "I feel ill, can I stay home?"  (answer in chunk 2)
      BM25    no chunk shares a word with the question     MISS
      vector  2 > 3 > 1   cosine 0.243 0.152 0.141         ok
      hybrid  2 > 3 > 1   RRF    0.0164 0.0161 0.0159      ok
   "When is payday?"  (answer in chunk 3)
      BM25    2 > 1 > 3   score  0.43 0.39 0.31            MISS
      vector  3 > 4 > 2   cosine 0.330 0.291 0.260         ok
      hybrid  2 > 3 > 1   RRF    0.0323 0.0323 0.0161      TIE with chunk 3
…
   top-1 right on the 6 answerable questions: BM25 3/6 | vector 6/6 | hybrid 5/6
   recall@3 (answer anywhere in the top 3):    BM25 5/6 | vector 6/6 | hybrid 6/6
   MRR (mean of 1/rank of the answer, 0 if missing): BM25 0.639 | vector 1.000 | hybrid 0.917
```

Why BM25 missed three times:

| Question | Words that matched | Why it missed |
| --- | --- | --- |
| I feel ill, can I stay home? | None | The handbook says "sick", never "ill" |
| When is payday? | Only "is" (IDF 0.357) | "payday" is not in the text. Chunk 2 won because it contains "is" twice |
| Can I wear sneakers at work? | "at" twice and "work" in chunk 1; "wear" and "at" in chunk 2 | "sneakers" is not in the text ("shoes" is), and chunk 1 is shorter |

And hybrid's "miss" on payday is an **exact tie**: chunk 2 got 1/61 (BM25 #1) + 1/63 (vector #3), and chunk 3 got 1/63 + 1/61.
Fusing a bad list with a good one can drag the good one down. A reranker fixes it, as
[section 12](#12-reranking-a-second-closer-look) shows on this very question; so can weighting one list more (Azure AI Search
supports vector weights).

> **Honest caveat:** this is 4 chunks and 6 conversational questions, written on purpose with different words from the
> handbook. It shows *why* vectors help with paraphrases. It does **not** show that vectors beat BM25 in general. On the BEIR
> benchmark (18 datasets), BM25 was a robust baseline that dense retrievers often failed to beat outside their training domain
> (Thakur et al., 2021). BM25 wins on exact tokens: product and error codes, names, acronyms, legal citations, and new jargon an
> embedding model never saw. In Anthropic's contextual-retrieval experiments, starting from embeddings alone (5.7% of right
> chunks missing from the top 20), **plain** hybrid search cut failures by only about 12% (to 5.0%), and plain hybrid plus a
> reranker by about 39% (3.5%). The big wins came from *contextual* retrieval: 35% with contextual embeddings, 49% adding
> contextual BM25, and 67% adding a reranker (1.9%). Details in [section 13](#five-popular-upgrades-and-the-price-of-each).

### Which is better, and when to use which

There is no single winner. Use this as a starting point, then [measure](#14-measuring-retrieval):

| Your situation | Start with | Why |
| --- | --- | --- |
| Users type exact codes, names, IDs, error messages | Keyword (BM25) | Exact tokens, scores you can explain, no embedding cost |
| Users ask in their own words over prose | Vector | Handles synonyms and paraphrases |
| Real users, real documents, production | **Hybrid + a reranker** | Covers both failure modes; the common production default |
| Prices, dates, counts, orders | SQL or an API | Exact answers, not similar ones |
| Questions in one language, documents in another | Vector, with a multilingual embedding model | BM25 needs the same words |
| A few pages in total | Paste it all into the prompt | Nothing to retrieve wrongly |

```mermaid
flowchart TD
    A{"Is the data structured?<br/>prices, dates, orders"}:::yellow -->|yes| SQL["Query it:<br/>SQL or an API"]:::teal
    A -->|no| B{"Does all of it fit<br/>in the prompt?"}:::yellow
    B -->|yes| ALL["Paste it all.<br/>No retrieval to get wrong"]:::green
    B -->|no| C{"How do users search?"}:::yellow
    C -->|"exact codes, names, IDs"| KW["Keyword search<br/>BM25"]:::orange
    C -->|"natural questions"| V["Vector search"]:::blue
    C -->|"both, or not sure"| H["Hybrid:<br/>BM25 + vector + RRF"]:::purple
    V --> RR{"Right chunk found<br/>but ranked low?"}:::yellow
    H --> RR
    RR -->|yes| RK["Add a reranker"]:::purple
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

## 10. BM25 from scratch

**BM25** ("BM" stands for *best matching*) is the ranking function behind most keyword search. Its full name, *Okapi BM25*,
comes from the Okapi search system at City University London, where it was developed in the 1980s and 1990s. It is still the
default in Lucene, Elasticsearch, OpenSearch, Solr and Azure AI Search.

### Step 1: the inverted index

Like the index at the back of a book, an **inverted index** maps each word to the chunks that contain it (its **postings**) and
how often it appears there. Built from the four handbook chunks:

| Word | Postings (chunk × count) | n = chunks containing it |
| --- | --- | --- |
| `sick` | 2 ×2 | 1 |
| `days` | 2 ×5 | 1 |
| `paid` | 2 ×1, 3 ×1 | 2 |
| `is` | 1 ×1, 2 ×2, 3 ×1 | 3 |
| `the` | 2 ×3, 3 ×4, 4 ×1 | 3 |
| `payday` | none | 0 |

At query time, the engine only looks up the query's words and scores only the chunks they point to. It never reads the other
documents, which is why keyword search is fast even over billions of documents.

```mermaid
flowchart LR
    Q(["paid sick days"]):::yellow --> T1["paid"]:::orange
    Q --> T2["sick"]:::orange
    Q --> T3["days"]:::orange
    T1 --> P1["chunk 2 ×1<br/>chunk 3 ×1"]:::teal
    T2 --> P2["chunk 2 ×2"]:::teal
    T3 --> P3["chunk 2 ×5"]:::teal
    P1 --> S["Score only chunks 2 and 3<br/>with BM25, then sort"]:::blue
    P2 --> S
    P3 --> S
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

### Step 2: the formula

```math
\text{score}(D, Q) \;=\; \sum_{q \in Q} \text{IDF}(q) \cdot
\frac{f(q, D)\,(k_1 + 1)}{f(q, D) + k_1 \left(1 - b + b\,\dfrac{|D|}{\text{avgdl}}\right)}
\qquad
\text{IDF}(q) \;=\; \ln\!\left(1 + \frac{N - n(q) + 0.5}{n(q) + 0.5}\right)
```

| Symbol | Meaning | In the handbook |
| --- | --- | --- |
| `f(q, D)` | How many times word `q` appears in chunk `D` (term frequency) | `days` appears 5 times in chunk 2 |
| `\|D\|` | Length of chunk `D`, in words | Chunk 2 has 88 words |
| `avgdl` | Average chunk length | 57.5 words |
| `N` | Number of chunks | 4 |
| `n(q)` | Number of chunks that contain `q` | `paid` is in 2 |
| `k1` | Saturation: how fast repeats stop helping | 1.2 |
| `b` | Length normalisation: how much long chunks are discounted | 0.75 |

It boils down to three ideas.

1. **Rare words count more** (IDF). `days` is in 1 of 4 chunks: IDF 1.204. `paid` is in 2: 0.693. `is` is in 3: 0.357. A word
   in every chunk would get only 0.105. Words in *no* chunk have the highest IDF (2.303) but add nothing, because nothing
   contains them.
2. **Repeats help, with diminishing returns** (`k1`). `days` appears 5 times in chunk 2 and adds 1.983. One occurrence of a
   word with the same IDF in the same chunk adds 0.989 (that is `wear` in the sneakers question). Five times the word, about
   twice the score.
3. **Long chunks are discounted** (`b`). Chunk 2 is 88 words against an average of 57.5, so every match in it counts a little
   less.

### Step 3: score a real question

Lab step 2 scores "How many paid sick days do employees get?" word by word:

```text
2  BM25    "How many paid sick days do employees get?"
   N=4 chunks, avgdl=57.5 words, k1=1.2, b=0.75, IDF = ln(1 + (N - n + 0.5) / (n + 0.5))
   word        n     IDF  tf in chunk 2    adds
   how         0   2.303              0   0.000
   many        0   2.303              0   0.000
   paid        2   0.693              1   0.570
   sick        1   1.204              2   1.441
   days        1   1.204              5   1.983
   do          1   1.204              0   0.000
   employees   1   1.204              2   1.441
   get         0   2.303              0   0.000
   total:    chunk 1 = 0.000   chunk 2 = 5.434   chunk 3 = 1.656   chunk 4 = 0.000
```

### Step 4: the two knobs

Lab step 3 shows what one matching word is worth (IDF left out) as you turn `k1` and `b`:

```text
3  KNOBS   one matching word, IDF left out
   k1 saturates repeats: tf*(k1+1)/(tf+k1) on an average-length chunk
      tf =           1      2      3      5     10    100
      k1 = 0.0    1.00   1.00   1.00   1.00   1.00   1.00
      k1 = 1.2    1.00   1.38   1.57   1.77   1.96   2.17
      k1 = 3.0    1.00   1.60   2.00   2.50   3.08   3.88
   b punishes long chunks: tf = 1, k1 = 1.2, chunk length / average length =
      ratio =      0.5      1      2      4
      b = 0.0     1.00   1.00   1.00   1.00
      b = 0.75    1.26   1.00   0.71   0.45
      b = 1.0     1.38   1.00   0.65   0.38
```

- `k1 = 0` gives a yes/no model: one mention counts the same as a hundred. With the default 1.2, a word repeated 100 times is
  worth only 2.17 times one mention, so keyword stuffing does not pay. Raise `k1` when repeats really do signal relevance.
- `b = 0` ignores length. With `b = 1`, a chunk four times the average length gets 0.38 per match instead of 1.00. Lower `b`
  when long documents are long because they cover more, not because they ramble.
- The defaults, **`k1 = 1.2` and `b = 0.75`**, are the same in Lucene, Elasticsearch, Azure AI Search (where you can change
  them per index) and SQLite FTS5 (where they are fixed).

### Step 5: the same formula, different versions

Implementations disagree on small details, so do not compare raw scores across engines. Rankings are what matter.

| Detail | Versions you will meet |
| --- | --- |
| IDF | The classic Okapi form `ln((N − n + 0.5) / (n + 0.5))` is **zero or negative** when a word is in half or more of the documents. Lucene adds 1 inside the log so it stays positive (the version used on this page). SQLite FTS5 keeps the classic form and floors it at a tiny positive number |
| The `(k1 + 1)` factor | It multiplies every score by the same constant, so it never changes the ranking. Lucene 8 and later drop it ([LUCENE-8563](https://issues.apache.org/jira/browse/LUCENE-8563)), so Elasticsearch scores are smaller than this page's but rank the same |
| The sign | SQLite's `bm25()` returns the score times −1, so that `ORDER BY bm25(t)` puts the best match first |

Lab step 4 checks the first and last rows. With 4 chunks, a word in 2 of them gets an IDF of `ln(2.5 / 2.5) = 0` in SQLite's
version, and `do` (in 1 chunk) gets 0.847 instead of 1.204. That is why SQLite scores chunk 3 at only 0.739 against our 1.656.
Plug SQLite's IDF into our formula and you get SQLite's numbers exactly (`True`).

### Step 6: analyzers decide what a "word" is

BM25 only counts what the **analyzer** hands it, so the analyzer matters as much as the formula:

- **Tokenizer.** This lab splits `doctor's` into `doctor` and `s`. Elasticsearch's standard analyzer keeps `dog's` as one token.
- **Lowercasing.** Without it, `Sick` and `sick` are different words.
- **Stop words.** Elasticsearch's standard analyzer keeps them by default. IDF makes them cheap, not free: in the payday question,
  the word `is` decided the whole ranking.
- **Stemming.** An English stemmer maps `days` to `day` and `breaks` to `break`, so more forms match.
- **Synonyms.** A synonym list with `ill, sick` would have fixed the lab's first miss ([exercise 2](#exercises)).

| BM25's strengths | BM25's weaknesses |
| --- | --- |
| Exact matches: codes, names, acronyms, rare words | Vocabulary mismatch: "ill" never finds "sick" |
| No model, no GPU, no embedding cost | Ignores word order and meaning ("dog bites man" = "man bites dog") |
| Scores you can explain word by word | Depends on the analyzer: stemming, stop words, synonyms |
| Fast at huge scale (inverted index) | Scores are not comparable across queries or engines |
| Updates instantly: no re-embedding | Weak for questions phrased very differently from the text |

## 11. BM25's relatives, from TF-IDF to rerankers

```mermaid
flowchart LR
    subgraph LEX["Lexical: exact words"]
        direction TB
        TF["TF-IDF"]:::orange --> BM["BM25<br/>BM25F, BM25+"]:::orange
    end
    subgraph LRN["Learned sparse"]
        direction TB
        SP["SPLADE<br/>doc2query"]:::purple
    end
    subgraph DEN["Dense: meaning"]
        direction TB
        BI["Bi-encoder<br/>DPR, text-embedding-3"]:::blue --> CB["Late interaction<br/>ColBERT"]:::blue
    end
    subgraph RER["Rerank the top results"]
        direction TB
        CE["Rerankers<br/>cross-encoders,<br/>Azure semantic ranker"]:::green
    end
    LEX --> LRN --> DEN --> RER
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
```

Left to right: more understanding of meaning, and more compute.

| Method | Family | The idea in one line | Cost |
| --- | --- | --- | --- |
| Boolean match | Lexical | A document matches or it does not. No ranking | Tiny |
| TF-IDF | Lexical | Term frequency × inverse document frequency. Repeats keep adding, no length correction | Tiny |
| **BM25** | Lexical | TF-IDF plus saturation (`k1`) and length normalisation (`b`) | Tiny |
| BM25F | Lexical, by field | Weight fields differently: a match in the title counts more than one in the body. SQLite's `bm25(table, 10.0, 5.0)` column weights are the same idea | Tiny |
| BM25+ | Lexical | Adds a small floor so very long documents are not over-penalised | Tiny |
| DFR, DFI, IB, LM Dirichlet | Lexical | Other probabilistic scoring models, offered by Lucene and Elasticsearch as alternatives | Tiny |
| doc2query | Lexical + model | At index time, generate likely questions for each chunk and add them to its text | Model calls at index time |
| SPLADE | Learned sparse | A model gives each word a weight, *including words that are not in the text* (it could add "ill" to a passage about "sick"), and still uses an inverted index | A model at index and query time |
| Bi-encoder (DPR, `text-embedding-3`) | Dense | One vector per text, compared with cosine. What this repo uses | One embedding per query |
| ColBERT | Late interaction | One vector *per token*; each query token finds its best match in the passage, and the matches add up | Many vectors per chunk |
| Cross-encoder reranker | Reranker | Reads the question and the passage *together* and outputs relevance. The most accurate and the slowest, so run it only on the top 20 to 100. [Section 12](#12-reranking-a-second-closer-look) covers it | One model call per (question, passage) |

The production pattern is **retrieve wide and cheap, then rerank narrow and expensive**:

```mermaid
flowchart LR
    C[("Millions of chunks")]:::teal --> R1["BM25 + vector<br/>cheap, high recall<br/>top 50"]:::orange --> F["RRF fusion"]:::orange --> R2["Cross-encoder reranker<br/>expensive, high precision<br/>top 5"]:::purple --> L["LLM"]:::blue
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
```

## 12. Reranking: a second, closer look

**Reranking** is a second search stage. The first stage (BM25, vector or hybrid search) quickly pulls a **shortlist** from
everything you have indexed. A **reranker** then reads each shortlisted chunk *together with the question*, gives it a new
score and re-orders the list, so that only the best few reach the chat model. A reranker never searches the whole collection.
It only re-orders what the first stage found.

Think of a library. The first stage is a librarian who pulls 50 likely books off the shelves in seconds, judging by titles and
the catalogue. The reranker is a subject expert who opens each of those 50 at the right page, reads it with your question in
mind and hands you the best five. The expert judges far better, but is far too slow to read the whole library.

### Why the first stage ranks imperfectly

- **BM25 only counts shared words.** "When is payday?" shares nothing useful with "Pay is issued every second Friday", so BM25
  ranked the payday chunk third ([section 9](#the-labs-scoreboard)).
- **A bi-encoder decides before it sees the question.** `text-embedding-3-small` turns each chunk into one vector *when the
  document is indexed*, so everything the chunk says is squeezed into 1,536 numbers before anyone asks anything. The question
  then meets that summary through a single cosine. That is what makes vector search fast, and what limits its precision: the
  payday chunk won with only 0.330, against 0.291 for the Contact chunk.
- **Fusion can blur a good list with a bad one.** RRF gave the payday chunk and a wrong chunk exactly the same score.

### Bi-encoder vs cross-encoder

```mermaid
flowchart LR
    subgraph BI["Bi-encoder: the first stage"]
        direction TB
        bq["Question"]:::yellow --> be1["Encoder"]:::blue --> bv1["Question vector"]:::blue --> cos["Cosine<br/>one dot product"]:::orange
        bc["Chunk"]:::yellow --> be2["Encoder<br/>run once, at indexing time"]:::blue --> bv2[("Chunk vector<br/>stored")]:::teal --> cos
    end
    subgraph CE["Cross-encoder: the reranker"]
        direction TB
        cin["Question + chunk<br/>as ONE input"]:::yellow --> ct["Transformer<br/>every question word attends<br/>to every chunk word"]:::purple --> cs["Relevance score<br/>no vector"]:::green
    end
    BI ~~~ CE
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

| | Bi-encoder (first stage) | Cross-encoder (reranker) |
| --- | --- | --- |
| Input | One text at a time | The question and one passage, together |
| The chunk side | Computed once at indexing time, then stored | Cannot be stored: the score depends on the pair |
| Output | A vector, compared with cosine | One relevance score, and no vector |
| Work per question over N chunks | One embedding, then N cheap dot products (or an ANN index) | N full model runs |
| Accuracy | Good | Better: the model reads the question and the passage side by side |
| Use it for | Searching millions of chunks | Re-ordering the top 20 to 100 |

Inside a cross-encoder, the question and the passage pass through the transformer as one input, so attention can connect
"payday" with "Pay is issued every second Friday" directly. The price is that nothing can be computed ahead of time. The
Sentence-Transformers documentation puts a number on it: clustering 10,000 sentences with a cross-encoder means scoring about
50 million pairs, roughly 65 hours, while a bi-encoder embeds them in about 5 seconds. Hence the split: BM25 and the bi-encoder
**retrieve**; the cross-encoder **reranks**.

### What happens during a rerank

```mermaid
sequenceDiagram
    autonumber
    participant A as Your app
    participant S as Search index (BM25 + vectors)
    participant R as Reranker
    participant L as Chat model
    A->>S: the question
    S-->>A: shortlist: top 50 after RRF
    loop every shortlisted chunk, in parallel
        A->>R: (question, chunk)
        R-->>A: relevance score
    end
    Note over A,S: sort by the new score,<br/>drop low scores, keep the top 5
    A->>L: question + the 5 best chunks
    L-->>A: answer with citations
```

### A real run on the handbook (lab step 6)

This repo installs no cross-encoder, so lab step 6 uses the chat model (`gpt-6-luna`) as the reranker. It sends one
(question, chunk) pair per call, with this prompt, and reads back a number:

```text
Question: {q}

Passage:
{p}

On a scale of 0 to 10, how well does this passage answer the question? 10 = it contains the answer, 0 = unrelated. Reply with only the number.
```

An excerpt of the output, with the full run in the [labs README](../doc_qa_agent/labs/README.md#retrieval_labpy):

```text
6  RERANK  hybrid's top 3 again, graded 0-10 by a chat model that reads the question with each chunk
   "When is payday?"  (answer in chunk 3)
      hybrid   2 > 3 > 1   RRF    0.0323 0.0323 0.0161     TIE with chunk 3
      reranked 3 > 2 > 1   grade  10 0 0                   ok, keeps 1 of 3
   "Can I wear sneakers at work?"  (answer in chunk 2)
      hybrid   2 > 1 > 3   RRF    0.0325 0.0323 0.0161     ok
      reranked 2 > 1 > 3   grade  7 0 0                    ok, keeps 1 of 3
   "Who is the CEO?"  (answer is NOT in the document)
      hybrid   4 > 2 > 3   RRF    0.0323 0.0323 0.0164
      reranked 4 > 2 > 3   grade  0 0 0                    keeps 0 of 3
   top-1 right on the 6 answerable questions: hybrid 5/6 | reranked 6/6
   recall@3 (answer anywhere in the top 3):    hybrid 6/6 | reranked 6/6   re-ordering cannot add a chunk
   MRR (mean of 1/rank of the answer, 0 if missing): hybrid 0.917 | reranked 1.000
   chunks handed to the answering model: 21 without the cutoff, 6 with it; none at all for "Who is the CEO?"
```

"When is payday?" before, during and after the rerank:

| | Chunk 2 (Time off, Dress code) | Chunk 3 (Tips and pay, Equipment) | Chunk 1 (Working hours) |
| --- | --- | --- | --- |
| **Before:** hybrid's RRF score and rank | 0.0323, #1 | 0.0323, #2 (an exact tie) | 0.0161, #3 |
| **During:** the reranker reads the question with the chunk | 0 / 10 | 10 / 10 | 0 / 10 |
| **After:** the new order | #2, dropped by the cutoff | **#1, kept** | #3, dropped |

What the run shows:

1. **It fixed the ranking.** Top-1 went from 5/6 to 6/6, and MRR from 0.917 to 1.000.
2. **It cannot fix recall.** Recall@3 stayed at 6/6. A reranker only re-orders the shortlist: if the right chunk is not on it,
   no reranker can bring it back. That is why the first stage is tuned for recall and shortlists generously.
3. **Its scores mean something on their own.** Cosine similarity is relative: chunk 4 scored 0.317 for "Who is the CEO?",
   although no chunk mentions a CEO. The reranker gave all three CEO candidates 0. With a cutoff of 3, the chat model receives
   6 chunks instead of 21 for the seven questions, and none at all for the CEO question, which makes "it is not in the
   document" the easy answer.
4. **Partial answers get partial grades.** "Can I wear sneakers at work?" got a median of 7, not 10: the handbook only says
   "Closed-toe, non-slip shoes are required behind the counter". Azure's semantic ranker uses the same idea on its 0-to-4
   scale, where 4 answers the question completely and 2 answers it partly.
5. **An LLM grader drifts a little.** Across our runs, "ill" got 7 to 10 and "sneakers" 6 to 10, while every other grade and
   every order stayed the same. Keep cutoffs coarse. Azure's documentation gives the same advice for `@search.rerankerScore`.
6. **It costs one model call per pair:** 21 here. The lab sends them in parallel with `model.batch`, and the whole live run,
   embeddings included, took about 16 seconds.

> **Honest caveat:** four chunks are too few to show what a reranker is worth. Here hybrid already had the right chunk first on
> 5 of 6 questions. Rerankers matter more on large collections, where the right chunk often lands far down the first stage's
> list. Measure on your own questions, before and after, with the metrics in [section 14](#14-measuring-retrieval).

### Kinds of reranker

| Kind | How it scores | Examples | Trade-off |
| --- | --- | --- | --- |
| **Cross-encoder** | One transformer reads the (question, passage) pair and outputs a relevance score | [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (trained on MS MARCO), [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (multilingual). Nogueira and Cho's BERT re-ranker (2019) took the top of the MS MARCO passage leaderboard, 27% better in MRR@10 than the previous best | Accurate. You host the model; one run per pair |
| **Hosted rerank API** | The same idea as a service: send the question and a list of passages, get them back sorted, with scores | Azure AI Search's **semantic ranker** reranks the top 50 of a BM25 or RRF result and returns `@search.rerankerScore` from 0 to 4. **Cohere Rerank** takes a `query`, a list of `documents` and `top_n` | Nothing to host, billed per use. Your text goes to the service |
| **Late interaction** | Keeps one vector *per token* of every passage, computed ahead of time. At query time each query token takes its best match in the passage (MaxSim), and the matches are added up | ColBERT, which its authors measured at two orders of magnitude faster than BERT re-rankers, with competitive quality | Many vectors per chunk to store. Can rerank, or retrieve on its own |
| **LLM, pointwise** | Ask a chat model to grade each (question, passage) pair | Lab step 6 | Easy to try if you already have a chat deployment. Every grade is a full chat call, and grades drift a little |
| **LLM, listwise** | Give the model several passages at once and ask for an order, such as `[2] > [3] > [1]`. For a long list, slide a window from the back of the list to the front | RankGPT (Sun et al., 2023), which found instructed LLMs competitive with, and sometimes better than, supervised rerankers | Compares passages with each other, but needs long prompts |

ColBERT's MaxSim score, as defined in the paper:

```math
S(q, d) \;=\; \sum_{i \,\in\, \text{query tokens}} \; \max_{j \,\in\, \text{passage tokens}} \; E_{q_i} \cdot E_{d_j}
```

### When to add a reranker

- **Measure first.** If recall@k is high but top-1 or MRR is low, the right chunk is being found and ranked badly: a reranker
  is the fix. If recall@k is low, fix the first stage (chunking, hybrid search, query rewriting) instead.
- **Shortlist wide, keep few.** The Sentence-Transformers example retrieves about 100 candidates; Azure's semantic ranker
  reranks the top 50. Then give the chat model the best 3 to 5, or everything above a cutoff.
- **Budget the latency.** Every question now costs one reranker run per candidate. Send them in parallel.
- **Check what a cutoff throws away.** A reranker judges the question literally. In [exercise 4](#exercises), "Who fixes a
  broken grinder?" got 0 for the right chunk in five calls out of seven, because the handbook says to report a broken grinder,
  not who fixes it. A cutoff would have dropped the one useful chunk.

## 13. Retrieval strategies used in industry

| Strategy | The problem it fixes | How | In this repo? |
| --- | --- | --- | --- |
| **Hybrid search** | Vocabulary mismatch in either direction | BM25 + vector, fused with RRF | Lab step 5 only |
| **Reranking** | The right chunk is retrieved but ranked 7th | A cross-encoder or Azure's semantic ranker over the top 20 to 100 | Lab step 6 only, with the chat model as the reranker ([section 12](#12-reranking-a-second-closer-look)) |
| **Query rewriting** | Chatty or vague questions, follow-ups like "what about those?" | An LLM rewrites the question into a standalone search query | **Yes.** The agent writes its own search text: the `(searching for: …)` line |
| Multi-query | One phrasing misses | Generate several variants, search each, fuse with RRF (Azure's query rewrite makes up to 10) | No |
| HyDE | The question looks nothing like the answer | An LLM writes a *hypothetical* answer; embed that instead of the question | No |
| Metadata filters and security trimming | Wrong version, wrong department, leaked documents | Filter by date, product or permission before or during the search | No |
| Parent-document ("small-to-big") | Small chunks lose context | Search small chunks, return their parent section | No |
| Contextual retrieval | Chunks that make no sense alone | Prepend LLM-written context to each chunk before embedding and BM25. Anthropic measured 49% fewer failed retrievals than embeddings alone, 67% with reranking | No |
| MMR (maximal marginal relevance) | The top results say the same thing | Pick results that match the query but differ from each other | No, but `store.max_marginal_relevance_search(query, k=3, fetch_k=20)` works on the same store |
| GraphRAG | "Global" questions such as "what are the main themes?" | An LLM builds an entity graph and community summaries; answer from the summaries | No |
| Agentic retrieval | The first search fails | Let the agent grade the results and search again | Partly: the agent *can* search again. The LangGraph "hybrid RAG" flow in [The RAG agent](rag-agent.md#three-styles-of-rag) is a future step |
| Incremental indexing and caching | Re-embedding everything on every start | Persist vectors; re-embed only chunks whose text changed | No: the index is rebuilt on every start |

A production pipeline puts several of these together:

```mermaid
flowchart LR
    subgraph IDX["Indexing: when documents change"]
        direction TB
        i1["Parse<br/>OCR, layout, Markdown"]:::orange --> i2["Clean<br/>drop headers, footers"]:::orange --> i3["Chunk<br/>by structure"]:::orange --> i4["Enrich<br/>title, section, date,<br/>permissions, context"]:::purple --> i5["Embed"]:::blue --> i6[("Index<br/>BM25 + vectors<br/>+ metadata")]:::teal
    end
    subgraph ASK["Query: every question"]
        direction TB
        q1["Rewrite the question"]:::purple --> q2["Hybrid search<br/>top 50"]:::orange --> q3["RRF fusion"]:::orange --> q4["Rerank<br/>keep the top 5"]:::purple --> q5["Permission filter"]:::teal --> q6["LLM answers<br/>with citations"]:::blue
    end
    IDX --> ASK
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
```

### Five popular upgrades, and the price of each

A widely shared summary of "advanced RAG" names five upgrades: smart chunking, hybrid search, reranking, query rewriting and
GraphRAG. It makes a good point: each one buys better retrieval with more moving parts, so the real decision is which price you
are willing to pay. Here is where each one plugs in, and when you pay for it:

```mermaid
flowchart LR
    subgraph IDX["Paid once, when documents are indexed"]
        direction TB
        c1["Smart chunking<br/>price: parsing and tuning"]:::orange
        c2["Contextual retrieval<br/>price: 1 LLM call per chunk"]:::purple
        c3["GraphRAG<br/>price: an LLM reads<br/>the whole corpus"]:::purple
    end
    subgraph QRY["Paid on every question"]
        direction TB
        q1["Query rewriting<br/>price: 1 LLM call, and drift"]:::purple --> q2["Hybrid search<br/>price: a second index,<br/>and fusion"]:::orange --> q3["Reranking<br/>price: 1 model call<br/>per candidate"]:::purple
    end
    IDX --> QRY
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
```

| Upgrade | What it buys | The price | What the evidence says | In this repo |
| --- | --- | --- | --- | --- |
| **Smart chunking** | Chunks that can answer a question on their own | Parsing work and tuning per document type. Semantic splitting also costs embeddings at index time | The right size depends on the answers: 64 to 128 tokens for short facts, 512 to 1,024 for long ones (Bhat et al., 2025). Meaning-based splitting showed no consistent gain over fixed sizes (Qu et al., 2024) | Recursive splitter, 24 to 109 tokens per chunk ([section 3](#how-big-should-a-chunk-be-what-the-evidence-says)) |
| **Hybrid search** | Exact words *and* meaning | A second index to build and keep in sync, and a fusion step | Plain BM25 + embeddings: about 12% fewer failed retrievals than embeddings alone (5.7% → 5.0%, Anthropic) | Lab step 5 |
| **Reranking** | The best few chunks first, weak ones dropped | One model call per candidate, on every question | About 30% fewer failures on top of plain hybrid (5.0% → 3.5%), about 34% on top of contextual hybrid (2.9% → 1.9%) | Lab step 6 |
| **Query rewriting** | A searchable query from a chatty or follow-up question | One more LLM call, and *drift*: the rewrite can change what was asked. Log the question and the rewrite side by side | Rewrite-Retrieve-Read (Ma et al., 2023) reported consistent gains on open-domain and multiple-choice QA | **Yes.** The agent writes its own search text, printed as `(searching for: …)` under your question |
| **GraphRAG** | Answers about the whole corpus, such as "what are the main themes?" | An LLM reads every chunk to extract entities and write summaries. Microsoft's README warns that indexing "can be an expensive operation" and says to "start small" | Edge et al. (2024) | No. A one-page handbook has no whole-corpus question worth that bill |

Three corrections to the popular version, all from Anthropic's own charts:

1. **The 49% is not hybrid search.** It is *contextual retrieval*: contextual embeddings plus contextual BM25, measured against
   embeddings alone. Plain hybrid search gave about 12%. Most of the gain came from an LLM writing 50 to 100 tokens of context
   for each chunk before indexing, a one-time cost Anthropic put at \$1.02 per million document tokens with prompt caching. It
   is a sixth upgrade, and the list leaves it out.
2. **The 67% is reranking on top of contextual retrieval.** Reranking plain hybrid gave about 39%. All of these are averages
   across Anthropic's test domains with one embedding model (Gemini Text 004), counting how often the right chunk was missing
   from the top 20.
3. **A reranker adds recall only when it reranks a wider list.** Anthropic fetched 150 chunks and reranked them down to 20, so
   chunks from places 21 to 150 could move up. Lab step 6 reranks 3 and keeps 3, so its recall@3 cannot change.

**Which of the five is missing here?** In `app.py`, query rewriting is in place (the model writes the search text) and chunking
is the simple recursive kind. Hybrid search and reranking exist only in the lab. GraphRAG and contextual retrieval are absent. A
sensible order for a real app, paying only for what your measurements show:

1. **Measure** recall@k and MRR on your own questions ([section 14](#14-measuring-retrieval)).
2. **Low recall:** add hybrid search if users type exact codes and names; try contextual retrieval or structure-aware chunking
   if chunks make no sense on their own.
3. **High recall, low MRR:** add a reranker over a wider shortlist.
4. **Questions about the whole corpus:** consider GraphRAG, and only then.

## 14. Measuring retrieval

Measure retrieval **on its own**, before judging answers. If the right chunk never arrives, no prompt can save the answer.
You need a list of questions, each with the chunk (or chunks) that holds its answer. The lab has six.

| Metric | Question it answers | Lab: BM25 / vector / hybrid |
| --- | --- | --- |
| Top-1 accuracy (hit@1) | Is the best result the right one? | 3/6 · 6/6 · 5/6 |
| **Recall@k** | Is the right chunk anywhere in the top `k`? This is what the model actually sees | 5/6 · 6/6 · 6/6 (k = 3) |
| Precision@k | What share of the `k` results is relevant? With one right chunk and `k = 3`, at most 1/3 | |
| **MRR** (mean reciprocal rank) | On average, how high is the first right chunk? 1/rank, or 0 if missing | 0.639 · 1.000 · 0.917 |
| nDCG@k | Like MRR, but allows several right chunks and graded relevance, discounting lower ranks by log₂(rank + 1) | |

BM25's MRR, worked out: the ranks of the right chunk were 1, missing, 3, 1, 2, 1, so
(1 + 0 + 1/3 + 1 + 1/2 + 1) / 6 = **0.639**.

Lab step 6 puts a reranker on top of hybrid: top-1 6/6, recall@3 6/6, MRR 1.000. MRR rose while recall stayed put. That
pattern, the right chunk found but ranked too low, is exactly the problem a reranker solves
([section 12](#12-reranking-a-second-closer-look)).

The full evaluation design, including answer and grounding metrics, is in [Agent evals](agent-evals.md).

## Glossary

| Term | Meaning |
| --- | --- |
| Chunk | A small piece of a document, the unit that is embedded and retrieved |
| Token | The unit a model reads: about 4 to 5 characters of English. The handbook is 284 tokens |
| Embedding | A vector produced by a neural model so that similar meanings point in similar directions |
| Dimension | How many numbers a vector has (1,536 here) |
| Cosine similarity | How closely two vectors point the same way, from −1 to 1 |
| Vector database | A database that stores vectors and finds the nearest ones to a query |
| ANN | Approximate nearest neighbour: fast search that may occasionally miss the true best match |
| HNSW | A layered graph index, the most common ANN index |
| Inverted index | A map from each word to the documents that contain it |
| BM25 | The standard keyword-ranking formula: IDF × saturated, length-normalised term frequency |
| IDF | Inverse document frequency: rare words weigh more |
| RRF | Reciprocal Rank Fusion: merges ranked lists by adding 1/(60 + rank) |
| Reranker | A second-stage model that reads the question with each shortlisted result and re-orders them. Slower and more accurate than the first stage |
| Bi-encoder | Encodes the question and each chunk separately into vectors, so chunk vectors can be computed ahead of time. The first stage of vector search |
| Cross-encoder | Encodes the question and one passage together and outputs a relevance score. The classic reranker |
| Late interaction | ColBERT's middle way: per-token vectors computed ahead of time, matched at query time with MaxSim |
| Pointwise / listwise | Reranking one passage at a time (a grade each) or several at once (an order) |
| Recall@k | The share of questions whose right chunk is in the top `k` |

## Exercises

All of them use [`retrieval_lab.py`](../doc_qa_agent/labs/retrieval_lab.py) or [`app.py`](../doc_qa_agent/app.py).

1. **Predict, then run.** Before you run the lab, guess which method misses "I feel ill, can I stay home?" and why.
2. **Add a synonym.** In `words()`, return `["sick" if w == "ill" else w for w in re.findall(...)]`. Re-run. BM25 now finds
   chunk 2 for the "ill" question, its recall@3 becomes 6/6, and its MRR rises to 0.806. You have built a synonym filter.
3. **Turn the knobs.** Set `K1 = 0.0`, then `3.0`, and `B = 0.0`, then `1.0`. Watch the `days` line in step 2.
4. **Add an exact-word question.** Add `"Who fixes a broken grinder?": 3` to `QUESTIONS`. Offline, BM25 gets it right and the
   vector and reranked rows say `(not scored)`; with `--azure` you get real scores for it. Now look at the reranker's grade. In
   our runs it was 0 in five calls out of seven and 7 in the other two: the handbook says to *report* a broken grinder to the
   shift lead, not who fixes it, so the cutoff often drops the only useful chunk. Ask "What should I do if the grinder breaks?"
   instead and it scores 10.
5. **Try MMR in the app.** In `search_document`, swap `store.similarity_search(query, k=3)` for
   `store.max_marginal_relevance_search(query, k=3, fetch_k=4)`. Do the passages change on a long PDF?
6. **Persist the index.** After `store.add_documents(chunks)`, call `store.dump("index.json")`. On the next start, use
   `InMemoryVectorStore.load("index.json", embeddings)` instead of re-embedding. Keep `index.json` out of git: it contains your
   document's text.
7. **Give the agent a second retriever.** Add a tool `lookup_section(name)` that runs `SELECT body FROM sections WHERE name = ?`.
   Ask "What does the Contact section say?" and watch which tool the agent picks.
8. **Measure your own document.** Write 10 questions about a long PDF, note the page that answers each, and compute recall@3
   with `k=3` versus `k=5`.
9. **Rerank in the app.** In `search_document`, fetch `k=10` instead of 3, grade each chunk with the lab's `RERANK_PROMPT`
   through `MODEL.batch(...)`, and return only the 3 best. On a long PDF, does the agent cite better pages? How much slower is
   each answer?
10. **Move the cutoff.** Set `RERANK_MIN = 8` in the lab and run it with `--azure` a few times. Does the sneakers chunk survive
    every run? What does that tell you about fine-grained thresholds?

## Sources

- How `app.py` and LangChain behave: read from the installed `langchain-core`, `langchain-openai` and `langchain-text-splitters`
  code, and measured by [`retrieval_lab.py`](../doc_qa_agent/labs/retrieval_lab.py).
- Embedding sizes and limits: [Azure OpenAI models](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/models).
- BM25: Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009);
  [Okapi BM25 on Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25);
  [Lucene `BM25Similarity`](https://lucene.apache.org/core/10_0_0/core/org/apache/lucene/search/similarities/BM25Similarity.html);
  [LUCENE-8563](https://issues.apache.org/jira/browse/LUCENE-8563);
  [Elasticsearch similarity settings](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity) and
  [standard analyzer](https://www.elastic.co/docs/reference/text-analysis/analysis-standard-analyzer);
  [SQLite FTS5 `bm25()`](https://www.sqlite.org/fts5.html).
- Azure AI Search: [BM25 scoring](https://learn.microsoft.com/en-us/azure/search/index-similarity-and-scoring),
  [configuring BM25](https://learn.microsoft.com/en-us/azure/search/index-ranking-similarity),
  [vector search](https://learn.microsoft.com/en-us/azure/search/vector-search-overview),
  [hybrid search](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview),
  [RRF scoring](https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking),
  [semantic ranker](https://learn.microsoft.com/en-us/azure/search/semantic-search-overview).
- RRF: Cormack, Clarke and Büttcher, [Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (SIGIR 2009).
- Reranking: Sentence-Transformers on [cross-encoders vs bi-encoders](https://www.sbert.net/examples/cross_encoder/applications/README.html)
  and [retrieve & re-rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html);
  Nogueira and Cho, [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (2019); Sun et al.,
  [Is ChatGPT Good at Search? (RankGPT)](https://arxiv.org/abs/2304.09542) (EMNLP 2023); the model cards for
  [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and
  [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3);
  [Cohere Rerank](https://docs.cohere.com/docs/rerank-overview); Azure's
  [how semantic ranker works](https://learn.microsoft.com/en-us/azure/search/semantic-search-overview#how-semantic-ranker-works).
- Benchmarks: Thakur et al., [BEIR](https://arxiv.org/abs/2104.08663) (2021); the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard).
- Indexes: Malkov and Yashunin, [HNSW](https://arxiv.org/abs/1603.09320) (2016); [FAISS](https://github.com/facebookresearch/faiss);
  [DiskANN](https://github.com/microsoft/DiskANN); [pgvector](https://github.com/pgvector/pgvector).
- Models and strategies: Karpukhin et al., [DPR](https://arxiv.org/abs/2004.04906) (2020); Khattab and Zaharia,
  [ColBERT](https://arxiv.org/abs/2004.12832) (2020); Formal et al., [SPLADE v2](https://arxiv.org/abs/2107.05720) (2021);
  Gao et al., [HyDE](https://arxiv.org/abs/2212.10496) (2022); Edge et al., [GraphRAG](https://arxiv.org/abs/2404.16130) (2024);
  Carbonell and Goldstein, [MMR](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf) (1998);
  Anthropic, [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024): the plain-hybrid and
  reranked-plain-hybrid figures (5.0% and 3.5%) are read from the bar charts in that post; the percentages are computed from them.
- Chunking and the five upgrades: Bhat et al., [Rethinking Chunk Size For Long-Document Retrieval](https://arxiv.org/abs/2505.21700)
  (2025); Qu et al., [Is Semantic Chunking Worth the Computational Cost?](https://arxiv.org/abs/2410.13070) (2024); Ma et al.,
  [Query Rewriting for Retrieval-Augmented Large Language Models](https://arxiv.org/abs/2305.14283) (EMNLP 2023); the
  [Microsoft GraphRAG README](https://github.com/microsoft/graphrag) (indexing cost warning).
- Parsing: [Azure AI Document Intelligence](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/overview),
  [MarkItDown](https://github.com/microsoft/markitdown).
