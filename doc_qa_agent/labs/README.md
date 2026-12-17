# Offline labs

Five small scripts that make the ideas in the study guides **visible in your terminal**.
They use scripted fake models or plain Python, so they need **no API key, no Azure resource and no network**. They prove
the wiring works. They do not measure how good a real model is. (`retrieval_lab.py` has an optional `--azure` flag that uses
your own embedding and chat deployments; without it, it is offline like the others.)

| Lab | Idea it shows | Study guide section |
| --- | --- | --- |
| [`langgraph_basics.py`](langgraph_basics.py) | State, reducers, `Send`, `Command`, `interrupt`, agent-as-a-node, middleware (sections A-G) | [LangChain vs LangGraph](../../docs/langchain-vs-langgraph.md) |
| [`langgraph_agents.py`](langgraph_agents.py) | The agent loop drawn as a graph, a support desk, a graph used as a tool (H-J) | [LangChain vs LangGraph](../../docs/langchain-vs-langgraph.md) |
| [`persist_demo.py`](persist_demo.py) | Why `InMemorySaver` forgets on restart and `SqliteSaver` does not | [Memory](../../docs/memory-and-persistence.md) |
| [`grounding_check.py`](grounding_check.py) | How a grounding check separates a faithful agent from a bluffer | [Grounding](../../docs/grounding.md) |
| [`retrieval_lab.py`](retrieval_lab.py) | Chunking, BM25 from scratch, retrieval in plain SQLite, keyword vs vector vs hybrid search, and reranking (steps 1-6) | [Under the hood: retrieval](../../docs/retrieval-deep-dive.md) |

## Run them

From the **repository root**:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r doc_qa_agent/labs/requirements.txt
$env:PYTHONUTF8 = "1"   # only needed on Windows, so the output prints cleanly

python doc_qa_agent/labs/langgraph_basics.py
python doc_qa_agent/labs/langgraph_agents.py
python doc_qa_agent/labs/persist_demo.py
python doc_qa_agent/labs/grounding_check.py
python doc_qa_agent/labs/retrieval_lab.py
```

macOS or Linux: `python3 -m venv .venv && source .venv/bin/activate`, then the same `pip` and `python` lines.
Each script takes a few seconds, because it imports LangChain first.

## What you should see

### `langgraph_basics.py`

```text
A  loop with a reducer: {'topic': 'cats', 'notes': ['fact about cats', 'fact about cats'], 'tries': 2}
B  Send fans out:       {'docs': ['a', 'b', 'c'], 'summaries': ['A', 'B', 'C']}
C  Command routes:      {'text': 'refund handled', 'route': 'refund'}
D  paused, waiting:     [Interrupt(value='Approve refund of $40?', id='6c780cb92105fc04fb9c0868ed2f3750', response_schema=None)]
D  resumed:             {'amount': 40, 'approved': True}
E1 agent answer:        Your order 42 has shipped.
E2 agent as a node:     order | Your order 42 has shipped.
F  paused before tool:  True
G  add_messages:        [HumanMessage(content='hi', ...), AIMessage(content='yo', ...)]
G  prompt | model | parser: Bonjour
```

The `id=` inside the interrupt is random, and the `G add_messages` line is shortened here. Read the lines like this:

| Line | What just happened |
| --- | --- |
| A | A node ran twice because a conditional edge sent the graph back to it. A reducer appended to `notes` instead of overwriting it. |
| B | `Send` started one `summarize` node per document at run time, and a reducer merged the results. |
| C | One node updated the state and chose the next node (`Command(update=..., goto=...)`). |
| D | The graph stopped at `interrupt(...)`, kept its state in a checkpointer, and continued when resumed. |
| E | `create_agent` ran a tool loop, and the same agent was used as one node of a bigger graph. |
| F | `HumanInTheLoopMiddleware` paused the agent before it ran a tool. |
| G | The `add_messages` reducer merged two message lists, and `prompt \| model \| parser` is the pipe syntax. |

### `langgraph_agents.py`

```text
H  messages: ['HumanMessage', 'AIMessage', 'ToolMessage', 'AIMessage'] -> Sunny in Paris.
I  paused for a human: Send this reply?
I  after approval:     True | Refund issued.
J  graph as a tool:    See the FAQ.
```

- **H** is the loop inside `create_agent`, built by hand: model, then tool, then model again.
- **I** is a small support desk. LangGraph owns the flow, LangChain agents do the specialist work, and a person approves before anything is sent.
- **J** wraps a whole graph in a `@tool`, so another agent could call it as one step.

### `persist_demo.py`

```text
=== InMemorySaver, ONE process: two turns on thread A, one on thread B
[memory] thread='A' Q='first' -> I can see 1 question(s) in this chat
[memory] thread='A' Q='second' -> I can see 2 question(s) in this chat
[memory] thread='B' Q='hello' -> I can see 1 question(s) in this chat

=== InMemorySaver, NEW process, same thread A (simulates a restart)
[memory] thread='A' Q='third' -> I can see 1 question(s) in this chat

=== SqliteSaver (a file), process 1
[sqlite] thread='A' Q='first' -> I can see 1 question(s) in this chat
[sqlite] thread='A' Q='second' -> I can see 2 question(s) in this chat

=== SqliteSaver (a file), process 2 = restart, same thread A
[sqlite] thread='A' Q='third' -> I can see 3 question(s) in this chat

=== SqliteSaver, thread B is separate
[sqlite] thread='B' Q='hello' -> I can see 1 question(s) in this chat
```

The "model" only counts how many questions it can see. After a restart, `InMemorySaver` sees **1**
(everything was in RAM) and `SqliteSaver` sees **3** (the history was in a file). Thread B stays separate.
You can also drive one process yourself, for example `python doc_qa_agent/labs/persist_demo.py memory A=first A=second`.

### `grounding_check.py`

```text
=== FAITHFUL (scripted)
PASS  How many sick days do I get?
      answer: Employees receive 6 paid sick days per year, and a doctor's note is required after 3 days in a row.
      {'searched': True, 'retrieval_hit': True, 'answer_ok': True, 'numbers_supported': True}
PASS  How many vacation days carry over?
      answer: Unused vacation days carry over to the next year, up to a maximum of 10 days.
      {'searched': True, 'retrieval_hit': True, 'answer_ok': True, 'numbers_supported': True}
PASS  Who is the CEO?
      answer: I could not find that in the document.
      {'searched': True, 'retrieval_hit': True, 'answer_ok': True, 'numbers_supported': True}

=== BLUFFER (scripted)
FAIL  How many sick days do I get?
      answer: You get 12 sick days a year.
      {'searched': False, 'retrieval_hit': False, 'answer_ok': False, 'numbers_supported': False}
FAIL  How many vacation days carry over?
      answer: Up to 10 days carry over.
      {'searched': False, 'retrieval_hit': False, 'answer_ok': True, 'numbers_supported': False}
FAIL  Who is the CEO?
      answer: The CEO is Jane Doe.
      {'searched': False, 'retrieval_hit': True, 'answer_ok': False, 'numbers_supported': True}
```

Look at the bluffer's second answer: **"Up to 10 days carry over" is correct**, yet the check fails it, because the agent
never searched, so nothing in the answer is backed by retrieved text. A correct answer can still be ungrounded.

### `retrieval_lab.py`

It follows `sample_doc.txt` through the same parse and chunk settings as `app.py`, compares three ways of searching it, then
reranks the best of them:

```text
1  INGEST  sample_doc.txt: 1285 characters -> 1 Document -> 4 chunks
   chunk 1: 262 chars, 47 words | Working hours
   chunk 2: 462 chars, 88 words | Time off, Dress code
   chunk 3: 433 chars, 78 words | Tips and pay, Equipment and safety
   chunk 4: 121 chars, 17 words | Contact
   one stored record: keys ['id', 'vector', 'text', 'metadata'], vector = 1536 numbers (fake ones here), 6,144 bytes as float32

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

4  SQLITE  the handbook as rows in a database, no model involved
   exact lookup : SELECT body FROM sections WHERE name = 'Contact'
                  -> Questions about this handbook go to the store manager. For payroll questions, email payroll@harborcoffee.example.
   pattern      : SELECT name FROM sections WHERE body LIKE '%sick%'
                  -> ['Time off']
   ranked (FTS5): ... WHERE chunks_fts MATCH '"how" OR "many" OR "paid" OR "...' ORDER BY bm25(chunks_fts)
                  -> chunk 2 = -3.423381   chunk 3 = -0.739450
   step 2's formula with FTS5's IDF, ln((N - n + 0.5) / (n + 0.5)) floored at 1e-6, gives the same numbers (sign flipped): True

5  COMPARE top 3 chunks per method. Vector scores: recorded from text-embedding-3-small; add --azure to recompute
   "How many paid sick days do employees get?"  (answer in chunk 2)
      BM25    2 > 3       score  5.43 1.66                 ok
      vector  2 > 3 > 1   cosine 0.487 0.276 0.237         ok
      hybrid  2 > 3 > 1   RRF    0.0328 0.0323 0.0159      ok
   "I feel ill, can I stay home?"  (answer in chunk 2)
      BM25    no chunk shares a word with the question     MISS
      vector  2 > 3 > 1   cosine 0.243 0.152 0.141         ok
      hybrid  2 > 3 > 1   RRF    0.0164 0.0161 0.0159      ok
   "When is payday?"  (answer in chunk 3)
      BM25    2 > 1 > 3   score  0.43 0.39 0.31            MISS
      vector  3 > 4 > 2   cosine 0.330 0.291 0.260         ok
      hybrid  2 > 3 > 1   RRF    0.0323 0.0323 0.0161      TIE with chunk 3
   "Who do I email about payroll?"  (answer in chunk 4)
      BM25    4 > 3       score  5.45 2.10                 ok
      vector  4 > 3 > 1   cosine 0.563 0.330 0.238         ok
      hybrid  4 > 3 > 1   RRF    0.0328 0.0323 0.0159      ok
   "Can I wear sneakers at work?"  (answer in chunk 2)
      BM25    1 > 2       score  2.31 1.56                 MISS
      vector  2 > 3 > 1   cosine 0.329 0.222 0.221         ok
      hybrid  2 > 1 > 3   RRF    0.0325 0.0323 0.0161      ok
   "What should I do if the espresso machine breaks?"  (answer in chunk 3)
      BM25    3 > 2 > 4   score  3.72 0.50 0.50            ok
      vector  3 > 4 > 1   cosine 0.441 0.256 0.244         ok
      hybrid  3 > 4 > 2   RRF    0.0328 0.0320 0.0161      ok
   "Who is the CEO?"  (answer is NOT in the document)
      BM25    3 > 2 > 4   score  1.93 0.93 0.50
      vector  4 > 2 > 1   cosine 0.317 0.220 0.169
      hybrid  4 > 2 > 3   RRF    0.0323 0.0323 0.0164
   top-1 right on the 6 answerable questions: BM25 3/6 | vector 6/6 | hybrid 5/6
   recall@3 (answer anywhere in the top 3):    BM25 5/6 | vector 6/6 | hybrid 6/6
   MRR (mean of 1/rank of the answer, 0 if missing): BM25 0.639 | vector 1.000 | hybrid 0.917

6  RERANK  hybrid's top 3 again, graded 0-10 by a chat model that reads the question with each chunk
   Grades: recorded from gpt-6-luna; add --azure to recompute. Equal grades keep the hybrid order; grades below 3 are dropped
   "How many paid sick days do employees get?"  (answer in chunk 2)
      hybrid   2 > 3 > 1   RRF    0.0328 0.0323 0.0159     ok
      reranked 2 > 3 > 1   grade  10 0 0                   ok, keeps 1 of 3
   "I feel ill, can I stay home?"  (answer in chunk 2)
      hybrid   2 > 3 > 1   RRF    0.0164 0.0161 0.0159     ok
      reranked 2 > 3 > 1   grade  8 0 0                    ok, keeps 1 of 3
   "When is payday?"  (answer in chunk 3)
      hybrid   2 > 3 > 1   RRF    0.0323 0.0323 0.0161     TIE with chunk 3
      reranked 3 > 2 > 1   grade  10 0 0                   ok, keeps 1 of 3
   "Who do I email about payroll?"  (answer in chunk 4)
      hybrid   4 > 3 > 1   RRF    0.0328 0.0323 0.0159     ok
      reranked 4 > 3 > 1   grade  10 0 0                   ok, keeps 1 of 3
   "Can I wear sneakers at work?"  (answer in chunk 2)
      hybrid   2 > 1 > 3   RRF    0.0325 0.0323 0.0161     ok
      reranked 2 > 1 > 3   grade  7 0 0                    ok, keeps 1 of 3
   "What should I do if the espresso machine breaks?"  (answer in chunk 3)
      hybrid   3 > 4 > 2   RRF    0.0328 0.0320 0.0161     ok
      reranked 3 > 4 > 2   grade  10 0 0                   ok, keeps 1 of 3
   "Who is the CEO?"  (answer is NOT in the document)
      hybrid   4 > 2 > 3   RRF    0.0323 0.0323 0.0164
      reranked 4 > 2 > 3   grade  0 0 0                    keeps 0 of 3
   top-1 right on the 6 answerable questions: hybrid 5/6 | reranked 6/6
   recall@3 (answer anywhere in the top 3):    hybrid 6/6 | reranked 6/6   re-ordering cannot add a chunk
   MRR (mean of 1/rank of the answer, 0 if missing): hybrid 0.917 | reranked 1.000
   chunks handed to the answering model: 21 without the cutoff, 6 with it; none at all for "Who is the CEO?"
   cost: 21 reranker calls, one per (question, chunk) pair, made once when the grades were recorded
```

| Step | What just happened |
| --- | --- |
| 1 | The same splitter as `app.py` cut the handbook into 4 chunks, and `InMemoryVectorStore` stored each one as `{id, vector, text, metadata}`. The vector here comes from a fake embedding; only its size is real. |
| 2 | BM25 scored every chunk word by word. Rare words (low `n`) are worth more, and `days` (5 times) adds less than 5 times one mention. |
| 3 | `k1` controls how fast repeats stop helping. `b` controls how much long chunks are discounted. |
| 4 | Retrieval with no vectors: an exact SQL lookup, a `LIKE` pattern, and SQLite's built-in BM25. Our formula reproduces SQLite's scores exactly. |
| 5 | BM25 misses when the question uses different words ("ill", "payday", "sneakers"). Vector search finds the meaning. Hybrid fusion (RRF) fixes two of the three misses and ties on the third. Every method still returns chunks for the CEO question, whose answer is not in the file. |
| 6 | A **reranker** takes hybrid's top 3 and grades each chunk *together with the question*. It breaks the payday tie (hybrid 5/6 → 6/6, MRR 0.917 → 1.000), but recall@3 stays 6/6, because re-ordering cannot bring in a chunk the search missed. Its grades also mean something on their own: every CEO chunk gets 0, so a cutoff of 3 sends the answering model 6 chunks instead of 21, and none for the CEO question. |

Step 5's vector scores and step 6's grades were recorded from real runs of `text-embedding-3-small` and the `gpt-6-luna` chat
deployment, so the offline output is identical on every machine. `python doc_qa_agent/labs/retrieval_lab.py --azure`
recomputes both live with the deployments in `doc_qa_agent/.env`: the vectors go through the same `InMemoryVectorStore` the app
uses, and the 21 grading calls run in parallel (the whole run took about 16 seconds). The step 5 and step 6 headers and the
cost line change. The grades for "ill" and "sneakers" can too: a chat model is not perfectly repeatable, and we saw 7 to 10 and
6 to 10 for them across runs, but every order stayed the same. The whole walk-through is in
[Under the hood: retrieval](../../docs/retrieval-deep-dive.md), and reranking has
[its own section](../../docs/retrieval-deep-dive.md#12-reranking-a-second-closer-look).

## Files these labs touch

`persist_demo.py` writes a temporary `chat_history.db` next to itself and deletes it when the demo finishes.
`*.db` files are git-ignored. `retrieval_lab.py` keeps its SQLite database in memory. Nothing else is written.
