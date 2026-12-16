# Offline labs

Four small scripts that make the ideas in the study guides **visible in your terminal**.
They use scripted fake models, so they need **no API key, no Azure resource and no network**. They prove
the wiring works. They do not measure how good a real model is.

| Lab | Idea it shows | Study guide section |
| --- | --- | --- |
| [`langgraph_basics.py`](langgraph_basics.py) | State, reducers, `Send`, `Command`, `interrupt`, agent-as-a-node, middleware (sections A-G) | [LangChain vs LangGraph](../../docs/langchain-vs-langgraph.md) |
| [`langgraph_agents.py`](langgraph_agents.py) | The agent loop drawn as a graph, a support desk, a graph used as a tool (H-J) | [LangChain vs LangGraph](../../docs/langchain-vs-langgraph.md) |
| [`persist_demo.py`](persist_demo.py) | Why `InMemorySaver` forgets on restart and `SqliteSaver` does not | [Memory](../../docs/memory-and-persistence.md) |
| [`grounding_check.py`](grounding_check.py) | How a grounding check separates a faithful agent from a bluffer | [Grounding](../../docs/grounding.md) |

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

## Files these labs touch

`persist_demo.py` writes a temporary `chat_history.db` next to itself and deletes it when the demo finishes.
`*.db` files are git-ignored. Nothing else is written.
