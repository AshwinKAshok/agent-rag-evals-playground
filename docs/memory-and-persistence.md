# Memory and persistence: why the agent forgets

> **A conversation is only remembered if something saves it.** In LangGraph that something is a **checkpointer**, and the
> bookmark that finds the right conversation is the **`thread_id`**.

The RAG agent in [`doc_qa_agent/app.py`](../doc_qa_agent/app.py) uses `checkpointer=InMemorySaver()`. Follow-up questions work,
but the moment you quit the program, the whole conversation is gone. The lab
[`persist_demo.py`](../doc_qa_agent/labs/persist_demo.py) shows this, and the fix, without an API key.

## The two ideas

| Idea | What it is | In `app.py` |
| --- | --- | --- |
| **Checkpointer** | Saves the agent's state (all messages so far) after every step | `InMemorySaver()` keeps it in RAM |
| **`thread_id`** | The name of one conversation. Same id = same memory. Different id = a blank slate | `{"configurable": {"thread_id": "chat-1"}}` |

```mermaid
flowchart LR
    Q(["Question + thread_id"]):::yellow --> L["Load the saved state<br/>for that thread"]:::purple
    L --> R["Run the agent<br/>with all earlier messages"]:::blue
    R --> S["Save the new state<br/>back to the checkpointer"]:::teal
    S --> A(["Answer"]):::green
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

## Which checkpointer?

| Checkpointer | Stores state in | Survives a restart? | Use it for |
| --- | --- | --- | --- |
| `InMemorySaver` | Python memory (RAM) | **No** | Learning, tests, quick experiments |
| `SqliteSaver` | A local `.db` file | **Yes** | Small apps, single machine, local development |
| `PostgresSaver` | A database server | **Yes** | Production, many users, many machines |

## What happens on a restart

The lab's "model" is a fake that only reports **how many of your questions it can see in the history it was given**. If the
number grows, the memory works. Each box below is one run of the app.

```mermaid
sequenceDiagram
    autonumber
    participant P1 as App run 1
    participant P2 as App run 2 (after a restart)
    participant RAM as InMemorySaver (RAM)
    participant DB as SqliteSaver (file)
    P1->>RAM: thread A: "first" then "second"
    RAM-->>P1: sees 1, then 2
    P1->>DB: thread A: "first" then "second"
    DB-->>P1: sees 1, then 2
    Note over P1,P2: the program exits and starts again
    P2->>RAM: thread A: "third"
    RAM-->>P2: sees 1 (RAM was wiped)
    P2->>DB: thread A: "third"
    DB-->>P2: sees 3 (read from the file)
```

The lab runs the two savers in separate steps, but the comparison is exactly this.

Run it:

```powershell
python doc_qa_agent/labs/persist_demo.py
```

The real output, trimmed to the lines that matter:

```text
=== InMemorySaver, ONE process: two turns on thread A, one on thread B
[memory] thread='A' Q='first' -> I can see 1 question(s) in this chat
[memory] thread='A' Q='second' -> I can see 2 question(s) in this chat
[memory] thread='B' Q='hello' -> I can see 1 question(s) in this chat

=== InMemorySaver, NEW process, same thread A (simulates a restart)
[memory] thread='A' Q='third' -> I can see 1 question(s) in this chat

=== SqliteSaver (a file), process 2 = restart, same thread A
[sqlite] thread='A' Q='third' -> I can see 3 question(s) in this chat

=== SqliteSaver, thread B is separate
[sqlite] thread='B' Q='hello' -> I can see 1 question(s) in this chat
```

| Observation | What it proves |
| --- | --- |
| Thread A grows 1, 2 in one process | A checkpointer gives the agent a memory within a run |
| Thread B starts again at 1, in the same process | Each `thread_id` is its own conversation |
| `InMemorySaver` after a restart: **1** | RAM was wiped, so the earlier questions are gone |
| `SqliteSaver` after a restart: **3** | The history was in a file, so the new process picked it up |

Peek inside the file the lab writes (run one process by hand, then open the database):

```powershell
python doc_qa_agent/labs/persist_demo.py sqlite A=one A=two B=hello
python -c "import sqlite3; c = sqlite3.connect('doc_qa_agent/labs/chat_history.db'); print(c.execute('select name, type from sqlite_master').fetchall())"
Remove-Item doc_qa_agent/labs/chat_history.db
```

The real output:

```text
[('checkpoints', 'table'), ('sqlite_autoindex_checkpoints_1', 'index'), ('writes', 'table'), ('sqlite_autoindex_writes_1', 'index')]
```

Two tables, `checkpoints` and `writes`, hold every saved step of every thread. The full demo deletes its own database. A manual
run leaves `chat_history.db` behind (it is git-ignored, but delete it anyway).

## Making `app.py` remember across restarts

Swap the saver for one that writes to a file. This form takes a connection, so nothing else in the program has to change:

```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver   # pip install langgraph-checkpoint-sqlite

saver = SqliteSaver(sqlite3.connect("chat_history.db", check_same_thread=False))
agent = create_agent(model=MODEL, tools=[search_document], system_prompt=..., checkpointer=saver)
```

Two things to think about before you do:

1. **The thread id.** `app.py` uses the constant `"chat-1"`. With a persistent saver, *every* run would continue the same
   conversation forever, even if you open a different document. Derive the id from something meaningful, for example the file
   name or a session id.
2. **What is *not* saved.** The checkpointer remembers the **chat**. It does not remember the **vector index**. `app.py` still
   re-reads, re-splits and re-embeds the document on every start.

## Pitfalls

| Pitfall | What you see | Fix |
| --- | --- | --- |
| Using `InMemorySaver` in production | Users lose their history on every deploy or crash | `SqliteSaver` for one machine, `PostgresSaver` for a service |
| A new `thread_id` on every call | The agent seems to have no memory | Reuse one id for the whole conversation |
| One `thread_id` shared by different users | One person sees another's context | Include a user or session id in the thread id |
| Never trimming history | Every turn sends more text, so cost and latency creep up | Trim or summarise old messages |

## Exercises

1. **Predict first.** Read the five steps in `demo()` and write down what number each will print, then run the lab.
2. **Drive it by hand.** Run `persist_demo.py memory A=one A=two` and then `persist_demo.py memory A=three`. Why does the last one say 1?
3. **Switch the chat.** In `app.py`, make the swap above, ask a question, quit, start again, and ask "what did I just ask you?". Does the agent know?
4. **Break it on purpose.** Keep the persistent saver but change `thread_id` to `str(uuid.uuid4())`. What changes, and why?
5. **Document leakage.** With a persistent saver and `thread_id="chat-1"`, run `app.py` on file X, then on file Y. What does the agent believe about the document?

## Where next

Memory keeps *what was said*. It does not make answers *true*. The next page is about checking that answers come from the
document: [Grounding](grounding.md).
