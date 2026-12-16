# LangChain vs LangGraph

> **LangChain builds an agent fast. LangGraph lets you draw the exact workflow.**
> Start with `create_agent`. Move to LangGraph the first time you want to draw the flow, add a pause, or run steps in parallel.

This page is the short version of the illustrated guide
[`explainers/langchain-langgraph-guide.html`](https://ashwinkashok.github.io/agent-rag-evals-playground/explainers/langchain-langgraph-guide.html). The labs
[`langgraph_basics.py`](../doc_qa_agent/labs/langgraph_basics.py) and
[`langgraph_agents.py`](../doc_qa_agent/labs/langgraph_agents.py) let you run every idea below without an API key.

![The LangChain family, from the study guide](images/explainer-langchain-family.png)

## How the pieces fit together

```mermaid
flowchart TB
    DA["Deep Agents<br/>harness for long tasks:<br/>planning, subagents, files"]:::purple
    LC["LangChain<br/>framework: models, tools,<br/>create_agent, middleware"]:::blue
    LG["LangGraph<br/>runtime: state, checkpoints,<br/>streaming, human pauses"]:::purple
    MT["Models and tools<br/>OpenAI, Anthropic, Ollama,<br/>your APIs and databases"]:::orange
    LS["LangSmith<br/>traces, debugging, evals"]:::green
    DA -->|built on| LC
    LC -->|built on| LG
    LC -->|calls| MT
    LS -.->|watches any layer| LC
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
```

| Layer | Kind | What it adds | Reach for it when |
| --- | --- | --- | --- |
| LangChain | Framework | Ready-made models, tools and the `create_agent` loop | You want a working agent quickly |
| LangGraph | Runtime | Durable execution, streaming, human pauses, persistence | You need control over the flow, or long-running stateful work |
| Deep Agents | Harness | Planning, subagents, a virtual filesystem | The agent must plan open-ended, long tasks |
| LangSmith | Platform | Tracing, evaluation, deployment | You need to see what the agent did and measure it |

LangChain agents already run on LangGraph, so saving, streaming and approvals work without you writing a graph.
LangGraph also works on its own.

*Analogy: LangChain is a meal kit (the parts are chosen and the recipe works). LangGraph is the kitchen flowchart you draw yourself: who cooks what, in which order, and when to wait.*

## Two shapes of workflow

**LangChain `create_agent`: one loop.** The model decides what happens next. Your code only runs the tools it asks for.

```mermaid
flowchart LR
    U(["User message"]):::yellow --> M["Chat model"]:::blue
    M -->|"asks for a tool"| T["Tools<br/>your code runs them"]:::orange
    T -->|"result goes back"| M
    M -->|"no more tool calls"| A(["Final answer"]):::green
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef orange fill:#3a2412,stroke:#f0883e,color:#e6edf3,stroke-width:2px
    classDef green fill:#12351d,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

**LangGraph `StateGraph`: a flow you draw.** *You* decide the edges. Nodes read and write one shared state.
This is the support desk from lab section **I**.

```mermaid
flowchart LR
    subgraph G["StateGraph: every node reads and writes one shared state (messages, category, approved)"]
        direction LR
        C["classify"]:::purple -->|refund| R["refund_agent<br/>a LangChain agent"]:::blue
        C -->|anything else| F["faq_agent<br/>a LangChain agent"]:::blue
        R --> P["approve<br/>pauses for a human"]:::yellow
    end
    S(("START")) --> C
    P --> E(("END"))
    F --> E
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

| Dimension | LangChain | LangGraph |
| --- | --- | --- |
| Level | High-level framework | Low-level runtime |
| Main entry point | `create_agent(...)` | `StateGraph(...).compile()` |
| Who picks the next step | The model, inside one loop | Your edges, which may call the model |
| How you customise | Middleware hooks around model and tool calls | Any node, branch, loop or parallel fan-out |
| Setup for a first result | A few lines | Declare state, nodes and edges first |
| Best at | Standard agents and quick builds | Custom, long-running, stateful workflows |

## Which one should I start with?

```mermaid
flowchart TD
    T(["Describe the task"]):::yellow --> Q1{"Is one model plus<br/>a few tools enough?"}
    Q1 -->|yes| Q2{"Need approvals,<br/>limits or retries?"}
    Q1 -->|no| Q3{"Must it plan long,<br/>open-ended work?"}
    Q2 -->|no| A1["LangChain<br/>create_agent"]:::blue
    Q2 -->|yes| A2["LangChain<br/>create_agent + middleware"]:::blue
    Q3 -->|yes| A3["Deep Agents"]:::purple
    Q3 -->|"no, a fixed flow"| A4["LangGraph graph"]:::purple
    A4 -->|"a step needs open-ended tool use"| A5["Wrap a LangChain agent<br/>as a node"]:::teal
    classDef blue fill:#0b2540,stroke:#58a6ff,color:#e6edf3,stroke-width:2px
    classDef purple fill:#2a1f45,stroke:#bc8cff,color:#e6edf3,stroke-width:2px
    classDef teal fill:#0f3238,stroke:#39c5cf,color:#e6edf3,stroke-width:2px
    classDef yellow fill:#3a3012,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

| Situation | Pick | Why |
| --- | --- | --- |
| Chatbot with web search and a calculator | LangChain | One model-and-tools loop is enough |
| Q&A over your own documents (this repo) | LangChain | A retriever as a tool inside the agent. Add a graph later if you add grading and retry steps |
| An agent must get approval before sending an email | LangChain middleware, or LangGraph | `HumanInTheLoopMiddleware` covers per-tool approval. Use `interrupt` when approval sits between your own steps |
| Ticket triage: classify, route, validate, retry | LangGraph | Fixed steps with branches and a loop. You want the routes explicit |
| Summarise N documents in parallel, then merge | LangGraph | `Send` fans out at run time and a reducer merges the results |
| A job that waits days for a person and must survive a restart | LangGraph | Checkpoints, `interrupt` and a database-backed checkpointer |
| A production support desk with routing, specialists and approval | Both | LangGraph owns the flow, LangChain agents do the specialist work |

## Run the ideas yourself

| Idea | Where to see it | Expected output line |
| --- | --- | --- |
| State, a reducer and a loop that stops by itself | `langgraph_basics.py` section **A** | `A  loop with a reducer: {'topic': 'cats', 'notes': ['fact about cats', 'fact about cats'], 'tries': 2}` |
| `Send`: one node run per item | section **B** | `B  Send fans out:       {'docs': ['a', 'b', 'c'], 'summaries': ['A', 'B', 'C']}` |
| `Command(update=..., goto=...)` | section **C** | `C  Command routes:      {'text': 'refund handled', 'route': 'refund'}` |
| `interrupt` and resume | section **D** | `D  paused, waiting:     [Interrupt(value='Approve refund of $40?', ...` then `D  resumed:             {'amount': 40, 'approved': True}` |
| An agent used as a node | section **E** | `E2 agent as a node:     order \| Your order 42 has shipped.` |
| Approval middleware | section **F** | `F  paused before tool:  True` |
| The agent loop, drawn by hand | `langgraph_agents.py` section **H** | `H  messages: ['HumanMessage', 'AIMessage', 'ToolMessage', 'AIMessage'] -> Sunny in Paris.` |
| A support desk with a human approval | section **I** | `I  paused for a human: Send this reply?` |
| A graph used as a tool | section **J** | `J  graph as a tool:    See the FAQ.` |

## A build order that works

| Stage | Build | You are done when you can explain... |
| --- | --- | --- |
| 1. LangChain basics | Invoice-to-JSON extractor, chat with memory, a tool-using assistant | A message, a tool and the agent loop |
| 2. Retrieval and guardrails | Chat with your docs (**this repo's `doc_qa_agent`**), a safe email assistant | A retriever as a tool, and middleware |
| 3. LangGraph core | A text pipeline with no LLM, a ticket router, a writer-and-reviewer loop | State, reducers, routing and loops |
| 4. Parallel work and pauses | A parallel page summariser, an approval workflow | `Send`, checkpoints and `interrupt` |
| 5. Combine | A support desk, a research assistant, a SQL analyst, a multi-agent supervisor | A LangChain agent as a node inside a graph |
| 6. Ship | Trace and evaluate in LangSmith, test in LangGraph Studio, deploy | How you would know it works (see [Agent evals](agent-evals.md)) |

## Mistakes that trip up beginners

| Mistake | What goes wrong | Fix |
| --- | --- | --- |
| Forgetting `compile()` | You cannot run the graph, and checkpointers never attach | Always call `compile()` last |
| No reducer on a list key | Each node overwrites the list | Use `Annotated[list, operator.add]` or `add_messages` |
| `InMemorySaver` in production | State is lost on restart (see the [memory page](memory-and-persistence.md)) | Use `SqliteSaver` or `PostgresSaver` |
| A new `thread_id` on every call | The agent forgets everything | Reuse one `thread_id` per conversation |
| Side effects before `interrupt()` | They run twice on resume | Put them after the interrupt, or make them idempotent |
| A cycle with no exit | The run hits the recursion limit and raises an error | Count tries in the state and end after a limit |
| Following old tutorials | `create_react_agent` and `LLMChain` are outdated | Use `create_agent` |

## Official documentation

- [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview) and [middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), [persistence](https://docs.langchain.com/oss/python/langgraph/persistence) and [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
