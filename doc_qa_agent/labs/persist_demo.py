"""Why InMemorySaver is not enough: chat memory with and without a database.

The "model" is a fake that only counts how many user questions it can see in the history it was
given, so you can SEE what the checkpointer remembers. No API key and no network are needed.

Run the whole demo (it starts a fresh process per step, to simulate restarting the app):
    python doc_qa_agent/labs/persist_demo.py

Or run one process yourself. Each argument is thread=question:
    python doc_qa_agent/labs/persist_demo.py memory A=first A=second B=hello
    python doc_qa_agent/labs/persist_demo.py sqlite A=third

Needs the SQLite checkpointer:  pip install langgraph-checkpoint-sqlite
"""
import contextlib
import subprocess
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

DB_PATH = Path(__file__).with_name("chat_history.db")  # git-ignored (*.db)


class CountModel(BaseChatModel):
    """Fake model: reports how many user questions are in the history it was given."""

    @property
    def _llm_type(self):
        return "count"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        n = sum(isinstance(m, HumanMessage) for m in messages)
        reply = AIMessage(content=f"I can see {n} question(s) in this chat")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def run(kind, turns):
    """One 'app process': turns is a list of (thread_id, question) handled by one saver."""
    saver_cm = InMemorySaver() if kind == "memory" else SqliteSaver.from_conn_string(str(DB_PATH))
    with saver_cm if kind == "sqlite" else contextlib.nullcontext(saver_cm) as saver:
        agent = create_agent(model=CountModel(), tools=[], checkpointer=saver)
        for thread, question in turns:
            out = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                {"configurable": {"thread_id": thread}},
            )
            print(f"[{kind}] thread={thread!r} Q={question!r} -> {out['messages'][-1].content}", flush=True)


def demo():
    DB_PATH.unlink(missing_ok=True)
    steps = [
        ("InMemorySaver, ONE process: two turns on thread A, one on thread B",
         ["memory", "A=first", "A=second", "B=hello"]),
        ("InMemorySaver, NEW process, same thread A (simulates a restart)", ["memory", "A=third"]),
        ("SqliteSaver (a file), process 1", ["sqlite", "A=first", "A=second"]),
        ("SqliteSaver (a file), process 2 = restart, same thread A", ["sqlite", "A=third"]),
        ("SqliteSaver, thread B is separate", ["sqlite", "B=hello"]),
    ]
    for title, args in steps:
        print(f"\n=== {title}", flush=True)
        subprocess.run([sys.executable, __file__, *args], check=True)
    DB_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        demo()
    else:
        kind, *pairs = sys.argv[1:]
        run(kind, [tuple(p.split("=", 1)) for p in pairs])
