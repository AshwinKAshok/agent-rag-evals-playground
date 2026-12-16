"""Grounding check: does the agent's answer stay inside the document?

Runs three test questions through a small copy of the document agent and flags any answer the
document does not support. The chat model is SCRIPTED (no API key, no network), so this lab shows
how a grounding check works, not how well a real model behaves:

    FAITHFUL  searches, then copies the best-matching retrieved sentence (grounded by construction)
    BLUFFER   never searches and answers from "memory" (the failure the check must catch)

For each answer the check records four things:

    searched           did the agent call the search tool at all?
    retrieval_hit      did the retrieved text contain the fact we expect? (True when there is nothing to find)
    answer_ok          does the answer state that fact (or admit "could not find" when absent)?
    numbers_supported  does every number in the answer also appear in the retrieved text?

Usage (from anywhere):
    python doc_qa_agent/labs/grounding_check.py
"""
import re
import sys
import zlib
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

SAMPLE_DOC = Path(__file__).resolve().parent.parent / "sample_doc.txt"
STOP = {"how", "many", "do", "i", "get", "the", "is", "who", "a", "what", "does", "to", "of", "and"}


class WordEmbeddings(Embeddings):
    """Toy embedding that counts words, so a search for "sick days" finds the sick-days chunk."""

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        v = [0.0] * 512
        for w in re.findall(r"[a-z]+", text.lower()):
            v[zlib.crc32(w.encode()) % 512] += 1
        return v


class ScriptedModel(BaseChatModel):
    """bluff=False: search, then copy the best-matching retrieved sentence (grounded by construction).
    bluff=True: never search, answer from 'memory'."""

    bluff: bool = False

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        question = [m for m in messages if m.type == "human"][-1].content
        words = set(re.findall(r"[a-z]+", question.lower())) - STOP
        if self.bluff:
            canned = {"sick": "You get 12 sick days a year.", "vacation": "Up to 10 days carry over."}
            text = next((a for k, a in canned.items() if k in question.lower()), "The CEO is Jane Doe.")
            msg = AIMessage(content=text)
        elif not isinstance(messages[-1], ToolMessage):
            msg = AIMessage(content="", tool_calls=[{"name": "search_document", "args": {"query": question}, "id": "c1"}])
        else:
            sentences = re.split(r"(?<=[.])\s+", messages[-1].content)
            best = max(sentences, key=lambda s: len(words & set(re.findall(r"[a-z]+", s.lower()))))
            hit = len(words & set(re.findall(r"[a-z]+", best.lower()))) >= 2
            msg = AIMessage(content=best if hit else "I could not find that in the document.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def build_agent(model):
    text = SAMPLE_DOC.read_text(encoding="utf-8")
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents([Document(page_content=text)])
    store = InMemoryVectorStore(WordEmbeddings())
    store.add_documents(chunks)

    @tool
    def search_document(query: str) -> str:
        """Search the document and return the passages most related to the query."""
        return "\n\n".join(d.page_content for d in store.similarity_search(query, k=3))

    return create_agent(model=model, tools=[search_document], system_prompt="Answer only from the document.")


# (question, a short fact that must appear, or None if the document does not contain the answer)
CASES = [("How many sick days do I get?", "6"), ("How many vacation days carry over?", "10"), ("Who is the CEO?", None)]


def check(agent, question, fact):
    msgs = agent.invoke({"messages": [{"role": "user", "content": question}]})["messages"]
    answer = msgs[-1].content
    retrieved = " ".join(m.content for m in msgs if m.type == "tool")
    numbers = re.findall(r"\d+(?:\.\d+)?", answer)
    return {
        "searched": any(isinstance(m, AIMessage) and m.tool_calls for m in msgs),
        "retrieval_hit": True if fact is None else fact in retrieved,
        "answer_ok": ("could not find" in answer.lower()) if fact is None else bool(re.search(rf"\b{fact}\b", answer)),
        "numbers_supported": all(n in retrieved for n in numbers),
    }, answer


for label, bluff in [("FAITHFUL (scripted)", False), ("BLUFFER (scripted)", True)]:
    print(f"\n=== {label}")
    agent = build_agent(ScriptedModel(bluff=bluff))
    for question, fact in CASES:
        result, answer = check(agent, question, fact)
        verdict = "PASS" if all(result.values()) else "FAIL"
        print(f"{verdict}  {question}\n      answer: {answer}\n      {result}")
sys.exit(0)
