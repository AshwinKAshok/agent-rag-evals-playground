"""LangGraph building blocks, runnable offline (no API key, no network).

Each numbered section is one idea from the LangChain/LangGraph study guide:

    A  state + reducer + conditional edge  -> a loop that stops by itself
    B  Send                                -> map-reduce: one node run per item
    C  Command(update=..., goto=...)       -> a node that updates state AND picks the next node
    D  interrupt + Command(resume=...)     -> pause for a human, resume later (needs a checkpointer)
    E  create_agent, and an agent as a node of a bigger graph
    F  HumanInTheLoopMiddleware            -> approval before a tool runs
    G  add_messages reducer and `prompt | model | parser`

Models are scripted fakes, so this proves the wiring works, not the quality of any real model.

Usage:
    python doc_qa_agent/labs/langgraph_basics.py
"""
import operator
from typing import Annotated, Literal

from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, Send, interrupt


# ---- A: state, reducer, conditional edge, loop -------------------------------------------
class State(TypedDict):
    topic: str
    notes: Annotated[list[str], operator.add]  # reducer: new notes are APPENDED
    tries: int  # no reducer: the new value overwrites


def research(state: State):
    return {"notes": [f"fact about {state['topic']}"], "tries": state.get("tries", 0) + 1}


def enough(state: State) -> Literal["research", "__end__"]:
    return END if len(state["notes"]) >= 2 else "research"


graph = (
    StateGraph(State)
    .add_node("research", research)
    .add_edge(START, "research")
    .add_conditional_edges("research", enough)
    .compile()
)
print("A  loop with a reducer:", graph.invoke({"topic": "cats", "notes": [], "tries": 0}))


# ---- B: Send (map-reduce) ----------------------------------------------------------------
class Overall(TypedDict):
    docs: list[str]
    summaries: Annotated[list[str], operator.add]


class DocState(TypedDict):
    doc: str


def fan_out(state: Overall):
    return [Send("summarize", {"doc": d}) for d in state["docs"]]


def summarize(state: DocState):
    return {"summaries": [state["doc"].upper()]}


graph = (
    StateGraph(Overall)
    .add_node("summarize", summarize)
    .add_conditional_edges(START, fan_out, ["summarize"])
    .add_edge("summarize", END)
    .compile()
)
print("B  Send fans out:      ", graph.invoke({"docs": ["a", "b", "c"], "summaries": []}))


# ---- C: Command(update + goto) -----------------------------------------------------------
class CState(TypedDict):
    text: str
    route: str


def classify(state: CState) -> Command[Literal["refund", "faq"]]:
    goto = "refund" if "refund" in state["text"] else "faq"
    return Command(update={"route": goto}, goto=goto)


def refund(state: CState):
    return {"text": "refund handled"}


def faq(state: CState):
    return {"text": "faq handled"}


graph = (
    StateGraph(CState)
    .add_node(classify)
    .add_node(refund)
    .add_node(faq)
    .add_edge(START, "classify")
    .compile()
)
print("C  Command routes:     ", graph.invoke({"text": "I want a refund", "route": ""}))


# ---- D: interrupt + resume ---------------------------------------------------------------
class DState(TypedDict):
    amount: int
    approved: bool


def approval(state: DState):
    approved = interrupt(f"Approve refund of ${state['amount']}?")
    return {"approved": approved}


graph = (
    StateGraph(DState)
    .add_node(approval)
    .add_edge(START, "approval")
    .add_edge("approval", END)
    .compile(checkpointer=InMemorySaver())  # a graph can only pause if it has a checkpointer
)
config = {"configurable": {"thread_id": "t1"}}
paused = graph.invoke({"amount": 40, "approved": False}, config)
print("D  paused, waiting:    ", paused["__interrupt__"])
print("D  resumed:            ", graph.invoke(Command(resume=True), config))


# ---- E: create_agent, and an agent used as a node ----------------------------------------
@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order."""
    return f"Order {order_id} shipped."


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def make_model():
    return ToolFake(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[{"name": "lookup_order", "args": {"order_id": "42"}, "id": "c1"}]),
                AIMessage(content="Your order 42 has shipped."),
            ]
        )
    )


agent = create_agent(model=make_model(), tools=[lookup_order], system_prompt="You are helpful")
result = agent.invoke({"messages": [{"role": "user", "content": "Where is order 42?"}]})
print("E1 agent answer:       ", result["messages"][-1].content)


class TicketState(MessagesState):
    category: str


def classify_ticket(state: TicketState):
    return {"category": "order"}


outer = (
    StateGraph(TicketState)
    .add_node("classify", classify_ticket)
    .add_node("order_agent", create_agent(model=make_model(), tools=[lookup_order]))
    .add_edge(START, "classify")
    .add_edge("classify", "order_agent")
    .add_edge("order_agent", END)
    .compile(checkpointer=InMemorySaver())
)
out = outer.invoke({"messages": [{"role": "user", "content": "Where is order 42?"}]},
                   {"configurable": {"thread_id": "t2"}})
print("E2 agent as a node:    ", out["category"], "|", out["messages"][-1].content)


# ---- F: human-in-the-loop middleware -----------------------------------------------------
guarded = create_agent(
    model=make_model(),
    tools=[lookup_order],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"lookup_order": True})],
    checkpointer=InMemorySaver(),
)
r = guarded.invoke({"messages": [{"role": "user", "content": "Where is order 42?"}]},
                   {"configurable": {"thread_id": "t3"}})
print("F  paused before tool: ", "__interrupt__" in r)


# ---- G: add_messages reducer and the pipe syntax -----------------------------------------
print("G  add_messages:       ", add_messages([HumanMessage(content="hi", id="1")], [AIMessage(content="yo", id="2")]))
fake = GenericFakeChatModel(messages=iter([AIMessage(content="Bonjour")]))
chain = ChatPromptTemplate.from_template("Translate to French: {text}") | fake | StrOutputParser()
print("G  prompt | model | parser:", chain.invoke({"text": "Hello"}))
