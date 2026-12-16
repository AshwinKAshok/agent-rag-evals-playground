"""The agent loop built by hand, and a LangGraph + LangChain "support desk", runnable offline.

    H  the loop inside create_agent, drawn as a StateGraph (model -> tools -> model -> ... -> end)
    I  a small support desk: LangGraph owns the flow, LangChain agents do the specialist work,
       and a human approves before anything is sent
    J  a whole graph wrapped as a tool that another agent could call

Models are scripted fakes (no API key, no network), so this proves the wiring, not model quality.

Usage:
    python doc_qa_agent/labs/langgraph_agents.py
"""
from langchain.agents import create_agent
from langchain.messages import AIMessage
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*msgs):
    return ToolFake(messages=iter(list(msgs)))


@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


# ---- H: the agent loop, built by hand ----------------------------------------------------
tools = [get_weather]
model = scripted(
    AIMessage(content="", tool_calls=[{"name": "get_weather", "args": {"city": "Paris"}, "id": "c1"}]),
    AIMessage(content="Sunny in Paris."),
).bind_tools(tools)


def call_model(state: MessagesState):
    return {"messages": [model.invoke(state["messages"])]}


loop = (
    StateGraph(MessagesState)
    .add_node("model", call_model)
    .add_node("tools", ToolNode(tools))
    .add_edge(START, "model")
    .add_conditional_edges("model", tools_condition)  # tool call requested? go to "tools", else end
    .add_edge("tools", "model")
    .compile()
)
out = loop.invoke({"messages": [{"role": "user", "content": "Weather in Paris?"}]})
print("H  messages:", [type(m).__name__ for m in out["messages"]], "->", out["messages"][-1].content)


# ---- I: support desk ---------------------------------------------------------------------
@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return "shipped"


@tool
def search_docs(q: str) -> str:
    """Search help docs."""
    return "see FAQ"


class TicketState(MessagesState):
    category: str
    approved: bool


def classify(state: TicketState):
    text = state["messages"][-1].content
    return {"category": "refund" if "refund" in text else "faq"}


def route(state: TicketState) -> str:
    return "refund_agent" if state["category"] == "refund" else "faq_agent"


def approve(state: TicketState):
    ok = interrupt("Send this reply?")  # the graph stops here until a human answers
    return {"approved": ok}


refund_agent = create_agent(model=scripted(AIMessage(content="Refund issued.")), tools=[lookup_order])
faq_agent = create_agent(model=scripted(AIMessage(content="See the FAQ.")), tools=[search_docs])

desk = (
    StateGraph(TicketState)
    .add_node("classify", classify)
    .add_node("refund_agent", refund_agent)
    .add_node("faq_agent", faq_agent)
    .add_node("approve", approve)
    .add_edge(START, "classify")
    .add_conditional_edges("classify", route)
    .add_edge("refund_agent", "approve")
    .add_edge("faq_agent", END)
    .add_edge("approve", END)
    .compile(checkpointer=InMemorySaver())
)
config = {"configurable": {"thread_id": "ticket-1"}}
r = desk.invoke({"messages": [{"role": "user", "content": "I want a refund"}]}, config)
print("I  paused for a human:", r["__interrupt__"][0].value)
r = desk.invoke(Command(resume=True), config)
print("I  after approval:    ", r["approved"], "|", r["messages"][-1].content)


# ---- J: a graph wrapped as a tool --------------------------------------------------------
@tool
def run_desk(ticket: str) -> str:
    """Run the support workflow for one ticket."""
    res = desk.invoke({"messages": [{"role": "user", "content": ticket}]}, {"configurable": {"thread_id": "tool-1"}})
    return str(res.get("__interrupt__", res["messages"][-1].content))


print("J  graph as a tool:   ", run_desk.invoke({"ticket": "How do I reset my password?"}))
