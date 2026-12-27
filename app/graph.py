from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from app.settings import settings
from app.tools import calculator, get_order, issue_refund, search_policies

SYSTEM_PROMPT = (
    "You are a support assistant for Example Store. "
    "Use get_order for any order number and calculator for any maths. "
    "Answer every policy question from search_policies only, and cite the file, like [refunds.md]. "
    "Before calling issue_refund, search the refund policy and check the order against it. "
    "If the policy does not allow the refund, explain why instead of refunding. "
    "If search_policies finds nothing, say you don't know. Never invent a policy or an order detail."
)

TOOLS = [calculator, search_policies, get_order, issue_refund]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

model = init_chat_model(settings.model, timeout=settings.request_timeout).bind_tools(TOOLS)


def call_model(state: MessagesState) -> dict:
    reply = model.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
    return {"messages": [reply]}


def run_tools(state: MessagesState) -> dict:
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        output = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def route_after_agent(state: MessagesState) -> str:
    last = state["messages"][-1]
    if not last.tool_calls:
        return END
    return "tools"


def build_graph() -> StateGraph:
    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", run_tools)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", END])
    builder.add_edge("tools", "agent")
    return builder


graph = build_graph().compile()
