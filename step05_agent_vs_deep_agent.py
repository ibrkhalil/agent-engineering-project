# Step 5: create_agent vs create_deep_agent. Same model, tools and prompt; see what each one adds.
from dotenv import load_dotenv
from langchain.agents import create_agent
from deepagents import create_deep_agent

load_dotenv()

from app.agent import SYSTEM_PROMPT, TOOLS, model  # noqa: E402

agent = create_agent(model=model, tools=TOOLS, system_prompt=SYSTEM_PROMPT)
deep_agent = create_deep_agent(model=model, tools=TOOLS, system_prompt=SYSTEM_PROMPT)

# The tools node holds every tool the model can call (a peek inside the graph)
print("create_agent tools:     ", sorted(agent.nodes["tools"].bound.tools_by_name))
print("create_deep_agent tools:", sorted(deep_agent.nodes["tools"].bound.tools_by_name))

question = (
    "Order 1004 headphones stopped working, and order 1002 has not arrived yet. "
    "Check both orders and tell me what the policies allow for each."
)

for name, graph in [("create_agent", agent), ("create_deep_agent", deep_agent)]:
    result = graph.invoke({"messages": [("user", question)]})
    calls = [c["name"] for m in result["messages"] for c in getattr(m, "tool_calls", [])]
    print(f"\n=== {name}: {len(calls)} tool calls")
    print("   ", calls)
    print(result["messages"][-1].content[:300])
