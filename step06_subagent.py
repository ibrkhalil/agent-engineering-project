# Step 6: a deep agent hands policy questions to a sub-agent with its own prompt and tools.
from dotenv import load_dotenv
from deepagents import create_deep_agent

load_dotenv()

from app.agent import model  # noqa: E402
from app.tools import get_order, search_policies  # noqa: E402

policy_expert = {
    "name": "policy-expert",
    "description": "Answers questions about refunds, shipping and warranty, citing the policy file.",
    "system_prompt": "Answer only from search_policies. Cite the file, like [refunds.md]. If nothing matches, say you don't know.",
    "tools": [search_policies],
}

agent = create_deep_agent(
    model=model,
    tools=[get_order],                 # the main agent only looks up orders
    system_prompt="You are a support assistant. Ask the policy-expert for anything about policies.",
    subagents=[policy_expert],         # reached through the built-in task tool
)

question = "Order 1004 headphones stopped working. What can the customer do?"

for chunk in agent.stream({"messages": [("user", question)]}, stream_mode="updates"):
    for node, update in chunk.items():
        for message in (update or {}).get("messages", []):
            for call in getattr(message, "tool_calls", []):
                print(f"[{node}] calls {call['name']}: {str(call['args'])[:100]}")
            if node == "model" and message.content and not getattr(message, "tool_calls", []):
                print("\nAnswer:", message.content)
