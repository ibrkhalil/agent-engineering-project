# Step 4: an agent that gets some of its tools from an MCP server.
# mcp-server-time is a ready-made server: uvx downloads and starts it, nothing to write.
import asyncio

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

from app.agent import model  # noqa: E402
from app.tools import get_order, search_policies  # noqa: E402

client = MultiServerMCPClient({
    "time": {"command": "uvx", "args": ["mcp-server-time"], "transport": "stdio"},
    # "time": {"command": "uvx", "args": ["mcp-server-time", "--local-timezone=Africa/Cairo"], "transport": "stdio"},
})


async def main():
    mcp_tools = await client.get_tools()            # the server tells us which tools it has
    print("Tools from the MCP server:", [t.name for t in mcp_tools])

    agent = create_agent(
        model=model,
        tools=[*mcp_tools, get_order, search_policies],   # MCP tools and Python tools side by side
        system_prompt=(
            "You are a support assistant for Example Store in Cairo. Use the tools; never guess. "
            "Only tell the time in Cairo (Africa/Cairo). For any other city or timezone, say you can't help with that. "
            "Also decline anything unrelated to Example Store orders and policies."
        ),
    )
    question = "What time is it now in Cairo and in Dubai? Also, what is the status of order 1002?"
    result = await agent.ainvoke({"messages": [("user", question)]})
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", []):
            print("  calls:", call["name"], call["args"])
    print("\nAnswer:", result["messages"][-1].text)


asyncio.run(main())
