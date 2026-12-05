import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP
from fastmcp.client.transports import PythonStdioTransport

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — MCP tools stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)

# In-process FastMCP server demonstrating zero-subprocess transport
inline_mcp = FastMCP("release-calendar")


@inline_mcp.tool()
def next_release_freeze(env: str) -> str:
    """Return the next production deployment freeze window."""
    return f"Environment '{env}' freezes Friday 18:00 UTC until Monday 06:00 UTC."


async def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    server_path = Path(__file__).with_name("mcp_server.py")

    # 1. Discover MCP tools over stdio transport using MCPAdapter
    stdio_transport = PythonStdioTransport(script_path=server_path, python_cmd=sys.executable)
    async with MCPAdapter(stdio_transport) as adapter:
        stdio_tools = await adapter.list_tools()
        print("1) STDIO MCP TOOL DISCOVERY:")
        print(f"   Tools: {[t.name for t in stdio_tools]}\n")

        # 2. Wire discovered MCP tools directly into create_agent
        agent = create_agent(
            model=MODEL_ID,
            tools=stdio_tools,
            system_prompt="Use MCP tools to answer accurately in one concise sentence.",
        )
        r2 = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Who owns auth-api and how many downtime minutes does 99.95% SLA allow in 30 days?",
                    }
                ]
            }
        )
        print("2) CREATE_AGENT + STDIO MCP TOOLS:")
        print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. In-process FastMCP transport (zero subprocess overhead for testing)
    async with MCPAdapter(inline_mcp) as mem_adapter:
        mem_tools = await mem_adapter.list_tools()
        mem_agent = create_agent(
            model=MODEL_ID,
            tools=mem_tools,
            system_prompt="Use the release-calendar tool and reply in one sentence.",
        )
        r3 = await mem_agent.ainvoke(
            {"messages": [{"role": "user", "content": "When is the next prod release freeze?"}]}
        )
        print("3) IN-PROCESS FASTMCP TRANSPORT:")
        print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Multi-server MCPConfig dictionary (local stdio + authenticated remote HTTP)
    mcp_config = {
        "mcpServers": {
            "workspace": {
                "command": sys.executable,
                "args": [str(server_path)],
            },
            # Remote HTTPS MCP server pattern with Bearer auth header:
            # "github": {"url": "https://api.example.com/mcp", "headers": {"Authorization": "Bearer <TOKEN>"}}
        }
    }
    async with MCPAdapter(mcp_config) as multi_adapter:
        multi_tools = await multi_adapter.list_tools()
        print("4) MULTI-SERVER MCP CONFIG & AUTH PATTERN:")
        print(f"   Loaded {len(multi_tools)} tools: {[t.name for t in multi_tools]}")


if __name__ == "__main__":
    asyncio.run(main())
