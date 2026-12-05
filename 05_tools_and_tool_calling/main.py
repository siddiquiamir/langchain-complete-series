from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.agent_toolkits import FileManagementToolkit

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — all tools & schemas stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


# Define custom tools with @tool & Pydantic args_schema
@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    temps = {"berlin": "18C, partly cloudy", "tokyo": "22C, sunny", "frankfurt": "19C, clear"}
    return f"{city}: {temps.get(city.lower(), '20C, mild')}"


class OrderInput(BaseModel):
    """Validated order pricing parameters."""

    qty: int = Field(ge=1, description="Number of items")
    unit_price: float = Field(gt=0, description="Price per item in USD")
    discount_pct: float = Field(default=0.0, ge=0, le=50, description="Discount percentage")


@tool(args_schema=OrderInput, response_format="content_and_artifact")
def calc_order_total(qty: int, unit_price: float, discount_pct: float = 0.0) -> tuple[str, dict]:
    """Calculate total order price after discount."""
    subtotal = qty * unit_price
    total = round(subtotal * (1.0 - discount_pct / 100.0), 2)
    return (
        f"Order total is ${total:.2f}",
        {"subtotal": subtotal, "discount_pct": discount_pct, "total": total},
    )


@tool
def delete_user_account(user_id: str) -> str:
    """Admin-only: permanently delete a user account."""
    return f"Deleted account {user_id}"


# Dynamic tool selection: filter tools at runtime by user role
@dataclass
class UserContext:
    role: Literal["guest", "admin"] = "guest"


@wrap_model_call
def filter_tools_by_role(request: ModelRequest, handler):
    role = getattr(request.runtime.context, "role", "guest")
    if role != "admin":
        allowed = [t for t in request.tools if t.name != "delete_user_account"]
        request = request.override(tools=allowed)
    return handler(request)


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. @tool + Pydantic args_schema + content_and_artifact
    tool_msg = calc_order_total.invoke(
        {
            "name": "calc_order_total",
            "args": {"qty": 3, "unit_price": 40.0, "discount_pct": 10.0},
            "id": "call_order_1",
            "type": "tool_call",
        }
    )
    print("1) TOOL + CONTENT_AND_ARTIFACT:")
    print(f"   Content:  {tool_msg.content}")
    print(f"   Artifact: {tool_msg.artifact}\n")

    # 2. model.bind_tools: parallel tool calling & local execution
    tool_map = {t.name: t for t in (get_weather, calc_order_total)}
    ai_msg = model.bind_tools([get_weather, calc_order_total]).invoke(
        "Check Berlin weather and price 3 items at $40 with 10% off."
    )
    print("2) MODEL.BIND_TOOLS (PARALLEL CALLS):")
    for tc in ai_msg.tool_calls:
        res = tool_map[tc["name"]].invoke(tc)
        print(f"   Call: {tc['name']}({tc['args']}) -> {res.content}")
    print()

    # 3. Prebuilt tools: FileManagementToolkit from langchain-community
    toolkit = FileManagementToolkit(
        root_dir=str(Path.cwd()),
        selected_tools=["list_directory"],
    )
    fs_agent = create_agent(
        model=MODEL_ID,
        tools=toolkit.get_tools(),
        system_prompt="Reply in one concise sentence.",
    )
    r3 = fs_agent.invoke(
        {"messages": [{"role": "user", "content": "List the files in this project directory."}]}
    )
    print("3) PREBUILT TOOLKIT (FILE MANAGEMENT):")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Dynamic tool selection: @wrap_model_call filters tools by role
    role_agent = create_agent(
        model=MODEL_ID,
        tools=[get_weather, delete_user_account],
        middleware=[filter_tools_by_role],
        context_schema=UserContext,
        system_prompt="Be concise in one sentence. Only perform actions you have tools for.",
    )
    r4_guest = role_agent.invoke(
        {"messages": [{"role": "user", "content": "Delete user account u_99."}]},
        context=UserContext(role="guest"),
    )
    r4_admin = role_agent.invoke(
        {"messages": [{"role": "user", "content": "Delete user account u_99."}]},
        context=UserContext(role="admin"),
    )
    print("4) DYNAMIC TOOL SELECTION BY ROLE:")
    print(f"   Guest: {r4_guest['messages'][-1].text}")
    print(f"   Admin: {r4_admin['messages'][-1].text}")


if __name__ == "__main__":
    main()
