from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agent harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5


class FakeToolModel(GenericFakeChatModel):
    """GenericFakeChatModel adapter supporting create_agent tool binding."""

    def bind_tools(self, tools: Any, *, tool_choice: str | None = None, **kwargs: Any) -> "FakeToolModel":
        return self


@tool
def check_order_status(order_id: str) -> str:
    """Look up shipping status for an order ID."""
    orders = {"ORD-101": "Shipped via DHL (tracking #9941).", "ORD-102": "Processing in warehouse."}
    return orders.get(order_id.upper(), f"Order {order_id.upper()} not found.")


def build_support_agent(model: Any):
    """Factory used identically by offline pytest suites and production runs."""
    return create_agent(
        model=model,
        tools=[check_order_status],
        system_prompt="You are a concise support agent. Check order tools and reply in one sentence.",
    )


def test_offline_direct_reply() -> None:
    fake = FakeToolModel(messages=iter([AIMessage(content="Hello! Share an order ID to check.")]))
    agent = build_support_agent(fake)
    res = agent.invoke({"messages": [{"role": "user", "content": "Hi there"}]})
    assert "order ID" in res["messages"][-1].text


def test_offline_tool_call_trace() -> None:
    fake = FakeToolModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[{"name": "check_order_status", "args": {"order_id": "ORD-101"}, "id": "call_1"}]),
                AIMessage(content="Order ORD-101 is Shipped via DHL (tracking #9941)."),
            ]
        )
    )
    agent = build_support_agent(fake)
    res = agent.invoke({"messages": [{"role": "user", "content": "Where is ORD-101?"}]})
    trace = [type(m).__name__ for m in res["messages"]]
    assert trace == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert "DHL" in res["messages"][-1].text


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    init_chat_model(MODEL_ID, max_tokens=150, timeout=30)

    # 1. Offline unit test: single-turn direct reply
    test_offline_direct_reply()
    print("1) OFFLINE DIRECT REPLY TEST:")
    print("   PASSED: GenericFakeChatModel deterministic greeting verified (0 API calls)\n")

    # 2. Offline unit test: multi-step tool-calling trace
    test_offline_tool_call_trace()
    print("2) OFFLINE TOOL-CALL TRACE TEST:")
    print("   PASSED: HumanMessage -> AIMessage -> ToolMessage -> AIMessage verified\n")

    # 3. Run pytest programmatically over all offline tests
    rc = pytest.main(["-q", "-W", "ignore", "-k", "offline", __file__])
    assert rc == 0, f"pytest failed with code {rc}"
    print("3) PYTEST SUITE SUMMARY:")
    print(f"   pytest -k offline exit_code={rc} (2/2 passed in CI mode)\n")

    # 4. Live integration smoke test with real frontier model
    live_agent = build_support_agent(MODEL_ID)
    r4 = live_agent.invoke({"messages": [{"role": "user", "content": "Check status of ORD-101."}]})
    print("4) LIVE INTEGRATION SMOKE TEST:")
    print(f"   Reply: {r4['messages'][-1].text}")


if __name__ == "__main__":
    main()
