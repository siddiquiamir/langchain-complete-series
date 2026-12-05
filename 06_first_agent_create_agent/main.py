from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agent harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


# Define agent tools and structured final response schema
@tool
def lookup_stock_price(ticker: str) -> str:
    """Look up current share price in USD for a stock ticker."""
    prices = {"NVDA": 140.0, "MSFT": 430.0, "GOOGL": 185.0}
    price = prices.get(ticker.upper(), 100.0)
    return f"{ticker.upper()}: ${price:.2f} USD per share"


@tool
def convert_currency(amount_usd: float, to_currency: Literal["EUR", "GBP"]) -> str:
    """Convert a USD amount into EUR or GBP."""
    rates = {"EUR": 0.92, "GBP": 0.79}
    converted = round(amount_usd * rates[to_currency], 2)
    return f"${amount_usd:.2f} USD = {converted:.2f} {to_currency}"


class PortfolioSummary(BaseModel):
    """Typed final answer from our create_agent loop."""

    ticker: str = Field(description="Stock ticker symbol")
    eur_value: float = Field(description="Total value in EUR")
    summary: str = Field(description="One-sentence investor summary")


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. Your first ReAct agent with create_agent
    basic_agent = create_agent(
        model=MODEL_ID,
        tools=[lookup_stock_price],
        system_prompt="You are a concise finance assistant. Reply in one sentence.",
    )
    r1 = basic_agent.invoke(
        {"messages": [{"role": "user", "content": "What is the price of NVDA?"}]}
    )
    print("1) FIRST AGENT (SINGLE TOOL LOOP):")
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. Multi-step tool chaining inside the create_agent harness
    chain_agent = create_agent(
        model=MODEL_ID,
        tools=[lookup_stock_price, convert_currency],
        system_prompt="Compute exact totals using tools and reply in one sentence.",
    )
    r2 = chain_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Check NVDA share price, multiply by 2 shares, and convert USD to EUR.",
                }
            ]
        },
        config={"recursion_limit": 8},
    )
    print("2) MULTI-STEP TOOL CHAINING:")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. Inspect every step inside the ReAct execution trace
    trace = [type(m).__name__ for m in r2["messages"]]
    print("3) AGENT EXECUTION TRACE & RECURSION SAFETY:")
    print(f"   Steps: {' -> '.join(trace)}")
    print(f"   Total messages: {len(trace)}\n")

    # 4. Agent + structured response_format together
    structured_agent = create_agent(
        model=MODEL_ID,
        tools=[lookup_stock_price, convert_currency],
        response_format=ProviderStrategy(PortfolioSummary),
        system_prompt="Use tools first, then populate the PortfolioSummary schema.",
    )
    r4 = structured_agent.invoke(
        {"messages": [{"role": "user", "content": "Value 2 NVDA shares in EUR."}]}
    )
    print("4) AGENT + STRUCTURED OUTPUT:")
    print(f"   Structured: {r4['structured_response']}")


if __name__ == "__main__":
    main()
