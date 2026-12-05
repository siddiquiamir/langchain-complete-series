from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ProviderStrategy,
    ToolStrategy,
)
from langchain.chat_models import init_chat_model

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — all Pydantic schemas stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=256, timeout=30, max_retries=3)


# Pydantic schemas: strongly typed contracts for LLM outputs
class SupportTicket(BaseModel):
    """Structured customer support ticket."""

    customer: str = Field(description="Customer name")
    priority: Literal["low", "medium", "high"] = Field(description="Urgency level")
    summary: str = Field(description="One-sentence issue summary")


class BugReport(BaseModel):
    """Software defect report."""

    component: str = Field(description="Affected module")
    severity: Literal["minor", "major", "critical"]
    steps: str = Field(description="Short reproduction steps")


class FeatureRequest(BaseModel):
    """Product enhancement request."""

    area: str = Field(description="Product area")
    benefit: str = Field(description="Expected user benefit")


class ProductReview(BaseModel):
    """Validated product review."""

    product: str = Field(description="Product name")
    rating: int = Field(ge=1, le=5, description="Star rating from 1 to 5")
    verdict: str = Field(description="Short 6-word verdict")


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. Direct structured output: model.with_structured_output(..., include_raw=True)
    structured_model = model.with_structured_output(
        SupportTicket, include_raw=True
    )
    r1 = structured_model.invoke(
        "Hi, I am Priya. Checkout fails with HTTP 500 right now!"
    )
    print("1) DIRECT WITH_STRUCTURED_OUTPUT:")
    print(f"   Ticket: {r1['parsed']}")
    print(f"   Error:  {r1['parsing_error']}")
    print(f"   Tokens: {r1['raw'].usage_metadata}\n")

    # 2. ProviderStrategy: native provider JSON schema via response_format
    agent_provider = create_agent(
        model=MODEL_ID,
        response_format=ProviderStrategy(SupportTicket),
    )
    r2 = agent_provider.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Amir here, dark mode toggle looks slightly off on mobile.",
                }
            ]
        }
    )
    print("2) PROVIDER STRATEGY (NATIVE JSON SCHEMA):")
    print(f"   Ticket: {r2['structured_response']}\n")

    # 3. ToolStrategy + Union schema: model picks the matching Pydantic class
    agent_union = create_agent(
        model=MODEL_ID,
        response_format=ToolStrategy(BugReport | FeatureRequest),
    )
    r3 = agent_union.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Please add CSV export to the billing dashboard so finance saves time.",
                }
            ]
        }
    )
    print("3) TOOL STRATEGY + UNION SCHEMA:")
    print(f"   Type:   {type(r3['structured_response']).__name__}")
    print(f"   Result: {r3['structured_response']}\n")

    # 4. ToolStrategy + handle_errors: automatic retry on Pydantic validation errors
    agent_safe = create_agent(
        model=MODEL_ID,
        response_format=ToolStrategy(
            ProductReview,
            handle_errors="Validation failed. Ensure rating is an integer between 1 and 5.",
        ),
    )
    r4 = agent_safe.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Review the Keychron Q1 Pro: solid aluminum build, best keyboard I own, 5 out of 5.",
                }
            ]
        }
    )
    print("4) TOOL STRATEGY + ERROR HANDLING:")
    print(f"   Review: {r4['structured_response']}")


if __name__ == "__main__":
    main()
