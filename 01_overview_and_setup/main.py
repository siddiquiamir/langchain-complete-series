"""Episode 01: LangChain v1 Overview, Architecture & Setup (Stats Wire)."""

from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

# Load API keys from the repository root .env file
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Switch providers in 1 line — LangChain v1 unifies all of them under init_chat_model():
MODEL_ID = "google_genai:gemini-4-hydrogen"   # Free Tier ($0) — Needs GOOGLE_API_KEY
# MODEL_ID = "google_genai:gemini-4-neon"     # Paid Gemini Tier — Needs GOOGLE_API_KEY
# MODEL_ID = "openai:gpt-6.2-sol"             # OpenAI — Needs OPENAI_API_KEY
# MODEL_ID = "anthropic:claude-opus-5-5"      # Anthropic Claude — Needs ANTHROPIC_API_KEY


def get_framework_info(topic: str) -> str:
    """Return a concise explanation of a core LangChain v1 architecture concept."""
    notes = {
        "create_agent": (
            "create_agent is the standard LangChain v1 entry point: Agent = Model + Harness "
            "(system prompt + tools + middleware loop)."
        ),
        "init_chat_model": (
            "init_chat_model lets you swap OpenAI, Anthropic, and Google Gemini models "
            "using a single provider:model string without rewriting your agent."
        ),
        "middleware": (
            "Middleware intercepts every step of the agent loop for PII redaction, "
            "summarization, rate limits, and human-in-the-loop approvals."
        ),
    }
    return notes.get(topic.strip().lower(), "Unknown topic; try create_agent, init_chat_model, or middleware.")


def main() -> None:
    print(f"Running with {MODEL_ID}...\n")
    model = init_chat_model(MODEL_ID)

    agent = create_agent(
        model=model,
        tools=[get_framework_info],
        system_prompt=(
            "You are a concise Python AI instructor. Use get_framework_info to verify "
            "each concept before answering in two clear sentences."
        ),
    )

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Briefly explain create_agent and why init_chat_model helps teams.",
                }
            ]
        }
    )

    for block in result["messages"][-1].content_blocks:
        if block.get("type") == "text":
            print(block["text"])


if __name__ == "__main__":
    main()
