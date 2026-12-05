from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, ModelRequest, dynamic_prompt
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — runtime & state stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


# Static Runtime Context (immutable per call) + Dynamic Agent State (mutable)
@dataclass
class AppContext:
    user_name: str
    plan: Literal["free", "pro"] = "free"


class CustomAgentState(AgentState):
    active_topic: str


@dynamic_prompt
def build_context_prompt(request: ModelRequest) -> str:
    ctx = request.runtime.context
    topic = request.state.get("active_topic", "general")
    return (
        f"You are helping {ctx.user_name} (plan={ctx.plan}, topic={topic}). "
        "Reply in one concise sentence. Use tools when asked to update topic or profile."
    )


@tool
def get_account_quota(runtime: ToolRuntime[AppContext]) -> str:
    """Read immutable runtime user tier to report API quota."""
    ctx = runtime.context
    quota = "100,000 req/day" if ctx.plan == "pro" else "500 req/day"
    return f"User {ctx.user_name} on {ctx.plan} plan has {quota}."


@tool
def switch_topic(new_topic: str, runtime: ToolRuntime[AppContext]) -> Command:
    """Update mutable active_topic in agent state during the conversation."""
    return Command(
        update={
            "active_topic": new_topic,
            "messages": [
                ToolMessage(
                    content=f"Switched active topic to '{new_topic}'.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    agent = create_agent(
        model=MODEL_ID,
        tools=[get_account_quota, switch_topic],
        middleware=[build_context_prompt],
        state_schema=CustomAgentState,
        context_schema=AppContext,
    )

    # 1. Static runtime context injection (@dynamic_prompt + ToolRuntime)
    r1 = agent.invoke(
        {"messages": [{"role": "user", "content": "What is my daily quota?"}], "active_topic": "onboarding"},
        context=AppContext(user_name="Amir", plan="free"),
    )
    print("1) STATIC CONTEXT (FREE PLAN):")
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. Same compiled agent with Pro runtime context — zero code changes
    r2 = agent.invoke(
        {"messages": [{"role": "user", "content": "What is my daily quota?"}], "active_topic": "agents"},
        context=AppContext(user_name="Priya", plan="pro"),
    )
    print("2) STATIC CONTEXT (PRO PLAN):")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. Dynamic state evolution via Command(update=...) inside a @tool
    r3 = agent.invoke(
        {"messages": [{"role": "user", "content": "Switch our active topic to rag-pipelines."}], "active_topic": "onboarding"},
        context=AppContext(user_name="Amir", plan="pro"),
    )
    print("3) DYNAMIC STATE UPDATE VIA COMMAND:")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Inspect evolved custom state fields returned by create_agent
    print("4) FINAL CUSTOM STATE FIELD:")
    print(f"   active_topic: {r3.get('active_topic')}")


if __name__ == "__main__":
    main()
