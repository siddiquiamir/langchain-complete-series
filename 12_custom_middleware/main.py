import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    ModelRequest,
    after_model,
    before_model,
    dynamic_prompt,
    wrap_tool_call,
)
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — custom middleware stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


class AuditState(AgentState):
    model_calls: int
    last_tool: str


@before_model(state_schema=AuditState)
def count_model_calls(state: AuditState, runtime: Any) -> dict[str, Any]:
    return {"model_calls": state.get("model_calls", 0) + 1}


@after_model(state_schema=AuditState)
def log_after_model(state: AuditState, runtime: Any) -> None:
    calls = state.get("model_calls", 0)
    last_name = type(state["messages"][-1]).__name__
    print(f"   [after_model] {last_name} logged (model_calls={calls})")


@wrap_tool_call
def time_tool_call(request: Any, handler: Any) -> Any:
    t0 = time.perf_counter()
    result = handler(request)
    ms = (time.perf_counter() - t0) * 1000
    print(f"   [wrap_tool_call] {request.tool_call['name']} completed in {ms:.2f}ms")
    return result


@dynamic_prompt
def persona_prompt(request: ModelRequest) -> str:
    calls = request.state.get("model_calls", 0)
    return f"You are a concise DevOps assistant (model call #{calls}). Reply in one sentence."


@tool
def check_build(service: str) -> str:
    """Check the latest CI build status for a service."""
    return f"{service}: build #418 PASSED (42/42 tests green)"


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. @before_model & @after_model with custom AuditState
    print("1) @before_model & @after_model HOOKS:")
    hook_agent = create_agent(
        model=MODEL_ID,
        tools=[],
        middleware=[count_model_calls, log_after_model],
        state_schema=AuditState,
        system_prompt="Reply concisely in one sentence.",
    )
    r1 = hook_agent.invoke(
        {"messages": [{"role": "user", "content": "Say hello from LangChain middleware."}], "model_calls": 0, "last_tool": "none"}
    )
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. @wrap_tool_call to intercept & time tool calls
    print("2) @wrap_tool_call TIMING INTERCEPTOR:")
    tool_agent = create_agent(
        model=MODEL_ID,
        tools=[check_build],
        middleware=[time_tool_call],
        system_prompt="Use check_build and report the status in one short sentence.",
    )
    r2 = tool_agent.invoke(
        {"messages": [{"role": "user", "content": "Check CI build status for checkout-api."}]}
    )
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. @dynamic_prompt reading live custom state
    print("3) @dynamic_prompt FROM CUSTOM STATE:")
    prompt_agent = create_agent(
        model=MODEL_ID,
        tools=[],
        middleware=[count_model_calls, persona_prompt],
        state_schema=AuditState,
    )
    r3 = prompt_agent.invoke(
        {"messages": [{"role": "user", "content": "What model call number are we on?"}], "model_calls": 0, "last_tool": "none"}
    )
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Compose all custom middleware hooks into one production pipeline
    print("4) FULL CUSTOM MIDDLEWARE PIPELINE:")
    full_agent = create_agent(
        model=MODEL_ID,
        tools=[check_build],
        middleware=[count_model_calls, persona_prompt, time_tool_call, log_after_model],
        state_schema=AuditState,
    )
    r4 = full_agent.invoke(
        {"messages": [{"role": "user", "content": "Verify CI build for payment-worker."}], "model_calls": 0, "last_tool": "none"}
    )
    print(f"   Total model_calls in state: {r4.get('model_calls')}")
    print(f"   Reply: {r4['messages'][-1].text}")


if __name__ == "__main__":
    main()
