from pathlib import Path

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — middleware stack stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)

# Stateful counter to demonstrate automatic ToolRetryMiddleware recovery
ATTEMPTS = {"metrics": 0}


@tool
def fetch_metrics(service: str) -> str:
    """Fetch live uptime and latency metrics for a microservice."""
    ATTEMPTS["metrics"] += 1
    if ATTEMPTS["metrics"] == 1:
        raise ConnectionError("Transient metrics timeout on attempt 1")
    return f"{service}: 99.98% uptime, p95=42ms (recovered on attempt {ATTEMPTS['metrics']})"


@tool
def fetch_logs(service: str) -> str:
    """Return recent deployment log lines for a service."""
    return (
        f"[{service}] 10:01 build=v2.4 ok | 10:02 migrations=12 applied | "
        f"10:03 healthcheck=200 OK | 10:04 traffic_shift=100% | status=HEALTHY"
    )


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. ModelRetryMiddleware & ToolRetryMiddleware for transient failure recovery
    retry_agent = create_agent(
        model=MODEL_ID,
        tools=[fetch_metrics],
        middleware=[
            ModelRetryMiddleware(max_retries=2, initial_delay=0.1),
            ToolRetryMiddleware(max_retries=2, initial_delay=0.1, retry_on=(ConnectionError,)),
        ],
        system_prompt="Use fetch_metrics and reply in one concise sentence.",
    )
    r1 = retry_agent.invoke(
        {"messages": [{"role": "user", "content": "Check uptime for auth-service."}]}
    )
    print("1) MODEL & TOOL RETRY MIDDLEWARE:")
    print(f"   Tool attempts: {ATTEMPTS['metrics']}")
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. ModelFallbackMiddleware & Call Limits to cap runaway loops and spend
    guarded_agent = create_agent(
        model=MODEL_ID,
        tools=[fetch_metrics],
        middleware=[
            ModelFallbackMiddleware(MODEL_ID),
            ModelCallLimitMiddleware(run_limit=4, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue"),
        ],
        system_prompt="Call fetch_metrics once and summarize in one short sentence.",
    )
    r2 = guarded_agent.invoke(
        {"messages": [{"role": "user", "content": "Report billing-api latency now."}]}
    )
    print("2) FALLBACK & CALL LIMIT MIDDLEWARE:")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. SummarizationMiddleware to compress older turns automatically
    sum_agent = create_agent(
        model=MODEL_ID,
        tools=[],
        middleware=[
            SummarizationMiddleware(
                model=MODEL_ID,
                trigger=("messages", 4),
                keep=("messages", 2),
            )
        ],
        system_prompt="Answer concisely in one sentence.",
    )
    history = [
        {"role": "user", "content": "Target region is eu-central-1."},
        {"role": "assistant", "content": "Noted: eu-central-1."},
        {"role": "user", "content": "Rollout window is Tuesday at 08:00 UTC."},
        {"role": "assistant", "content": "Confirmed: Tuesday 08:00 UTC."},
        {"role": "user", "content": "Summarize our target region and rollout window."},
    ]
    r3 = sum_agent.invoke({"messages": history})
    print("3) SUMMARIZATION MIDDLEWARE:")
    print(f"   Messages after compression: {len(r3['messages'])}")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. ContextEditingMiddleware to clear stale tool payloads past token trigger
    edit_agent = create_agent(
        model=MODEL_ID,
        tools=[fetch_logs],
        middleware=[
            ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=80, keep=1)])
        ],
        system_prompt="Use fetch_logs and summarize status in one short sentence.",
    )
    r4 = edit_agent.invoke(
        {"messages": [{"role": "user", "content": "Inspect deploy logs for auth-service."}]}
    )
    print("4) CONTEXT EDITING MIDDLEWARE:")
    print(f"   Reply: {r4['messages'][-1].text}")


if __name__ == "__main__":
    main()
