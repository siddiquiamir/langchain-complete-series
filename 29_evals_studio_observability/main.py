import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agent harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5


class TelemetryHandler(BaseCallbackHandler):
    """Capture per-call latency (ms) and token usage across agent runs."""

    def __init__(self) -> None:
        self.t0 = 0.0
        self.llm_calls = 0
        self.total_ms = 0.0
        self.input_tokens = 0
        self.output_tokens = 0

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        self.t0 = time.perf_counter()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.llm_calls += 1
        self.total_ms += (time.perf_counter() - self.t0) * 1000.0
        for gen_list in response.generations:
            for gen in gen_list:
                usage = getattr(gen.message, "usage_metadata", None) or {}
                self.input_tokens += int(usage.get("input_tokens", 0))
                self.output_tokens += int(usage.get("output_tokens", 0))


@tool
def lookup_sla_policy(tier: str) -> str:
    """Look up uptime SLA and refund policy for a customer plan tier."""
    policies = {
        "pro": "Pro tier includes 99.9% uptime SLA and a 14-day full refund window.",
        "enterprise": "Enterprise tier includes 99.99% uptime SLA and 30-day custom billing.",
    }
    return policies.get(tier.lower(), "Free tier has best-effort community support.")


class JudgeVerdict(BaseModel):
    """Typed LLM-as-a-judge evaluation grade."""

    score_1_to_5: int = Field(ge=1, le=5, description="Factual accuracy score from 1 to 5")
    grounded: bool = Field(description="True if answer matches tool ground truth")
    critique: str = Field(description="One-sentence grading explanation")


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    base_model = init_chat_model(MODEL_ID, max_tokens=220, timeout=30)

    # 1. Run agent with TelemetryHandler callback for observability
    telemetry = TelemetryHandler()
    support_agent = create_agent(
        model=MODEL_ID,
        tools=[lookup_sla_policy],
        system_prompt="Always call lookup_sla_policy before answering SLA or refund questions.",
    )
    question = "What is the uptime SLA and refund window for the Pro plan?"
    res = support_agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"callbacks": [telemetry]},
    )
    answer = res["messages"][-1].text.strip()
    print("1) OBSERVED AGENT RUN:")
    print(f"   Answer: {answer}\n")

    # 2. Trajectory evaluation: verify exact tool-call sequence
    actual_tools = [
        tc["name"]
        for m in res["messages"]
        if isinstance(m, AIMessage)
        for tc in (m.tool_calls or [])
    ]
    expected_tools = ["lookup_sla_policy"]
    trajectory_pass = actual_tools == expected_tools
    print("2) TRAJECTORY EVALUATION:")
    print(f"   Expected={expected_tools} | Actual={actual_tools} | Pass={trajectory_pass}\n")

    # 3. Pydantic LLM-as-a-judge correctness evaluation
    judge = base_model.with_structured_output(JudgeVerdict)
    verdict = judge.invoke(
        f"Reference truth: Pro tier includes 99.9% uptime SLA and 14-day full refund.\n"
        f"Question: {question}\nCandidate answer: {answer}"
    )
    print("3) PYDANTIC LLM-AS-JUDGE GRADE:")
    print(f"   Verdict: score={verdict.score_1_to_5}/5 grounded={verdict.grounded} | {verdict.critique}\n")

    # 4. Latency, token usage & LangSmith Studio trace readiness
    tracing_on = os.getenv("LANGSMITH_TRACING", "false")
    print("4) LATENCY, TOKENS & LANGSMITH READINESS:")
    print(
        f"   Calls={telemetry.llm_calls} | Latency={telemetry.total_ms:.0f}ms | "
        f"Tokens(in={telemetry.input_tokens}, out={telemetry.output_tokens}) | "
        f"LANGSMITH_TRACING={tracing_on}"
    )


if __name__ == "__main__":
    main()
