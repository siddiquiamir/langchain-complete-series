from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, ModelRequest, dynamic_prompt
from langchain.agents.structured_output import ProviderStrategy
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — routing, handoffs & skills stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)

SKILLS = {
    "refund_playbook": "Refund Rule: Issue full credit within 14 days for SLA breaches.",
    "debug_playbook": "Debug Rule: Check container OOM logs before restarting workers.",
}


class RouteDecision(BaseModel):
    """Structured routing output for incoming support tickets."""

    target: Literal["billing", "tech_support", "general"] = Field(description="Target specialist")
    reason: str = Field(description="One-sentence routing rationale")


class SupportState(AgentState):
    active_role: str
    loaded_skill: str


@dynamic_prompt
def role_and_skill_prompt(request: ModelRequest) -> str:
    role = request.state.get("active_role", "triage")
    skill = request.state.get("loaded_skill", "none")
    skill_note = SKILLS.get(skill, "No playbook loaded yet.")
    return (
        f"Current role: {role}. Active skill: {skill_note} "
        "Use handoff_to_role or load_skill when requested, and reply in one sentence."
    )


@tool
def handoff_to_role(
    target_role: Literal["billing", "tech_support"], runtime: ToolRuntime
) -> Command:
    """Hand off the conversation to a specialist role."""
    return Command(
        update={
            "active_role": target_role,
            "messages": [
                ToolMessage(
                    content=f"Handed off conversation to {target_role}.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool
def load_skill(
    skill_name: Literal["refund_playbook", "debug_playbook"], runtime: ToolRuntime
) -> Command:
    """Load an on-demand specialist skill playbook into agent state."""
    return Command(
        update={
            "loaded_skill": skill_name,
            "messages": [
                ToolMessage(
                    content=f"Loaded {skill_name}: {SKILLS[skill_name]}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. Structured Router classifies ticket before execution
    router_agent = create_agent(
        model=MODEL_ID,
        tools=[],
        response_format=ProviderStrategy(RouteDecision),
        system_prompt="Classify each support ticket into billing, tech_support, or general.",
    )
    r1 = router_agent.invoke(
        {"messages": [{"role": "user", "content": "My worker pod keeps crashing with OOM."}]}
    )
    decision: RouteDecision = r1["structured_response"]
    print("1) STRUCTURED ROUTER DECISION:")
    print(f"   Target: {decision.target} | Reason: {decision.reason}\n")

    # 2. Agent Handoff: triage transfers active_role via Command
    handoff_agent = create_agent(
        model=MODEL_ID,
        tools=[handoff_to_role, load_skill],
        middleware=[role_and_skill_prompt],
        state_schema=SupportState,
    )
    r2 = handoff_agent.invoke(
        {
            "messages": [{"role": "user", "content": "Hand me off to tech_support immediately."}],
            "active_role": "triage",
            "loaded_skill": "none",
        }
    )
    print("2) STATE-DRIVEN ROLE HANDOFF:")
    print(f"   New active_role: {r2.get('active_role')}")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. On-Demand Skill Loading injects playbook only when needed
    r3 = handoff_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "Load debug_playbook and give me the OOM rule."}
            ],
            "active_role": "tech_support",
            "loaded_skill": "none",
        }
    )
    print("3) ON-DEMAND SKILL LOADING:")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Inspect combined final SupportState
    print("4) FINAL HANDOFF & SKILL STATE:")
    print(f"   active_role={r3.get('active_role')}, loaded_skill={r3.get('loaded_skill')}")


if __name__ == "__main__":
    main()
