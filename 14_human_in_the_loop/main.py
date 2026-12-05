from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, InterruptOnConfig
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — HITL interrupts stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


@tool
def check_balance(account: str) -> str:
    """Read current balance for an account (safe read-only tool)."""
    return f"Account {account} balance: $12,400 USD"


@tool
def transfer_funds(recipient: str, amount: int) -> str:
    """Transfer USD funds to a recipient (requires human review)."""
    return f"Transferred ${amount} USD to {recipient}."


@tool
def delete_record(record_id: str) -> str:
    """Permanently delete a financial audit record."""
    return f"Deleted record {record_id}."


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    agent = create_agent(
        model=MODEL_ID,
        tools=[check_balance, transfer_funds, delete_record],
        checkpointer=InMemorySaver(),
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "transfer_funds": True,
                    "delete_record": InterruptOnConfig(allowed_decisions=["approve", "reject"]),
                }
            )
        ],
        system_prompt="Use tools for account actions and summarize outcomes in one sentence.",
    )

    # 1. Safe read-only tool executes immediately with no interrupt
    r1 = agent.invoke(
        {"messages": [{"role": "user", "content": "Check balance for checking-01."}]},
        {"configurable": {"thread_id": "hitl-safe"}},
    )
    print("1) READ-ONLY TOOL (NO INTERRUPT):")
    print(f"   Interrupted: {'__interrupt__' in r1}")
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. Risky tool pauses with __interrupt__, then human APPROVES
    cfg_approve = {"configurable": {"thread_id": "hitl-approve"}}
    p2 = agent.invoke(
        {"messages": [{"role": "user", "content": "Transfer $100 to Alice."}]},
        cfg_approve,
    )
    req2 = p2["__interrupt__"][0].value["action_requests"][0]
    r2 = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg_approve)
    print("2) HUMAN APPROVE DECISION:")
    print(f"   Paused tool: {req2['name']} args={req2['args']}")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. Human EDITS risky tool arguments before execution ($5000 -> $250)
    cfg_edit = {"configurable": {"thread_id": "hitl-edit"}}
    p3 = agent.invoke(
        {"messages": [{"role": "user", "content": "Transfer $5000 to Bob."}]},
        cfg_edit,
    )
    req3 = p3["__interrupt__"][0].value["action_requests"][0]
    edit_cmd = Command(
        resume={
            "decisions": [
                {
                    "type": "edit",
                    "edited_action": {
                        "name": "transfer_funds",
                        "args": {"recipient": "Bob", "amount": 250},
                    },
                }
            ]
        }
    )
    r3 = agent.invoke(edit_cmd, cfg_edit)
    print("3) HUMAN EDIT DECISION ($5000 -> $250):")
    print(f"   Original args: {req3['args']}")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Human REJECTS destructive tool call with policy feedback
    cfg_reject = {"configurable": {"thread_id": "hitl-reject"}}
    agent.invoke(
        {"messages": [{"role": "user", "content": "Delete record REC-909."}]},
        cfg_reject,
    )
    reject_cmd = Command(
        resume={
            "decisions": [
                {"type": "reject", "message": "Policy forbids deleting audit records."}
            ]
        }
    )
    r4 = agent.invoke(reject_cmd, cfg_reject)
    print("4) HUMAN REJECT DECISION:")
    print(f"   Reply: {r4['messages'][-1].text}")


if __name__ == "__main__":
    main()
