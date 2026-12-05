from pathlib import Path

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — multi-agent hierarchy stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


# Domain tools owned exclusively by specialized subagents
@tool
def search_policy_docs(topic: str) -> str:
    """Search company SLA and refund policy documentation."""
    low = topic.lower()
    if "refund" in low:
        return "Enterprise SLA allows full refunds within 14 days for downtime over 1%."
    if "security" in low:
        return "All customer PII must be encrypted with AES-256 at rest."
    return "Standard SLA guarantees 99.9% monthly uptime."


@tool
def lookup_invoice(invoice_id: str) -> str:
    """Look up billing amount and payment status for an invoice ID."""
    invoices = {
        "INV-104": "INV-104: $480.00 USD (PAID, customer=Acme Corp)",
        "INV-209": "INV-209: $1,250.00 USD (PENDING, customer=Nova Labs)",
    }
    return invoices.get(invoice_id.upper(), f"{invoice_id}: Not found in billing ledger.")


# Build two isolated specialist subagents
policy_subagent = create_agent(
    model=MODEL_ID,
    tools=[search_policy_docs],
    system_prompt="You are a compliance specialist. Use search_policy_docs and reply in one sentence.",
)

billing_subagent = create_agent(
    model=MODEL_ID,
    tools=[lookup_invoice],
    system_prompt="You are a billing specialist. Use lookup_invoice and reply in one sentence.",
)

DELEGATIONS: list[str] = []


@tool
def ask_policy_agent(question: str) -> str:
    """Delegate a policy, SLA, or compliance question to the Policy Subagent."""
    DELEGATIONS.append("policy_subagent")
    res = policy_subagent.invoke({"messages": [{"role": "user", "content": question}]})
    return res["messages"][-1].text


@tool
def ask_billing_agent(question: str) -> str:
    """Delegate an invoice or billing question to the Billing Subagent."""
    DELEGATIONS.append("billing_subagent")
    res = billing_subagent.invoke({"messages": [{"role": "user", "content": question}]})
    return res["messages"][-1].text


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. Run a specialized subagent directly
    r1 = policy_subagent.invoke(
        {"messages": [{"role": "user", "content": "What is our refund policy?"}]}
    )
    print("1) DIRECT SPECIALIST SUBAGENT:")
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. Build Supervisor Agent delegating via @tool wrappers
    supervisor = create_agent(
        model=MODEL_ID,
        tools=[ask_policy_agent, ask_billing_agent],
        system_prompt=(
            "You are a team supervisor. Delegate policy questions to ask_policy_agent "
            "and invoice lookups to ask_billing_agent. Combine answers in one sentence."
        ),
    )
    r2 = supervisor.invoke(
        {"messages": [{"role": "user", "content": "Check status of invoice INV-104."}]}
    )
    print("2) SUPERVISOR SINGLE DELEGATION:")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. Cross-domain coordination across BOTH subagents
    DELEGATIONS.clear()
    r3 = supervisor.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Check invoice INV-209 and state our refund policy window.",
                }
            ]
        }
    )
    print("3) SUPERVISOR MULTI-SUBAGENT COORDINATION:")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Inspect context isolation & delegation trace
    print("4) CONTEXT ISOLATION & DELEGATION TRACE:")
    print(f"   Subagents invoked: {DELEGATIONS}")
    print(f"   Supervisor message count: {len(r3['messages'])}")


if __name__ == "__main__":
    main()
