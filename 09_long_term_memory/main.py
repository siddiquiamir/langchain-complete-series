from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — long-term store stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


# Runtime user context scopes store namespaces cleanly
@dataclass
class UserContext:
    user_id: str


@tool
def save_user_memory(key: str, fact: str, runtime: ToolRuntime[UserContext]) -> str:
    """Persist a user preference or profile fact into long-term store."""
    ns = ("memories", runtime.context.user_id)
    runtime.store.put(ns, key, {"fact": fact})
    return f"Saved '{key}' for {runtime.context.user_id}."


@tool
def recall_user_memories(runtime: ToolRuntime[UserContext]) -> str:
    """Read all stored long-term facts for the current user."""
    ns = ("memories", runtime.context.user_id)
    items = runtime.store.search(ns)
    if not items:
        return "No saved long-term memories found."
    return "; ".join(f"{it.key}: {it.value['fact']}" for it in items)


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    store = InMemoryStore()
    agent = create_agent(
        model=MODEL_ID,
        tools=[save_user_memory, recall_user_memories],
        checkpointer=InMemorySaver(),
        store=store,
        context_schema=UserContext,
        system_prompt="Use save_user_memory to store preferences and recall_user_memories before answering user-preference questions. Reply in one concise sentence.",
    )
    ctx_amir = UserContext(user_id="amir")

    # 1. Monday session (thread_id="mon"): write memory via @tool -> runtime.store
    r1 = agent.invoke(
        {"messages": [{"role": "user", "content": "Remember that my editor is VS Code and theme is dark."}]},
        {"configurable": {"thread_id": "session-mon"}},
        context=ctx_amir,
    )
    print("1) WRITE LONG-TERM MEMORY (thread session-mon):")
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. Friday session (brand-new thread_id="fri"): cross-session recall!
    r2 = agent.invoke(
        {"messages": [{"role": "user", "content": "Which editor and theme do I prefer?"}]},
        {"configurable": {"thread_id": "session-fri"}},
        context=ctx_amir,
    )
    print("2) CROSS-SESSION RECALL (thread session-fri):")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. Inspect namespaces & items directly inside InMemoryStore
    items = store.search(("memories", "amir"))
    print("3) INSPECT NAMESPACE STORE:")
    print(f"   Stored keys: {[it.key for it in items]}")
    print(f"   Values:      {[it.value for it in items]}\n")

    # 4. Namespace isolation: user 'priya' cannot see 'amir' memories
    r4 = agent.invoke(
        {"messages": [{"role": "user", "content": "What editor do I prefer?"}]},
        {"configurable": {"thread_id": "session-priya"}},
        context=UserContext(user_id="priya"),
    )
    print("4) NAMESPACE ISOLATION (user priya):")
    print(f"   Reply: {r4['messages'][-1].text}")


if __name__ == "__main__":
    main()
