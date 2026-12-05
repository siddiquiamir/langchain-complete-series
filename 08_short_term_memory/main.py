from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, before_model
from langchain.chat_models import init_chat_model

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — checkpointer memory stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=160, timeout=30, max_retries=3)


# Custom @before_model middleware to keep short-term message history bounded
@before_model
def trim_old_messages(state: AgentState, runtime) -> dict | None:
    msgs = state["messages"]
    if len(msgs) <= 4:
        return None
    to_remove = [RemoveMessage(id=m.id) for m in msgs[:-4] if getattr(m, "id", None)]
    return {"messages": to_remove} if to_remove else None


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    checkpointer = InMemorySaver()
    agent = create_agent(
        model=MODEL_ID,
        tools=[],
        checkpointer=checkpointer,
        system_prompt="Be concise in one short sentence.",
    )

    # 1. Thread-scoped short-term memory with thread_id="user-1"
    cfg_1 = {"configurable": {"thread_id": "user-1"}}
    agent.invoke({"messages": [{"role": "user", "content": "Hi, my name is Amir and I build Python agents."}]}, cfg_1)
    r1 = agent.invoke({"messages": [{"role": "user", "content": "What is my name and what do I build?"}]}, cfg_1)
    print("1) THREAD MEMORY (thread_id='user-1'):")
    print(f"   Reply: {r1['messages'][-1].text}\n")

    # 2. Thread isolation: a separate thread_id starts completely blank
    cfg_2 = {"configurable": {"thread_id": "user-2"}}
    r2 = agent.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, cfg_2)
    print("2) THREAD ISOLATION (thread_id='user-2'):")
    print(f"   Reply: {r2['messages'][-1].text}\n")

    # 3. Inspect persisted checkpoint state for any thread
    snapshot = agent.get_state(cfg_1)
    saved_msgs = snapshot.values.get("messages", [])
    print("3) INSPECT CHECKPOINT STATE:")
    print(f"   Saved messages on user-1: {len(saved_msgs)}")
    print(f"   Message roles: {[type(m).__name__ for m in saved_msgs]}\n")

    # 4. Bounded window trimming via @before_model middleware
    trimmed_agent = create_agent(
        model=MODEL_ID,
        tools=[],
        checkpointer=InMemorySaver(),
        middleware=[trim_old_messages],
        system_prompt="Answer concisely in one sentence.",
    )
    cfg_trim = {"configurable": {"thread_id": "trim-demo"}}
    trimmed_agent.invoke({"messages": [{"role": "user", "content": "Fact 1: My favorite color is cyan."}]}, cfg_trim)
    trimmed_agent.invoke({"messages": [{"role": "user", "content": "Fact 2: My studio is Stats Wire."}]}, cfg_trim)
    trimmed_agent.invoke({"messages": [{"role": "user", "content": "Fact 3: Today we cover memory."}]}, cfg_trim)
    final_snap = trimmed_agent.get_state(cfg_trim)
    print("4) BOUNDED WINDOW TRIMMING:")
    print(f"   Messages kept in checkpoint: {len(final_snap.values.get('messages', []))}")


if __name__ == "__main__":
    main()
