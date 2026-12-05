from pathlib import Path

from dotenv import load_dotenv
from langgraph.config import get_stream_writer

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — streaming APIs stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)


# Custom @tool that streams live progress events via get_stream_writer
@tool
def analyze_logs(service: str) -> str:
    """Scan service logs and report latency health."""
    writer = get_stream_writer()
    writer({"service": service, "stage": "scanning", "progress": 50})
    writer({"service": service, "stage": "complete", "progress": 100})
    return f"{service}: 0 errors detected, p95 latency is 42ms."


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. Direct model token streaming via model.stream()
    print("1) DIRECT MODEL.STREAM():")
    chunks = []
    for chunk in model.stream("Define AI agent streaming in one short sentence."):
        if chunk.text:
            chunks.append(chunk.text)
    print(f"   Streamed {len(chunks)} chunks -> {''.join(chunks).strip()}\n")

    agent = create_agent(
        model=MODEL_ID,
        tools=[analyze_logs],
        system_prompt="Use tools when asked to inspect services, and reply in one sentence.",
    )
    query = {"messages": [{"role": "user", "content": "Check billing-api health logs."}]}

    # 2. Agent stream_mode="messages": live LLM tokens + metadata
    print("2) AGENT STREAM_MODE='messages':")
    token_chunks = []
    nodes_seen = []
    for msg_chunk, meta in agent.stream(query, stream_mode="messages"):
        node = meta.get("langgraph_node")
        if node and node not in nodes_seen:
            nodes_seen.append(node)
        if node == "model" and msg_chunk.text:
            token_chunks.append(msg_chunk.text)
    print(f"   Nodes: {nodes_seen} | Token chunks: {len(token_chunks)}")
    print(f"   Text:  {''.join(token_chunks).strip()}\n")

    # 3. Agent stream_mode="updates": trace each step boundary cleanly
    print("3) AGENT STREAM_MODE='updates':")
    steps = []
    for update in agent.stream(query, stream_mode="updates"):
        for node_name in update.keys():
            steps.append(node_name)
    print(f"   Step sequence: {' -> '.join(steps)}\n")

    # 4. Agent stream_mode=['updates', 'custom']: real-time progress inside tools
    print("4) CUSTOM TOOL EVENTS + UPDATES:")
    custom_events = []
    for mode, data in agent.stream(query, stream_mode=["updates", "custom"]):
        if mode == "custom":
            custom_events.append(data)
    for ev in custom_events:
        print(f"   Progress: {ev}")


if __name__ == "__main__":
    main()
