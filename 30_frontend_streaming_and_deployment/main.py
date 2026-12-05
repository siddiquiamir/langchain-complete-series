import json
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agent harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5


class ChatRequest(BaseModel):
    """Incoming frontend chat request payload."""

    message: str


@tool
def get_service_card(service: str) -> str:
    """Fetch live service telemetry to render a Generative UI status card."""
    metrics = {
        "api": {"title": "API Gateway", "metric": "99.98% uptime | 42ms p95", "status": "healthy"},
        "db": {"title": "Vector Cluster", "metric": "1.4M docs | 11ms p95", "status": "healthy"},
    }
    card = metrics.get(service.lower(), {"title": service, "metric": "nominal", "status": "ok"})
    return json.dumps(card)


def build_agent():
    """Create the production streaming agent shared across API workers."""
    init_chat_model(MODEL_ID, max_tokens=200, timeout=30)
    return create_agent(
        model=MODEL_ID,
        tools=[get_service_card],
        system_prompt="Use get_service_card for status questions and reply concisely in one sentence.",
    )


app = FastAPI(title="LangChain v1 Streaming API")
agent = build_agent()


def sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_ID, "next_series": "LangGraph Complete Series"}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    def event_stream() -> Iterator[str]:
        inputs = {"messages": [{"role": "user", "content": req.message}]}
        for mode, chunk in agent.stream(inputs, stream_mode=["messages", "updates"]):
            if mode == "messages":
                msg, _ = chunk
                if type(msg).__name__ == "AIMessageChunk" and msg.text:
                    yield sse_event("token", {"text": msg.text})
            elif mode == "updates" and "tools" in chunk:
                for tm in chunk["tools"]["messages"]:
                    yield sse_event("ui_card", {"card": json.loads(tm.content)})
        yield sse_event("done", {"finished": True})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    client = TestClient(app)

    # 1. Verify FastAPI /health deployment endpoint via TestClient
    h = client.get("/health")
    print("1) FASTAPI /health ENDPOINT:")
    print(f"   HTTP {h.status_code} -> {h.json()}\n")

    # 2. Stream live tokens & Generative UI cards over POST /chat/stream
    tokens: list[str] = []
    cards: list[dict] = []
    cur_event = "message"
    with client.stream("POST", "/chat/stream", json={"message": "Check api service health."}) as resp:
        for line in resp.iter_lines():
            if line.startswith("event: "):
                cur_event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if cur_event == "token":
                    tokens.append(data["text"])
                elif cur_event == "ui_card":
                    cards.append(data["card"])
    print("2) SSE /chat/stream LIVE TESTCLIENT:")
    print(f"   Streamed {len(tokens)} token chunks -> {''.join(tokens).strip()}\n")

    # 3. Inspect emitted Generative UI card payload
    print("3) GENERATIVE UI CARD EVENT:")
    print(f"   Card payload -> {cards[0] if cards else 'none'}\n")

    # 4. Bridge from LangChain v1 to LangGraph Complete Series
    print("4) SERIES FINALE & LANGGRAPH BRIDGE:")
    print("   Next on Stats Wire: LangGraph Complete Series (custom StateGraph, cycles & persistence).")


if __name__ == "__main__":
    main()
