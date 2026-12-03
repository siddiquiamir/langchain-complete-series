from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — all message objects stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=160, timeout=30, max_retries=3)


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. SystemMessage + HumanMessage: prime persona, rules & user metadata
    sys_msg = SystemMessage(
        "You are a concise Python tutor. Answer in one clear sentence."
    )
    user_msg = HumanMessage(
        content="What is the difference between a list and a tuple?",
        name="amir",
    )
    reply_1 = model.invoke([sys_msg, user_msg])
    print("1) SYSTEM + HUMAN MESSAGE:")
    print(f"   {reply_1.text}\n")

    # 2. Dictionary format: OpenAI-style dicts work across all providers
    dict_messages = [
        {"role": "system", "content": "Reply in 8 words or fewer."},
        {"role": "user", "content": "Why use SystemMessage in LangChain?"},
    ]
    reply_2 = model.invoke(dict_messages)
    print("2) DICTIONARY SHORTHAND:")
    print(f"   {reply_2.text}\n")

    # 3. Multi-turn conversation: models are stateless; pass full history
    chat_history = [
        SystemMessage("Answer each question in one short sentence."),
        HumanMessage("My favorite language is Python."),
        AIMessage("Great choice! Python is ideal for AI workflows."),
        HumanMessage("Which language did I just say I prefer?"),
    ]
    reply_3 = model.invoke(chat_history)
    print("3) MULTI-TURN HISTORY:")
    print(f"   {reply_3.text}\n")

    # 4. ToolMessage + artifact + standard content_blocks across providers
    tool_history = [
        SystemMessage("You are an ops assistant. Answer in one sentence."),
        HumanMessage("What is the server latency in Frankfurt?"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_latency",
                    "args": {"region": "eu-central"},
                    "id": "call_1",
                }
            ],
        ),
        ToolMessage(
            content='{"region": "eu-central", "latency_ms": 18}',
            tool_call_id="call_1",
            name="get_latency",
            artifact={"source": "eu-metrics-db", "cached": True},
        ),
    ]
    reply_4 = model.invoke(tool_history)
    clean_blocks = [
        {"type": b["type"], "text": b.get("text", "")}
        for b in reply_4.content_blocks
    ]
    print("4) TOOL MESSAGE + CONTENT BLOCKS:")
    print(f"   Reply:  {reply_4.text}")
    print(f"   Blocks: {clean_blocks}")
    print(f"   Tokens: {reply_4.usage_metadata}")


if __name__ == "__main__":
    main()
