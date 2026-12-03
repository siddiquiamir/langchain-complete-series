import base64
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_core.callbacks import get_usage_metadata_callback

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — the rest of this script stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(
    MODEL_ID,
    # temperature=0.2,  # Works on GPT-6.2 Sol & Opus 5.5 (Gemini 3.5+ uses fixed defaults)
    max_tokens=180,
    timeout=30,
    max_retries=3,
)


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    with get_usage_metadata_callback() as usage_cb:
        # 1. Invoke: single request -> complete AIMessage + token usage
        reply = model.invoke(
            "In one short sentence, why use init_chat_model in LangChain?"
        )
        print("1) INVOKE:")
        print(f"   {reply.text}")
        print(f"   Tokens: {reply.usage_metadata}\n")

        # 2. Stream: yield AIMessageChunk pieces + sum into one full AIMessage
        print("2) STREAM:")
        print("   ", end="", flush=True)
        full_msg = None
        for chunk in model.stream(
            "Name three cloud LLM providers supported by LangChain in one line."
        ):
            print(chunk.text, end="", flush=True)
            full_msg = chunk if full_msg is None else full_msg + chunk
        print(f"\n   Merged type: {type(full_msg).__name__}\n")

        # 3. Batch: run independent prompts in parallel with a concurrency cap
        prompts = [
            "Define LLM in 6 words.",
            "Define RAG in 6 words.",
            "Define AI agent in 6 words.",
        ]
        batch_replies = model.batch(prompts, config={"max_concurrency": 3})
        print("3) BATCH (max_concurrency=3):")
        for idx, item in enumerate(batch_replies, start=1):
            print(f"   [{idx}] {item.text}")
        print()

        # 4. Multimodal: send a local PNG chart using standard content blocks
        chart_bytes = (Path(__file__).parent / "sample_chart.png").read_bytes()
        chart_b64 = base64.b64encode(chart_bytes).decode("utf-8")

        vision_msg = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Which quarter had the highest revenue and its value? "
                        "Reply in one short sentence."
                    ),
                },
                {
                    "type": "image",
                    "base64": chart_b64,
                    "mime_type": "image/png",
                },
            ]
        )
        vision_reply = model.invoke([vision_msg])
        print("4) MULTIMODAL (sample_chart.png):")
        print(f"   {vision_reply.text}\n")

    # Aggregate token usage across all four calls above
    print("5) TOTAL TOKEN USAGE:")
    for model_name, stats in usage_cb.usage_metadata.items():
        print(
            f"   {model_name} -> in: {stats['input_tokens']}, "
            f"out: {stats['output_tokens']}, total: {stats['total_tokens']}"
        )


if __name__ == "__main__":
    main()
