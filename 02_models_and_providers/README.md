# Episode 02 — Models & Providers (`init_chat_model`, Stream, Batch, Tokens & Multimodal)

Official code for **Episode 02** of the **LangChain v1 Complete Python Series** on [Stats Wire](https://www.youtube.com/@StatsWire).

## What This Episode Covers

1. **Every Import Explained**: `base64`, `Path`, `load_dotenv`, `init_chat_model`, `HumanMessage`, and `get_usage_metadata_callback`
2. **One Unified Model Interface (`init_chat_model`)**: Swap **Google Gemini**, **OpenAI GPT-6.2 Sol**, and **Anthropic Claude Opus 5.5** in 1 line
3. **Production Parameters & Resilience**: `max_tokens`, `timeout`, `max_retries` (with exponential backoff), and `temperature` compatibility across providers
4. **Core Invocation Methods**:
   - `.invoke()` -> returns a complete `AIMessage` with `.text` and `.usage_metadata`
   - `.stream()` -> yields `AIMessageChunk` tokens in real time and merges chunks via `+`
   - `.batch()` -> runs multiple independent prompts in parallel with `config={"max_concurrency": 3}`
5. **Multimodal Vision Input**: Pass local PNG images (`sample_chart.png`) via standard content blocks (`{"type": "image", "base64": ..., "mime_type": "image/png"}`)
6. **Cross-Call Token Tracking**: Aggregate `input_tokens`, `output_tokens`, and `total_tokens` with `get_usage_metadata_callback()`

## Run Locally

```bash
cd 02_models_and_providers
uv sync --python 3.11
uv run main.py
```

## 1-Line Provider Swaps

Edit `MODEL_ID` in `main.py` to match the API key in your root `.env`:

- `google_genai:gemini-3.5-flash-lite` (Free tier on Google AI Studio)
- `google_genai:gemini-4-neon` (Google Gemini 4 Neon)
- `openai:gpt-6.2-sol` (OpenAI GPT-6.2 Sol)
- `anthropic:claude-opus-5-5` (Anthropic Claude Opus 5.5)
