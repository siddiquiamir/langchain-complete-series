# Episode 03 — Messages, System Prompts & Content Blocks

Official code for **Episode 03** of the **LangChain v1 Complete Python Series** on [Stats Wire](https://www.youtube.com/@StatsWire).

## What This Episode Covers

1. **Every Import Explained**: `Path`, `load_dotenv`, `init_chat_model`, `AIMessage`, `HumanMessage`, `SystemMessage`, and `ToolMessage`
2. **SystemMessage + HumanMessage**: Prime the model's persona/rules and pass structured user inputs (with optional `name` metadata)
3. **Dictionary Shorthand**: Pass OpenAI-style `{"role": ..., "content": ...}` messages across Google Gemini, OpenAI, and Anthropic seamlessly
4. **Multi-Turn Conversation History**: Keep stateless chat models stateful by passing ordered `[SystemMessage, HumanMessage, AIMessage, HumanMessage]` history
5. **ToolMessage, Artifacts & Standard Content Blocks**: Ground answers with `tool_call_id` matching, attach app-only `artifact` metadata, and read normalized `.content_blocks` and `.usage_metadata`

## Run Locally

```bash
cd 03_messages_and_prompts
uv sync --python 3.11
uv run main.py
```

## 1-Line Provider Swaps

Edit `MODEL_ID` in `main.py` to match the API key in your root `.env`:

- `google_genai:gemini-3.5-flash-lite` (Free tier on Google AI Studio)
- `google_genai:gemini-4-neon` (Google Gemini 4 Neon)
- `openai:gpt-6.2-sol` (OpenAI GPT-6.2 Sol)
- `anthropic:claude-opus-5-5` (Anthropic Claude Opus 5.5)
