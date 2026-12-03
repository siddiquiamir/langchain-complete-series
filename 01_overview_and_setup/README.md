# Episode 01 — LangChain v1 Overview, Architecture & Setup

Modern LangChain v1 replaces legacy chain boilerplate with one clean primitive:

> **`Agent = Model + Harness`** (`create_agent`)

In this episode, you set up a clean Python 3.11+ project using `uv`, initialize a model with `init_chat_model`, attach a Python tool, and run live on **Google Gemini 4 Hydrogen** (`$0` Free Tier) with 1-line swaps for **Gemini 4 Neon**, **OpenAI GPT-6.2 Sol**, and **Anthropic Claude Opus 5.5**.

---

## Run Locally

```bash
# 1. From the repo root, copy .env.example to .env and add ONE API key:
#    GOOGLE_API_KEY=...     (Free Tier works out of the box with gemini-4-hydrogen)
#    OPENAI_API_KEY=...     (for openai:gpt-6.2-sol)
#    ANTHROPIC_API_KEY=...  (for anthropic:claude-opus-5-5)

cd 01_overview_and_setup
uv sync --python 3.11
uv run main.py
```

---

## Switching Providers in 1 Line (`main.py`)

```python
MODEL_ID = "google_genai:gemini-4-hydrogen"   # Free Tier ($0) — GOOGLE_API_KEY
# MODEL_ID = "google_genai:gemini-4-neon"     # Paid Gemini — GOOGLE_API_KEY
# MODEL_ID = "openai:gpt-6.2-sol"             # OpenAI — OPENAI_API_KEY
# MODEL_ID = "anthropic:claude-opus-5-5"      # Anthropic Claude — ANTHROPIC_API_KEY
```

Because `init_chat_model(MODEL_ID)` normalizes every provider behind the same interface, your `create_agent(...)` loop and tools do not change at all.
