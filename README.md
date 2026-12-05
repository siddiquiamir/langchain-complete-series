# Complete LangChain v1 Python Series — Stats Wire

Official code repository for the **LangChain v1 Python** YouTube playlist on [Stats Wire (@StatsWire)](https://www.youtube.com/@StatsWire).

Every episode builds a clean, runnable project from scratch using modern **LangChain v1** (`create_agent`, Middleware, Guardrails, RAG, Vector Databases, `langchain.mcp`, Multi-Agent Patterns, Testing & Evals) — with zero outdated `LLMChain` or `AgentExecutor` legacy code.

---

## Quickstart

Each episode lives in its own numbered folder (`01_...` through `30_...`) with a standalone `pyproject.toml` so you can run any video directly with [`uv`](https://docs.astral.sh/uv/):

```bash
# 1. Clone the repository
git clone https://github.com/siddiquiamir/langchain-complete-series.git
cd langchain-complete-series

# 2. Configure your API key in .env (supports Gemini 4 Neon, GPT-6.2 Sol, or Claude Opus 5.5)
cp .env.example .env

# 3. Run any episode folder (example: Episode 01)
cd 01_overview_and_setup
uv sync
uv run main.py
```

---

## Complete Playlist Curriculum (Videos 01 – 30)

| # | Folder | Video Topic & Key Concepts |
| :-: | :--- | :--- |
| 01 | [`01_overview_and_setup`](./01_overview_and_setup) | **LangChain v1 Overview, Architecture & Setup** (`Agent = Model + Harness`, `uv` + VS Code, package layout) |
| 02 | [`02_models_and_providers`](./02_models_and_providers) | **Models & Providers** (`init_chat_model`, Gemini, OpenAI, Anthropic, Parameters, `.invoke()`, `.stream()`, `.batch()`, Token Usage & Multimodal) |
| 03 | [`03_messages_and_prompts`](./03_messages_and_prompts) | **Messages, System Prompts & Content Blocks** (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`) |
| 04 | [`04_structured_output`](./04_structured_output) | **Structured Output with Pydantic** (`response_format`, Provider vs Tool-Calling Strategy & Error Handling) |
| 05 | [`05_tools_and_tool_calling`](./05_tools_and_tool_calling) | **Tools & Tool Calling** (`@tool`, Pydantic Schemas, Prebuilt Tools & Dynamic Tool Selection) |
| 06 | [`06_first_agent_create_agent`](./06_first_agent_create_agent) | **Building Your First Agent with `create_agent`** (Core Agent Loop & Harness) |
| 07 | [`07_streaming_and_events`](./07_streaming_and_events) | **Streaming & Event Streaming** (Token Streaming, Tool Calls, Reasoning Tokens & Custom Updates) |
| 08 | [`08_short_term_memory`](./08_short_term_memory) | **Short-Term Memory** (Conversation Threads, Checkpointers, Trimming & Custom State) |
| 09 | [`09_long_term_memory`](./09_long_term_memory) | **Long-Term Memory** (Cross-Session Stores, Namespaces, Reading & Writing Memories from Tools) |
| 10 | [`10_runtime_and_context_engineering`](./10_runtime_and_context_engineering) | **Runtime & Context Engineering** (Static Runtime Context vs Dynamic State) |
| 11 | [`11_prebuilt_middleware`](./11_prebuilt_middleware) | **Prebuilt Middleware** (Model/Tool Retries, Fallbacks, Model Router, Call Limits, Summarization & Context Editing) |
| 12 | [`12_custom_middleware`](./12_custom_middleware) | **Custom Middleware** (`@before_model`, `@after_model`, `@wrap_tool_call`, `@dynamic_prompt` & Custom State) |
| 13 | [`13_guardrails`](./13_guardrails) | **Guardrails** (Built-in PII Detection/Redaction + Custom Input & Output Safety Guardrails) |
| 14 | [`14_human_in_the_loop`](./14_human_in_the_loop) | **Human-in-the-Loop (HITL)** (Approve, Edit & Reject Risky Tool Calls with Interrupts) |
| 15 | [`15_document_loaders`](./15_document_loaders) | **Document Loaders** (PDFs, Web Pages, CSVs, Markdown, Directory Loaders & Document Metadata) |
| 16 | [`16_text_splitters_and_chunking`](./16_text_splitters_and_chunking) | **Text Splitters & Chunking Strategies** (Recursive, Token, Structure-Aware, Semantic & Small-to-Big) |
| 17 | [`17_embeddings`](./17_embeddings) | **Embeddings Explained & Implemented** (OpenAI, Gemini, HuggingFace & Free Local Ollama Embeddings) |
| 18 | [`18_vector_databases`](./18_vector_databases) | **Vector Databases / Vector Stores** (InMemory, Chroma, FAISS, Qdrant & PGVector — Indexing & Similarity Search) |
| 19 | [`19_retrievers_and_optimization`](./19_retrievers_and_optimization) | **Retrievers & Retrieval Optimization** (Metadata Filtering, Query Transformation, Hybrid Search, MMR & Reranking) |
| 20 | [`20_rag_two_step_pipeline`](./20_rag_two_step_pipeline) | **RAG Part 1: 2-Step RAG Pipeline From Scratch** (Deterministic Retrieve → Generate with Citations) |
| 21 | [`21_rag_agentic_and_hybrid`](./21_rag_agentic_and_hybrid) | **RAG Part 2: Agentic RAG & Hybrid RAG** (Letting Agents Decide When & How to Search) |
| 22 | [`22_mcp_integration`](./22_mcp_integration) | **Model Context Protocol (`langchain.mcp` & `MCPAdapter`)** (Tools, Transports, Connections & Auth) |
| 23 | [`23_multi_agent_subagents`](./23_multi_agent_subagents) | **Multi-Agent Pattern 1: Subagents** (Supervisor Delegating to Specialized Subagents) |
| 24 | [`24_multi_agent_handoffs_routers_skills`](./24_multi_agent_handoffs_routers_skills) | **Multi-Agent Pattern 2: Handoffs, Routers & On-Demand Skills** |
| 25 | [`25_project_sql_agent`](./25_project_sql_agent) | **Real-World Project 1: Safe SQL Database Agent From Scratch** |
| 26 | [`26_project_data_analysis_agent`](./26_project_data_analysis_agent) | **Real-World Project 2: Data Analysis Agent From Scratch** (`create_agent` + Middleware) |
| 27 | [`27_project_voice_agent`](./27_project_voice_agent) | **Real-World Project 3: Voice AI Agent with LangChain** (STT → Agent → TTS) |
| 28 | [`28_testing_agents`](./28_testing_agents) | **Testing LangChain Agents** (Offline Unit Tests with Fake Chat Models + Integration Tests) |
| 29 | [`29_evals_studio_observability`](./29_evals_studio_observability) | **Agent Evals, LangSmith Studio & Production Observability** |
| 30 | [`30_frontend_streaming_and_deployment`](./30_frontend_streaming_and_deployment) | **Frontend Streaming, Generative UI & Production Deployment** (Bridge to LangGraph Series) |

---

## Upcoming Series on Stats Wire

1. **LangGraph Complete Series** — Low-level stateful orchestration, custom graphs, cyclic workflows, persistence, and multi-agent architectures.
2. **LlamaIndex Complete Series** — Document ingestion, indexing pipelines, workflows, and production RAG with LlamaIndex.
