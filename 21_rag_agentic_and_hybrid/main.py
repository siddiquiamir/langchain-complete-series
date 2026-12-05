from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agentic RAG harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=220, timeout=30, max_retries=3)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
BASE_DIR = Path(__file__).resolve().parent
VEC_STORE: InMemoryVectorStore | None = None
BM25_RET: BM25Retriever | None = None
PRICING_DOCS: list[Document] = []


@tool
def search_hybrid_specs(query: str) -> str:
    """Search technical product specs (architecture, SLA, rate limits) via Hybrid BM25 + Vector RRF."""
    assert VEC_STORE is not None and BM25_RET is not None
    scores: dict[str, float] = {}
    by_id: dict[str, Document] = {}
    for ret in (BM25_RET, VEC_STORE.as_retriever(search_kwargs={"k": 2})):
        for rank, doc in enumerate(ret.invoke(query), start=1):
            did = doc.metadata["id"]
            by_id[did] = doc
            scores[did] = scores.get(did, 0.0) + 1.0 / (60 + rank)
    top_ids = sorted(scores, key=lambda x: scores[x], reverse=True)[:2]
    return "\n".join(by_id[did].page_content for did in top_ids)


@tool
def lookup_pricing_plans(plan_query: str) -> str:
    """Look up subscription pricing, monthly USD, and included requests from pricing.csv."""
    q = plan_query.lower()
    hits = [d.page_content for d in PRICING_DOCS if q in d.page_content.lower()]
    return "\n".join(hits) if hits else "\n".join(d.page_content for d in PRICING_DOCS)


def main() -> None:
    global VEC_STORE, BM25_RET
    print(f"Provider model: {MODEL_ID}\n")

    # 1. Build Hybrid Spec Index (Dense Vector + Sparse BM25) & Pricing Table
    spec_lines = [ln.strip() for ln in (BASE_DIR / "product_specs.md").read_text(encoding="utf-8").splitlines() if ln.strip()]
    spec_docs = [Document(page_content=ln, metadata={"id": f"spec-{i}"}) for i, ln in enumerate(spec_lines, start=1)]
    VEC_STORE = InMemoryVectorStore.from_documents(spec_docs, embeddings)
    BM25_RET = BM25Retriever.from_documents(spec_docs, k=2)
    PRICING_DOCS.extend(CSVLoader(str(BASE_DIR / "pricing.csv"), encoding="utf-8").load())
    print("1) HYBRID INDEX & PRICING READY:")
    print(f"   Specs indexed: {len(spec_docs)} | Pricing tiers: {len(PRICING_DOCS)}\n")

    agent = create_agent(
        model=MODEL_ID,
        tools=[search_hybrid_specs, lookup_pricing_plans],
        system_prompt=(
            "You are a concise product engineer. Skip retrieval for pure math or greetings; "
            "for product specs or pricing, call the relevant tool(s) and reply in one sentence."
        ),
    )

    # 2. Agent skips retrieval for direct non-RAG math
    r_direct = agent.invoke({"messages": [{"role": "user", "content": "What is 24 * 15?"}]})
    print("2) DIRECT ANSWER (ZERO RETRIEVAL):")
    print(f"   Reply: {r_direct['messages'][-1].text}\n")

    # 3. Agentic multi-tool Hybrid RAG across specs + pricing
    r_rag = agent.invoke(
        {"messages": [{"role": "user", "content": "What is the Enterprise SLA uptime (SLA-9999) and Pro plan monthly price?"}]}
    )
    print("3) AGENTIC HYBRID MULTI-TOOL RAG:")
    print(f"   Reply: {r_rag['messages'][-1].text}\n")

    # 4. Audit tool-call trace (Direct vs Agentic Retrieval)
    direct_tools = sum(1 for m in r_direct["messages"] if type(m).__name__ == "ToolMessage")
    rag_tools = [m.name for m in r_rag["messages"] if type(m).__name__ == "ToolMessage"]
    print("4) AGENTIC DECISION TRACE AUDIT:")
    print(f"   Direct query tool calls: {direct_tools}")
    print(f"   Hybrid RAG tool calls: {rag_tools}")


if __name__ == "__main__":
    main()
