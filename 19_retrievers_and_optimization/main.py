import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — retrieval pipeline stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
NOTES_PATH = Path(__file__).resolve().parent / "architecture_notes.json"
BM25_RET: BM25Retriever | None = None
VEC_STORE: InMemoryVectorStore | None = None


class QueryVariations(BaseModel):
    """Three diverse search rewrites for multi-query retrieval."""

    queries: list[str] = Field(description="Exactly 3 complementary search queries")


def hybrid_rrf_search(query: str, k: int = 3) -> list[tuple[float, Document]]:
    """Combine sparse BM25 + dense vector ranks via Reciprocal Rank Fusion."""
    assert BM25_RET is not None and VEC_STORE is not None
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    for retriever in (BM25_RET, VEC_STORE.as_retriever(search_kwargs={"k": 4})):
        for rank, doc in enumerate(retriever.invoke(query), start=1):
            did = doc.metadata["id"]
            doc_map[did] = doc
            scores[did] = scores.get(did, 0.0) + 1.0 / (60 + rank)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(sc, doc_map[did]) for did, sc in ranked[:k]]


@tool
def search_optimized_rag(query: str) -> str:
    """Run hybrid BM25 + dense vector RRF search for technical RAG questions."""
    hits = hybrid_rrf_search(query, k=2)
    return "\n".join(f"[{d.metadata['id']} rrf={sc:.4f}] {d.page_content}" for sc, d in hits)


def main() -> None:
    global BM25_RET, VEC_STORE
    print(f"Provider model: {MODEL_ID}\n")

    raw = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
    docs = [Document(page_content=item["text"], metadata={"id": item["id"], "topic": item["topic"]}) for item in raw]
    VEC_STORE = InMemoryVectorStore.from_documents(docs, embeddings)
    BM25_RET = BM25Retriever.from_documents(docs, k=4)

    # 1. MMR (Maximal Marginal Relevance) to cut duplicate chunks
    mmr_docs = VEC_STORE.max_marginal_relevance_search("How does MMR avoid duplicates?", k=2, fetch_k=4, lambda_mult=0.5)
    print("1) MMR DIVERSITY RETRIEVAL:")
    print(f"   Topics: {[d.metadata['topic'] for d in mmr_docs]}\n")

    # 2. Hybrid Search: BM25 exact keyword + Dense Vector RRF fusion
    hybrid_hits = hybrid_rrf_search("ERR-429-QUOTA fusion ranking", k=3)
    print("2) HYBRID BM25 + VECTOR RRF FUSION:")
    for sc, doc in hybrid_hits:
        print(f"   [{sc:.4f}] {doc.metadata['id']} -> {doc.metadata['topic']}")
    print()

    # 3. Query Transformation (Multi-Query expansion with structured output)
    rewriter = model.with_structured_output(QueryVariations)
    expanded = rewriter.invoke("How do I fix missing recall in RAG?")
    seen: dict[str, Document] = {}
    for q in expanded.queries:
        for d in VEC_STORE.similarity_search(q, k=1):
            seen[d.metadata["id"]] = d
    print("3) MULTI-QUERY TRANSFORMATION:")
    print(f"   Rewrites: {expanded.queries}")
    print(f"   Unique docs retrieved: {list(seen.keys())}\n")

    # 4. Hybrid-optimized retriever tool inside create_agent
    agent = create_agent(
        model=MODEL_ID,
        tools=[search_optimized_rag],
        system_prompt="Use search_optimized_rag to answer in one concise sentence.",
    )
    res = agent.invoke(
        {"messages": [{"role": "user", "content": "Why combine BM25 with vector search for ERR-429-QUOTA?"}]}
    )
    print("4) AGENT WITH HYBRID RRF RETRIEVER:")
    print(f"   Reply: {res['messages'][-1].text}")


if __name__ == "__main__":
    main()
