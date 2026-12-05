import json
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — vector store & agent stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Swap any VectorStore backend with the same LangChain VectorStore API:
vector_store = InMemoryVectorStore(embedding=embeddings)
# vector_store = Chroma(collection_name="docs", embedding_function=embeddings)
# vector_store = QdrantVectorStore.from_documents(docs, embeddings, location=":memory:")
# vector_store = PGVector(embeddings=embeddings, connection="postgresql+psycopg://...")

CORPUS_PATH = Path(__file__).resolve().parent / "docs_corpus.json"
ACTIVE_STORE: InMemoryVectorStore | None = None


@tool
def search_vector_db(query: str) -> str:
    """Retrieve the top-2 vector store matches for a user question."""
    assert ACTIVE_STORE is not None
    retriever = ACTIVE_STORE.as_retriever(search_kwargs={"k": 2})
    docs = retriever.invoke(query)
    return "\n".join(f"[{d.metadata['title']} | {d.metadata['category']}] {d.page_content}" for d in docs)


def main() -> None:
    global ACTIVE_STORE
    print(f"Provider model: {MODEL_ID}\n")

    raw_items = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    docs = [
        Document(
            page_content=item["content"],
            metadata={"title": item["title"], "category": item["category"], "year": item["year"]},
        )
        for item in raw_items
    ]

    # 1. Index Document objects into InMemoryVectorStore
    ids = vector_store.add_documents(docs)
    print("1) INDEX DOCUMENTS INTO VECTOR STORE:")
    print(f"   Indexed {len(ids)} vectors | First ID: {ids[0][:12]}...\n")

    # 2. Similarity search with cosine relevance scores
    hits = vector_store.similarity_search_with_score("Which database uses PostgreSQL SQL joins?", k=2)
    print("2) SIMILARITY SEARCH WITH SCORES:")
    for doc, score in hits:
        print(f"   [{score:.4f}] {doc.metadata['title']} ({doc.metadata['category']})")
    print()

    # 3. Metadata predicate filtering + dump/load persistence
    local_hits = vector_store.similarity_search(
        "fast vector indexing", k=2, filter=lambda d: d.metadata.get("category") == "local"
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        dump_path = str(Path(tmp_dir) / "index.json")
        vector_store.dump(dump_path)
        reloaded_store = InMemoryVectorStore.load(dump_path, embeddings)
    ACTIVE_STORE = reloaded_store
    print("3) METADATA FILTER & PERSISTENCE (DUMP/LOAD):")
    print(f"   Local-only hits: {[d.metadata['title'] for d in local_hits]}")
    print(f"   Reloaded vector count: {len(reloaded_store.store)}\n")

    # 4. Agent backed by reloaded vector_store.as_retriever()
    agent = create_agent(
        model=MODEL_ID,
        tools=[search_vector_db],
        system_prompt="Use search_vector_db to answer in one concise sentence.",
    )
    res = agent.invoke(
        {"messages": [{"role": "user", "content": "Compare Qdrant and PGVector for production workloads."}]}
    )
    print("4) AGENT BACKED BY VECTOR STORE RETRIEVER:")
    print(f"   Reply: {res['messages'][-1].text}")


if __name__ == "__main__":
    main()
