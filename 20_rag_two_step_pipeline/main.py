from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — 2-step RAG pipeline stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=250, timeout=30, max_retries=3)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
HANDBOOK_PATH = Path(__file__).resolve().parent / "company_handbook.md"


class CitedAnswer(BaseModel):
    """Structured 2-step RAG response enforcing explicit source citations."""

    answer: str = Field(description="Concise answer strictly grounded in retrieved context")
    citations: list[str] = Field(description="Exact section tags like SEC-1, SEC-3; empty if unanswerable")
    grounded: bool = Field(description="True only if retrieved context fully supports the answer")


def retrieve_context(question: str, store: InMemoryVectorStore, k: int = 3) -> tuple[list[Document], str]:
    """Step 1 (Deterministic Retrieve): fetch top-k chunks and format numbered context."""
    docs = store.similarity_search(question, k=k)
    context = "\n".join(f"[Chunk {i}] {d.page_content}" for i, d in enumerate(docs, start=1))
    return docs, context


def generate_cited_answer(question: str, context: str) -> CitedAnswer:
    """Step 2 (Deterministic Generate): produce grounded structured answer with citations."""
    structured_llm = model.with_structured_output(CitedAnswer)
    prompt = (
        "Answer ONLY using the retrieved handbook chunks below. "
        "Cite exact [SEC-N] tags in citations. If the context does not contain the answer, "
        "set grounded=False, citations=[], and state that the handbook does not cover it.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return structured_llm.invoke(prompt)


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. Offline Indexing: Load, Split & Embed company_handbook.md
    raw_text = HANDBOOK_PATH.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=180, chunk_overlap=25)
    chunks = splitter.create_documents([raw_text], metadatas=[{"source": HANDBOOK_PATH.name}])
    vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)
    print("1) OFFLINE INDEXING COMPLETE:")
    print(f"   Chunks indexed: {len(chunks)} from {HANDBOOK_PATH.name}\n")

    # 2. Step 1 (Retrieve): Deterministic Top-K Context Assembly
    q_in_scope = "What is the remote work stipend and what hardware key is required for SSH?"
    docs, context = retrieve_context(q_in_scope, vector_store, k=3)
    print("2) STEP 1 — DETERMINISTIC RETRIEVE:")
    print(f"   Retrieved {len(docs)} chunks | First: {docs[0].page_content[:62]}...\n")

    # 3. Step 2 (Generate): Grounded Answer with Citations
    r_ok = generate_cited_answer(q_in_scope, context)
    print("3) STEP 2 — GROUNDED GENERATE WITH CITATIONS:")
    print(f"   Grounded: {r_ok.grounded} | Citations: {r_ok.citations}")
    print(f"   Answer: {r_ok.answer}\n")

    # 4. Guardrail Test: Decline Out-of-Scope Question Without Hallucination
    q_oob = "What is served on Tuesday in the office cafeteria lunch menu?"
    _, oob_ctx = retrieve_context(q_oob, vector_store, k=2)
    r_oob = generate_cited_answer(q_oob, oob_ctx)
    print("4) OUT-OF-SCOPE GROUNDING CHECK:")
    print(f"   Grounded: {r_oob.grounded} | Citations: {r_oob.citations}")
    print(f"   Answer: {r_oob.answer}")


if __name__ == "__main__":
    main()
