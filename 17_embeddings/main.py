import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — embedding & agent harness stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

# Swap embedding provider in 1 line (Gemini / OpenAI / HuggingFace / Local Ollama):
EMBED_MODEL = "models/gemini-embedding-001"
embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
# embeddings = OllamaEmbeddings(model="nomic-embed-text")

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)
SNIPPETS_PATH = Path(__file__).resolve().parent / "snippets.json"
CORPUS: list[str] = []
CORPUS_VECTORS: list[np.ndarray] = []


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


@tool
def semantic_lookup(query: str) -> str:
    """Find the closest semantic snippet using live Gemini embedding cosine similarity."""
    q_vec = np.array(embeddings.embed_query(query))
    scored = sorted(
        ((cosine_similarity(q_vec, v), txt) for v, txt in zip(CORPUS_VECTORS, CORPUS)),
        reverse=True,
    )
    score, best = scored[0]
    return f"score={score:.4f} | {best}"


def main() -> None:
    print(f"Provider model: {MODEL_ID} | Embedding: {EMBED_MODEL}\n")

    # 1. Single-query embedding with GoogleGenerativeAIEmbeddings
    q_text = "How do embeddings power semantic RAG search?"
    q_vec = np.array(embeddings.embed_query(q_text))
    print("1) SINGLE QUERY EMBEDDING:")
    print(f"   Dimensions: {len(q_vec)} | Preview: {[round(float(x), 4) for x in q_vec[:3]]}\n")

    # 2. Batch embed_documents() & cosine similarity ranking
    CORPUS.extend(json.loads(SNIPPETS_PATH.read_text(encoding="utf-8")))
    raw_vecs = embeddings.embed_documents(CORPUS)
    CORPUS_VECTORS.extend(np.array(v) for v in raw_vecs)
    ranked = sorted(
        ((cosine_similarity(q_vec, v), txt) for v, txt in zip(CORPUS_VECTORS, CORPUS)),
        reverse=True,
    )
    print("2) BATCH EMBED & COSINE RANKING:")
    for score, txt in ranked:
        print(f"   [{score:.4f}] {txt[:64]}...")
    print()

    # 3. Matryoshka dimension reduction (output_dimensionality=256)
    compact_emb = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, output_dimensionality=256)
    c_q = np.array(compact_emb.embed_query(q_text))
    c_docs = [np.array(v) for v in compact_emb.embed_documents(CORPUS[:2])]
    print("3) MATRYOSHKA COMPACT EMBEDDINGS (256-DIM):")
    print(f"   Reduced dims: {len(c_q)} | Top score: {cosine_similarity(c_q, c_docs[0]):.4f}\n")

    # 4. Semantic search tool inside create_agent
    agent = create_agent(
        model=MODEL_ID,
        tools=[semantic_lookup],
        system_prompt="Use semantic_lookup to answer in one concise sentence with the match score.",
    )
    res = agent.invoke(
        {"messages": [{"role": "user", "content": "How can Gemini reduce embedding storage dimensions?"}]}
    )
    print("4) AGENT WITH LIVE SEMANTIC EMBEDDINGS:")
    print(f"   Reply: {res['messages'][-1].text}")


if __name__ == "__main__":
    main()
