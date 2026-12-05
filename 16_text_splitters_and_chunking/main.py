from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — splitting & agent harness stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)
HANDBOOK_PATH = Path(__file__).resolve().parent / "handbook.md"
CHILD_CHUNKS: list[Document] = []
PARENT_SECTIONS: dict[str, str] = {}


@tool
def search_small_to_big(keyword: str) -> str:
    """Match compact child chunks by keyword and return their full parent section."""
    q = keyword.lower()
    for chunk in CHILD_CHUNKS:
        if q in chunk.page_content.lower():
            pid = chunk.metadata["parent_id"]
            h2 = chunk.metadata.get("h2", "General")
            return f"[{h2} | {pid}] {PARENT_SECTIONS[pid]}"
    return "No matching chunk found."


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    raw_text = HANDBOOK_PATH.read_text(encoding="utf-8")

    # 1. RecursiveCharacterTextSplitter with boundary overlap
    rec_splitter = RecursiveCharacterTextSplitter(chunk_size=140, chunk_overlap=30)
    rec_chunks = rec_splitter.create_documents([raw_text])
    print("1) RECURSIVE CHARACTER SPLITTER:")
    print(f"   Chunks: {len(rec_chunks)} | First len: {len(rec_chunks[0].page_content)} chars")
    print(f"   Preview[0]: {rec_chunks[0].page_content.splitlines()[0]}\n")

    # 2. TokenTextSplitter using tiktoken cl100k_base
    tok_splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=36, chunk_overlap=8)
    tok_chunks = tok_splitter.split_text(raw_text)
    print("2) TOKEN TEXT SPLITTER (TIKTOKEN):")
    print(f"   Token-bounded chunks: {len(tok_chunks)} | Sample: {tok_chunks[0][:56]!r}\n")

    # 3. MarkdownHeaderTextSplitter + Small-to-Big parent-child chunking
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "h2")])
    parents = md_splitter.split_text(raw_text)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=105, chunk_overlap=20)
    for idx, parent in enumerate(parents, start=1):
        pid = f"sec-{idx}"
        parent.metadata["parent_id"] = pid
        PARENT_SECTIONS[pid] = parent.page_content
        CHILD_CHUNKS.extend(child_splitter.split_documents([parent]))
    print("3) MARKDOWN HEADER + SMALL-TO-BIG:")
    print(f"   Parent sections: {len(parents)} -> Child chunks: {len(CHILD_CHUNKS)}")
    print(f"   Child[0] meta: {CHILD_CHUNKS[0].metadata}\n")

    # 4. Agent querying child chunks and expanding to parent sections
    agent = create_agent(
        model=MODEL_ID,
        tools=[search_small_to_big],
        system_prompt="Use search_small_to_big to answer in one concise sentence.",
    )
    res = agent.invoke(
        {"messages": [{"role": "user", "content": "How does small-to-big chunking work at generation time?"}]}
    )
    print("4) AGENT OVER SMALL-TO-BIG CHUNKS:")
    print(f"   Reply: {res['messages'][-1].text}")


if __name__ == "__main__":
    main()
