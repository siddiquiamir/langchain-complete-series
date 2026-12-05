import json
from collections.abc import Iterator
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader, DirectoryLoader, TextLoader
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — loader & agent harness stay identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

model = init_chat_model(MODEL_ID, max_tokens=200, timeout=30, max_retries=3)
DOCS_DIR = Path(__file__).resolve().parent / "docs"
LOADED_DOCS: list[Document] = []


class JsonCatalogLoader(BaseLoader):
    """Custom streaming loader that yields one Document per JSON catalog entry."""

    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path

    def lazy_load(self) -> Iterator[Document]:
        items = json.loads(self.file_path.read_text(encoding="utf-8"))
        for item in items:
            yield Document(
                page_content=f"{item['topic']}: {item['summary']}",
                metadata={"source": self.file_path.name, "id": item["id"], "tag": item["tag"]},
            )


@tool
def search_loaded_docs(keyword: str) -> str:
    """Search across all loaded Document objects and return content with metadata."""
    q = keyword.lower()
    hits = [d for d in LOADED_DOCS if q in d.page_content.lower() or q in str(d.metadata).lower()]
    if not hits:
        return "No matching documents found."
    return "\n".join(f"[{d.metadata.get('loader', 'doc')}] {d.page_content} | meta={d.metadata}" for d in hits[:4])


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")

    # 1. TextLoader & DirectoryLoader for Markdown files
    single = TextLoader(str(DOCS_DIR / "overview.md"), encoding="utf-8").load()
    dir_loader = DirectoryLoader(
        str(DOCS_DIR), glob="*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    )
    md_docs = dir_loader.load()
    for d in md_docs:
        d.metadata["loader"] = "DirectoryLoader"
    print("1) TEXT & DIRECTORY LOADERS:")
    print(f"   Single file chars: {len(single[0].page_content)} | Directory MD count: {len(md_docs)}")
    print(f"   Sample metadata: {{'source': {Path(md_docs[0].metadata['source']).name!r}}}\n")

    # 2. CSVLoader with source_column and metadata_columns
    csv_loader = CSVLoader(
        file_path=str(DOCS_DIR / "models.csv"),
        source_column="model_id",
        metadata_columns=["provider", "tier"],
        encoding="utf-8",
    )
    csv_docs = csv_loader.load()
    for d in csv_docs:
        d.metadata["loader"] = "CSVLoader"
    print("2) CSV LOADER WITH METADATA COLUMNS:")
    print(f"   Rows loaded: {len(csv_docs)} | First meta: {csv_docs[0].metadata}\n")

    # 3. Custom BaseLoader with streaming lazy_load()
    json_docs = list(JsonCatalogLoader(DOCS_DIR / "catalog.json").lazy_load())
    for d in json_docs:
        d.metadata["loader"] = "JsonCatalogLoader"
    print("3) CUSTOM BASELOADER (LAZY_LOAD):")
    print(f"   Streamed docs: {len(json_docs)} | First: {json_docs[0].page_content}\n")

    # 4. Query metadata-tagged Documents via create_agent
    LOADED_DOCS.extend(md_docs + csv_docs + json_docs)
    agent = create_agent(
        model=MODEL_ID,
        tools=[search_loaded_docs],
        system_prompt="Use search_loaded_docs to answer in one concise sentence citing the loader.",
    )
    res = agent.invoke(
        {"messages": [{"role": "user", "content": "Which model is on the free tier and what does lazy_load do?"}]}
    )
    print("4) AGENT OVER LOADED DOCUMENTS:")
    print(f"   Total indexed docs: {len(LOADED_DOCS)}")
    print(f"   Reply: {res['messages'][-1].text}")


if __name__ == "__main__":
    main()
