from functools import lru_cache
from pathlib import Path

from langchain.embeddings import init_embeddings
from langchain_chroma import Chroma
from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.settings import settings

POLICY_DIR = Path("data/policies")


def load_chunks() -> list:
    splitter = MarkdownHeaderTextSplitter([("#", "policy"), ("##", "section")])
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
            chunk.metadata["source"] = path.name
            chunks.append(chunk)
    return chunks


@lru_cache
def get_store() -> Chroma:
    store = Chroma(
        collection_name="policies",
        embedding_function=init_embeddings(settings.embedding_model),
        persist_directory="chroma_db",
        collection_metadata={"hnsw:space": "cosine"},
    )
    if not store.get(limit=1)["ids"]:
        index(store)
    return store


def index(store: Chroma) -> None:
    chunks = load_chunks()
    ids = [f"{c.metadata['source']}#{i}" for i, c in enumerate(chunks)]
    store.add_documents(chunks, ids=ids)
    print(f"Indexed {len(chunks)} chunks")


def reindex() -> None:
    store = get_store()
    store.reset_collection()
    index(store)


if __name__ == "__main__":
    reindex()
