import hashlib
from functools import lru_cache
from pathlib import Path

from langchain.embeddings import init_embeddings
from langchain_chroma import Chroma
from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.settings import settings

POLICY_DIR = Path("data/policies")
CHROMA_DIR = "chroma_db"
TOP_K = 4   # sections returned per search


def load_chunks() -> list:
    splitter = MarkdownHeaderTextSplitter([("#", "policy"), ("##", "section")])
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
            chunk.metadata["source"] = path.name
            chunks.append(chunk)
    return chunks


def collection_name() -> str:
    """A name that changes with the policies or the embedding model, so old vectors are never searched."""
    text = settings.embedding_model + "".join(f"{c.metadata}{c.page_content}" for c in load_chunks())
    return "policies-" + hashlib.sha256(text.encode()).hexdigest()[:12]


@lru_cache
def get_store() -> Chroma:
    store = Chroma(
        collection_name=collection_name(),
        embedding_function=init_embeddings(settings.embedding_model),
        persist_directory=CHROMA_DIR,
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


def search(query: str) -> list:
    """The policy sections closest to the query, best first, without the weak matches.
    EMBEDDING_MODEL=none skips embeddings and returns every section: fine while the policies are small."""
    if settings.embedding_model == "none":
        return load_chunks()
    results = get_store().similarity_search_with_relevance_scores(query, k=TOP_K)
    return [doc for doc, score in results if score >= settings.min_relevance]


def reindex() -> None:
    store = get_store()
    store.reset_collection()
    index(store)


if __name__ == "__main__":
    reindex()
