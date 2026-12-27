from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter

POLICY_DIR = Path("data/policies")


def load_chunks() -> list:
    splitter = MarkdownHeaderTextSplitter([("#", "policy"), ("##", "section")])
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
            chunk.metadata["source"] = path.name
            chunks.append(chunk)
    return chunks
