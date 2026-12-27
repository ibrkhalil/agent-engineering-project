import re

import pytest
from langchain_core.embeddings import Embeddings

from app import knowledge
from app.tools import search_policies

WORDS = ["roaming", "gulf", "europe", "downgrade", "fee", "credit", "outage", "dispute", "bills"]


class WordEmbeddings(Embeddings):
    """Counts known words, so tests need no model. The last number avoids an all-zero vector."""

    def embed_query(self, text):
        words = re.findall(r"\w+", text.lower())
        return [float(words.count(w)) for w in WORDS] + [0.01]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(knowledge, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(knowledge, "init_embeddings", lambda model: WordEmbeddings())
    monkeypatch.setattr(knowledge.settings, "min_relevance", 0.3)
    monkeypatch.setattr(knowledge.settings, "embedding_model", "word-counts")   # not "none" from .env
    knowledge.get_store.cache_clear()
    yield
    knowledge.get_store.cache_clear()


def test_every_policy_section_is_stored():
    assert len(knowledge.get_store().get()["ids"]) == len(knowledge.load_chunks()) == 9


def test_search_returns_the_closest_section_first():
    top = knowledge.search("roaming gulf europe")[0]

    assert (top.metadata["source"], top.metadata["section"]) == ("roaming.md", "Prices")


def test_tool_returns_only_matching_sections():
    result = search_policies.invoke({"query": "dispute"})

    assert "[billing.md] Disputes" in result
    assert "roaming.md" not in result


def test_weak_matches_are_dropped(monkeypatch):
    monkeypatch.setattr(knowledge.settings, "min_relevance", 1.1)

    assert search_policies.invoke({"query": "roaming"}) == "No matching policy found."


def test_edited_policy_is_reindexed(tmp_path, monkeypatch):
    policy = tmp_path / "roaming.md"
    monkeypatch.setattr(knowledge, "POLICY_DIR", tmp_path)
    policy.write_text("# Roaming\n\n## Prices\nroaming costs 400", encoding="utf-8")
    assert "400" in search_policies.invoke({"query": "roaming"})

    policy.write_text("# Roaming\n\n## Prices\nroaming costs 999", encoding="utf-8")
    knowledge.get_store.cache_clear()   # what a restart does

    result = search_policies.invoke({"query": "roaming"})
    assert "999" in result and "400" not in result
