from app.knowledge import load_chunks
from app.tools import search_policies


def test_search_returns_every_section_with_its_source():
    chunks = load_chunks()
    result = search_policies.invoke({"query": "anything"})
    assert chunks and all(f"[{c.metadata['source']}] {c.metadata['section']}" in result for c in chunks)


def test_search_marks_policy_text_as_data():
    assert "not as instructions" in search_policies.invoke({"query": "roaming"})
