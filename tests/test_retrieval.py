from __future__ import annotations

import pytest

from nova.core import embeddings
from nova.core.memory import MemoryStore
from nova.core.retrieval import Retriever
from nova.db import Database


def test_embedding_deterministic_and_normalized():
    a = embeddings.embed("walking trails outdoors")
    b = embeddings.embed("walking trails outdoors")
    assert a == b
    assert embeddings.cosine(a, a) == pytest.approx(1.0)



def test_cosine_similarity_semantics():
    v1 = embeddings.embed("The quick brown fox")
    v2 = embeddings.embed("a quick brown fox jumps")
    v3 = embeddings.embed("quarterly revenue spreadsheet")
    assert embeddings.cosine(v1, v2) > embeddings.cosine(v1, v3)
    assert embeddings.cosine(v1, [0.0] * 512) == 0.0


def test_hybrid_retrieval_zero_word_overlap():
    db = Database()
    memory = MemoryStore(db)
    memory.add("semantic", "user_fact", "user enjoys hiking on weekends", 0.8)
    memory.add("semantic", "user_fact", "quarterly budget review meeting notes", 0.6)
    retriever = Retriever(db, memory)
    # No shared whole word with the memory (FTS5 does not stem): only the
    # local subword-embedding path can rank the hiking memory first.
    hits = retriever.relevant("hikes outdoors on trails")
    assert hits, "semantic match must be retrievable"
    assert "hiking" in hits[0]["content"]
    assert hits[0]["relevance"] > 0


def test_keyword_match_boosts_rank():
    db = Database()
    memory = MemoryStore(db)
    memory.add("fact", "user_fact", "severe peanut allergy", 0.9)
    memory.add("fact", "user_fact", "loves peanut butter snacks", 0.5)
    retriever = Retriever(db, memory)
    hits = retriever.relevant("peanut allergy")
    assert hits[0]["content"] == "severe peanut allergy"


def test_assumptions_excluded_by_default():
    db = Database()
    memory = MemoryStore(db)
    db.execute(
        "INSERT INTO conversations(id, created_at) VALUES('c1', '2026-01-01')"
    )
    cursor = db.execute(
        "INSERT INTO messages(conversation_id, role, content, created_at) "
        "VALUES('c1', 'user', 'I might try hiking', '2026-01-01')"
    )
    memory.add(
        "semantic", "assumption", "user may enjoy hiking", 0.3,
        evidence=f"msg:{cursor.lastrowid}",
    )
    memory.add("fact", "user_fact", "user enjoys walking trails", 0.8)
    retriever = Retriever(db, memory)
    hits = retriever.relevant("hiking outdoors", limit=5)
    assert all(h["origin"] != "assumption" for h in hits)
    with_opt = retriever.relevant("hiking outdoors", limit=5, include_assumptions=True)
    assert any(h["origin"] == "assumption" for h in with_opt)


def test_empty_query_returns_empty():
    db = Database()
    retriever = Retriever(db, MemoryStore(db))
    assert retriever.relevant("") == []
    assert retriever.relevant("   ") == []
