"""Hybrid memory retrieval: FTS5 keyword match + local semantic similarity.

Assumptions are excluded by default — inferred content must not silently
drive answers as if it were verified fact.
"""

from __future__ import annotations

from nova.core import embeddings
from nova.core.memory import MemoryStore, sanitize_fts_query
from nova.db import Database

_FTS_WEIGHT = 0.6
_SEMANTIC_WEIGHT = 0.4


class Retriever:
    def __init__(self, db: Database, memory: MemoryStore) -> None:
        self.db = db
        self.memory = memory

    def relevant(
        self, query: str, *, limit: int = 6, include_assumptions: bool = False,
    ) -> list[dict]:
        """Memories ranked by hybrid keyword + semantic score, best first."""
        query = query.strip()
        if not query:
            return []
        if include_assumptions:
            candidates = self.db.query(
                "SELECT * FROM memories WHERE status = 'active' LIMIT 400"
            )
        else:
            candidates = self.db.query(
                "SELECT * FROM memories WHERE status = 'active' AND origin != 'assumption' "
                "LIMIT 400"
            )
        if not candidates:
            return []
        fts_hits = {
            row["id"]: rank
            for rank, row in enumerate(
                self.db.query(
                    "SELECT m.id FROM memories_fts f JOIN memories m ON m.id = f.rowid "
                    "WHERE memories_fts MATCH ? AND m.status = 'active' "
                    "ORDER BY rank LIMIT 40",
                    (sanitize_fts_query(query),),
                )
            )
        }
        query_vec = embeddings.embed(query)
        scored: list[tuple[float, dict]] = []
        for row in candidates:
            semantic = embeddings.cosine(query_vec, embeddings.embed(row["content"]))
            keyword = 1.0 / (1.0 + fts_hits[row["id"]]) if row["id"] in fts_hits else 0.0
            score = _FTS_WEIGHT * keyword + _SEMANTIC_WEIGHT * semantic
            if score > 0.05:
                scored.append((score, row))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        results = []
        for score, row in scored[:limit]:
            item = dict(row)
            item["relevance"] = round(score, 4)
            results.append(item)
        return results
