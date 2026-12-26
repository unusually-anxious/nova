"""Hybrid memory retrieval: FTS5 keyword match + local semantic similarity.

Assumptions are excluded by default — inferred content must not silently
drive answers as if it were verified fact.

Candidates are the union of three bounded sets, so a relevant memory is
findable no matter how large the store grows (the old code scanned only
the oldest 400 rows):

- FTS5 top-50 for an OR/prefix query built from the query terms (the old
  implicit-AND query matched almost no natural-language question),
- the 200 most recent active memories,
- the 200 most important active memories.

Ranking blends IDF-weighted keyword overlap, semantic (hashed n-gram)
similarity, importance and recency. A memory must show an actual relevance
signal — meaningful keyword overlap or a semantic score above a floor —
before importance/recency can boost it, so irrelevant filler is not
injected into prompts just for being new or important.
"""

from __future__ import annotations

import datetime as _dt
import math
import re

from nova.core import embeddings
from nova.core.memory import MemoryStore
from nova.db import Database

_FTS_CANDIDATES = 50
_RECENT_CANDIDATES = 200
_IMPORTANT_CANDIDATES = 200
_MAX_QUERY_TERMS = 20

_KEYWORD_WEIGHT = 0.50
_SEMANTIC_WEIGHT = 0.35
_IMPORTANCE_WEIGHT = 0.075
_RECENCY_WEIGHT = 0.075

# Eligibility gates: at least one real relevance signal, and a combined
# score that irrelevant filler (near-zero keyword/semantic) cannot reach
# on importance + recency alone (max 0.15, and only counted past the gate).
_SEMANTIC_FLOOR = 0.12
_KEYWORD_FLOOR = 0.25
_SCORE_THRESHOLD = 0.14

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for",
    "with", "about", "to", "from", "in", "on", "is", "are", "was", "were",
    "be", "been", "do", "does", "did", "have", "has", "had", "what",
    "when", "where", "who", "whom", "which", "why", "how", "i", "me",
    "my", "we", "our", "you", "your", "he", "she", "it", "they", "them",
    "this", "that", "these", "those", "am", "as", "so", "than", "then",
    "there", "here", "can", "could", "would", "should", "will", "just",
})

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def query_terms(query: str) -> list[str]:
    """Meaningful query terms, deduplicated, order-preserving."""
    seen: dict[str, None] = {}
    for word in _words(query):
        if word not in _STOPWORDS:
            seen.setdefault(word, None)
    terms = list(seen)
    if not terms:  # query was all stopwords; fall back to raw words
        terms = list(dict.fromkeys(_words(query)))
    return terms[:_MAX_QUERY_TERMS]


def or_fts_query(terms: list[str]) -> str:
    """Sanitized OR/prefix FTS5 query: each term quoted, prefix-matched.

    Terms come from `_words`, so they contain no quotes or FTS operators;
    quoting keeps that guarantee even if the tokenizer changes.
    """
    if not terms:
        return '""'
    return " OR ".join(f'"{term}"*' for term in terms)


def _term_matches(term: str, content_words: set[str]) -> bool:
    if term in content_words:
        return True
    if len(term) >= 4:
        # Prefix/stem-ish match: hiking~hikes share via FTS prefix on the
        # shorter form; here allow either direction for longer terms.
        return any(
            word.startswith(term) or term.startswith(word)
            for word in content_words
            if len(word) >= 4
        )
    return False


def _recency(created_at: object, now: _dt.datetime) -> float:
    if not isinstance(created_at, str):
        return 0.0
    try:
        parsed = _dt.datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    age_days = max(0.0, (now - parsed.astimezone(_dt.timezone.utc)).total_seconds() / 86400.0)
    return 1.0 / (1.0 + age_days / 30.0)


def _importance(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    return min(1.0, max(0.0, number))


class Retriever:
    def __init__(self, db: Database, memory: MemoryStore) -> None:
        self.db = db
        self.memory = memory

    def _candidates(
        self, terms: list[str], include_assumptions: bool,
    ) -> dict[int, dict]:
        origin_clause = "" if include_assumptions else "AND origin != 'assumption' "
        by_id: dict[int, dict] = {}

        def add(rows: list[dict]) -> None:
            for row in rows:
                by_id.setdefault(row["id"], row)

        if terms:
            add(self.db.query(
                "SELECT m.* FROM memories_fts f JOIN memories m ON m.id = f.rowid "
                "WHERE memories_fts MATCH ? AND m.status = 'active' "
                + ("" if include_assumptions else "AND m.origin != 'assumption' ")
                + "ORDER BY rank, m.id DESC LIMIT ?",
                (or_fts_query(terms), _FTS_CANDIDATES),
            ))
        add(self.db.query(
            "SELECT * FROM memories WHERE status = 'active' "
            + origin_clause
            + "ORDER BY id DESC LIMIT ?",
            (_RECENT_CANDIDATES,),
        ))
        add(self.db.query(
            "SELECT * FROM memories WHERE status = 'active' "
            + origin_clause
            + "ORDER BY importance DESC, id DESC LIMIT ?",
            (_IMPORTANT_CANDIDATES,),
        ))
        return by_id

    def relevant(
        self, query: str, *, limit: int = 6, include_assumptions: bool = False,
    ) -> list[dict]:
        """Memories ranked by hybrid keyword + semantic score, best first."""
        if not isinstance(query, str) or not query.strip():
            return []
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        limit = min(limit, 100)
        terms = query_terms(query)
        candidates = self._candidates(terms, include_assumptions)
        if not candidates:
            return []

        # IDF over the candidate set: a query term present in half the
        # candidates carries far less signal than a rare exact term.
        content_words: dict[int, set[str]] = {
            row_id: set(_words(str(row.get("content") or "")))
            for row_id, row in candidates.items()
        }
        total = len(candidates)
        idf: dict[str, float] = {}
        for term in terms:
            df = sum(
                1 for words in content_words.values() if _term_matches(term, words)
            )
            idf[term] = math.log(1.0 + (total + 1.0) / (df + 1.0))
        idf_total = sum(idf.values())

        query_vec = embeddings.embed(query)
        now = _dt.datetime.now(_dt.timezone.utc)
        scored: list[tuple[float, dict]] = []
        for row_id, row in candidates.items():
            words = content_words[row_id]
            keyword = (
                sum(idf[t] for t in terms if _term_matches(t, words)) / idf_total
                if idf_total > 0 else 0.0
            )
            semantic = max(
                0.0,
                embeddings.cosine(
                    query_vec, embeddings.embed(str(row.get("content") or ""))
                ),
            )
            if keyword < _KEYWORD_FLOOR and semantic < _SEMANTIC_FLOOR:
                continue
            score = (
                _KEYWORD_WEIGHT * keyword
                + _SEMANTIC_WEIGHT * semantic
                + _IMPORTANCE_WEIGHT * _importance(row.get("importance"))
                + _RECENCY_WEIGHT * _recency(row.get("created_at"), now)
            )
            if score >= _SCORE_THRESHOLD:
                scored.append((score, row))
        scored.sort(key=lambda pair: (-pair[0], -pair[1]["id"]))
        results = []
        for score, row in scored[:limit]:
            item = dict(row)
            item["relevance"] = round(score, 4)
            results.append(item)
        return results
