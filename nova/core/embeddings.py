"""Local embedding fallback: hashed n-gram vectors.

The AMD provider exposes no embeddings endpoint (Phase 0 finding), so
similarity uses deterministic hashed char-trigram + word-unigram vectors.
Pure stdlib; no numpy dependency.
"""

from __future__ import annotations

import hashlib
import math

_DIM = 512


def _tokens(text: str) -> list[str]:
    words = "".join(c.lower() if c.isalnum() else " " for c in text).split()
    grams: list[str] = []
    for word in words:
        if len(word) <= 3:
            grams.append(word)
        else:
            grams.extend(word[i:i + 3] for i in range(len(word) - 2))
    grams.extend(words)
    return grams


def embed(text: str) -> list[float]:
    vec = [0.0] * _DIM
    for token in _tokens(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "little") % _DIM
        sign = 1.0 if digest[7] % 2 == 0 else -1.0
        vec[index] += sign
    return vec


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
