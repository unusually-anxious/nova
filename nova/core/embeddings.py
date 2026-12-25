"""Local embedding fallback: hashed n-gram vectors.

The AMD provider exposes no embeddings endpoint (Phase 0 finding), so
similarity uses deterministic hashed char-trigram + word-unigram vectors.
Pure stdlib; no numpy dependency.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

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
    if not isinstance(text, str):
        raise ValueError("embed() requires a string")
    vec = [0.0] * _DIM
    for token in _tokens(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "little") % _DIM
        sign = 1.0 if digest[7] % 2 == 0 else -1.0
        vec[index] += sign
    return vec


def _validated(vec: Sequence[float], name: str) -> list[float]:
    if isinstance(vec, (str, bytes)):
        raise ValueError(f"cosine() argument {name} must be a numeric sequence")
    try:
        values = list(vec)
    except TypeError as exc:
        raise ValueError(f"cosine() argument {name} must be a numeric sequence") from exc
    out: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"cosine() argument {name} contains a non-numeric value")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"cosine() argument {name} contains inf/NaN")
        out.append(number)
    return out


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; mismatched dimensions are an error, never truncated."""
    va = _validated(a, "a")
    vb = _validated(b, "b")
    if len(va) != len(vb):
        raise ValueError(
            f"cosine() dimension mismatch: {len(va)} != {len(vb)}"
        )
    if not va:
        return 0.0
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(x * x for x in vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    # Clamp floating-point overshoot.
    return min(1.0, max(-1.0, dot / (na * nb)))
