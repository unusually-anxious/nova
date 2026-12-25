"""Evidence ledger + basic failure tracking (v1.2 Phase 1).

Blueprint 9.0: basic failure tracking and evidence-linked debugging
records ship alongside the initial coding engine -- capture cannot be
reconstructed retroactively.  Blueprint 12.1: never invent results; a
number without a recorded run does not exist.  This module is the
record: an append-only, hash-chained JSONL ledger (tamper-evident, not
tamper-proof -- anyone with write access can rewrite the whole file,
but any edit/insert/delete/reorder breaks the chain and is detected by
``verify_chain``), plus the minimal FailureRecord/FailureStore.

Migration note (Phase 5 postmortem, blueprint 9.0/9.1): records here are
versioned (``schema_version``); the full Phase 5 postmortem schema is a
superset.  Migration backfills ``recognition_signature`` from tags,
``root_cause`` from diagnosis (hypothesis-class until a proving fix
exists) and provenance from job/operation links, with a tested,
interruption-safe migration and no data loss.  Early records that lack
evidence links remain hypothesis-class forever; they are never silently
upgraded.  ``FailureRecord`` already carries the 9.1 field names so the
migration is additive.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64
DEFAULT_EXCERPT_CAP = 2000

PathLike = Union[str, Path]


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


# --------------------------------------------------------------------------
# Secret redaction
# --------------------------------------------------------------------------

_SECRET_PATTERNS = (
    # Authorization: Bearer <token> / Basic <token>
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"),
     r"\1 [REDACTED]"),
    # key=value / key: value for secret-ish names (quoted or bare)
    (re.compile(
        r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
        r"secret|password|passwd|private[_-]?key|client[_-]?secret|"
        r"authorization)\b(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"),
     r"\1\2[REDACTED]"),
    # Well-known token shapes
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[REDACTED]"),          # OpenAI-style
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{8,}"), "[REDACTED]"),     # GitHub
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{8,}"), "[REDACTED]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),            # AWS access key id
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}"), "[REDACTED]"),   # Slack
    (re.compile(r"\bAIza[0-9A-Za-z_-]{8,}"), "[REDACTED]"),         # Google API key
    # JWTs
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}"),
     "[REDACTED]"),
    # PEM blocks
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
                re.DOTALL), "[REDACTED]"),
)


def redact_secrets(text: Any) -> str:
    """Best-effort secret redaction for excerpts.  Defence in depth only:
    callers must still avoid putting secrets in evidence at all."""
    if text is None:
        return ""
    out = str(text)
    for pattern, replacement in _SECRET_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def cap_excerpt(text: Any, cap: int = DEFAULT_EXCERPT_CAP) -> str:
    """Redact, then cap length (marker appended when truncated)."""
    out = redact_secrets(text)
    if cap is not None and len(out) > cap:
        return out[:cap] + f"...[truncated {len(out) - cap} chars]"
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_ref(path: PathLike, kind: str = "file") -> dict:
    """Build an artifact dict {kind, path, sha256, bytes} for a real file."""
    p = Path(path)
    data = p.read_bytes()
    return {"kind": kind, "path": str(p), "sha256": sha256_bytes(data),
            "bytes": len(data)}


# --------------------------------------------------------------------------
# Evidence ledger (append-only JSONL, hash-chained)
# --------------------------------------------------------------------------

class LedgerError(RuntimeError):
    pass


@dataclass
class ChainVerification:
    ok: bool
    entries: int
    errors: list = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


def _entry_hash(entry_without_hash: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(entry_without_hash).encode("utf-8")).hexdigest()


class EvidenceLedger:
    """Append-only JSONL ledger with a SHA-256 hash chain.

    Each entry carries ``prev_hash`` (the previous entry's hash, or
    GENESIS_HASH) and ``entry_hash`` over the canonical JSON of every
    other field.  Entries are never edited or deleted by this class;
    corrections are new entries referencing the old id.
    """

    def __init__(self, path: PathLike, *, excerpt_cap: int = DEFAULT_EXCERPT_CAP) -> None:
        self.path = Path(path)
        self.excerpt_cap = excerpt_cap
        self._lock = threading.Lock()
        self._last_hash: Optional[str] = None
        self._count: Optional[int] = None

    # -- internals ---------------------------------------------------------
    def _ensure_parent(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_entries(self) -> list:
        if not self.path.exists():
            return []
        entries = []
        with open(self.path, "r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except ValueError as exc:
                    raise LedgerError(
                        f"{self.path}:{lineno}: invalid JSON: {exc}") from exc
        return entries

    def _tail(self) -> tuple:
        """(last_hash, count), cached after first read; record() updates it.

        A fresh instance re-reads the file, so appending from a second
        process/instance continues the chain correctly as long as writes
        are not concurrent.  (Single-writer is the Phase 1 contract.)
        """
        if self._last_hash is None:
            entries = self._read_entries()
            self._count = len(entries)
            self._last_hash = entries[-1]["entry_hash"] if entries else GENESIS_HASH
        return self._last_hash, self._count

    # -- public API ----------------------------------------------------------
    def record(self, claim: str, *,
               artifacts: Optional[Sequence[Mapping[str, Any]]] = None,
               commands: Optional[Sequence[Any]] = None,
               outputs_excerpt: Any = None,
               cost: Any = None,
               actor: str = "agent",
               job_id: Optional[str] = None,
               kind: str = "claim",
               extra: Optional[Mapping[str, Any]] = None) -> str:
        """Append one evidence entry; returns the entry id.

        ``artifacts``: dicts like {kind, path|ref, sha256, bytes} (see
        artifact_ref).  ``commands``: strings or argv lists, redacted.
        ``outputs_excerpt``: redacted and capped.  ``cost``: number or
        dict (e.g. {amount, currency, tokens_in, tokens_out}).
        """
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("claim must be a non-empty string")
        clean_artifacts = []
        for artifact in artifacts or []:
            if not isinstance(artifact, Mapping):
                raise TypeError("each artifact must be a mapping")
            item = dict(artifact)
            item.setdefault("kind", "file")
            if "path" not in item and "ref" not in item:
                raise ValueError("artifact needs a 'path' or 'ref'")
            clean_artifacts.append(item)
        clean_commands = []
        for command in commands or []:
            if isinstance(command, (list, tuple)):
                clean_commands.append([redact_secrets(str(part)) for part in command])
            else:
                clean_commands.append(redact_secrets(command))
        with self._lock:
            prev_hash, count = self._tail()
            entry = {
                "schema_version": SCHEMA_VERSION,
                "id": uuid.uuid4().hex,
                "seq": count,
                "timestamp": _now(),
                "kind": kind,
                "claim": redact_secrets(claim),
                "artifacts": clean_artifacts,
                "commands": clean_commands,
                "outputs_excerpt": cap_excerpt(outputs_excerpt, self.excerpt_cap),
                "cost": cost,
                "actor": actor,
                "job_id": job_id,
                "extra": dict(extra or {}),
                "prev_hash": prev_hash,
            }
            entry["entry_hash"] = _entry_hash(entry)
            self._ensure_parent()
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(_canonical(entry) + "\n")
                handle.flush()
            self._last_hash = entry["entry_hash"]
            self._count = count + 1
            return entry["id"]

    def entries(self) -> list:
        return self._read_entries()

    def verify_chain(self) -> ChainVerification:
        """Recompute the whole chain.  Detects edits, inserts, deletes,
        reordering and truncation of interior entries.  (Truncating the
        tail is only detectable against an externally recorded head hash;
        record the head hash in Core audit if that matters.)"""
        errors: list = []
        try:
            entries = self._read_entries()
        except LedgerError as exc:
            return ChainVerification(ok=False, entries=0, errors=[str(exc)])
        prev_hash = GENESIS_HASH
        seen_ids = set()
        for index, entry in enumerate(entries):
            label = f"entry {index} (id={entry.get('id')!r})"
            if entry.get("seq") != index:
                errors.append(f"{label}: seq {entry.get('seq')!r} != {index}")
            if entry.get("prev_hash") != prev_hash:
                errors.append(f"{label}: prev_hash does not match previous entry_hash")
            stored = entry.get("entry_hash")
            recomputed = _entry_hash(
                {k: v for k, v in entry.items() if k != "entry_hash"})
            if stored != recomputed:
                errors.append(f"{label}: entry_hash mismatch (tampered or corrupt)")
            if entry.get("id") in seen_ids:
                errors.append(f"{label}: duplicate id")
            seen_ids.add(entry.get("id"))
            prev_hash = stored or prev_hash
        return ChainVerification(ok=not errors, entries=len(entries), errors=errors)


# --------------------------------------------------------------------------
# Basic failure tracking (blueprint 9.0 -> 9.1 postmortem superset)
# --------------------------------------------------------------------------

FAILURE_STATUSES = ("hypothesis", "verified", "unresolved", "quarantined")


@dataclass
class FailureRecord:
    """One failed attempt / debugging record.

    Evidence discipline (blueprint 9.1): ``root_cause`` and ``fix`` are
    claims and require ``evidence_refs`` (ledger entry ids / artifact
    refs).  Without evidence the record stays ``hypothesis`` -- it is
    never presented as fact and never silently upgraded.  Records whose
    claims contradict existing evidence, or that fail validation, are
    ``quarantined`` (stored, not retrievable as lessons).
    """
    attempt: str
    context: str = ""
    failure_evidence: str = ""
    root_cause: str = ""
    fix: str = ""
    recognition_signature: str = ""
    applicability_limits: str = ""
    provenance: str = ""
    evidence_refs: list = field(default_factory=list)
    status: str = "hypothesis"          # hypothesis|verified|unresolved|quarantined
    job_id: Optional[str] = None
    phase: str = ""
    tags: list = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=_now)
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> list:
        """Return a list of validation problems (empty == valid).

        Also normalises status: a root_cause/fix claim without evidence
        refs is downgraded to ``hypothesis`` (labelled, not rejected --
        capture first, upgrade only with evidence).
        """
        problems: list = []
        if not isinstance(self.attempt, str) or not self.attempt.strip():
            problems.append("attempt is required")
        if self.status not in FAILURE_STATUSES:
            problems.append(f"invalid status {self.status!r}")
        if not isinstance(self.evidence_refs, list) or \
                any(not isinstance(r, str) or not r for r in self.evidence_refs):
            problems.append("evidence_refs must be a list of non-empty strings")
        claims = [name for name in ("root_cause", "fix")
                  if isinstance(getattr(self, name), str)
                  and getattr(self, name).strip()]
        if claims and not self.evidence_refs:
            if self.status == "verified":
                problems.append(
                    f"{'/'.join(claims)} claimed as verified without evidence_refs")
                self.status = "hypothesis"
            elif self.status not in ("quarantined",):
                # Hypothesis/unresolved is the honest label until evidence lands.
                self.status = "hypothesis" if self.status != "unresolved" else self.status
        if self.status == "verified" and not self.evidence_refs:
            problems.append("verified status requires evidence_refs")
            self.status = "hypothesis"
        return problems

    @property
    def is_retrievable(self) -> bool:
        """Quarantined records are stored but never served as lessons."""
        return self.status != "quarantined"

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("attempt", "context", "failure_evidence", "root_cause",
                    "fix", "recognition_signature", "applicability_limits",
                    "provenance"):
            data[key] = cap_excerpt(data[key])
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FailureRecord":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


class FailureStore:
    """Append-only JSONL store for FailureRecords (same retention/export
    discipline as the ledger: no silent pruning)."""

    def __init__(self, path: PathLike) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: FailureRecord, *,
               quarantine_on_problems: bool = True) -> FailureRecord:
        """Validate and append.  Invalid records are quarantined (still
        captured -- capture cannot be reconstructed later) unless
        ``quarantine_on_problems`` is False, in which case ValueError."""
        problems = record.validate()
        if problems:
            if not quarantine_on_problems:
                raise ValueError("; ".join(problems))
            record.status = "quarantined"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(_canonical(record.to_dict()) + "\n")
                handle.flush()
        return record

    def all(self, *, include_quarantined: bool = False) -> list:
        if not self.path.exists():
            return []
        records = []
        with open(self.path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = FailureRecord.from_dict(json.loads(line))
                if include_quarantined or record.is_retrievable:
                    records.append(record)
        return records

    def search(self, query: Union[str, Iterable[str]], *,
               include_quarantined: bool = False) -> list:
        """Keyword search over recognition_signature/tags/attempt/context.

        All keywords must match (case-insensitive substring).  Quarantined
        records are excluded unless explicitly requested.
        """
        if isinstance(query, str):
            keywords = [k for k in re.split(r"\s+", query.strip()) if k]
        else:
            keywords = [str(k) for k in query if str(k).strip()]
        if not keywords:
            return []
        lowered = [k.lower() for k in keywords]
        hits = []
        for record in self.all(include_quarantined=include_quarantined):
            haystack = " ".join([
                record.recognition_signature, " ".join(record.tags),
                record.attempt, record.context, record.root_cause,
            ]).lower()
            if all(k in haystack for k in lowered):
                hits.append(record)
        return hits


__all__ = [
    "SCHEMA_VERSION", "GENESIS_HASH", "DEFAULT_EXCERPT_CAP",
    "redact_secrets", "cap_excerpt", "sha256_bytes", "sha256_file",
    "artifact_ref", "LedgerError", "ChainVerification", "EvidenceLedger",
    "FAILURE_STATUSES", "FailureRecord", "FailureStore",
]
