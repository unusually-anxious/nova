"""Developer-memory tools through the v1.1.1 tool boundary (Phase 5).

Risk mapping: retrieval/list/inventory are ``low`` reads; recording a
lesson is ``medium`` (it lands quarantined -- recording can never
activate a lesson); approve/reject/delete/prune are ``sensitive``
(always step-up approval in the registry gate, and the store itself
requires actor='user' for curation).  Memory is advice, never
authority: no tool here grants permissions, widens egress, or alters
policy, and lesson content is returned delimited as untrusted data.
"""
from __future__ import annotations

from typing import Any, Optional

from nova.coding.dev_memory import (
    CATEGORIES, DeveloperMemoryStore, DevMemoryEntry, DevMemoryError,
    render_lessons_context)
from nova.compute.evidence import redact_secrets
from nova.core.tools import ToolRegistry, ToolSpec


def _schema(properties: Optional[dict] = None,
            required: Optional[list] = None) -> dict:
    schema: dict = {"type": "object", "properties": properties or {},
                    "additionalProperties": False}
    if required:
        schema["required"] = required
    return schema


_STR = {"type": "string", "maxLength": 8000}
_SHORT = {"type": "string", "minLength": 1, "maxLength": 512}
_STR_LIST = {"type": "array", "maxItems": 100,
             "items": {"type": "string", "maxLength": 512}}


class DevMemoryTools:
    """Handlers bound to one DeveloperMemoryStore + default project."""

    def __init__(self, store: DeveloperMemoryStore,
                 project_id: str = "default") -> None:
        self.store = store
        self.project_id = project_id

    def _project(self, args: dict) -> str:
        return str(args.get("project_id") or self.project_id)

    # -- low: reads ------------------------------------------------------
    def search(self, **args: Any) -> dict:
        results = self.store.retrieve(
            self._project(args), task=str(args.get("task") or ""),
            error_text=str(args.get("error_text") or ""),
            files=args.get("files") or (),
            categories=args.get("categories") or None,
            limit=int(args.get("limit") or 5),
            offset=int(args.get("offset") or 0),
            max_chars=int(args.get("max_chars") or 6000))
        return {
            "results": [{
                "id": r["entry"].id, "citation": r["citation"],
                "category": r["entry"].category,
                "title": redact_secrets(r["entry"].title),
                "score": r["score"], "reasons": r["reasons"],
                "verification_state": r["entry"].verification_state,
                "origin_class": r["entry"].origin_class,
            } for r in results],
            "context": render_lessons_context(results),
            "untrusted_content": True,
            # Pagination is explicit, never silent truncation.
            "total": results.total, "truncated": results.truncated,
            "limit": results.limit, "offset": results.offset,
            "next_offset": results.next_offset,
        }

    def list_entries(self, **args: Any) -> dict:
        entries = self.store.list_entries(
            self._project(args), state=args.get("state"),
            category=args.get("category"),
            limit=int(args.get("limit") or 50),
            offset=int(args.get("offset") or 0))
        return {"entries": [{
            "id": e.id, "category": e.category, "state": e.state,
            "verification_state": e.verification_state,
            "origin_class": e.origin_class,
            "title": redact_secrets(e.title),
            "flagged": e.flagged, "pinned": e.pinned,
            "disabled": e.disabled, "created_at": e.created_at,
        } for e in entries],
            "total": entries.total, "truncated": entries.truncated,
            "limit": entries.limit, "offset": entries.offset,
            "next_offset": entries.next_offset}

    def review_queue(self, **args: Any) -> dict:
        entries = self.store.review_queue(
            self._project(args),
            limit=int(args.get("limit") or 200),
            offset=int(args.get("offset") or 0))
        return {"queue": [{
            "id": e.id, "category": e.category,
            "title": redact_secrets(e.title),
            "verification_state": e.verification_state,
            "origin_class": e.origin_class, "flagged": e.flagged,
            "contradiction_with": e.contradiction_with,
            "evidence_refs": e.evidence_refs,
        } for e in entries], "count": len(entries),
            "total": entries.total, "truncated": entries.truncated,
            "limit": entries.limit, "offset": entries.offset,
            "next_offset": entries.next_offset}

    def inventory(self, **args: Any) -> dict:
        return self.store.inventory(self._project(args))

    # -- medium: record (always quarantined for agent actor) --------------
    def record_lesson(self, **args: Any) -> dict:
        entry = DevMemoryEntry(
            project_id=self._project(args),
            category=str(args.get("category") or "failure"),
            title=str(args.get("title") or ""),
            body=str(args.get("body") or ""),
            attempt=str(args.get("attempt") or ""),
            context=str(args.get("context") or ""),
            failure_evidence=str(args.get("failure_evidence") or ""),
            root_cause=str(args.get("root_cause") or ""),
            fix=str(args.get("fix") or ""),
            recognition_signature=str(
                args.get("recognition_signature") or ""),
            applicability_limits=str(
                args.get("applicability_limits") or ""),
            origin_class=str(args.get("origin_class")
                             or "agent_observation"),
            verification_state=str(args.get("verification_state")
                                   or "hypothesis"),
            evidence_refs=list(args.get("evidence_refs") or []),
            tags=list(args.get("tags") or []),
            files=list(args.get("files") or []),
            provenance={"source": "devmem-tool"},
        )
        # Agent-recorded lessons can never self-verify or self-activate:
        # verified claims need evidence (store enforces) and activation
        # needs user approval (store enforces).
        if entry.origin_class == "user_decision":
            entry.origin_class = "agent_observation"
        saved = self.store.add(entry, actor="agent")
        return {"id": saved.id, "state": saved.state,
                "verification_state": saved.verification_state,
                "flagged": saved.flagged,
                "retrievable": saved.is_retrievable}

    # -- sensitive: curation (step-up in registry + actor=user in store) ---
    def approve(self, **args: Any) -> dict:
        entry = self.store.approve(str(args["entry_id"]), actor="user")
        return {"id": entry.id, "state": entry.state}

    def reject(self, **args: Any) -> dict:
        entry = self.store.reject(str(args["entry_id"]), actor="user")
        return {"id": entry.id, "state": entry.state}

    def delete(self, **args: Any) -> dict:
        entry = self.store.delete(str(args["entry_id"]), actor="user")
        return {"id": entry.id, "state": entry.state}

    def set_disabled(self, **args: Any) -> dict:
        entry = self.store.set_disabled(
            str(args["entry_id"]), bool(args.get("disabled", True)),
            actor="user")
        return {"id": entry.id, "disabled": entry.disabled}


_TOOL_DEFS = [
    ("devmem_search", "low",
     "Retrieve verified developer-memory lessons for a task (delimited, "
     "provenance-labelled; advice only).",
     _schema({"project_id": _SHORT, "task": _STR, "error_text": _STR,
              "files": _STR_LIST,
              "categories": {"type": "array", "maxItems": 9,
                             "items": {"type": "string",
                                       "enum": list(CATEGORIES)}},
              "limit": {"type": "integer", "minimum": 1, "maximum": 20},
              "offset": {"type": "integer", "minimum": 0},
              "max_chars": {"type": "integer", "minimum": 500,
                            "maximum": 50000}}),
     "search", True, 60.0),
    ("devmem_list", "low", "List developer-memory entries.",
     _schema({"project_id": _SHORT,
              "state": {"type": "string",
                        "enum": ["quarantined", "active", "superseded"]},
              "category": {"type": "string", "enum": list(CATEGORIES)},
              "limit": {"type": "integer", "minimum": 1, "maximum": 200},
              "offset": {"type": "integer", "minimum": 0}}),
     "list_entries", True, 60.0),
    ("devmem_review_queue", "low",
     "List quarantined lessons awaiting operator review.",
     _schema({"project_id": _SHORT,
              "limit": {"type": "integer", "minimum": 1, "maximum": 200},
              "offset": {"type": "integer", "minimum": 0}}),
     "review_queue", True, 60.0),
    ("devmem_inventory", "low", "Developer-memory inventory counts.",
     _schema({"project_id": _SHORT}), "inventory", True, 60.0),
    ("devmem_record_lesson", "medium",
     "Record a lesson/postmortem (lands quarantined; never "
     "self-activates).",
     _schema({"project_id": _SHORT,
              "category": {"type": "string", "enum": list(CATEGORIES)},
              "title": _SHORT, "body": _STR, "attempt": _STR,
              "context": _STR, "failure_evidence": _STR,
              "root_cause": _STR, "fix": _STR,
              "recognition_signature": _STR,
              "applicability_limits": _STR,
              "origin_class": {"type": "string", "enum": [
                  "verified_fact", "agent_observation",
                  "agent_hypothesis"]},
              "verification_state": {"type": "string", "enum": [
                  "hypothesis", "verified", "unresolved"]},
              "evidence_refs": _STR_LIST, "tags": _STR_LIST,
              "files": _STR_LIST},
             ["title"]),
     "record_lesson", False, 60.0),
    ("devmem_approve", "sensitive",
     "Approve a quarantined lesson into retrieval (operator step-up).",
     _schema({"entry_id": _SHORT}, ["entry_id"]), "approve", False, 60.0),
    ("devmem_reject", "sensitive",
     "Reject a lesson; content deleted, tombstone kept (operator step-up).",
     _schema({"entry_id": _SHORT}, ["entry_id"]), "reject", False, 60.0),
    ("devmem_delete", "sensitive",
     "Delete a lesson; never resurrectable (operator step-up).",
     _schema({"entry_id": _SHORT}, ["entry_id"]), "delete", False, 60.0),
    ("devmem_set_disabled", "sensitive",
     "Disable/enable a lesson's retrieval (operator step-up).",
     _schema({"entry_id": _SHORT, "disabled": {"type": "boolean"}},
             ["entry_id"]), "set_disabled", False, 60.0),
]

DEVMEM_TOOL_NAMES = [name for name, *_ in _TOOL_DEFS]


def register_devmem_tools(registry: ToolRegistry,
                          tools: DevMemoryTools,
                          seed_permissions: bool = True) -> list:
    """Register devmem tools; returns registered names.  Seeding never
    bypasses approval: medium/sensitive tools still pass the registry
    autonomy gate, sensitive always requires approval."""
    names = []
    for name, risk, description, schema, handler_name, idempotent, \
            timeout in _TOOL_DEFS:
        registry.register(ToolSpec(
            name=name, description=description,
            handler=getattr(tools, handler_name), risk_class=risk,
            idempotent=idempotent,
            metadata={"source": "dev-memory",
                      "project_id": tools.project_id},
            input_schema=schema, timeout_seconds=timeout))
        if seed_permissions:
            row = registry.db.query_one(
                "SELECT allowed FROM tool_permissions WHERE tool_name = ?",
                (name,))
            if row is None:
                registry.set_permission(name, True)
        names.append(name)
    registry._devmem_tools = tools  # type: ignore[attr-defined]
    return names


__all__ = ["DevMemoryTools", "register_devmem_tools", "DEVMEM_TOOL_NAMES",
           "DevMemoryError"]
