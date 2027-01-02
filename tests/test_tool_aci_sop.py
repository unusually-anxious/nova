"""Tool ACI + SOP regression (agent-guides review improvements #1/#4).

Every builtin tool must carry a non-trivial model-facing description
(purpose, when/when-not, failure recovery) and a description for every
parameter, including nested multi_edit items.  Chat capability block
must contain the structured SOP routines with honesty rules intact.
Descriptions only: schema semantics (types/required/enums) unchanged.
"""
from __future__ import annotations

import copy

from nova.coding.memory_tools import _TOOL_DEFS as DEVMEM_DEFS
from nova.coding.tools import TOOL_CATALOG, _TOOL_DEFS as CODING_DEFS
from nova.compute.tools_integration import _DESCRIPTIONS, _SCHEMAS
from nova.config import AgentConfig
from nova.core.conversation import ConversationEngine
from nova.core.tool_docs import TOOL_DOCS, apply_tool_docs
from nova.core.tools import ToolRegistry
from nova.db import Database
from nova.exec_tools import register_execution_tools
from nova.files import FileManager, register_file_tools
from nova.phone_control import PhoneControlManager, register_phone_tools

MIN_DESC = 120
MIN_PARAM_DESC = 15


def _assert_documented(name, description, schema):
    assert len(description) >= MIN_DESC, (
        f"{name}: description too thin ({len(description)} chars)")
    for key, prop in ((schema or {}).get("properties") or {}).items():
        assert len(prop.get("description") or "") >= MIN_PARAM_DESC, (
            f"{name}.{key}: parameter undescribed")
        items = prop.get("items") or {}
        for nkey, nprop in (items.get("properties") or {}).items():
            assert len(nprop.get("description") or "") >= MIN_PARAM_DESC, (
                f"{name}.{key}[].{nkey}: nested parameter undescribed")


def test_every_builtin_tool_documented():
    # Coding + devmem catalogs (name, risk, desc, schema, ...)
    for defs in (CODING_DEFS, DEVMEM_DEFS):
        for name, _risk, desc, schema, *_ in defs:
            enriched_desc, enriched_schema = apply_tool_docs(
                name, desc, schema)
            _assert_documented(name, enriched_desc, enriched_schema)
    # Compute tools
    for name, schema in _SCHEMAS.items():
        desc, enriched = apply_tool_docs(name, _DESCRIPTIONS[name], schema)
        _assert_documented(name, desc, enriched)
    # Coding catalog shown to operators matches enriched docs
    for entry in TOOL_CATALOG:
        assert len(entry["description"]) >= MIN_DESC, entry["name"]


def test_chat_tools_registered_documented(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    try:
        reg = ToolRegistry(AgentConfig(), db)
        reg.register_builtins()
        files = FileManager(tmp_path / "files")
        register_file_tools(reg, files)
        register_execution_tools(reg, files)
        register_phone_tools(reg, PhoneControlManager(tmp_path, db))
        infos = {i["name"]: i for i in reg.list_tools()}
        for name in ConversationEngine.CHAT_TOOL_NAMES:
            info = infos[name]
            _assert_documented(name, info["description"],
                               info["input_schema"])
    finally:
        db.close()


def test_tool_docs_cover_all_chat_and_registry_tools():
    expected = set(ConversationEngine.CHAT_TOOL_NAMES)
    expected |= {d[0] for d in CODING_DEFS}
    expected |= {d[0] for d in DEVMEM_DEFS}
    expected |= set(_SCHEMAS)
    # routing tools registered in routing_tools.py
    expected |= {"model_route_explain", "model_route_stats",
                 "model_route_decide", "model_route_record_outcome",
                 "model_pin"}
    missing = expected - set(TOOL_DOCS)
    assert not missing, f"tools missing ACI docs: {sorted(missing)}"


def test_enrichment_preserves_schema_semantics():
    schema = {"type": "object",
              "properties": {"path": {"type": "string", "minLength": 1},
                             "overwrite": {"type": "boolean"}},
              "required": ["path"], "additionalProperties": False}
    original = copy.deepcopy(schema)
    desc, enriched = apply_tool_docs("write_file", "old", schema)
    assert schema == original  # caller's schema not mutated
    stripped = copy.deepcopy(enriched)
    for prop in stripped["properties"].values():
        prop.pop("description", None)
    assert stripped == original
    assert desc != "old"


def test_unknown_custom_tool_passes_through():
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    desc, out = apply_tool_docs("custom_thing", "author desc", schema)
    assert desc == "author desc"
    assert out is schema


def test_capability_block_contains_sops_and_honesty_rules():
    eng = object.__new__(ConversationEngine)
    defs = [{"function": {"name": n}}
            for n in ConversationEngine.CHAT_TOOL_NAMES]
    block = eng._chat_capability_block(defs)
    # Honesty rules preserved in substance
    for phrase in ("You DO have tool access",
                   "Never claim you have no tools",
                   "Only claim a file/project was created after a "
                   "tool result confirms it",
                   "Never claim tests passed or invent output",
                   "approval_required",
                   "do not claim completion"):
        assert phrase in block, phrase
    # Structured SOP routines with edge-case branches
    for phrase in ("Routines (follow these steps",
                   "1. Build-and-verify:",
                   "list_projects, reuse a fitting project",
                   "run_tests",
                   "never weaken/delete tests to get green",
                   "report evidence",
                   "2. File/project work:",
                   "'found 0' means re-read",
                   "3. Notes/memory:",
                   "Never store secrets/keys in notes",
                   "4. Bigger work:",
                   "never claim it started before approval",
                   "5. Failure escalation:",
                   "after 2 failed attempts",
                   "STOP retrying"):
        assert phrase in block, phrase
    assert eng._chat_capability_block([]) == ""
