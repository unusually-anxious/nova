"""Chat execution tools + chat persistence regression (Kai 2026-12-31).

NOVA in chat could write files but not run them, so she could not
show real test output.  run_command/run_tests close that gap through
the classifier + A1 sandbox + registry gate.  Separately, messages
appeared to vanish on refresh: recency must bump on the user message
(mid-turn refresh), restore must pick most-recent not pinned-first,
and concurrent restores must not duplicate-render.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from nova.config import AgentConfig
from nova.core.actor_auth import ActorAuthority
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.core.tools import PermissionDenied, ToolRegistry
from nova.db import Database
from nova.exec_tools import ExecToolError, ExecutionTools, register_execution_tools
from nova.files import FileManager, register_file_tools


@pytest.fixture()
def env(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    authority = ActorAuthority(b"x" * 48)
    reg = ToolRegistry(AgentConfig(), db)
    reg.actor_authority = authority
    files = FileManager(tmp_path / "files")
    register_file_tools(reg, files)
    register_execution_tools(reg, files)
    proj = files.create_project("exec-test")
    yield reg, files, authority, proj["id"]
    db.close()


def delegated(reg, authority, name, args):
    token = authority.mint("user_delegated", "conversation-tool-loop")
    return asyncio.run(reg.execute("user_delegated", name, args,
                                   actor_token=token))


def result_of(out):
    return out.get("result", out)


# -- execution: happy path -------------------------------------------------

def test_run_command_real_output(env):
    reg, files, authority, pid = env
    files.write_file(pid, "hello.py", "print('real-output-42')\n")
    out = delegated(reg, authority, "run_command",
                    {"project_id": pid, "argv": ["python3", "hello.py"]})
    res = result_of(out)
    assert res["exit_code"] == 0
    assert "real-output-42" in res["stdout"]
    assert res["sandbox_tier"] in ("sandbox", "gate-only")
    assert res["egress_mode"] in ("netns-blocked", "unrestricted-gate")
    assert res["sandbox_disclosure"]


def test_expense_tracker_end_to_end(env):
    """Scripted expense-tracker flow: write files via chat tools,
    run pytest via run_tests, demo via run_command, real output."""
    reg, files, authority, pid = env
    files.write_file(pid, "expenses.py", (
        "import json, sys\n"
        "def add(amount, category, note):\n"
        "    data = json.load(open('expenses.json')) if __import__('os').path.exists('expenses.json') else []\n"
        "    data.append({'amount': amount, 'category': category, 'note': note})\n"
        "    json.dump(data, open('expenses.json', 'w'))\n"
        "def summary():\n"
        "    data = json.load(open('expenses.json'))\n"
        "    totals = {}\n"
        "    for e in data: totals[e['category']] = totals.get(e['category'], 0) + e['amount']\n"
        "    return totals\n"
        "if __name__ == '__main__':\n"
        "    if sys.argv[1] == 'add': add(float(sys.argv[2]), sys.argv[3], sys.argv[4])\n"
        "    elif sys.argv[1] == 'summary': print(summary())\n"))
    files.write_file(pid, "test_expenses.py", (
        "import expenses\n"
        "def test_add_and_summary(tmp_path, monkeypatch):\n"
        "    monkeypatch.chdir(tmp_path)\n"
        "    expenses.add(10.0, 'food', 'lunch')\n"
        "    expenses.add(5.0, 'food', 'snack')\n"
        "    assert expenses.summary() == {'food': 15.0}\n"))
    out = delegated(reg, authority, "run_tests", {"project_id": pid})
    res = result_of(out)
    assert res["exit_code"] == 0, res
    assert "1 passed" in res["stdout"]
    delegated(reg, authority, "run_command",
              {"project_id": pid,
               "argv": ["python3", "expenses.py", "add", "12.5", "food", "lunch"]})
    out = delegated(reg, authority, "run_command",
                    {"project_id": pid,
                     "argv": ["python3", "expenses.py", "summary"]})
    res = result_of(out)
    assert res["exit_code"] == 0
    assert "12.5" in res["stdout"]


# -- execution: adversarial --------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["sh", "-c", "echo pwned"],
    ["bash", "-c", "echo pwned"],
    ["python3", "-c", "print(1)"],
    ["python3", "-m", "pip", "install", "requests"],
    ["curl", "https://example.com"],
    ["git", "push"],
    ["rm", "-rf", "."],
    ["python3", "../outside.py"],
    ["python3", "/etc/passwd"],
    ["pytest", "--rootdir=/"],
    ["echo;rm", "x"],
])
def test_refused_commands(env, argv):
    reg, files, authority, pid = env
    tools = ExecutionTools(files)
    with pytest.raises(ExecToolError):
        tools.run_command(pid, argv)


def test_cwd_escape_refused(env, tmp_path):
    reg, files, authority, pid = env
    tools = ExecutionTools(files)
    with pytest.raises(ExecToolError):
        tools.run_command(pid, ["pwd"], cwd="../..")
    with pytest.raises(ExecToolError):
        tools.run_tests(pid, path="../../etc")


def test_timeout_kills(env):
    reg, files, authority, pid = env
    files.write_file(pid, "slow.py", "import time; time.sleep(30)\n")
    tools = ExecutionTools(files)
    res = tools.run_command(pid, ["python3", "slow.py"],
                            timeout_seconds=1)
    assert res["timed_out"] is True
    assert res["exit_code"] is None
    assert res["duration_seconds"] < 15


def test_output_flood_capped(env):
    reg, files, authority, pid = env
    files.write_file(pid, "loud.py",
                     "print('x' * 200000)\n")
    tools = ExecutionTools(files)
    res = tools.run_command(pid, ["python3", "loud.py"])
    assert res["exit_code"] == 0
    assert len(res["stdout"]) <= 8000
    assert res["stdout_truncated"] is True


def test_network_blocked_or_labelled(env):
    reg, files, authority, pid = env
    files.write_file(pid, "net.py", (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    print('CONNECTED')\n"
        "except OSError as e:\n"
        "    print('BLOCKED', type(e).__name__)\n"))
    tools = ExecutionTools(files)
    res = tools.run_command(pid, ["python3", "net.py"],
                            timeout_seconds=15)
    if res["sandbox_tier"] == "sandbox":
        assert "BLOCKED" in res["stdout"]
        assert res["egress_mode"] == "netns-blocked"
    else:
        # Gate-only (Termux/Windows): must be honestly labelled.
        assert res["gate_not_sandbox"] is True
        assert "gate-only" in res["sandbox_disclosure"]


def test_write_outside_blocked_in_sandbox(env, tmp_path):
    reg, files, authority, pid = env
    outside = tmp_path / "escape.txt"
    files.write_file(pid, "escape.py", (
        f"open({str(outside)!r}, 'w').write('pwned')\n"
        "print('wrote')\n"))
    tools = ExecutionTools(files)
    res = tools.run_command(pid, ["python3", "escape.py"])
    if res["sandbox_tier"] == "sandbox":
        assert not outside.exists()
    else:
        assert res["gate_not_sandbox"] is True


def test_forged_actor_refused(env):
    reg, files, authority, pid = env
    with pytest.raises(PermissionDenied):
        asyncio.run(reg.execute(
            "user_delegated", "run_command",
            {"project_id": pid, "argv": ["pwd"]},
            actor_token="nova-actor-v1.forged." + "0" * 64))
    with pytest.raises(PermissionDenied):
        asyncio.run(reg.execute(
            "user_delegated", "run_command",
            {"project_id": pid, "argv": ["pwd"]}))


def test_chat_definitions_include_execution(env):
    reg, files, authority, pid = env
    names = [t["name"] for t in reg.list_tools() if t["allowed"]]
    assert "run_command" in names and "run_tests" in names
    assert "run_command" in ConversationEngine.CHAT_TOOL_NAMES
    assert "run_tests" in ConversationEngine.CHAT_TOOL_NAMES


# -- persistence regression ----------------------------------------------------

class _StubModel:
    async def chat(self, messages, **kwargs):
        return {"content": "hi there", "tool_calls": [],
                "finish": "stop", "usage": {}, "model": "stub"}


def _engine(db):
    cfg = AgentConfig()
    return ConversationEngine(db, cfg, Personality(db), MemoryStore(db),
                              Retriever(db, MemoryStore(db)), _StubModel())


def test_message_saved_then_reloaded_fresh_instance(tmp_path):
    path = str(tmp_path / "nova.db")
    db = Database(path)
    conv = _engine(db)
    out = asyncio.run(conv.handle_user_message("hello?"))
    cid = out["conversation_id"]
    db.close()
    # Fresh store instance, same file: history must be present.
    db2 = Database(path)
    conv2 = _engine(db2)
    msgs = conv2.get_messages(cid)
    assert [m["content"] for m in msgs] == ["hello?", "hi there"]
    assert conv2.list_conversations()[0]["id"] == cid
    db2.close()


def test_user_message_bumps_recency_before_reply(tmp_path):
    """Mid-turn refresh: user msg saved, reply not yet.  This
    conversation must already be the most recent one."""
    db = Database(str(tmp_path / "nova.db"))
    conv = _engine(db)
    older = asyncio.run(conv.handle_user_message("first chat"))
    # Simulate a second conversation whose user message is saved but
    # whose reply has not completed (stream in flight / failed).
    cid2 = conv._ensure_conversation(None)
    conv._add_message(cid2, "user", "expense tracker goal", "neutral")
    convs = conv.list_conversations()
    assert convs[0]["id"] == cid2
    assert conv.get_messages(cid2)[0]["content"] == "expense tracker goal"
    db.close()


def test_frontend_restore_guards():
    html = (Path(__file__).parent.parent / "nova" / "static"
            / "index.html").read_text(encoding="utf-8")
    # Concurrent restores cannot duplicate-render.
    assert "restoreInFlight" in html
    assert "seenIds" in html
    # Restore picks most recent activity, not pinned-first limit=1.
    assert '"/api/conversations?limit=50"' in html
    assert '"/api/conversations?limit=1"' not in html
