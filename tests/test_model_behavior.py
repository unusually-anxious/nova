"""Model behavior tuning: routing defaults, prompt rules, chat->goal."""

from __future__ import annotations

import pytest

from nova.config import AgentConfig
from nova.core.intent import detect_execution_intent
from nova.core.personality import Personality
from nova.db import Database


def test_routing_defaults_deepseek_primary_glm_reasoning():
    cfg = AgentConfig()
    assert cfg.primary_model == "DeepSeek-V4.1-Flash"
    assert cfg.structured_model == "DeepSeek-V4.1-Flash"
    assert cfg.reasoning_model == "GLM-5.3-Flash"
    assert cfg.fallback_model == "GLM-5.3-Flash"
    # Round-trip preserves explicit user config (defaults only changed).
    custom = AgentConfig.from_dict(
        {"primary_model": "GLM-5.3-Flash",
         "fallback_model": "DeepSeek-V4.1-Flash"})
    assert custom.primary_model == "GLM-5.3-Flash"
    assert AgentConfig.from_dict(cfg.to_dict()).structured_model == \
        "DeepSeek-V4.1-Flash"


def test_behavior_prompt_rules_present(tmp_ws):
    db = Database(str(tmp_ws / "data" / "nova.db"))
    prompt = Personality(db, tmp_ws / "config" / "identity.json") \
        .synthesize_system_prompt({})
    for needle in ("concise by default", "apology loops", "sycophancy",
                   "Never claim you executed",
                   "do not end with a question",
                   "ask for exactly what is needed, once",
                   "admit what you do not know",
                   "never claim it was never said",
                   "explicit approval"):
        assert needle in prompt, needle
    db.close()


@pytest.mark.parametrize("text", [
    "Complete all five challenges now, don't ask permission, just execute",
    "please fix the login bug",
    "Build me a script that renames these files",
    "Can you research tokenlab pricing for me?",
    "I need you to write a summary of this document",
])
def test_execution_intent_detected(text):
    assert detect_execution_intent(text) is not None


@pytest.mark.parametrize("text", [
    "How do I fix the login bug?",
    "What do you think about these five challenges?",
    "Tell me about yourself",
    "Why is the sky blue?",
    "Imagine you could build anything, what would it be?",
    "Thanks, that was great",
    "Fix the thing we discussed earlier.",
    "Do it now",
])
def test_non_intent_not_detected(text):
    assert detect_execution_intent(text) is None


class _StubModel:
    def __init__(self, reply="On it."):
        self.reply = reply
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {"content": self.reply, "model": "stub"}


def _engine(tmp_ws, reply="On it."):
    from nova.core.conversation import ConversationEngine
    from nova.core.memory import MemoryStore
    from nova.core.retrieval import Retriever
    db = Database(str(tmp_ws / "data" / "nova.db"))
    cfg = AgentConfig()
    memory = MemoryStore(db)
    engine = ConversationEngine(
        db, cfg, Personality(db, tmp_ws / "config" / "identity.json"),
        memory, Retriever(db, memory), _StubModel(reply))
    return db, cfg, engine


@pytest.mark.asyncio
async def test_chat_execution_intent_creates_proposal_not_execution(tmp_ws):
    from nova.core.autonomy import DeliberationEngine
    db, cfg, engine = _engine(tmp_ws)
    autonomy = DeliberationEngine(db, cfg, tools=None, model=None)
    engine.goal_proposer = autonomy.propose_goal
    out = await engine.handle_user_message(
        "Complete all five challenges now, don't ask permission")
    assert out["goal_proposal"]["status"] == "proposed"
    assert "will not run until you approve" in out["reply"]
    goals = autonomy.list_goals()
    assert len(goals) == 1 and goals[0]["status"] == "proposed"
    # Approval still required: no tasks exist before approval+planning.
    assert db.query("SELECT * FROM tasks") == []
    # Repeat request deduplicates instead of piling up proposals.
    out2 = await engine.handle_user_message(
        "Complete all five challenges now, don't ask permission",
        out["conversation_id"])
    assert out2["goal_proposal"].get("deduplicated") is True
    assert len(autonomy.list_goals()) == 1
    db.close()


@pytest.mark.asyncio
async def test_chat_question_creates_no_proposal(tmp_ws):
    from nova.core.autonomy import DeliberationEngine
    db, cfg, engine = _engine(tmp_ws, reply="Here is how.")
    engine.goal_proposer = DeliberationEngine(
        db, cfg, tools=None, model=None).propose_goal
    out = await engine.handle_user_message("How do I fix the login bug?")
    assert "goal_proposal" not in out
    assert db.query("SELECT * FROM goals") == []
    db.close()


@pytest.mark.asyncio
async def test_explicit_model_still_falls_back_on_empty(tmp_ws):
    """Structured call to DeepSeek with empty completion -> GLM fallback."""
    import httpx
    from nova.core.model_manager import ModelManager
    from nova.credentials import SecretStore
    import json as _json
    secrets_path = tmp_ws / "config" / "secrets.json"
    secrets_path.parent.mkdir(parents=True, exist_ok=True)
    secrets_path.write_text(_json.dumps({"api_key": "test-key"}))
    seen = []

    def handler(request):
        body = _json.loads(request.content)
        seen.append((body["model"], body["max_tokens"]))
        content = "" if body["model"] == "DeepSeek-V4.1-Flash" else "fallback ok"
        return httpx.Response(200, json={
            "model": body["model"],
            "choices": [{"message": {"content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5,
                      "total_tokens": 10}})

    db = Database(str(tmp_ws / "data" / "nova.db"))
    cfg = AgentConfig()
    manager = ModelManager(cfg, db, SecretStore(secrets_path),
                           transport=httpx.MockTransport(handler))
    result = await manager.chat(
        [{"role": "user", "content": "hi"}],
        model=cfg.structured_model, max_tokens=300)
    assert result["content"] == "fallback ok"
    assert seen[0][0] == "DeepSeek-V4.1-Flash"
    assert seen[1][0] == "GLM-5.3-Flash"
    # Reasoning-model floor: GLM call budgeted at >=2000 despite 300 ask.
    assert seen[1][1] >= 2000
    await manager.aclose()
    db.close()
