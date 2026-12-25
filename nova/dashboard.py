"""Localhost-only FastAPI dashboard.

Security model (plan v1.3/v1.4, D1 + E1):
- Login exchanges the dashboard token for a short-lived server-side session
  (30 min sliding). Failed logins are rate-limited (5 per 15 min).
- Every protected route authenticates the session AND routes mutations through
  AuthorizationService.check() — session validity, resource/action, and, for
  sensitive changes, freshness of user presence (step-up nonce from
  re-entering the dashboard token). Tokens never travel in URLs.
- Auth binds to 127.0.0.1 by convention (uvicorn --host 127.0.0.1).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import hmac
import json
import logging
import secrets
import uuid
from collections import deque
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from nova.config import AgentConfig
from nova.core.agent_core import AgentCore

logger = logging.getLogger(__name__)

SESSION_TTL_S = 30 * 60
STEPUP_TTL_S = 120
LOGIN_WINDOW_S = 15 * 60
LOGIN_MAX_FAILS = 5
SSE_QUEUE_MAX = 100


class AuthorizationService:
    """The only path from an HTTP handler to protected state."""

    SENSITIVE = {
        ("PATCH", "settings"), ("PATCH", "personality"), ("PATCH", "tools"),
        ("POST", "emergency_stop"), ("POST", "emergency_stop_clear"),
        ("DELETE", "memories_bulk"), ("POST", "memories_export"),
        ("POST", "operations_approve"), ("POST", "operations_resolve"),
    }

    def __init__(self, db) -> None:
        self.db = db
        self._stepup: dict[str, float] = {}

    @staticmethod
    def classify(method: str, resource: str) -> str:
        if (method.upper(), resource) in AuthorizationService.SENSITIVE:
            return "sensitive"
        if method.upper() in ("POST", "PATCH", "PUT", "DELETE"):
            return "write"
        return "read"

    def grant_stepup(self) -> dict:
        nonce = secrets.token_urlsafe(24)
        self._stepup[nonce] = _utcnow() + STEPUP_TTL_S
        return {"nonce": nonce, "expires_in_s": STEPUP_TTL_S}

    def consume_stepup(self, nonce: str | None) -> bool:
        """Single-use, time-boxed proof of fresh user presence."""
        if not nonce:
            return False
        expires = self._stepup.pop(nonce, None)  # single-use even if expired
        return expires is not None and expires >= _utcnow()

    def check(self, method: str, resource: str, actor: dict,
              stepup_nonce: str | None = None) -> None:
        level = self.classify(method, resource)
        if level == "read":
            return
        if level == "sensitive":
            if not self.consume_stepup(stepup_nonce):
                raise HTTPException(
                    status_code=403,
                    detail="This change requires fresh authentication. "
                           "Re-enter your dashboard token first (step-up).",
                )
        self.audit(actor.get("session_hash", "?"), f"{method} {resource}", "authorized")

    def audit(self, actor: str, action: str, detail: str) -> None:
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) VALUES(?,?,?,?)",
            (actor, action, detail, _utcnow_iso()),
        )



def _stepup(request: Request) -> str | None:
    return request.headers.get("x-nova-stepup")


def _utcnow() -> float:
    return _dt.datetime.now(_dt.timezone.utc).timestamp()


def _utcnow_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class AgentState:
    """Process-singleton holding the core and per-process security state."""

    def __init__(self) -> None:
        self.core: AgentCore | None = None
        self.auth: AuthorizationService | None = None
        self._login_fails: deque[float] = deque()
        self._core_lock = asyncio.Lock()

    async def core_instance(self) -> AgentCore:
        async with self._core_lock:
            if self.core is None:
                core = AgentCore()
                await core.startup()
                self.core = core
                self.auth = AuthorizationService(core.db)
            return self.core

    def login_rate_limited(self) -> bool:
        now = _utcnow()
        while self._login_fails and now - self._login_fails[0] > LOGIN_WINDOW_S:
            self._login_fails.popleft()
        return len(self._login_fails) >= LOGIN_MAX_FAILS

    def record_login_fail(self) -> None:
        self._login_fails.append(_utcnow())


_STATE = AgentState()


async def get_state() -> AgentState:
    await _STATE.core_instance()
    return _STATE


async def get_core(state: AgentState = Depends(get_state)) -> AgentCore:
    return state.core


async def get_auth(state: AgentState = Depends(get_state)) -> AuthorizationService:
    return state.auth


async def get_actor(request: Request, core: AgentCore = Depends(get_core)) -> dict:
    token = None
    auth_header = request.headers.get("authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
    if not token:
        token = request.cookies.get("nova_session")
    if not token:
        raise HTTPException(401, "sign in first")
    row = core.db.query_one(
        "SELECT * FROM sessions WHERE token_hash = ? AND revoked = 0", (_hash(token),)
    )
    if not row:
        raise HTTPException(401, "invalid session")
    if _utcnow() >= _dt.datetime.fromisoformat(row["expires_at"]).timestamp():
        raise HTTPException(401, "session expired")
    core.db.execute(
        "UPDATE sessions SET expires_at = ? WHERE token_hash = ?",
        ((_dt.datetime.now(_dt.timezone.utc) +
          _dt.timedelta(seconds=SESSION_TTL_S)).isoformat(timespec="seconds"),
         _hash(token)),
    )
    return {"session_hash": _hash(token)}


# -- request models --------------------------------------------------------------

class LoginBody(BaseModel):
    token: str


class ChatBody(BaseModel):
    message: str
    conversation_id: str | None = None


class MemoryBody(BaseModel):
    kind: str = "fact"
    origin: str = "user_fact"
    content: str
    importance: float = 0.7
    evidence: str | None = None


class MemoryPatchBody(BaseModel):
    content: str


class StepupBody(BaseModel):
    token: str


class SettingsBody(BaseModel):
    autonomy_level: int


class TraitBody(BaseModel):
    trait: str
    value: float


class GoalBody(BaseModel):
    title: str
    description: str = ""


class ApproveBody(BaseModel):
    approved: bool = True


class DecideBody(BaseModel):
    accept: bool


class ReactBody(BaseModel):
    interested: bool


class ReminderBody(BaseModel):
    message: str
    due_at: str
    repeat_seconds: float | None = None


class ToolPermBody(BaseModel):
    allowed: bool


class ResolveBody(BaseModel):
    resolution: str
    result: str | None = None


# -- app factory ---------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(title="NOVA", version="1.0.0",
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    static_dir = Path(__file__).parent / "static"

    @app.get("/")
    async def index():
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health")
    async def health(core: AgentCore = Depends(get_core)):
        return {
            "status": "ok",
            "autonomy_level": core.config.autonomy_level,
            "model_configured": core.secrets.has_api_key(),
            "emergency_stop": core.db.get_setting("emergency_stop") == "1",
        }

    # -- auth -----------------------------------------------------------------

    @app.post("/api/login")
    async def login(body: LoginBody, state: AgentState = Depends(get_state)):
        if state.login_rate_limited():
            raise HTTPException(429, "too many failed logins; wait 15 minutes")
        if not state.core.secrets.verify_dashboard_token(body.token):
            state.record_login_fail()
            state.auth.audit("anonymous", "login_failed", "bad dashboard token")
            raise HTTPException(401, "invalid dashboard token")
        token = secrets.token_urlsafe(32)
        state.core.db.execute(
            "INSERT INTO sessions(token_hash, created_at, expires_at) VALUES(?,?,?)",
            (_hash(token), _utcnow_iso(),
             (_dt.datetime.now(_dt.timezone.utc) +
              _dt.timedelta(seconds=SESSION_TTL_S)).isoformat(timespec="seconds")),
        )
        state.auth.audit("user", "login", "dashboard session created")
        response = JSONResponse({"session_token": token, "expires_in_s": SESSION_TTL_S})
        response.set_cookie(
            "nova_session", token, httponly=True, samesite="strict",
            max_age=SESSION_TTL_S, path="/",
        )
        return response

    @app.post("/api/logout")
    async def logout(request: Request, actor: dict = Depends(get_actor),
                     core: AgentCore = Depends(get_core)):
        auth_header = request.headers.get("authorization", "")
        token = auth_header[7:] if auth_header.startswith("Bearer ") \
            else request.cookies.get("nova_session", "")
        if token:
            core.db.execute(
                "UPDATE sessions SET revoked = 1 WHERE token_hash = ?", (_hash(token),)
            )
        return {"ok": True}

    @app.post("/api/security/stepup")
    async def stepup(body: StepupBody, actor: dict = Depends(get_actor),
                     state: AgentState = Depends(get_state)):
        if not state.core.secrets.verify_dashboard_token(body.token):
            state.record_login_fail()
            state.auth.audit(actor["session_hash"], "stepup_failed", "bad token")
            raise HTTPException(401, "invalid dashboard token")
        state.auth.audit(actor["session_hash"], "stepup_granted", "fresh proof")
        return state.auth.grant_stepup()

    # -- chat ------------------------------------------------------------------

    @app.post("/api/chat")
    async def chat(body: ChatBody, actor: dict = Depends(get_actor),
                   core: AgentCore = Depends(get_core),
                   auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "chat", actor)
        result = await core.conversation.handle_user_message(
            body.message, body.conversation_id
        )
        return result

    @app.get("/api/conversations")
    async def conversations(actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        return core.conversation.list_conversations()

    @app.get("/api/conversations/{conversation_id}/messages")
    async def messages(conversation_id: str, actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core)):
        return core.conversation.get_messages(conversation_id)

    @app.post("/api/conversations/{conversation_id}/summarize")
    async def summarize(conversation_id: str, actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "summarize", actor)
        return {"summary": await core.conversation.summarize(conversation_id)}

    # -- memory -----------------------------------------------------------------

    @app.get("/api/memories")
    async def list_memories(query: str | None = None,
                            actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core)):
        if query:
            return core.memory.search(query, limit=50)
        return core.memory.active(limit=200)

    @app.post("/api/memories")
    async def add_memory(body: MemoryBody, actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core),
                         auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "memories", actor)
        try:
            mid = core.memory.add(body.kind, body.origin, body.content, body.importance,
                                  evidence=body.evidence)
        except ValueError as exc:  # includes the evidence guard
            raise HTTPException(400, str(exc))
        return core.memory.get(mid)

    @app.patch("/api/memories/{memory_id}")
    async def correct_memory(memory_id: int, body: MemoryPatchBody,
                             actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core),
                             auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "memories", actor)
        core.memory.correct(memory_id, body.content)
        return core.memory.get(memory_id)

    @app.post("/api/memories/{memory_id}/supersede")
    async def supersede_memory(memory_id: int, body: MemoryBody,
                               actor: dict = Depends(get_actor),
                               core: AgentCore = Depends(get_core),
                               auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "memories", actor)
        new_id = core.memory.supersede(memory_id, body.kind, body.origin,
                                       body.content, body.importance,
                                       evidence=body.evidence)
        return core.memory.get(new_id)

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: int, actor: dict = Depends(get_actor),
                            core: AgentCore = Depends(get_core),
                            auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "memories", actor)
        core.memory.delete(memory_id)
        return {"ok": True}

    @app.delete("/api/memories")
    async def purge_all_memories(request: Request, actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check(request.method, "memories_bulk", actor,
                   request.headers.get("x-nova-stepup"))
        rows = core.memory.active(limit=10000)
        for row in rows:
            core.memory.delete(row["id"])
        return {"ok": True, "deleted": len(rows)}

    @app.post("/api/memories/export")
    async def export_memories(request: Request, actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "memories_export", actor, _stepup(request))
        return JSONResponse(content=json.loads(core.memory.export_all()))

    # -- personality & settings (sensitive) ---------------------------------------

    @app.get("/api/personality")
    async def get_personality(actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core)):
        return {"identity": core.personality.identity.to_dict(),
                "traits": core.personality.traits()}

    @app.patch("/api/personality/traits")
    async def set_trait(body: TraitBody, request: Request,
                        actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        auth.check("PATCH", "personality", actor, _stepup(request))
        value = core.personality.set_trait(body.trait, body.value)
        return {"trait": body.trait, "value": value}

    @app.get("/api/settings")
    async def get_settings(actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core)):
        return core.config.to_dict()

    @app.patch("/api/settings")
    async def set_autonomy(body: SettingsBody, request: Request,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check(request.method, "settings", actor, _stepup(request))
        old = core.config.autonomy_level
        core.config.autonomy_level = body.autonomy_level  # validated by model
        auth.audit(actor["session_hash"], "autonomy_changed",
                   f"{old} -> {body.autonomy_level}")
        return {"autonomy_level": body.autonomy_level}

    # -- goals & autonomy ------------------------------------------------------------

    @app.get("/api/goals")
    async def goals(status: str | None = None, actor: dict = Depends(get_actor),
                    core: AgentCore = Depends(get_core)):
        return core.autonomy.list_goals(status)

    @app.post("/api/goals")
    async def propose_goal(body: GoalBody, actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "goals", actor)
        return core.autonomy.propose_goal(body.title, body.description)

    @app.post("/api/goals/{goal_id}/approve")
    async def approve_goal(goal_id: str, body: ApproveBody,
                           actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "goals", actor)
        return core.autonomy.approve_goal(goal_id, body.approved)

    @app.post("/api/goals/{goal_id}/plan")
    async def plan_goal(goal_id: str, actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "goals", actor)
        return {"tasks": await core.autonomy.plan_goal(goal_id)}

    @app.post("/api/autonomy/run-cycle")
    async def run_cycle(actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core),
                        auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "autonomy_cycle", actor)
        return await core.autonomy.run_cycle()

    # -- proposals & curiosity ---------------------------------------------------------

    @app.get("/api/proposals")
    async def proposals(actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core)):
        return core.db.query(
            "SELECT * FROM proposals WHERE status = 'pending' ORDER BY created_at DESC"
        )

    @app.post("/api/proposals/{proposal_id}/decide")
    async def decide_proposal(proposal_id: str, body: DecideBody,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "proposals", actor)
        return core.learning.decide_proposal(proposal_id, body.accept)

    @app.get("/api/curiosity")
    async def curiosity_pending(actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core)):
        return core.curiosity.pending_questions()

    @app.post("/api/curiosity/generate")
    async def curiosity_generate(actor: dict = Depends(get_actor),
                                 core: AgentCore = Depends(get_core),
                                 auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "curiosity", actor)
        out = await core.curiosity.generate_question()
        return out or {"question": None, "why": "no question this cycle"}

    @app.post("/api/curiosity/{proposal_id}/react")
    async def curiosity_react(proposal_id: str, body: ReactBody,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "curiosity", actor)
        return core.curiosity.react(proposal_id, body.interested)

    # -- scheduler ----------------------------------------------------------------------

    @app.get("/api/reminders")
    async def reminders(actor: dict = Depends(get_actor),
                        core: AgentCore = Depends(get_core)):
        return core.scheduler.list_reminders()

    @app.post("/api/reminders")
    async def add_reminder(body: ReminderBody, actor: dict = Depends(get_actor),
                           core: AgentCore = Depends(get_core),
                           auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "reminders", actor)
        return core.scheduler.add_reminder(body.message, body.due_at, body.repeat_seconds)

    @app.post("/api/reminders/fire-due")
    async def fire_due(actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core)):
        fired = core.scheduler.due_reminders()
        for item in fired:
            await core.event_bus.publish("notification",
                                         {"kind": "reminder", "message": item["message"]})
        return fired

    @app.get("/api/briefing")
    async def briefing(actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core)):
        pending = core.curiosity.pending_questions()
        question = pending[0]["question"] if pending else None
        return core.scheduler.briefing(curiosity_question=question)

    # -- activity, operations, tools --------------------------------------------------------

    @app.get("/api/activity")
    async def activity(limit: int = 100, actor: dict = Depends(get_actor),
                       core: AgentCore = Depends(get_core)):
        return core.db.query(
            "SELECT * FROM decision_log ORDER BY id DESC LIMIT ?", (min(limit, 500),)
        )

    @app.get("/api/usage")
    async def usage(actor: dict = Depends(get_actor),
                    core: AgentCore = Depends(get_core)):
        return {"calls_today": core.model.calls_today(),
                "daily_budget": core.config.daily_model_calls}

    @app.get("/api/operations")
    async def operations(actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core)):
        return {
            "awaiting_approval": core.tools.pending_approvals(),
            "needs_review": core.tools.operations_needing_review(),
        }

    @app.post("/api/operations/{op_id}/approve")
    async def approve_operation(op_id: str, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "operations_approve", actor, _stepup(request))
        return await core.tools.approve_operation(op_id)

    @app.post("/api/operations/{op_id}/decline")
    async def decline_operation(op_id: str, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "operations_approve", actor, _stepup(request))
        core.tools.decline_operation(op_id)
        return {"ok": True}

    @app.post("/api/operations/{op_id}/resolve")
    async def resolve_operation(op_id: str, body: ResolveBody, request: Request,
                                actor: dict = Depends(get_actor),
                                core: AgentCore = Depends(get_core),
                                auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "operations_resolve", actor, _stepup(request))
        core.tools.resolve_review(op_id, body.resolution, body.result)
        return {"ok": True}

    @app.get("/api/tools")
    async def tools_list(actor: dict = Depends(get_actor),
                         core: AgentCore = Depends(get_core)):
        return core.tools.list_tools()

    @app.patch("/api/tools/{tool_name}")
    async def tool_permission(tool_name: str, body: ToolPermBody, request: Request,
                              actor: dict = Depends(get_actor),
                              core: AgentCore = Depends(get_core),
                              auth: AuthorizationService = Depends(get_auth)):
        auth.check(request.method, "tools", actor, _stepup(request))
        core.tools.set_permission(tool_name, body.allowed)
        return {"tool": tool_name, "allowed": body.allowed}

    # -- security -----------------------------------------------------------------------------

    @app.post("/api/security/emergency-stop")
    async def emergency_stop(request: Request, actor: dict = Depends(get_actor),
                             core: AgentCore = Depends(get_core),
                             auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "emergency_stop", actor, _stepup(request))
        core.tools.emergency_stop()
        core.db.execute("UPDATE sessions SET revoked = 1 WHERE revoked = 0")
        await core.event_bus.publish("notification", {"kind": "emergency_stop"})
        return {"ok": True}

    @app.post("/api/security/emergency-stop/clear")
    async def emergency_stop_clear(request: Request, actor: dict = Depends(get_actor),
                                   core: AgentCore = Depends(get_core),
                                   auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "emergency_stop_clear", actor, _stepup(request))
        core.tools.clear_emergency_stop()
        return {"ok": True}

    @app.post("/api/consolidate")
    async def consolidate(body: dict, actor: dict = Depends(get_actor),
                          core: AgentCore = Depends(get_core),
                          auth: AuthorizationService = Depends(get_auth)):
        auth.check("POST", "consolidate", actor)
        conversation_id = body.get("conversation_id")
        if not conversation_id:
            raise HTTPException(400, "conversation_id required")
        stored = await core.consolidator.consolidate(conversation_id)
        return {"stored": stored}

    # -- SSE events -------------------------------------------------------------------------

    @app.get("/api/events", response_class=EventSourceResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
    async def events(request: Request, actor: dict = Depends(get_actor),
                     core: AgentCore = Depends(get_core)):
        queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAX)

        def on_event(payload: dict) -> None:
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                logger.warning("SSE queue overflow; dropping event")

        core.event_bus.subscribe("notification", on_event)
        core.event_bus.subscribe("conversation.turn", on_event)

        async def generator():
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    payload = await queue.get()
                    yield {"event": "message", "data": json.dumps(payload, default=str)}
            finally:
                core.event_bus.unsubscribe("notification", on_event)
                core.event_bus.unsubscribe("conversation.turn", on_event)

        return EventSourceResponse(generator(), ping=15)

    return app
