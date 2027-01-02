"""AgentCore: assembles every subsystem with its dependencies and lifecycle.

v1.1: real background lifecycle — reminder, autonomy and maintenance loops
run while the process is up and shut down cleanly; persisted autonomy level
overrides the config file; MCP servers connect from config/mcp_servers.json
(scrubbed env, trusted local code); emergency stop pauses background work
and cooperatively cancels in-flight tool operations.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import uuid
import logging
import os
from pathlib import Path

from nova.config import AgentConfig
from nova.core.autonomy import DeliberationEngine
from nova.core.consolidation import Consolidator
from nova.core.conversation import ConversationEngine
from nova.core.curiosity import CuriosityEngine
from nova.core.event_bus import EventBus
from nova.core.learning import LearningEngine
from nova.core.mcp_client import McpBridge
from nova.core.memory import MemoryStore
from nova.core.model_manager import ModelManager
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.core.scheduler import Scheduler
from nova.core.tools import ToolRegistry
from nova.credentials import SecretStore
from nova.db import Database

logger = logging.getLogger(__name__)


def _default_base_dir() -> Path:
    """Stable home for config/data/secrets, independent of launch cwd.

    Previously base_dir defaulted to "." so starting NOVA from a
    different directory silently created a fresh database (history,
    memories and settings appeared lost). Resolution order:
    $NOVA_HOME, then cwd if it already looks like a NOVA home
    (config/ or data/ present), else the project root containing
    the nova package.
    """
    env = os.environ.get("NOVA_HOME")
    if env:
        return Path(env)
    cwd = Path.cwd()
    if (cwd / "config").is_dir() or (cwd / "data").is_dir():
        return cwd
    return Path(__file__).resolve().parents[2]


class AgentCore:
    def __init__(self, config: AgentConfig | None = None,
                 base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None \
            else _default_base_dir()
        self.config = config or AgentConfig.from_file(
            self.base_dir / "config" / "app.json")
        # Resolve relative data paths under base_dir consistently.
        for attr in ("data_dir", "db_path", "notes_dir"):
            value = Path(getattr(self.config, attr))
            if not value.is_absolute():
                setattr(self.config, attr, str(self.base_dir / value))
        Path(self.config.data_dir).mkdir(parents=True, exist_ok=True)

        self.db = Database(self.config.db_path)
        # Termux diagnosis: if history "is not saving", the first
        # question is which DB file this process opened (launch cwd
        # can select a different base dir).  Log it once at startup.
        logger.info("NOVA database: %s (base_dir=%s)",
                    self.config.db_path, self.base_dir)
        # Persisted autonomy level (dashboard PATCH) wins over the file, so
        # lowering it for safety survives restarts (review M8).
        persisted = self.db.get_setting("autonomy_level")
        if persisted is not None:
            try:
                level = int(persisted)
                if 0 <= level <= 4:
                    self.config.autonomy_level = level
            except ValueError:
                logger.warning("ignoring invalid persisted autonomy_level %r",
                               persisted)
        self.secrets = SecretStore(self.base_dir / "config" / "secrets.json")
        self.event_bus = EventBus()
        self.personality = Personality(
            self.db, self.base_dir / "config" / "identity.json")
        self.memory = MemoryStore(self.db)
        self.retriever = Retriever(self.db, self.memory)
        self.model = ModelManager(self.config, self.db, self.secrets)
        self.learning = LearningEngine(self.db, self.personality)
        self.conversation = ConversationEngine(
            self.db, self.config, self.personality, self.memory,
            self.retriever, self.model, self.event_bus,
        )
        self.consolidator = Consolidator(self.memory, self.model,
                                         self.conversation)
        self.tools = ToolRegistry(self.config, self.db)
        self.tools.register_builtins()
        from nova.files import FileManager, register_file_tools
        self.files = FileManager(Path(self.config.data_dir) / "files")
        register_file_tools(self.tools, self.files)
        from nova.exec_tools import register_execution_tools
        register_execution_tools(self.tools, self.files)
        # Phone control (Android accessibility companion): toggle +
        # session + blocklist gates live in PhoneControlManager;
        # tools seed disabled, Kai enables them when pairing.
        from nova.phone_control import (PhoneControlManager,
                                        register_phone_tools)
        self.phone = PhoneControlManager(self.base_dir, self.db)
        register_phone_tools(self.tools, self.phone)
        # F-B7 actor authentication: one server-side authority for the
        # tool registry, memory boundaries, and conversation.  Secret
        # lives in the data dir (0600), never in model/tool context.
        from nova.core.actor_auth import ActorAuthority
        self.actor_authority = ActorAuthority.from_secret_file(
            Path(self.config.data_dir) / "actor_secret")
        self.tools.actor_authority = self.actor_authority
        self.memory.actor_authority = self.actor_authority
        self.conversation.actor_authority = self.actor_authority
        self.conversation.tool_registry = self.tools
        self.conversation.file_manager = self.files
        self.mcp = McpBridge(self.tools)
        from nova.extensions import ExtensionManager
        self.extensions = ExtensionManager(self.base_dir, self.tools,
                                           self.mcp)
        self.extensions.register_custom_tools()
        self.conversation.skills_provider = \
            self.extensions.skills_prompt_block
        self.autonomy = DeliberationEngine(self.db, self.config, self.tools,
                                           self.model)
        self.conversation.goal_proposer = self.autonomy.propose_goal
        self.conversation.emergency_stop = self.emergency_stop
        self.scheduler = Scheduler(self.db)
        self.curiosity = CuriosityEngine(self.db, self.config, self.memory,
                                         self.model)
        self.conversation.learning = self.learning
        self.conversation.consolidator = self.consolidator
        self.conversation.scheduler = self.scheduler
        self.conversation.curiosity = self.curiosity
        self._background_tasks: list[asyncio.Task] = []
        self._stopping = asyncio.Event()

    async def startup(self, start_background: bool = True) -> list[dict]:
        """Startup recovery + MCP connect + background lifecycle."""
        if not self.secrets.dashboard_token_exists():
            token = self.secrets.ensure_dashboard_token()
            # Shown exactly once at first boot; only the hash is persisted.
            print(f"[NOVA] first boot: dashboard token (save it now): {token}")
        recovered = await self.tools.recover()
        # Reconcile tasks whose operations recovery just resolved (B10).
        try:
            self.autonomy.recover_running_tasks()
        except Exception:  # noqa: BLE001
            logger.exception("task recovery failed")
        if recovered:
            logger.info("startup recovery resolved %d operations", len(recovered))
        await self._connect_configured_mcp()
        if start_background:
            self.start_background()
        return recovered

    async def _connect_configured_mcp(self) -> None:
        # Only enabled entries auto-connect; servers added through the
        # Extensions UI start disabled and connect on explicit test/enable.
        for entry in self.extensions.startup_mcp_entries():
            try:
                await self.mcp.connect(entry["name"], entry["command"],
                                       entry["args"], env=entry["env"])
                logger.info("connected MCP server %s", entry["name"])
            except Exception as exc:  # noqa: BLE001 — MCP must not block boot
                logger.warning("MCP server %s failed to connect: %s",
                               entry["name"], exc)

    # -- background lifecycle ---------------------------------------------------

    def start_background(self) -> None:
        # Restartable: dead/finished supervisors are replaced (B13).
        self._background_tasks = [
            t for t in self._background_tasks if not t.done()]
        if self._background_tasks:
            return
        self._stopping = asyncio.Event()
        self._background_tasks = [
            asyncio.create_task(
                self._supervise("reminders", self._reminder_loop),
                name="nova-reminders"),
            asyncio.create_task(
                self._supervise("autonomy", self._autonomy_loop),
                name="nova-autonomy"),
            asyncio.create_task(
                self._supervise("maintenance", self._maintenance_loop),
                name="nova-maintenance"),
        ]

    async def _supervise(self, name, factory) -> None:
        backoff = 1.0
        while not self._stopping.is_set():
            try:
                await factory()
                if self._stopping.is_set():
                    return
                logger.warning("background loop %s exited; restarting", name)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("background loop %s crashed; restarting", name)
            if await self._sleep(backoff):
                return
            backoff = min(backoff * 2, 30.0)

    async def _sleep(self, seconds: float) -> bool:
        """Sleep interruptibly; returns True if stopping."""
        try:
            await asyncio.wait_for(self._stopping.wait(), timeout=seconds)
            return True
        except asyncio.TimeoutError:
            return False

    def _emergency_active(self) -> bool:
        return self.db.get_setting("emergency_stop") == "1"

    # -- durable reminder delivery (B13) -----------------------------------
    # Pending notifications persist in settings until acked via
    # POST /api/notifications/{id}/ack; SSE replays them on connect.
    _PENDING_KEY = "pending_reminder_notifications"

    def pending_notifications(self) -> list[dict]:
        raw = self.db.get_setting(self._PENDING_KEY)
        try:
            data = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            return []
        return data if isinstance(data, list) else []

    def _store_pending(self, items: list[dict]) -> None:
        # No silent truncation: dropping the oldest unacked intent would
        # lose a notification whose reminder is already claimed fired.
        # Growth is bounded by acks; an ever-growing list means acks are
        # broken, which must be visible, not papered over by data loss.
        self.db.set_setting(self._PENDING_KEY, json.dumps(items))

    def ack_notification(self, delivery_id: str) -> bool:
        # Transactional read-modify-write: concurrent ack/deliver must
        # not lose or resurrect notifications (lost-update race).
        with self.db.tx():
            items = self.pending_notifications()
            kept = [i for i in items if i.get("delivery_id") != delivery_id]
            if len(kept) == len(items):
                return False
            self._store_pending(kept)
            return True

    async def deliver_due_reminders(self) -> list[dict]:
        """Claim due reminders and persist delivery intent atomically.

        The outbox intent (pending notification) and the scheduler claim
        (status='fired' / advanced due_at) commit in ONE transaction, so
        there is no crash window between them:

        - crash before commit: both roll back; the reminder is still
          scheduled and fires (with a fresh intent) on a later pass;
        - crash after commit, before publish/ack: the intent is durable
          and is republished on the next pass / SSE connect until acked.

        Intent selection uses the scheduler's own parsed due rows and
        the exact moment passed to ``due_reminders``, so the intent set
        and the claimed set cannot diverge (the previous string-compare
        ``due_at <= now`` query missed legacy-naive/offset timestamps
        the scheduler would still claim, losing those notifications if
        the process died after the claim). No schema change needed: the
        outbox already lives in ``settings``.
        """
        moment = _dt.datetime.now(_dt.timezone.utc)
        now = moment.isoformat(timespec="seconds")
        with self.db.tx():
            pending = self.pending_notifications()
            known = {(i.get("reminder_id"), i.get("due_at")) for i in pending}
            for due_dt, row in self.scheduler._scheduled_rows():  # noqa: SLF001
                if due_dt is None or due_dt > moment:
                    continue  # poison rows are quarantined by the claim
                if (row["id"], row["due_at"]) not in known:
                    pending.append({
                        "delivery_id": uuid.uuid4().hex,
                        "reminder_id": row["id"], "due_at": row["due_at"],
                        "kind": "reminder", "message": row["message"],
                        "created_at": now})
                    known.add((row["id"], row["due_at"]))
            self._store_pending(pending)
            fired = self.scheduler.due_reminders(moment)
        # Publish ALL pending every pass: unacked intents must replay
        # even when unrelated reminders fired this pass (asymmetry bug
        # starved older pending notifications until a quiet pass).
        for item in self.pending_notifications():
            await self.event_bus.publish("notification", dict(item))
        return fired

    async def _reminder_loop(self) -> None:
        while not self._stopping.is_set():
            if not self._emergency_active():
                try:
                    await self.deliver_due_reminders()
                except Exception:  # noqa: BLE001 — loop must survive
                    logger.exception("reminder loop iteration failed")
            if await self._sleep(30):
                break

    async def _autonomy_loop(self) -> None:
        while not self._stopping.is_set():
            if not self._emergency_active() and self.config.autonomy_level >= 1:
                try:
                    # Level 1: queue approved-goal (explicit) tasks for
                    # approval unattended; tool gate prevents execution.
                    # Level >=2: full cycle.
                    await self.autonomy.run_cycle(
                        explicit_only=self.config.autonomy_level == 1)
                except Exception:  # noqa: BLE001
                    logger.exception("autonomy loop iteration failed")
            if await self._sleep(300):
                break

    def _setting_enabled(self, key: str) -> bool:
        raw = self.db.get_setting(key)
        if raw is not None:
            return raw == "1"  # explicit DB "0" overrides config default
        return bool(getattr(self.config, key, False))

    async def _maintenance_loop(self) -> None:
        first = True
        while not self._stopping.is_set():
            if not self._emergency_active():
                try:
                    # A6: decay/prune are OPT-IN (default off). Enable via
                    # settings maintenance_decay_enabled=1 /
                    # maintenance_prune_enabled=1. Nothing is destroyed
                    # by default.
                    if self._setting_enabled("maintenance_decay_enabled"):
                        # Opt-in is on: pass enabled=True or apply_decay
                        # is a documented no-op.
                        self.learning.apply_decay(enabled=True)
                        logger.info("maintenance: preference decay applied")
                    if self._setting_enabled("maintenance_prune_enabled"):
                        keep = 500
                        try:
                            keep = max(500, int(self.db.get_setting(
                                "maintenance_prune_keep_max") or 500))
                        except ValueError:
                            pass
                        pruned = self.memory.prune(keep_max=keep, enabled=True)
                        logger.info("maintenance: pruned %s memories", pruned)
                    if self._setting_enabled("retention_enabled"):
                        days = 90
                        try:
                            days = max(1, int(self.db.get_setting(
                                "retention_days") or 90))
                        except ValueError:
                            pass
                        self.db.prune_retention(days)
                    self.autonomy.review_stale_goals()
                    # Curiosity is model spend: not on the immediate pass.
                    if not first and self.config.autonomy_level >= 1:
                        await self.curiosity.generate_question()
                except Exception:  # noqa: BLE001
                    logger.exception("maintenance loop iteration failed")
            first = False
            if await self._sleep(3600):
                break

    def emergency_stop(self) -> dict:
        """Emergency stop: cancel in-flight ops, pause background work.

        Also propagates to registered compute backends (agent-side
        stop), not just the local tool registry.
        """
        from nova.compute.tools_integration import propagate_emergency_stop
        status = propagate_emergency_stop(self.tools)
        summary = dict(status.get("registry_summary") or {})
        summary["compute_propagation"] = status
        # Match the dashboard stop: no session survives an emergency.
        self.db.execute("UPDATE sessions SET revoked = 1 WHERE revoked = 0")
        # Phone control too: toggle off + phone session cleared.
        try:
            self.phone.stop(actor="system")
        except Exception:  # noqa: BLE001 -- stop must not fail on this
            logger.exception("phone stop during emergency stop failed")
        return summary

    async def shutdown(self) -> None:
        self._stopping.set()
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks,
                                 return_exceptions=True)
        self._background_tasks = []
        # Disconnect MCP servers, awaiting each close: the sync
        # disconnect() only schedules client.close() as a task, which
        # loop exit could abandon (subprocess/transport leak).
        clients = getattr(self.mcp, "_clients", {})
        for name in list(clients):
            try:
                disconnect_async = getattr(self.mcp, "disconnect_async", None)
                if disconnect_async is not None:
                    await disconnect_async(name)
                else:
                    self.mcp.disconnect(name)
            except Exception:  # noqa: BLE001
                logger.warning("MCP disconnect failed for %s", name)
        await self.model.aclose()
        self.db.close()
