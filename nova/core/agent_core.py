"""AgentCore: assembles every subsystem with its dependencies and lifecycle.

v1.1: real background lifecycle — reminder, autonomy and maintenance loops
run while the process is up and shut down cleanly; persisted autonomy level
overrides the config file; MCP servers connect from config/mcp_servers.json
(scrubbed env, trusted local code); emergency stop pauses background work
and cooperatively cancels in-flight tool operations.
"""

from __future__ import annotations

import asyncio
import json
import logging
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


class AgentCore:
    def __init__(self, config: AgentConfig | None = None,
                 base_dir: str | Path = ".") -> None:
        self.base_dir = Path(base_dir)
        self.config = config or AgentConfig.from_file(
            self.base_dir / "config" / "app.json")
        # Resolve relative data paths under base_dir consistently.
        for attr in ("data_dir", "db_path", "notes_dir"):
            value = Path(getattr(self.config, attr))
            if not value.is_absolute():
                setattr(self.config, attr, str(self.base_dir / value))
        Path(self.config.data_dir).mkdir(parents=True, exist_ok=True)

        self.db = Database(self.config.db_path)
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
        self.mcp = McpBridge(self.tools)
        self.autonomy = DeliberationEngine(self.db, self.config, self.tools,
                                           self.model)
        self.scheduler = Scheduler(self.db)
        self.curiosity = CuriosityEngine(self.db, self.config, self.memory,
                                         self.model)
        self._background_tasks: list[asyncio.Task] = []
        self._stopping = asyncio.Event()

    async def startup(self, start_background: bool = True) -> list[dict]:
        """Startup recovery + MCP connect + background lifecycle."""
        if not self.secrets.dashboard_token_exists():
            token = self.secrets.ensure_dashboard_token()
            # Shown exactly once at first boot; only the hash is persisted.
            print(f"[NOVA] first boot: dashboard token (save it now): {token}")
        recovered = await self.tools.recover()
        if recovered:
            logger.info("startup recovery resolved %d operations", len(recovered))
        await self._connect_configured_mcp()
        if start_background:
            self.start_background()
        return recovered

    async def _connect_configured_mcp(self) -> None:
        path = self.base_dir / "config" / "mcp_servers.json"
        if not path.exists():
            return
        try:
            servers = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("ignoring invalid mcp_servers.json: %s", exc)
            return
        if not isinstance(servers, list):
            logger.warning("mcp_servers.json must be a JSON array; ignoring")
            return
        for entry in servers:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            command = entry.get("command")
            if not name or not command:
                continue
            try:
                await self.mcp.connect(
                    str(name), str(command),
                    [str(a) for a in entry.get("args") or []],
                    env={str(k): str(v)
                         for k, v in (entry.get("env") or {}).items()},
                )
                logger.info("connected MCP server %s", name)
            except Exception as exc:  # noqa: BLE001 — MCP must not block boot
                logger.warning("MCP server %s failed to connect: %s", name, exc)

    # -- background lifecycle ---------------------------------------------------

    def start_background(self) -> None:
        if self._background_tasks:
            return
        self._stopping = asyncio.Event()
        self._background_tasks = [
            asyncio.create_task(self._reminder_loop(), name="nova-reminders"),
            asyncio.create_task(self._autonomy_loop(), name="nova-autonomy"),
            asyncio.create_task(self._maintenance_loop(),
                                name="nova-maintenance"),
        ]

    async def _sleep(self, seconds: float) -> bool:
        """Sleep interruptibly; returns True if stopping."""
        try:
            await asyncio.wait_for(self._stopping.wait(), timeout=seconds)
            return True
        except asyncio.TimeoutError:
            return False

    def _emergency_active(self) -> bool:
        return self.db.get_setting("emergency_stop") == "1"

    async def _reminder_loop(self) -> None:
        while not self._stopping.is_set():
            if await self._sleep(30):
                break
            if self._emergency_active():
                continue
            try:
                fired = self.scheduler.due_reminders()
                for item in fired:
                    await self.event_bus.publish(
                        "notification",
                        {"kind": "reminder", "message": item["message"]})
            except Exception:  # noqa: BLE001 — loop must survive
                logger.exception("reminder loop iteration failed")

    async def _autonomy_loop(self) -> None:
        while not self._stopping.is_set():
            if await self._sleep(300):
                break
            if self._emergency_active() or self.config.autonomy_level < 2:
                continue
            try:
                await self.autonomy.run_cycle()
            except Exception:  # noqa: BLE001
                logger.exception("autonomy loop iteration failed")

    async def _maintenance_loop(self) -> None:
        while not self._stopping.is_set():
            if await self._sleep(3600):
                break
            if self._emergency_active():
                continue
            try:
                self.learning.apply_decay()
                self.memory.prune()
                self.autonomy.review_stale_goals()
                if self.config.autonomy_level >= 1:
                    await self.curiosity.generate_question()
            except Exception:  # noqa: BLE001
                logger.exception("maintenance loop iteration failed")

    def emergency_stop(self) -> dict:
        """Emergency stop: cancel in-flight ops, pause background work."""
        summary = self.tools.emergency_stop()
        return summary

    async def shutdown(self) -> None:
        self._stopping.set()
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks,
                                 return_exceptions=True)
        self._background_tasks = []
        # Disconnect MCP servers (bridge API is sync-disconnect).
        clients = getattr(self.mcp, "_clients", {})
        for name in list(clients):
            try:
                self.mcp.disconnect(name)
            except Exception:  # noqa: BLE001
                logger.warning("MCP disconnect failed for %s", name)
        await self.model.aclose()
        self.db.close()
