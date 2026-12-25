"""AgentCore: assembles every subsystem with its dependencies and lifecycle."""

from __future__ import annotations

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
    def __init__(self, config: AgentConfig | None = None, base_dir: str | Path = ".") -> None:
        self.base_dir = Path(base_dir)
        self.config = config or AgentConfig.from_file(self.base_dir / "config" / "app.json")
        Path(self.config.data_dir).mkdir(parents=True, exist_ok=True)

        self.db = Database(self.base_dir / self.config.db_path)
        self.secrets = SecretStore(self.base_dir / "config" / "secrets.json")
        self.event_bus = EventBus()
        self.personality = Personality(self.db, self.base_dir / "config" / "identity.json")
        self.memory = MemoryStore(self.db)
        self.retriever = Retriever(self.db, self.memory)
        self.model = ModelManager(self.config, self.db, self.secrets)
        self.learning = LearningEngine(self.db, self.personality)
        self.conversation = ConversationEngine(
            self.db, self.config, self.personality, self.memory,
            self.retriever, self.model, self.event_bus,
        )
        self.consolidator = Consolidator(self.memory, self.model, self.conversation)
        self.tools = ToolRegistry(self.config, self.db)
        self.tools.register_builtins()
        self.mcp = McpBridge(self.tools)
        self.autonomy = DeliberationEngine(self.db, self.config, self.tools, self.model)
        self.scheduler = Scheduler(self.db)
        self.curiosity = CuriosityEngine(self.db, self.config, self.memory, self.model)

    async def startup(self) -> list[dict]:
        """Startup recovery: resolve operations a crash left in `running`."""
        if not self.secrets.dashboard_token_exists():
            token = self.secrets.ensure_dashboard_token()
            # Shown exactly once at first boot; only the hash is persisted.
            print(f"[NOVA] first boot: dashboard token (save it now): {token}")
        recovered = await self.tools.recover()
        if recovered:
            logger.info("startup recovery resolved %d operations", len(recovered))
        return recovered

    async def shutdown(self) -> None:
        await self.model.aclose()
        self.db.close()
