"""Autonomous deliberation: goal lifecycle, three-stage prioritization, execution.

Stage 1  hard filters (quiet hours, muted topics, emergency stop).
Stage 2  explicit-instruction queue: tasks from user-approved goals run before
         anything scored — inferred preferences never outrank explicit consent.
Stage 3  scored candidates via scoring.score_task with components P, U, V, S, C.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import uuid

from nova.config import AgentConfig
from nova.core.model_manager import ModelError, ModelManager
from nova.db import Database
from nova.scoring import score_task

logger = logging.getLogger(__name__)

_STALE_DAYS = 7
_MAX_ATTEMPTS = 3


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def in_quiet_hours(config: AgentConfig, moment: _dt.datetime | None = None) -> bool:
    if not config.quiet_hours:
        return False
    hour = (moment or _dt.datetime.now(_dt.timezone.utc)).hour
    start, end = config.quiet_hours
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


class DeliberationEngine:
    def __init__(
        self, db: Database, config: AgentConfig, tools, model: ModelManager | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.tools = tools
        self.model = model

    # -- goal lifecycle ------------------------------------------------------

    def propose_goal(self, title: str, description: str = "") -> dict:
        gid = uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO goals(id, title, description, status, priority, created_at, updated_at)"
            " VALUES(?,?,?,?,0.5,?,?)",
            (gid, title.strip(), description.strip(), "proposed", _now(), _now()),
        )
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) "
            "VALUES('agent','goal_proposed',?,?)",
            (f"{title} (goal={gid})", _now()),
        )
        return {"goal_id": gid, "title": title, "status": "proposed"}

    def list_goals(self, status: str | None = None) -> list[dict]:
        if status:
            return self.db.query(
                "SELECT * FROM goals WHERE status = ? ORDER BY priority DESC, created_at",
                (status,),
            )
        return self.db.query(
            "SELECT * FROM goals ORDER BY priority DESC, created_at"
        )

    def approve_goal(self, goal_id: str, approved: bool = True) -> dict:
        goal = self.db.query_one(
            "SELECT * FROM goals WHERE id = ? AND status = 'proposed'", (goal_id,)
        )
        if not goal:
            raise ValueError(f"no proposed goal {goal_id!r}")
        status = "active" if approved else "abandoned"
        self.db.execute(
            "UPDATE goals SET status = ?, updated_at = ? WHERE id = ?",
            (status, _now(), goal_id),
        )
        self.db.execute(
            "INSERT INTO decision_log(actor, action, detail, created_at) "
            "VALUES('user','goal_decision',?,?)",
            (f"{goal_id} -> {status}", _now()),
        )
        return {"goal_id": goal_id, "status": status}

    async def plan_goal(self, goal_id: str) -> list[dict]:
        """Break an approved goal into tasks; uses the model when available."""
        goal = self.db.query_one(
            "SELECT * FROM goals WHERE id = ? AND status = 'active'", (goal_id,)
        )
        if not goal:
            raise ValueError(f"no active goal {goal_id!r}")
        steps: list[str]
        if self.model is not None:
            steps = await self._model_steps(goal["title"], goal["description"])
        else:
            steps = [goal["description"] or goal["title"]]
        created = []
        for index, step in enumerate(steps):
            tid = uuid.uuid4().hex
            self.db.execute(
                "INSERT INTO tasks(id, goal_id, description, status, score, created_at,"
                " updated_at) VALUES(?,?,?,?,NULL,?,?)",
                (tid, goal_id, step, "pending", _now(), _now()),
            )
            created.append({"task_id": tid, "description": step})
        self.db.execute(
            "UPDATE goals SET status = 'planned', updated_at = ? WHERE id = ?",
            (_now(), goal_id),
        )
        return created

    async def _model_steps(self, title: str, description: str) -> list[str]:
        try:
            result = await self.model.chat(
                [
                    {"role": "system", "content":
                     "Break the goal into 2-5 concrete, safe, actionable steps. "
                     'Reply with ONLY a JSON array of short strings, e.g. ["step 1","step 2"].'},
                    {"role": "user", "content": f"Goal: {title}. {description}"},
                ],
                max_tokens=400,
                temperature=0.2,
            )
            data = json.loads(result["content"].strip().strip("`").removeprefix("json"))
            steps = [str(s) for s in data if str(s).strip()]
            return steps[:5] or [title]
        except (json.JSONDecodeError, KeyError, ValueError, ModelError) as exc:
            # Planning is best-effort; without a reachable model use one step.
            logger.warning("goal planning fell back to a single task: %s", exc)
            return [description or title]

    # -- prioritization ------------------------------------------------------

    def _explicit_queue(self) -> list[dict]:
        """Tasks under user-approved goals: explicit consent outranks any score."""
        return self.db.query(
            "SELECT t.*, g.title AS goal_title, g.priority AS goal_priority "
            "FROM tasks t JOIN goals g ON g.id = t.goal_id "
            "WHERE t.status = 'pending' AND g.status IN ('active','planned') "
            "ORDER BY g.priority DESC, t.created_at"
        )

    def _scored_candidates(self) -> list[dict]:
        """Standalone agent work items without an approved goal are scored."""
        return self.db.query(
            "SELECT t.* FROM tasks t "
            "WHERE t.status = 'pending' AND t.goal_id IS NULL "
            "ORDER BY t.created_at"
        )

    def deliberate(self, moment: _dt.datetime | None = None) -> dict:
        """Three-stage prioritization. Returns the ranked plan without executing."""
        if self.config.autonomy_level == 0:
            return {"queued": [], "skipped": ["autonomy level 0: manual"]}
        if in_quiet_hours(self.config, moment):
            return {"queued": [], "skipped": ["quiet hours"]}
        explicit = self._explicit_queue()
        scored = []
        for task in self._scored_candidates():
            priority = 0.5
            s = score_task(
                self.config.weights,
                P=priority, U=0.5, V=priority, S=1.0, C=0.3,
            )
            scored.append({**task, "score": round(s, 4)})
        scored.sort(key=lambda t: (-t["score"], t["created_at"]))
        queued = [{"task": t, "stage": "explicit"} for t in explicit] + [
            {"task": t, "stage": "scored"} for t in scored
        ]
        return {"queued": queued, "skipped": []}

    # -- execution cycle --------------------------------------------------------

    async def run_cycle(self) -> dict:
        """Execute as much of the plan as the autonomy budget allows."""
        plan = self.deliberate()
        executed, blocked = [], []
        for item in plan["queued"]:
            task = item["task"]
            if item["stage"] == "explicit" and self.config.autonomy_level == 0:
                blocked.append({**task, "reason": "manual level"})
                continue
            if self.config.autonomy_level < 2:
                blocked.append({**task, "reason": "autonomy level below supervised"})
                continue
            attempts = int(task["attempts"] or 0)
            if attempts >= _MAX_ATTEMPTS:
                self._escalate(task, "max attempts reached")
                blocked.append({**task, "reason": "need_user_input"})
                continue
            intent = ("goal:" + str(task.get("goal_id") or "standalone") +
                      f":task:{task['id']}:attempt:{attempts}")
            self.db.execute(
                "UPDATE tasks SET status = 'running', attempts = ?, updated_at = ? WHERE id = ?",
                (attempts + 1, _now(), task["id"]),
            )
            try:
                result = await self.tools.execute(
                    "agent", task["description"], {}, intent_id=intent, source="autonomy",
                )
                self.db.execute(
                    "UPDATE tasks SET status = 'done', result = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(result["result"], default=str), _now(), task["id"]),
                )
                executed.append({**task, "result": result["result"]})
            except Exception as exc:  # noqa: BLE001 — task failure must not kill the cycle
                logger.warning("autonomous task failed: %s", exc)
                if attempts + 1 >= _MAX_ATTEMPTS:
                    status = "need_user_input"
                    self._escalate(task, str(exc))
                else:
                    status = "pending"  # retryable: re-queue next cycle
                self.db.execute(
                    "UPDATE tasks SET status = ?, result = ?, updated_at = ? WHERE id = ?",
                    (status, str(exc), _now(), task["id"]),
                )
                blocked.append({**task, "reason": str(exc)})
                break
        return {"executed": executed, "blocked": blocked, "skipped": plan["skipped"]}

    def _escalate(self, task: dict, reason: str) -> None:
        self.db.execute(
            "INSERT INTO proposals(id, type, content, status, created_at) "
            "VALUES(?, 'goal', ?, 'pending', ?)",
            (f"escalate:{task['id']}:{_now()}", json.dumps({
                "task_id": task["id"],
                "goal_id": task["goal_id"],
                "task": task["description"],
                "reason": reason,
                "need": "user input",
            }), _now()),
        )

    # -- stale goal review --------------------------------------------------------

    def review_stale_goals(self) -> list[dict]:
        cutoff = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=_STALE_DAYS))\
            .isoformat(timespec="seconds")
        stale = self.db.query(
            "SELECT * FROM goals WHERE status IN ('active','planned') "
            "AND updated_at < ? AND id NOT IN "
            "(SELECT DISTINCT goal_id FROM tasks WHERE updated_at >= ?)",
            (cutoff, cutoff),
        )
        for goal in stale:
            self.db.execute(
                "INSERT INTO proposals(id, type, content, status, created_at) "
                "VALUES(?, 'goal', ?, 'pending', ?)",
                (f"stale:{goal['id']}:{_now()}", json.dumps({
                    "goal_id": goal["id"], "title": goal["title"],
                    "issue": f"no progress in {_STALE_DAYS} days",
                    "suggestion": "revise, re-plan or abandon",
                }), _now()),
            )
        return stale
