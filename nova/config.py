"""JSON configuration loading with validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ScoringWeights:
    """Weights for the autonomy scoring formula.

    score = (1 - C) * (wp*P + wu*U + wv*V + ws*S) / (1 - wc)
    """

    wp: float = 0.30
    wu: float = 0.20
    wv: float = 0.25
    ws: float = 0.15
    wc: float = 0.10

    def __post_init__(self) -> None:
        values = {
            "wp": self.wp, "wu": self.wu, "wv": self.wv,
            "ws": self.ws, "wc": self.wc,
        }
        for name, value in values.items():
            if value < 0:
                raise ConfigError(f"scoring weight {name} must be >= 0, got {value}")
        total = sum(values.values())
        if abs(total - 1.0) > 1e-9:
            raise ConfigError(f"scoring weights must sum to 1.0, got {total}")
        if self.wc >= 1:
            raise ConfigError(f"scoring weight wc must be < 1, got {self.wc}")


@dataclass
class AgentConfig:
    endpoint: str = "https://api.tokenlab.amd.com/v1"
    primary_model: str = "GLM-5.3-Flash"
    fallback_model: str = "DeepSeek-V4.1-Flash"
    autonomy_level: int = 1
    daily_model_calls: int = 200
    daily_autonomous_actions: int = 10
    max_tokens: int = 1500
    context_messages: int = 12
    dashboard_port: int = 8717
    quiet_hours: tuple[int, int] | None = None
    data_dir: str = "data"
    db_path: str = "data/nova.db"
    notes_dir: str = "data/notes"
    weights: ScoringWeights = field(default_factory=ScoringWeights)

    def __post_init__(self) -> None:
        if not isinstance(self.autonomy_level, int) or not 0 <= self.autonomy_level <= 4:
            raise ConfigError(f"autonomy_level must be an integer 0-4, got {self.autonomy_level!r}")
        if self.daily_model_calls < 1:
            raise ConfigError("daily_model_calls must be >= 1")
        if self.max_tokens < 64:
            raise ConfigError("max_tokens must be >= 64")

    def to_dict(self) -> dict[str, Any]:
        d = {
            "endpoint": self.endpoint,
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "autonomy_level": self.autonomy_level,
            "daily_model_calls": self.daily_model_calls,
            "daily_autonomous_actions": self.daily_autonomous_actions,
            "max_tokens": self.max_tokens,
            "context_messages": self.context_messages,
            "dashboard_port": self.dashboard_port,
            "quiet_hours": list(self.quiet_hours) if self.quiet_hours else None,
            "data_dir": self.data_dir,
            "db_path": self.db_path,
            "notes_dir": self.notes_dir,
            "scoring_weights": {
                "wp": self.weights.wp, "wu": self.weights.wu, "wv": self.weights.wv,
                "ws": self.weights.ws, "wc": self.weights.wc,
            },
        }
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AgentConfig":
        kwargs: dict[str, Any] = {}
        simple = {
            "endpoint", "primary_model", "fallback_model", "autonomy_level",
            "daily_model_calls", "daily_autonomous_actions", "max_tokens",
            "context_messages", "dashboard_port", "data_dir", "db_path", "notes_dir",
        }
        for key in simple:
            if key in raw:
                kwargs[key] = raw[key]
        if raw.get("quiet_hours") is not None:
            qh = raw["quiet_hours"]
            if not (
                isinstance(qh, list) and len(qh) == 2
                and all(isinstance(v, int) and 0 <= v <= 23 for v in qh)
            ):
                raise ConfigError("quiet_hours must be [start_hour, end_hour] integers in 0-23 or null")
            kwargs["quiet_hours"] = (qh[0], qh[1])
        if "scoring_weights" in raw:
            kwargs["weights"] = ScoringWeights(**raw["scoring_weights"])
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str | Path) -> "AgentConfig":
        p = Path(path)
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigError(f"config file {p} must contain a JSON object")
        return cls.from_dict(raw)
