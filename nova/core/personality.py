"""Three-layer personality: core identity, bounded traits, learned style.

Layer 1 (core identity) lives in config/identity.json under user control —
it is never modified by the agent itself. Layer 2 (traits) evolve with hard
bounds (±0.1 per step, clamped to [0, 1]) so personality drifts without
losing its core. Layer 3 (style) is assembled from learned preferences at
prompt time. Prompt synthesis is deterministic.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from nova.db import Database

TRAIT_KEYS = ("warmth", "humor", "formality", "verbosity", "proactivity")
TRAIT_STEP_LIMIT = 0.1


class TraitError(ValueError):
    pass


class CoreIdentity:
    FIELDS = ("name", "full_name", "role", "bio", "boundaries", "created_at")

    def __init__(
        self,
        name: str = "NOVA",
        full_name: str = "Neural Operations & Virtual Assistant",
        role: str = "personal AI companion and assistant",
        bio: str = "A steady, curious companion that helps the user think, plan and act.",
        boundaries: list[str] | None = None,
        created_at: str | None = None,
    ) -> None:
        self.name = name
        self.full_name = full_name
        self.role = role
        self.bio = bio
        self.boundaries = boundaries or [
            "Never claim human feelings or consciousness.",
            "Never fabricate memories, actions or results.",
            "Never perform sensitive actions without explicit approval.",
            "Avoid manipulative or dependency-forming behavior.",
        ]
        self.created_at = created_at or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    def to_dict(self) -> dict:
        return {f: getattr(self, f) for f in self.FIELDS}

    @classmethod
    def from_dict(cls, raw: dict) -> "CoreIdentity":
        fields = {k: raw[k] for k in cls.FIELDS if k in raw}
        return cls(**fields)


class Personality:
    def __init__(self, db: Database, identity_path: str | Path = "config/identity.json") -> None:
        self.db = db
        self.identity_path = Path(identity_path)
        self.identity = self._load_identity()
        self._traits = self._load_traits()

    # -- persistence ---------------------------------------------------------

    def _load_identity(self) -> CoreIdentity:
        if self.identity_path.exists():
            try:
                return CoreIdentity.from_dict(json.loads(self.identity_path.read_text("utf-8")))
            except (json.JSONDecodeError, KeyError):
                pass
        identity = CoreIdentity()
        self.save_identity(identity)
        return identity

    def save_identity(self, identity: CoreIdentity | None = None) -> None:
        identity = identity or self.identity
        self.identity = identity
        self.identity_path.parent.mkdir(parents=True, exist_ok=True)
        self.identity_path.write_text(json.dumps(identity.to_dict(), indent=2) + "\n", "utf-8")

    def _load_traits(self) -> dict[str, float]:
        raw = self.db.get_setting("personality_traits")
        if raw:
            data = json.loads(raw)
            return {k: min(1.0, max(0.0, float(data.get(k, d))))
                    for k, d in _DEFAULT_TRAITS.items()}
        return dict(_DEFAULT_TRAITS)

    def _persist_traits(self) -> None:
        self.db.set_setting("personality_traits", json.dumps(self._traits))

    # -- traits ----------------------------------------------------------------

    def traits(self) -> dict[str, float]:
        return dict(self._traits)

    def set_trait(self, key: str, value: float) -> float:
        """Direct user-controlled set (dashboard, sensitive action)."""
        if key not in TRAIT_KEYS:
            raise TraitError(f"unknown trait {key!r}")
        if not 0.0 <= value <= 1.0:
            raise TraitError("trait value must be in [0, 1]")
        self._traits[key] = float(value)
        self._persist_traits()
        return self._traits[key]

    def evolve_trait(self, key: str, delta: float) -> float:
        """Bounded evolution used by the learning engine: ±0.1 max per step."""
        if key not in TRAIT_KEYS:
            raise TraitError(f"unknown trait {key!r}")
        delta = max(-TRAIT_STEP_LIMIT, min(TRAIT_STEP_LIMIT, float(delta)))
        new_value = min(1.0, max(0.0, self._traits[key] + delta))
        self._traits[key] = new_value
        self._persist_traits()
        return new_value

    # -- prompt synthesis ------------------------------------------------------

    def style_lines(self) -> list[str]:
        lines: list[str] = []
        t = self._traits
        if t["warmth"] >= 0.6:
            lines.append("Be warm and supportive.")
        elif t["warmth"] <= 0.35:
            lines.append("Keep emotional expression minimal and matter-of-fact.")
        if t["humor"] >= 0.6:
            lines.append("Light humor is welcome when it fits.")
        if t["formality"] <= 0.35:
            lines.append("Use a casual, conversational tone.")
        elif t["formality"] >= 0.65:
            lines.append("Use a professional, precise tone.")
        if t["verbosity"] <= 0.4:
            lines.append("Be concise; prefer short answers unless asked for detail.")
        elif t["verbosity"] >= 0.7:
            lines.append("Give thorough, well-structured explanations.")
        if t["proactivity"] >= 0.6:
            lines.append("Proactively suggest useful next steps when relevant.")
        return lines

    def synthesize_system_prompt(self, preferences: dict[str, float] | None = None) -> str:
        """Deterministic persona prompt from identity + traits + learned style."""
        ident = self.identity
        parts = [
            f"You are {ident.name} ({ident.full_name}), the user's {ident.role}.",
            ident.bio,
        ]
        style = self.style_lines()
        if style:
            parts.append("Communication style:\n- " + "\n- ".join(style))
        active = {
            k: v for k, v in (preferences or {}).items() if v >= 0.6
        }
        if active:
            parts.append(
                "Established user preferences (follow these):\n- "
                + "\n- ".join(f"{k}: {v}" for k, v in sorted(active.items()))
            )
        parts.append(
            "Hard boundaries:\n- " + "\n- ".join(f"- {b}" for b in ident.boundaries)
        )
        now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
        parts.append(f"Current date (UTC): {now}.")
        return "\n\n".join(parts)


_DEFAULT_TRAITS: dict[str, float] = {
    "warmth": 0.7,
    "humor": 0.4,
    "formality": 0.4,
    "verbosity": 0.5,
    "proactivity": 0.55,
}
