"""Approval policy for the Phase 3 single-agent coding loop (v1.2).

Kai-approved policy, encoded as data + a pure decision function:

- default autonomy 3 (trusted, Kai 2026-12-31), trusted-project autonomy 3;
- sensitive operations ALWAYS step up to explicit approval, at any
  autonomy level (this is mandatory: it cannot be configured off);
- ``coding_git_push`` and ``coding_deps_install`` are disabled by
  default and only exist when explicitly enabled (and even then they
  are sensitive, so they still need step-up approval per use).

:meth:`EffectivePolicy.decision` mirrors the ToolRegistry autonomy gate
(``nova/core/tools.py``): agent ``low`` needs level >= 2, ``medium``
needs >= 3, ``sensitive`` always needs approval.  Unknown risk classes
are denied (fail closed) rather than queued.

Earned trust is advisory only.  :class:`EarnedTrustTracker` records
outcomes and may *recommend* that a human review a project for trusted
status; it holds no reference to the policy and can never change what
:meth:`ApprovalPolicy.resolve` returns.  Escalation is a human edit to
``trusted_projects``, never an automatic consequence of a success streak.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

#: Tools that always require step-up approval, whatever the autonomy level.
SENSITIVE_TOOLS = frozenset({
    "coding_delete_file",
    "coding_worktree_remove",
    "coding_git_commit",
    "coding_git_push",
    "coding_deps_install",
})

#: Tools that are not available at all unless explicitly enabled in policy.
DISABLED_BY_DEFAULT = frozenset({
    "coding_git_push",
    "coding_deps_install",
})

_VALID_RISK = ("low", "medium", "sensitive")
_MIN_AUTONOMY = 0
_MAX_AUTONOMY = 4


def _validate_autonomy(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if not _MIN_AUTONOMY <= value <= _MAX_AUTONOMY:
        raise ValueError(
            f"{name} must be between {_MIN_AUTONOMY} and {_MAX_AUTONOMY}, "
            f"got {value}")
    return value


def _validate_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class EffectivePolicy:
    """Resolved policy for one project: the only thing the loop consults.

    Immutable; a change of policy means resolving a new instance.
    ``sensitive_always_step_up`` exists for explicitness in logs/config
    dumps and is enforced ``True`` -- Kai's policy makes it mandatory.
    """

    autonomy_level: int
    trusted: bool
    push_enabled: bool
    install_enabled: bool
    sensitive_always_step_up: bool = True

    def __post_init__(self) -> None:
        _validate_autonomy("autonomy_level", self.autonomy_level)
        _validate_bool("trusted", self.trusted)
        _validate_bool("push_enabled", self.push_enabled)
        _validate_bool("install_enabled", self.install_enabled)
        if self.sensitive_always_step_up is not True:
            raise ValueError(
                "sensitive_always_step_up is mandatory and cannot be disabled")

    def decision(self, risk_class: Any) -> str:
        """Return ``"allow"``, ``"approval"`` or ``"deny"`` for a risk class.

        Mirrors the ToolRegistry gate for the agent actor.  Anything that
        is not exactly a known risk class (after case/whitespace
        normalisation) is denied: an unclassified operation must never
        be silently queued as if it were merely awaiting approval.
        """
        if not isinstance(risk_class, str):
            return "deny"
        risk = risk_class.strip().lower()
        if risk == "sensitive":
            return "approval"
        if risk == "medium":
            return "allow" if self.autonomy_level >= 3 else "approval"
        if risk == "low":
            return "allow" if self.autonomy_level >= 2 else "approval"
        return "deny"

    def decision_for_tool(self, tool_name: Any,
                          risk_class: Optional[str] = None) -> str:
        """Decision for a named coding tool.

        Disabled-by-default tools are denied outright while their enable
        flag is off (not merely approval-gated: they should not exist).
        Sensitive tools always need step-up approval.  Any other tool
        falls back to :meth:`decision` on its declared ``risk_class``;
        without one it is denied.
        """
        if not isinstance(tool_name, str) or not tool_name:
            return "deny"
        if tool_name == "coding_git_push" and not self.push_enabled:
            return "deny"
        if tool_name == "coding_deps_install" and not self.install_enabled:
            return "deny"
        if tool_name in SENSITIVE_TOOLS:
            return "approval"
        if risk_class is None:
            return "deny"
        return self.decision(risk_class)

    def to_dict(self) -> dict:
        """JSON-safe snapshot (for logs / job records)."""
        return {
            "autonomy_level": self.autonomy_level,
            "trusted": self.trusted,
            "push_enabled": self.push_enabled,
            "install_enabled": self.install_enabled,
            "sensitive_always_step_up": True,
        }


@dataclass
class ApprovalPolicy:
    """Standing approval policy; resolve per project before each job.

    Defaults are Kai's approved policy.  ``trusted_projects`` is the
    human-maintained allowlist that earns ``trusted_autonomy``; nothing
    adds to it automatically (see :class:`EarnedTrustTracker`).
    """

    default_autonomy: int = 3
    trusted_autonomy: int = 3
    sensitive_always_step_up: bool = True
    push_enabled: bool = False
    install_enabled: bool = False
    trusted_projects: Iterable[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        _validate_autonomy("default_autonomy", self.default_autonomy)
        _validate_autonomy("trusted_autonomy", self.trusted_autonomy)
        if self.sensitive_always_step_up is not True:
            raise ValueError(
                "sensitive_always_step_up is mandatory and cannot be disabled")
        _validate_bool("push_enabled", self.push_enabled)
        _validate_bool("install_enabled", self.install_enabled)
        object.__setattr__(self, "trusted_projects",
                           self._normalise_projects(self.trusted_projects))

    @staticmethod
    def _normalise_projects(projects: Any) -> frozenset:
        if isinstance(projects, (str, bytes)) or projects is None:
            raise ValueError(
                "trusted_projects must be an iterable of project ids, "
                "not a single string")
        normalised = set()
        for project_id in projects:
            if not isinstance(project_id, str) or not project_id.strip():
                raise ValueError(
                    f"trusted_projects entries must be non-empty strings, "
                    f"got {project_id!r}")
            normalised.add(project_id)
        return frozenset(normalised)

    def __setattr__(self, name: str, value: Any) -> None:
        # The mandatory parts of the policy stay mandatory after
        # construction too; a stray assignment must not weaken them.
        if name == "sensitive_always_step_up" and value is not True:
            raise ValueError(
                "sensitive_always_step_up is mandatory and cannot be disabled")
        if name in ("default_autonomy", "trusted_autonomy"):
            _validate_autonomy(name, value)
        elif name in ("push_enabled", "install_enabled"):
            _validate_bool(name, value)
        elif name == "trusted_projects":
            value = self._normalise_projects(value)
        object.__setattr__(self, name, value)

    def resolve(self, project_id: Optional[str]) -> EffectivePolicy:
        """Effective policy for ``project_id`` (``None`` = untrusted)."""
        trusted = project_id is not None and project_id in self.trusted_projects
        return EffectivePolicy(
            autonomy_level=(self.trusted_autonomy if trusted
                            else self.default_autonomy),
            trusted=trusted,
            push_enabled=self.push_enabled,
            install_enabled=self.install_enabled,
            sensitive_always_step_up=True,
        )

    def to_dict(self) -> dict:
        """JSON-safe representation (round-trips through :meth:`from_dict`)."""
        return {
            "default_autonomy": self.default_autonomy,
            "trusted_autonomy": self.trusted_autonomy,
            "sensitive_always_step_up": True,
            "push_enabled": self.push_enabled,
            "install_enabled": self.install_enabled,
            "trusted_projects": sorted(self.trusted_projects),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ApprovalPolicy":
        """Build from a mapping (e.g. parsed JSON config).

        Accepts the canonical :meth:`to_dict` keys plus the aliases used
        in ``config/coding.example.json`` (``default_autonomy_level``,
        ``trusted_project_autonomy_level``, ``sensitive_always_approval``,
        ``enable_install``).  Unknown keys raise rather than being
        silently ignored, so a typo cannot quietly change the policy.
        """
        if not isinstance(data, Mapping):
            raise ValueError("ApprovalPolicy.from_dict expects a mapping")
        aliases = {
            "default_autonomy_level": "default_autonomy",
            "trusted_project_autonomy_level": "trusted_autonomy",
            "sensitive_always_approval": "sensitive_always_step_up",
            "enable_install": "install_enabled",
        }
        canonical = {
            "default_autonomy", "trusted_autonomy",
            "sensitive_always_step_up", "push_enabled", "install_enabled",
            "trusted_projects",
        }
        kwargs: dict = {}
        for key, value in data.items():
            target = aliases.get(key, key)
            if target not in canonical:
                raise ValueError(f"unknown ApprovalPolicy key {key!r}")
            if target in kwargs:
                raise ValueError(
                    f"ApprovalPolicy key {target!r} given more than once "
                    f"(directly and/or via alias)")
            kwargs[target] = value
        return cls(**kwargs)


class EarnedTrustTracker:
    """Records job outcomes per project; advisory recommendations only.

    Deliberately holds no policy reference: recording any number of
    successes cannot change autonomy, enable push/install, or waive
    step-up approval.  The most it can do is tell a human that a project
    looks eligible for a trust review; a human then edits
    ``ApprovalPolicy.trusted_projects`` if they agree.
    """

    #: Successes (with zero failures) before a review is recommended.
    REVIEW_SUCCESS_THRESHOLD = 10

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats: dict = {}

    @staticmethod
    def _validate_project_id(project_id: Any) -> str:
        if not isinstance(project_id, str) or not project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        return project_id

    @staticmethod
    def _empty(project_id: str) -> dict:
        return {
            "project_id": project_id,
            "successes": 0,
            "failures": 0,
            "sensitive_successes": 0,
            "sensitive_failures": 0,
            "total": 0,
        }

    def record_outcome(self, project_id: str, success: bool, *,
                       sensitive: bool = False) -> dict:
        """Record one finished job outcome; returns the updated counts."""
        project_id = self._validate_project_id(project_id)
        if not isinstance(success, bool):
            raise ValueError("success must be a bool")
        if not isinstance(sensitive, bool):
            raise ValueError("sensitive must be a bool")
        with self._lock:
            counts = self._stats.setdefault(project_id, self._empty(project_id))
            if success:
                counts["successes"] += 1
                if sensitive:
                    counts["sensitive_successes"] += 1
            else:
                counts["failures"] += 1
                if sensitive:
                    counts["sensitive_failures"] += 1
            counts["total"] += 1
            return dict(counts)

    def stats(self, project_id: str) -> dict:
        """Counts for ``project_id`` (zeros if never recorded)."""
        project_id = self._validate_project_id(project_id)
        with self._lock:
            counts = self._stats.get(project_id)
            return dict(counts) if counts is not None else self._empty(project_id)

    def all_stats(self) -> dict:
        """Snapshot of every project's counts, keyed by project id."""
        with self._lock:
            return {pid: dict(counts)
                    for pid, counts in sorted(self._stats.items())}

    def recommendation(self, project_id: str) -> str:
        """Advisory string for a human; never changes any policy.

        ``eligible_for_review`` after >= 10 successes with zero failures;
        otherwise explains why not.  Acting on it is a human decision.
        """
        counts = self.stats(project_id)
        successes, failures = counts["successes"], counts["failures"]
        if failures:
            return (
                f"not_eligible: {failures} failure(s) recorded for "
                f"{project_id!r}; a human should review before any trust "
                f"change (advisory only, policy unchanged)")
        if successes >= self.REVIEW_SUCCESS_THRESHOLD:
            return (
                f"eligible_for_review: {successes} successes and no "
                f"failures for {project_id!r}; a human may consider adding "
                f"it to trusted_projects (advisory only, policy unchanged)")
        return (
            f"insufficient_history: {successes}/"
            f"{self.REVIEW_SUCCESS_THRESHOLD} successes and no failures "
            f"for {project_id!r} (advisory only, policy unchanged)")


__all__ = [
    "SENSITIVE_TOOLS",
    "DISABLED_BY_DEFAULT",
    "EffectivePolicy",
    "ApprovalPolicy",
    "EarnedTrustTracker",
]
