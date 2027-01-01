"""JSON configuration loading with validation.

v1.1 (M11): every field is type- and range-checked. The model endpoint must
be HTTPS (plain HTTP is only allowed for explicit loopback hosts) and must
not embed credentials, because the API key and full conversation context are
sent to it. Scoring weights must be finite numbers.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class ConfigError(ValueError):
    pass


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(name: str, value: Any, lo: int, hi: int | None = None) -> int:
    if not _is_int(value):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    if value < lo or (hi is not None and value > hi):
        bound = f"{lo}-{hi}" if hi is not None else f">= {lo}"
        raise ConfigError(f"{name} must be {bound}, got {value}")
    return value


def _require_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string, got {value!r}")
    return value


_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")


def _validate_hostname(hostname: str, endpoint: str) -> None:
    """Reject space/underscore/empty-label hosts urlparse happily accepts.

    A hostname with a space (or other non-DNS characters) would either
    fail obscurely at request time or, worse, be interpreted differently
    by the HTTP client than by this validator.
    """
    try:
        ipaddress.ip_address(hostname)
        return  # IPv4 / IPv6 literal (urlparse strips [] for IPv6)
    except ValueError:
        pass
    host = hostname[:-1] if hostname.endswith(".") else hostname
    if not host or len(host) > 253:
        raise ConfigError(f"endpoint host is invalid, got {endpoint!r}")
    for label in host.split("."):
        if not label or len(label) > 63 or not _HOST_LABEL.fullmatch(label):
            raise ConfigError(f"endpoint host is invalid, got {endpoint!r}")


def _validate_endpoint(value: Any) -> str:
    endpoint = _require_nonempty_str("endpoint", value)
    # No whitespace/control characters anywhere (incl. in the host or
    # path): clients strip/encode them inconsistently, which is exactly
    # how validator-vs-client URL confusion happens.
    if endpoint != endpoint.strip() or any(
            ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F
            for ch in endpoint):
        raise ConfigError(
            f"endpoint must not contain whitespace or control characters, "
            f"got {endpoint!r}"
        )
    # Query/fragment have no business on a model base endpoint: a query
    # could smuggle parameters past review, a fragment is silently
    # dropped by clients (validator/client disagreement).
    if "?" in endpoint or "#" in endpoint:
        raise ConfigError(
            f"endpoint must not contain a query string or fragment, "
            f"got {endpoint!r}"
        )
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ConfigError(
            f"endpoint must be an https URL with a host, got {endpoint!r}"
        )
    if parsed.username or parsed.password:
        raise ConfigError("endpoint must not embed credentials in the URL")
    _validate_hostname(parsed.hostname, endpoint)
    try:
        port = parsed.port  # raises ValueError for >65535 / non-numeric
    except ValueError as exc:
        raise ConfigError(
            f"endpoint port is invalid, got {endpoint!r}") from exc
    if port is not None and not 1 <= port <= 65_535:
        raise ConfigError(
            f"endpoint port must be 1-65535, got {port} in {endpoint!r}")
    if parsed.scheme == "http" and parsed.hostname not in _LOOPBACK_HOSTS:
        raise ConfigError(
            "endpoint must use https (http is only allowed for localhost/127.0.0.1/::1)"
        )
    return endpoint


def _validate_timezone(value: Any) -> str:
    tz = _require_nonempty_str("timezone", value)
    # UTC aliases resolve without any tz database (Termux ships none, and
    # ZoneInfo("UTC") crashing there blocked dashboard startup). Other
    # IANA names raise an actionable ConfigError when tzdata is missing
    # rather than silently running in the wrong timezone.
    from nova.timezones import TimezoneUnavailable, resolve_timezone
    try:
        resolve_timezone(tz)
    except TimezoneUnavailable as exc:
        raise ConfigError(str(exc)) from exc
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return tz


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
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(
                    f"scoring weight {name} must be a number, got {value!r}"
                )
            if not math.isfinite(value):
                raise ConfigError(f"scoring weight {name} must be finite, got {value}")
            if value < 0:
                raise ConfigError(f"scoring weight {name} must be >= 0, got {value}")
            object.__setattr__(self, name, float(value))
        if self.wc >= 1:
            raise ConfigError(f"scoring weight wc must be < 1, got {self.wc}")
        total = sum(values.values())
        if abs(total - 1.0) > 1e-9:
            raise ConfigError(f"scoring weights must sum to 1.0, got {total}")


_PROVIDER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def validate_provider(value: Any) -> str:
    """Provider id slug (amd-tokenlab, openai, localhost, custom, ...).

    The provider only labels which OpenAI-compatible endpoint the
    settings UI configured; routing still uses endpoint + model names.
    """
    provider = _require_nonempty_str("provider", value).strip()
    if not _PROVIDER_RE.fullmatch(provider):
        raise ConfigError(
            "provider must be a slug of letters/digits/._- (max 64 chars)")
    return provider


def validate_endpoint(value: Any) -> str:
    """Public wrapper for endpoint validation (settings UI reuse)."""
    return _validate_endpoint(value)


@dataclass
class AgentConfig:
    endpoint: str = "https://api.tokenlab.amd.com/v1"
    # Provider label for the configured endpoint (settings UI). The
    # endpoint + model fields remain the routing truth; existing
    # configs without a provider default to the TokenLab endpoint's.
    provider: str = "amd-tokenlab"
    # DeepSeek is primary for chat/structured output: live verification
    # showed GLM-5.3-Flash reasoning overhead truncates/empties small
    # completions, while DeepSeek answered cleanly with 0 reasoning
    # tokens and faster. GLM remains the reasoning model (generous
    # max_tokens enforced in ModelManager) and the chat fallback.
    # Existing user configs keep their explicit values; only defaults
    # changed (see docs/MODEL_BEHAVIOR.md migration note).
    primary_model: str = "DeepSeek-V4.1-Flash"
    fallback_model: str = "GLM-5.3-Flash"
    structured_model: str = "DeepSeek-V4.1-Flash"
    reasoning_model: str = "GLM-5.3-Flash"
    autonomy_level: int = 3  # Kai 2026-12-31: trusted by default; sensitive still step-up
    # Legacy budget: successful model calls per day. Kept for compatibility;
    # daily_successful_model_calls defaults to this when unset.
    daily_model_calls: int = 200
    # Total model request attempts per day (including retries/failures).
    daily_model_requests: int = 400
    # Successful model calls per day; None means "use daily_model_calls".
    daily_successful_model_calls: int | None = None
    # Total (prompt+completion) token budget per day.
    daily_token_budget: int = 500_000
    daily_autonomous_actions: int = 10
    max_tokens: int = 1500
    context_messages: int = 12
    dashboard_port: int = 8717
    quiet_hours: tuple[int, int] | None = None
    timezone: str = "UTC"
    data_dir: str = "data"
    db_path: str = "data/nova.db"
    notes_dir: str = "data/notes"
    weights: ScoringWeights = field(default_factory=ScoringWeights)
    # Optional egress allowlist for approved chat network/install
    # commands. Empty = exact-argv approval authorises that host;
    # non-empty = host must match (exact or *.domain) even approved.
    egress_allowlist: tuple = ()
    # Photo vision allowlist: model names the operator has verified
    # accept OpenAI-compatible image_url data-URI parts at the
    # configured endpoint. Empty (default) = no model is assumed
    # vision-capable, so uploaded image bytes are never sent remotely
    # (metadata-only fallback with an honest note). Add e.g.
    # "vision_models": ["<model>"] only after verifying the provider.
    vision_models: tuple = ()

    def __post_init__(self) -> None:
        self.provider = validate_provider(self.provider)
        self.endpoint = _validate_endpoint(self.endpoint)
        self.primary_model = _require_nonempty_str("primary_model", self.primary_model)
        self.fallback_model = _require_nonempty_str("fallback_model", self.fallback_model)
        self.structured_model = _require_nonempty_str(
            "structured_model", self.structured_model)
        self.reasoning_model = _require_nonempty_str(
            "reasoning_model", self.reasoning_model)
        self.autonomy_level = _require_int("autonomy_level", self.autonomy_level, 0, 4)
        self.daily_model_calls = _require_int("daily_model_calls", self.daily_model_calls, 1)
        self.daily_model_requests = _require_int(
            "daily_model_requests", self.daily_model_requests, 1
        )
        if self.daily_successful_model_calls is not None:
            self.daily_successful_model_calls = _require_int(
                "daily_successful_model_calls", self.daily_successful_model_calls, 1
            )
        self.daily_token_budget = _require_int("daily_token_budget", self.daily_token_budget, 1)
        self.daily_autonomous_actions = _require_int(
            "daily_autonomous_actions", self.daily_autonomous_actions, 0
        )
        self.max_tokens = _require_int("max_tokens", self.max_tokens, 64, 100_000)
        self.context_messages = _require_int("context_messages", self.context_messages, 1, 200)
        self.dashboard_port = _require_int("dashboard_port", self.dashboard_port, 1, 65_535)
        if self.quiet_hours is not None:
            qh = self.quiet_hours
            if not (
                isinstance(qh, (list, tuple)) and len(qh) == 2
                and all(_is_int(v) and 0 <= v <= 23 for v in qh)
            ):
                raise ConfigError(
                    "quiet_hours must be [start_hour, end_hour] integers in 0-23 or null"
                )
            self.quiet_hours = (qh[0], qh[1])
        self.timezone = _validate_timezone(self.timezone)
        self.data_dir = _require_nonempty_str("data_dir", self.data_dir)
        self.db_path = _require_nonempty_str("db_path", self.db_path)
        self.notes_dir = _require_nonempty_str("notes_dir", self.notes_dir)
        if isinstance(self.egress_allowlist, (str, bytes)) or not isinstance(
                self.egress_allowlist, (list, tuple)):
            raise ConfigError("egress_allowlist must be a list of hostnames")
        hosts = []
        for h in self.egress_allowlist:
            if not isinstance(h, str) or not h.strip() or "/" in h or " " in h:
                raise ConfigError(f"egress_allowlist entry {h!r} is not a hostname")
            hosts.append(h.strip().lower())
        self.egress_allowlist = tuple(hosts)
        if isinstance(self.vision_models, (str, bytes)) or not isinstance(
                self.vision_models, (list, tuple)):
            raise ConfigError("vision_models must be a list of model names")
        vision = []
        for m in self.vision_models:
            if not isinstance(m, str) or not m.strip():
                raise ConfigError(
                    f"vision_models entry {m!r} is not a model name")
            if m.strip() not in vision:
                vision.append(m.strip())
        self.vision_models = tuple(vision)
        if not isinstance(self.weights, ScoringWeights):
            raise ConfigError(f"weights must be ScoringWeights, got {self.weights!r}")

    @property
    def successful_call_budget(self) -> int:
        """Effective successful-calls budget (falls back to daily_model_calls)."""
        if self.daily_successful_model_calls is not None:
            return self.daily_successful_model_calls
        return self.daily_model_calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "endpoint": self.endpoint,
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "structured_model": self.structured_model,
            "reasoning_model": self.reasoning_model,
            "autonomy_level": self.autonomy_level,
            "egress_allowlist": list(self.egress_allowlist),
            "vision_models": list(self.vision_models),
            "daily_model_calls": self.daily_model_calls,
            "daily_model_requests": self.daily_model_requests,
            "daily_successful_model_calls": self.daily_successful_model_calls,
            "daily_token_budget": self.daily_token_budget,
            "daily_autonomous_actions": self.daily_autonomous_actions,
            "max_tokens": self.max_tokens,
            "context_messages": self.context_messages,
            "dashboard_port": self.dashboard_port,
            "quiet_hours": list(self.quiet_hours) if self.quiet_hours is not None else None,
            "timezone": self.timezone,
            "data_dir": self.data_dir,
            "db_path": self.db_path,
            "notes_dir": self.notes_dir,
            "scoring_weights": {
                "wp": self.weights.wp, "wu": self.weights.wu, "wv": self.weights.wv,
                "ws": self.weights.ws, "wc": self.weights.wc,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AgentConfig":
        if not isinstance(raw, dict):
            raise ConfigError("config must be a JSON object")
        kwargs: dict[str, Any] = {}
        simple = {
            "provider", "endpoint", "primary_model", "fallback_model",
            "structured_model", "reasoning_model", "autonomy_level",
            "daily_model_calls", "daily_model_requests",
            "daily_successful_model_calls", "daily_token_budget",
            "daily_autonomous_actions", "max_tokens",
            "context_messages", "dashboard_port", "timezone",
            "data_dir", "db_path", "notes_dir",
        }
        # Unknown keys are rejected, not ignored: silently dropping a
        # typo'd safety/budget key ("autonomy_levl", "daily_token_budgets")
        # leaves the operator believing a setting took effect when the
        # default is actually in force. Forward compatibility is via an
        # explicit code change adding the key here, not silent acceptance.
        unknown = sorted(set(raw) - simple - {"quiet_hours", "scoring_weights", "egress_allowlist", "vision_models"})
        if unknown:
            raise ConfigError(
                f"unknown config key(s): {', '.join(unknown)}; "
                f"known keys are: {', '.join(sorted(simple | {'quiet_hours', 'scoring_weights', 'egress_allowlist', 'vision_models'}))}"
            )
        for key in simple:
            if key in raw:
                kwargs[key] = raw[key]
        if "egress_allowlist" in raw:
            kwargs["egress_allowlist"] = raw["egress_allowlist"]
        if "vision_models" in raw:
            kwargs["vision_models"] = raw["vision_models"]
        if "quiet_hours" in raw:
            # Pass through (including None); __post_init__ validates/normalizes.
            kwargs["quiet_hours"] = raw["quiet_hours"]
        if "scoring_weights" in raw:
            sw = raw["scoring_weights"]
            if not isinstance(sw, dict) or set(sw) != {"wp", "wu", "wv", "ws", "wc"}:
                raise ConfigError(
                    "scoring_weights must be an object with exactly wp/wu/wv/ws/wc"
                )
            kwargs["weights"] = ScoringWeights(**sw)
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str | Path) -> "AgentConfig":
        p = Path(path)
        if p.is_symlink():
            # Config decides endpoint/autonomy/budgets: refuse a link
            # an agent-writable tree could point elsewhere.  Operators
            # using symlinked dotfiles must copy/bind the real file.
            raise ConfigError(f"config file {p} must not be a symlink")
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigError(f"config file {p} must contain a JSON object")
        return cls.from_dict(raw)
