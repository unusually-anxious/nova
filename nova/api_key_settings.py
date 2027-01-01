"""API-key settings: provider / base URL / model / write-only key.

Storage split (existing mechanisms, no new secret store):
- The API key lives in ``config/secrets.json`` via
  :class:`nova.credentials.SecretStore` (atomic write, mode 0600).
  It is write-only through this module: status/results/errors/logs
  never contain the key, and validation messages never echo submitted
  values (a key pasted into the wrong field must not bounce back).
- Provider / base URL / model live in ``config/app.json`` as
  ``provider`` / ``endpoint`` / ``primary_model`` (+ ``structured_model``
  follows the primary; fallback/reasoning models are left as configured
  in the file). Saving applies live to the running core as well.

Precedence (unchanged from SecretStore): a non-empty ``NOVA_API_KEY``
environment variable wins over the stored key. Status reports
``key_source``/``env_key_overrides`` so the UI can say so honestly;
clearing removes only the stored key.

Base-URL rules (SSRF, consistent with the webhook rules in
nova/extensions.py): https required; private/reserved/link-local/
multicast/unspecified IP literals and ``.local``/``.internal`` hosts
refused; loopback is allowed only for the explicit ``localhost``
provider, which is also the only provider allowed plain http (and
then only to a loopback host). DNS answers are validated and the
connection pinned to a validated IP at test-connection time (no
check-then-resolve-again rebinding window); saving does not resolve
DNS, so settings can be saved offline — the model client itself
resolves at request time like it always has.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import socket
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

from nova.config import AgentConfig, ConfigError, validate_endpoint, \
    validate_provider

logger = logging.getLogger(__name__)

LOCALHOST_PROVIDER = "localhost"
TEST_TIMEOUT_S = 10.0
TEST_MAX_RESPONSE = 64 * 1024

#: UI presets. Only the TokenLab model default is asserted (it is this
#: repo's configured default); other providers leave the model for the
#: user to type rather than guessing a current model name.
PROVIDER_PRESETS = (
    {"id": "amd-tokenlab", "label": "AMD TokenLab",
     "base_url": "https://api.tokenlab.amd.com/v1",
     "model": "DeepSeek-V4.1-Flash"},
    {"id": "openai", "label": "OpenAI",
     "base_url": "https://api.openai.com/v1", "model": ""},
    {"id": "openrouter", "label": "OpenRouter",
     "base_url": "https://openrouter.ai/api/v1", "model": ""},
    {"id": "deepseek", "label": "DeepSeek",
     "base_url": "https://api.deepseek.com/v1", "model": ""},
    {"id": LOCALHOST_PROVIDER, "label": "Localhost (e.g. Ollama)",
     "base_url": "http://127.0.0.1:11434/v1", "model": ""},
    {"id": "custom", "label": "Custom (OpenAI-compatible)",
     "base_url": "", "model": ""},
)

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_NUMERIC_LABEL = re.compile(r"(0[xX][0-9a-fA-F]+|[0-9]+)")


class ApiKeySettingsError(ValueError):
    """User-facing settings error. Messages never echo submitted values."""


def redact(text: str, secret: str = "") -> str:
    """Strip a secret (and Bearer-shaped values) out of *text*."""
    out = str(text)
    if secret:
        out = out.replace(secret, "[redacted]")
    return re.sub(r"(?i)bearer\s+\S+", "Bearer [redacted]", out)


def _host_ip(host: str):
    """IP literal for *host* (unwrapping IPv4-mapped IPv6), else None."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped if mapped is not None else ip


def _is_loopback_host(host: str) -> bool:
    if host in _LOOPBACK_HOSTS:
        return True
    ip = _host_ip(host)
    return bool(ip is not None and ip.is_loopback)


def validate_provider_id(value) -> str:
    try:
        return validate_provider(value)
    except ConfigError:
        raise ApiKeySettingsError(
            "provider must be a slug of letters/digits/._- "
            "(max 64 chars)") from None


def validate_model(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ApiKeySettingsError("model must be a non-empty string")
    model = value.strip()
    if len(model) > 200 or any(
            ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F
            for ch in model):
        raise ApiKeySettingsError(
            "model must be at most 200 chars with no whitespace/controls")
    return model


def validate_base_url(provider: str, value) -> str:
    """Validate + normalize a provider base URL (see module docstring).

    Normalization: trailing slash dropped, and a trailing
    ``/chat/completions`` is stripped (the client appends it).
    """
    if not isinstance(value, str) or not value.strip():
        raise ApiKeySettingsError("base URL must be a non-empty string")
    url = value.strip()
    try:
        # Scheme/host/credentials/whitespace/query/fragment/port rules
        # shared with config loading. Its messages echo the value, so
        # they are replaced with a generic one here.
        validate_endpoint(url)
    except ConfigError:
        raise ApiKeySettingsError(
            "base URL must be an https URL with a valid host and port, "
            "no embedded credentials, query, or fragment (http only "
            "for a loopback localhost provider)") from None
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    loopback = _is_loopback_host(host)
    if provider == LOCALHOST_PROVIDER:
        if not loopback:
            raise ApiKeySettingsError(
                "the localhost provider must point at a loopback host "
                "(localhost, 127.0.0.1, or ::1)")
    else:
        if parsed.scheme != "https":
            raise ApiKeySettingsError(
                "base URL must use https (http is only allowed for "
                "the localhost provider)")
        if loopback:
            raise ApiKeySettingsError(
                "loopback base URLs are only allowed for the "
                "localhost provider")
        if host.endswith((".local", ".internal")):
            raise ApiKeySettingsError(
                "base URL host is not allowed (local/internal)")
        ip = _host_ip(host)
        if ip is not None:
            if not ip.is_global:
                raise ApiKeySettingsError(
                    "base URL must not point at a private/reserved "
                    "address")
        elif all(_NUMERIC_LABEL.fullmatch(label)
                 for label in host.split(".")):
            # 2130706433 / 0x7f000001 / 0177.0.0.1 style hosts: not a
            # valid IP literal here, but some resolvers parse them as
            # one (inet_aton forms). Refuse rather than disagree.
            raise ApiKeySettingsError("base URL host is invalid")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")].rstrip("/")
    netloc = parsed.netloc
    return f"{parsed.scheme}://{netloc}{path}"


def binding_params(provider: str, base_url: str, model: str,
                   api_key: str, vision: bool = False) -> dict:
    """Step-up binding params: exact non-secret values + key presence.

    The key itself is never sent to the step-up endpoint or hashed
    into a nonce record; the approver is the person who typed it.
    """
    return {"provider": provider, "base_url": base_url, "model": model,
            "api_key_set": bool(api_key and api_key.strip()),
            "vision": bool(vision)}


def settings_status(config, secrets) -> dict:
    """Configured-or-not + provider/model/base URL. Never the key."""
    source = secrets.api_key_source()
    return {
        "configured": source != "none",
        "key_source": source,
        "stored_key_configured": secrets.has_stored_api_key(),
        "env_key_overrides": source == "environment",
        "provider": getattr(config, "provider", "amd-tokenlab"),
        "base_url": config.endpoint,
        "model": config.primary_model,
        "vision_supported": config.primary_model in tuple(
            getattr(config, "vision_models", ()) or ()),
        "providers": [dict(p) for p in PROVIDER_PRESETS],
    }


def _write_config_file(config_path: Path, provider: str, base_url: str,
                       model: str, vision: bool = False) -> None:
    """Persist provider/endpoint/models into config/app.json atomically.

    Existing keys are preserved; only provider/endpoint/primary_model/
    structured_model change. The merged result must validate as an
    AgentConfig before anything is written.
    """
    if config_path.is_symlink():
        raise ApiKeySettingsError(
            "config file is a symlink; refusing to write through it")
    raw: dict = {}
    if config_path.exists():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise ApiKeySettingsError(
                "existing config file is not valid JSON; "
                "refusing to overwrite it") from None
        if not isinstance(raw, dict):
            raise ApiKeySettingsError(
                "existing config file must contain a JSON object; "
                "refusing to overwrite it")
    raw.update({"provider": provider, "endpoint": base_url,
                "primary_model": model, "structured_model": model})
    # Photo vision allowlist (Part C): the settings checkbox is the
    # user's explicit claim this model accepts image_url parts.
    vision_models = [m for m in raw.get("vision_models", [])
                     if isinstance(m, str) and m != model]
    if vision:
        vision_models.append(model)
    raw["vision_models"] = vision_models
    try:
        AgentConfig.from_dict(raw)
    except ConfigError:
        raise ApiKeySettingsError(
            "resulting config would be invalid; nothing was saved"
        ) from None
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.is_symlink():
        raise ApiKeySettingsError(
            "config file is a symlink; refusing to write through it")
    payload = (json.dumps(raw, indent=2, sort_keys=True) + "\n").encode()
    fd, tmp_name = tempfile.mkstemp(
        dir=str(config_path.parent), prefix=".app-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if config_path.is_symlink():
            raise ApiKeySettingsError(
                "config file is a symlink; refusing to write through it")
        os.replace(tmp_path, config_path)
        os.chmod(config_path, 0o600)
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def save_settings(core, provider, base_url, model, api_key: str = "",
                  vision: bool = False) -> dict:
    """Validate, persist (config file, then secret), apply live.

    Config is written before the key so a failure cannot leave a new
    key paired with the old endpoint. An empty *api_key* keeps the
    existing stored key. Returns settings_status (never the key).
    """
    provider = validate_provider_id(provider)
    base_url = validate_base_url(provider, base_url)
    model = validate_model(model)
    key = api_key.strip() if isinstance(api_key, str) else ""
    if key:
        # Validate shape without writing yet (set_api_key re-checks).
        if len(key) > 4096 or any(
                ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F
                for ch in key):
            raise ApiKeySettingsError(
                "api_key must be at most 4096 chars with no "
                "whitespace or control characters")
    config_path = Path(core.base_dir) / "config" / "app.json"
    _write_config_file(config_path, provider, base_url, model, vision)
    if key:
        try:
            core.secrets.set_api_key(key)
        except ValueError:
            raise ApiKeySettingsError("api_key was rejected") from None
    # Apply live so no restart is needed.
    core.config.provider = provider
    core.config.primary_model = model
    core.config.structured_model = model
    core.config.endpoint = base_url
    _vision = [m for m in tuple(getattr(core.config, "vision_models", ()) or ())
               if m != model]
    if vision:
        _vision.append(model)
    core.config.vision_models = tuple(_vision)
    model_manager = getattr(core, "model", None)
    if model_manager is not None and hasattr(model_manager, "set_endpoint"):
        model_manager.set_endpoint(base_url)
    logger.info("api-key settings saved provider=%s model=%s key_updated=%s",
                provider, model, bool(key))
    return settings_status(core.config, core.secrets)


def clear_stored_key(core) -> dict:
    removed = core.secrets.clear_api_key()
    logger.info("stored api key cleared removed=%s", removed)
    status = settings_status(core.config, core.secrets)
    status["removed_stored_key"] = removed
    return status


# -- test connection ----------------------------------------------------------


def _resolve_public(host: str, port: int) -> list:
    """Resolve once; refuse if ANY answer is non-public (SSRF).

    Returns validated IP strings to pin the connection to, mirroring
    the webhook resolver in nova/extensions.py.
    """
    ip = _host_ip(host)
    if ip is not None:
        if not ip.is_global:
            raise ApiKeySettingsError(
                "base URL host is a private/reserved address; refused")
        return [str(ip)]
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except OSError:
        raise ApiKeySettingsError(
            "base URL host does not resolve") from None
    ips = []
    for info in infos:
        resolved = _host_ip(info[4][0])
        if resolved is None or not resolved.is_global:
            raise ApiKeySettingsError(
                "base URL host resolves to a private/reserved "
                "address; refused")
        if str(resolved) not in ips:
            ips.append(str(resolved))
    if not ips:
        raise ApiKeySettingsError("base URL host does not resolve")
    return ips


async def test_connection(provider, base_url, model, api_key: str, *,
                          transport=None, resolver=None,
                          timeout: float = TEST_TIMEOUT_S) -> dict:
    """One bounded chat-completions ping. Mockable via *transport*.

    Returns {ok, provider, model, status_code, latency_ms, detail}.
    The provider response body is never returned (it could echo the
    key), redirects are not followed, and error details are generic
    categories — no exception text, no key, in result or log.
    """
    import httpx

    provider = validate_provider_id(provider)
    base_url = validate_base_url(provider, base_url)
    model = validate_model(model)
    key = api_key.strip() if isinstance(api_key, str) else ""
    if not key:
        raise ApiKeySettingsError(
            "no API key to test with: enter one or save one first")
    timeout = max(0.1, min(float(timeout), 30.0))
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower().rstrip(".")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    url = base_url.rstrip("/") + "/chat/completions"
    body = {"model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1}
    headers = {"Authorization": f"Bearer {key}"}

    # Pin public hosts to a validated IP (SNI/Host/cert hostname stay
    # the original name); loopback localhost-provider connects direct.
    targets = [(url, headers, {})]
    if provider != LOCALHOST_PROVIDER:
        resolve = resolver or _resolve_public
        ips = await asyncio.to_thread(resolve, host, port)
        # Validate whatever the resolver returned (injected or real):
        # only public IPs may be pinned for a non-localhost provider.
        validated = []
        for candidate in ips or []:
            ip = _host_ip(str(candidate))
            if ip is None or not ip.is_global:
                raise ApiKeySettingsError(
                    "base URL host resolves to a private/reserved "
                    "address; refused")
            if str(ip) not in validated:
                validated.append(str(ip))
        if not validated:
            raise ApiKeySettingsError("base URL host does not resolve")
        ips = validated
        targets = []
        for ip in ips:
            pinned = str(httpx.URL(url).copy_with(host=ip))
            display = f"[{host}]" if ":" in host else host
            host_header = display if port == 443 else f"{display}:{port}"
            extensions = {} if _host_ip(host) is not None \
                else {"sni_hostname": host}
            targets.append((pinned, {**headers, "Host": host_header},
                            extensions))

    started = time.monotonic()
    status_code = None
    detail = "could not connect to provider"
    ok = False
    last_exc_name = ""
    async def _attempt(target_url, target_headers, extensions) -> int:
        async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
                follow_redirects=False, trust_env=False,
                transport=transport) as client:
            async with client.stream(
                    "POST", target_url, json=body,
                    headers=target_headers,
                    extensions=extensions) as resp:
                read = 0
                async for chunk in resp.aiter_bytes(8192):
                    read += len(chunk)
                    if read > TEST_MAX_RESPONSE:
                        break  # body discarded either way
                return resp.status_code

    for target_url, target_headers, extensions in targets:
        try:
            # wait_for (not asyncio.timeout: Python 3.10 support).
            status_code = await asyncio.wait_for(
                _attempt(target_url, target_headers, extensions),
                timeout=timeout + 2.0)
            break
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            last_exc_name = type(exc).__name__
            continue  # try the next validated address
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            last_exc_name = type(exc).__name__
            detail = "provider connection timed out"
            break
        except Exception as exc:  # noqa: BLE001 — category only, no text
            last_exc_name = type(exc).__name__
            detail = "could not connect to provider"
            break
    latency_ms = int((time.monotonic() - started) * 1000)
    if status_code is not None:
        if 200 <= status_code < 300:
            ok, detail = True, "connection ok"
        elif status_code in (401, 403):
            detail = f"provider rejected the key (HTTP {status_code})"
        elif 300 <= status_code < 400:
            detail = (f"provider returned a redirect (HTTP {status_code}); "
                      "check the base URL")
        else:
            detail = f"provider returned HTTP {status_code}"
    logger.info("api-key test provider=%s model=%s ok=%s status=%s error=%s",
                provider, model, ok, status_code, last_exc_name or "-")
    return {"ok": ok, "provider": provider, "model": model,
            "status_code": status_code, "latency_ms": latency_ms,
            "detail": redact(detail, key)}
