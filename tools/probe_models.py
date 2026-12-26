"""Minimal AMD Token Lab capability probes (Phase 0/1).

Run only with a key present. Uses minimal requests: no limit exhaustion, no
context-window stress tests, no repeated inference beyond validation.
Results are recorded into config/model_capabilities.json.

Hardening: every request is time-bounded, the request count is fixed and
small (<=4 per model), streamed chunks are capped, error strings are
truncated and never contain the API key, and proxy environment variables are
dropped before any client is constructed so model traffic (and the key) can
never be routed through an ambient proxy (httpx trust_env equivalent).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nova.config import AgentConfig  # noqa: E402
from nova.credentials import MissingCredential, SecretStore  # noqa: E402
from nova.core.model_manager import ModelManager  # noqa: E402
from nova.db import Database  # noqa: E402

CAPABILITIES_PATH = Path("config/model_capabilities.json")
REQUEST_TIMEOUT = 60.0      # seconds per probe request
MAX_STREAM_CHUNKS = 100     # bound streamed output we consume
_PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
               "all_proxy", "ALL_PROXY")


def _known_secrets() -> list[str]:
    """API keys from the environment AND config/secrets.json."""
    keys = []
    env_key = os.environ.get("NOVA_API_KEY")
    if env_key:
        keys.append(env_key)
    try:
        data = json.loads(
            Path("config/secrets.json").read_text(encoding="utf-8"))
        file_key = data.get("api_key") if isinstance(data, dict) else None
        if isinstance(file_key, str) and file_key:
            keys.append(file_key)
    except (OSError, ValueError):
        pass
    # Longest first so a key that is a prefix of another cannot leave a tail.
    return sorted(set(keys), key=len, reverse=True)


def _safe_error(exc: BaseException) -> str:
    """Error text for the report: API key redacted, then truncated.

    Redaction happens BEFORE truncation: truncating first could cut a
    key straddling the boundary and leak its prefix.
    """
    text = f"{type(exc).__name__}: {exc}"
    for key in _known_secrets():
        text = text.replace(key, "[redacted]")
    return text[:300]


async def probe(config: AgentConfig) -> dict:
    db = Database(":memory:")
    secrets = SecretStore("config/secrets.json")
    manager = ModelManager(config, db, secrets)
    try:
        return await _probe(config, manager)
    finally:
        await manager.aclose()
        db.close()


async def _probe(config: AgentConfig, manager: ModelManager) -> dict:
    report: dict = {"probed_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}

    for name, model in (("primary", config.primary_model),
                        ("fallback", config.fallback_model)):
        entry: dict = {}
        try:
            basic = await asyncio.wait_for(manager.chat(
                [{"role": "user", "content": "Reply with exactly: OK"}],
                model=model, max_tokens=200,
            ), timeout=REQUEST_TIMEOUT)
            entry["basic_inference"] = {"ok": bool(basic["content"]), "finish": basic["finish"]}
        except Exception as exc:  # noqa: BLE001 — a failed probe is still data
            entry["basic_inference"] = {"ok": False, "error": _safe_error(exc)}
            report[name] = entry
            continue

        try:
            with_tools = await asyncio.wait_for(manager.chat(
                [{"role": "user", "content": "What time is it? Use the tool."}],
                model=model,
                tools=[{"type": "function", "function": {
                    "name": "clock_now",
                    "description": "Current time",
                    "parameters": {"type": "object", "properties": {}}}}],
                max_tokens=400,
            ), timeout=REQUEST_TIMEOUT)
            entry["native_tool_calling"] = {"ok": bool(with_tools["tool_calls"])}
        except Exception as exc:  # noqa: BLE001
            entry["native_tool_calling"] = {"ok": False, "error": _safe_error(exc)}

        try:
            async def _count_chunks() -> int:
                count = 0
                async for _chunk in manager.stream_chat(
                    [{"role": "user", "content": "Count from 1 to 3"}],
                    model=model, max_tokens=200,
                ):
                    count += 1
                    if count >= MAX_STREAM_CHUNKS:
                        break
                return count

            chunks = await asyncio.wait_for(_count_chunks(),
                                            timeout=REQUEST_TIMEOUT)
            entry["streaming"] = {"ok": chunks > 0, "chunks": chunks}
        except Exception as exc:  # noqa: BLE001
            entry["streaming"] = {"ok": False, "error": _safe_error(exc)}

        try:
            structured = await asyncio.wait_for(manager.chat(
                [{"role": "user", "content":
                  'Return ONLY JSON: {"answer": 42}'}],
                model=model, max_tokens=300, temperature=0,
            ), timeout=REQUEST_TIMEOUT)
            parsed = json.loads(structured["content"].strip().strip("`").removeprefix("json"))
            entry["structured_json"] = {"ok": parsed.get("answer") == 42}
        except Exception as exc:  # noqa: BLE001
            entry["structured_json"] = {"ok": False, "error": _safe_error(exc)}

        report[name] = entry

    report["summary"] = {
        "embeddings_endpoint": "absent (confirmed finding; local hashed n-gram fallback)",
        "reasoning_token_quirk":
            "open-ended prompts can exhaust max_tokens with finish=length and empty "
            "content; default generation budget stays at 1500",
    }
    report["rate_limit_profile"] = {
        "policy": "handle 429 with Retry-After; single same-model retry then fallback",
    }
    return report


def main() -> int:
    for var in _PROXY_VARS:  # never route the API key through an ambient proxy
        os.environ.pop(var, None)
    try:
        config = AgentConfig.from_file("config/app.json")
    except Exception as exc:  # noqa: BLE001 - report, don't traceback
        print(f"config error: {_safe_error(exc)}", file=sys.stderr)
        return 2
    secrets = SecretStore("config/secrets.json")
    if not secrets.has_api_key():
        print("No API key configured (NOVA_API_KEY or config/secrets.json); "
              "probes not run.", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(asyncio.wait_for(probe(config),
                                              timeout=REQUEST_TIMEOUT * 10))
    except Exception as exc:  # noqa: BLE001
        print(f"probe failed: {_safe_error(exc)}", file=sys.stderr)
        return 1
    CAPABILITIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CAPABILITIES_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(CAPABILITIES_PATH)  # atomic; no half-written report
    print(f"capabilities written to {CAPABILITIES_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MissingCredential as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2)
