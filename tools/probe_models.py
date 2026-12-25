"""Minimal AMD Token Lab capability probes (Phase 0/1).

Run only with a key present. Uses minimal requests: no limit exhaustion, no
context-window stress tests, no repeated inference beyond validation.
Results are recorded into config/model_capabilities.json.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nova.config import AgentConfig  # noqa: E402
from nova.credentials import MissingCredential, SecretStore  # noqa: E402
from nova.core.model_manager import ModelManager  # noqa: E402
from nova.db import Database  # noqa: E402

CAPABILITIES_PATH = Path("config/model_capabilities.json")


async def probe(config: AgentConfig) -> dict:
    db = Database(":memory:")
    secrets = SecretStore("config/secrets.json")
    manager = ModelManager(config, db, secrets)
    report: dict = {"probed_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}

    for name, model in (("primary", config.primary_model),
                        ("fallback", config.fallback_model)):
        entry: dict = {}
        try:
            basic = await manager.chat(
                [{"role": "user", "content": "Reply with exactly: OK"}],
                model=model, max_tokens=200,
            )
            entry["basic_inference"] = {"ok": bool(basic["content"]), "finish": basic["finish"]}
        except Exception as exc:  # noqa: BLE001 — a failed probe is still data
            entry["basic_inference"] = {"ok": False, "error": str(exc)}
            report[name] = entry
            continue

        try:
            with_tools = await manager.chat(
                [{"role": "user", "content": "What time is it? Use the tool."}],
                model=model,
                tools=[{"type": "function", "function": {
                    "name": "clock_now",
                    "description": "Current time",
                    "parameters": {"type": "object", "properties": {}}}}],
                max_tokens=400,
            )
            entry["native_tool_calling"] = {"ok": bool(with_tools["tool_calls"])}
        except Exception as exc:  # noqa: BLE001
            entry["native_tool_calling"] = {"ok": False, "error": str(exc)}

        try:
            chunks = 0
            async for chunk in manager.stream_chat(
                [{"role": "user", "content": "Count from 1 to 3"}],
                model=model, max_tokens=200,
            ):
                chunks += 1
            entry["streaming"] = {"ok": chunks > 0, "chunks": chunks}
        except Exception as exc:  # noqa: BLE001
            entry["streaming"] = {"ok": False, "error": str(exc)}

        try:
            structured = await manager.chat(
                [{"role": "user", "content":
                  'Return ONLY JSON: {"answer": 42}'}],
                model=model, max_tokens=300, temperature=0,
            )
            parsed = json.loads(structured["content"].strip().strip("`").removeprefix("json"))
            entry["structured_json"] = {"ok": parsed.get("answer") == 42}
        except Exception as exc:  # noqa: BLE001
            entry["structured_json"] = {"ok": False, "error": str(exc)}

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
    await manager.aclose()
    db.close()
    return report


def main() -> int:
    config = AgentConfig.from_file("config/app.json")
    secrets = SecretStore("config/secrets.json")
    if not secrets.has_api_key():
        print("No API key configured (NOVA_API_KEY or config/secrets.json); "
              "probes not run.", file=sys.stderr)
        return 2
    report = asyncio.run(probe(config))
    CAPABILITIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    CAPABILITIES_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"capabilities written to {CAPABILITIES_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MissingCredential as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2)
