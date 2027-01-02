"""Photo vision: magic-byte validation, vision_models allowlist,
image_url payloads (streaming + non-streaming), honest metadata-only
fallback, and no image bytes in persistence/logs. Mock provider only;
no live spend, no real key."""
from __future__ import annotations

import base64
import json
import logging
import pathlib

import httpx
import pytest
import pytest_asyncio

from nova.config import AgentConfig, ConfigError
from nova.core.chat_extras import parse_attachment, sniff_image_mime
from nova.core.conversation import ConversationEngine
from nova.core.memory import MemoryStore
from nova.core.model_manager import InvalidModelRequest, ModelManager
from nova.core.personality import Personality
from nova.core.retrieval import Retriever
from nova.credentials import SecretStore
from nova.db import Database

MARKER = b"UNIQUEPIXELDATA-xyz"
PNG = b"\x89PNG\r\n\x1a\n" + MARKER
JPEG = b"\xff\xd8\xff\xe0" + MARKER
GIF = b"GIF89a" + MARKER
WEBP = b"RIFF\x10\x00\x00\x00WEBP" + MARKER
BMP = b"BM" + MARKER


def att(name, mime, data):
    return {"name": name, "mime": mime,
            "data_base64": base64.b64encode(data).decode()}


class ScriptedModel:
    def __init__(self):
        self.prompts = []
        self.stream_prompts = []

    async def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        return {"content": "I see it", "tool_calls": [],
                "model": kwargs.get("model") or "DeepSeek-V4.1-Flash",
                "usage": {"prompt_tokens": 5, "completion_tokens": 5,
                          "total_tokens": 10}}

    async def stream_chat(self, messages, **kwargs):
        self.stream_prompts.append(messages)
        yield {"delta": "streamed ", "model": kwargs.get("model")}
        yield {"delta": "reply", "model": kwargs.get("model"),
               "finish": "stop",
               "usage": {"prompt_tokens": 5, "completion_tokens": 5,
                         "total_tokens": 10}}


def make_engine(tmp_ws, vision_models=()):
    db = Database()
    memory = MemoryStore(db)
    model = ScriptedModel()
    config = AgentConfig(vision_models=list(vision_models))
    config.notes_dir = str(tmp_ws / "notes")
    conv = ConversationEngine(db, config, Personality(db), memory,
                              Retriever(db, memory), model)
    return conv, db, model


@pytest_asyncio.fixture()
async def vision_engine(tmp_ws):
    conv, db, model = make_engine(
        tmp_ws, vision_models=["DeepSeek-V4.1-Flash"])
    yield conv, db, model
    db.close()


@pytest_asyncio.fixture()
async def plain_engine(tmp_ws):
    conv, db, model = make_engine(tmp_ws)
    yield conv, db, model
    db.close()


def last_user_content(prompts):
    return [m for m in prompts[-1] if m["role"] == "user"][-1]["content"]


# -- validation ---------------------------------------------------------

@pytest.mark.parametrize("data,mime,name", [
    (PNG, "image/png", "x.png"), (JPEG, "image/jpeg", "x.jpg"),
    (GIF, "image/gif", "x.gif"), (WEBP, "image/webp", "x.webp"),
])
def test_sniff_and_parse_supported_formats(data, mime, name):
    assert sniff_image_mime(data) == mime
    parsed = parse_attachment(att(name, mime, data))
    assert parsed["kind"] == "image" and parsed["vision_mime"] == mime
    assert parsed["_image_data_uri"].startswith(f"data:{mime};base64,")
    assert "no OCR" in parsed["note"]


def test_bmp_downgraded_metadata_only():
    parsed = parse_attachment(att("x.bmp", "image/bmp", BMP))
    assert parsed["kind"] == "image"
    assert parsed["_image_data_uri"] is None
    assert "not sent" in parsed["note"]


def test_spoofed_image_refused():
    with pytest.raises(ValueError, match="magic-byte"):
        parse_attachment(att("x.png", "image/png", b"not an image"))
    with pytest.raises(ValueError, match="does not match"):
        parse_attachment(att("x.png", "image/png", JPEG))
    with pytest.raises(ValueError, match="extension implies"):
        parse_attachment(att("x.jpg", "image/png", PNG))


def test_image_claim_with_text_or_pdf_content_refused():
    with pytest.raises(ValueError, match="claimed image"):
        parse_attachment({"name": "x.png", "mime": "image/png",
                          "text": "hello"})
    with pytest.raises(ValueError, match="claimed PDF"):
        parse_attachment(att("x.pdf", "application/pdf", PNG))


def test_image_disguised_as_text_treated_as_image():
    parsed = parse_attachment(att("evil.txt", "text/plain", PNG))
    assert parsed["kind"] == "image" and parsed["vision_mime"] == "image/png"


def test_oversize_image_refused():
    # Original photos up to 20 MiB; beyond that refused clearly.
    big = PNG + b"\x00" * (20 * 1024 * 1024)
    with pytest.raises(ValueError, match="20 MiB"):
        parse_attachment(att("big.png", "image/png", big))


def test_vision_models_config_default_empty_and_roundtrip():
    assert AgentConfig().vision_models == ()
    cfg = AgentConfig(vision_models=["m1", "m1", " m2 "])
    assert cfg.vision_models == ("m1", "m2")
    assert AgentConfig.from_dict(cfg.to_dict()).vision_models == ("m1", "m2")
    with pytest.raises(ConfigError):
        AgentConfig(vision_models="m1")
    with pytest.raises(ConfigError):
        AgentConfig.from_dict({"vision_models": [""]})


# -- conversation paths ---------------------------------------------------

@pytest.mark.asyncio
async def test_vision_model_receives_image_url_parts(vision_engine, caplog):
    conv, db, model = vision_engine
    with caplog.at_level(logging.DEBUG):
        out = await conv.handle_user_message(
            "what is this?", attachments=[att("x.png", "image/png", PNG)])
    content = last_user_content(model.prompts)
    assert isinstance(content, list)
    assert content[0]["type"] == "text" and "what is this?" in content[0]["text"]
    img = [p for p in content if p["type"] == "image_url"]
    assert len(img) == 1
    url = img[0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == PNG
    meta = out["attachments"][0]
    assert meta["remote_send"] is True
    assert meta["vision_status"] == "sent_to_vision_model"
    assert "remote model provider" in meta["warning"]
    # Bytes/base64 never persisted or logged; metadata only.
    b64 = base64.b64encode(PNG).decode()
    persisted = json.dumps(conv.get_messages(out["conversation_id"]))
    assert b64 not in persisted and MARKER.decode() not in persisted
    assert "_image_data_uri" not in persisted
    assert b64 not in caplog.text and MARKER.decode() not in caplog.text
    assert meta["vision_mime"] == "image/png" and meta["size"] == len(PNG)


@pytest.mark.asyncio
async def test_non_vision_model_metadata_only_honest_note(plain_engine):
    conv, db, model = plain_engine
    out = await conv.handle_user_message(
        "what is this?", attachments=[att("x.png", "image/png", PNG)])
    content = last_user_content(model.prompts)
    assert isinstance(content, str)
    assert base64.b64encode(PNG).decode() not in json.dumps(model.prompts)
    meta = out["attachments"][0]
    assert meta["remote_send"] is False
    assert meta["vision_status"] == "not_sent_non_vision_model"
    assert "NOT sent" in meta["note"] and "vision_models" in meta["note"]
    assert "NOT sent" in meta["warning"]


@pytest.mark.asyncio
async def test_streaming_vision_image_only(vision_engine):
    conv, db, model = vision_engine
    events = [e async for e in conv.stream_user_message(
        "describe", attachments=[att("x.jpg", "image/jpeg", JPEG)])]
    content = last_user_content(model.stream_prompts)
    img = [p for p in content if p["type"] == "image_url"]
    assert img[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    done = events[-1]
    assert done["type"] == "done" and done["reply"] == "streamed reply"
    assert done["attachments"][0]["vision_status"] == "sent_to_vision_model"
    persisted = json.dumps(conv.get_messages(done["conversation_id"]))
    assert base64.b64encode(JPEG).decode() not in persisted


@pytest.mark.asyncio
async def test_streaming_non_vision_no_image_bytes(plain_engine):
    conv, db, model = plain_engine
    events = [e async for e in conv.stream_user_message(
        "describe", attachments=[att("x.gif", "image/gif", GIF)])]
    assert base64.b64encode(GIF).decode() not in json.dumps(
        model.stream_prompts)
    done = events[-1]
    assert done["attachments"][0]["vision_status"] == \
        "not_sent_non_vision_model"


# -- ModelManager payload (mock provider) --------------------------------

def make_manager(handler, tmp_ws, vision_models=()):
    cfg = AgentConfig(vision_models=list(vision_models))
    db = Database()
    secrets = SecretStore("config/secrets.json")
    secrets.secrets_path.parent.mkdir(parents=True, exist_ok=True)
    secrets.secrets_path.write_text('{"api_key": "test-key"}')
    return ModelManager(cfg, db, secrets,
                        transport=httpx.MockTransport(handler))


def vision_messages():
    uri = "data:image/png;base64," + base64.b64encode(PNG).decode()
    return [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": uri}}]}]


def ok_resp(model):
    return {"choices": [{"message": {"role": "assistant",
                                     "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "model": model}


@pytest.mark.asyncio
async def test_manager_chat_payload_and_fallback_strips_image(tmp_ws):
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if body["model"] == "DeepSeek-V4.1-Flash":
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=ok_resp(body["model"]))

    mgr = make_manager(handler, tmp_ws,
                       vision_models=["DeepSeek-V4.1-Flash"])
    result = await mgr.chat(vision_messages())
    assert result["model"] == "GLM-5.3-Flash"
    first = bodies[0]["messages"][0]["content"]
    assert first[1]["type"] == "image_url"
    assert first[1]["image_url"]["url"].startswith("data:image/png;base64,")
    # Non-vision fallback never receives the bytes.
    assert base64.b64encode(PNG).decode() not in json.dumps(bodies[1])
    assert "image omitted" in bodies[1]["messages"][0]["content"]
    await mgr.aclose(); mgr.db.close()


@pytest.mark.asyncio
async def test_manager_stream_payload_vision(tmp_ws):
    bodies = []
    sse = ('data: {"choices": [{"delta": {"content": "ok"},'
           ' "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=sse)

    mgr = make_manager(handler, tmp_ws,
                       vision_models=["DeepSeek-V4.1-Flash"])
    chunks = [c async for c in mgr.stream_chat(vision_messages())]
    assert bodies[0]["stream"] is True
    content = bodies[0]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "hi"}
    assert content[1]["image_url"]["url"].startswith(
        "data:image/png;base64,")
    assert "".join(c.get("delta", "") for c in chunks) == "ok"
    await mgr.aclose(); mgr.db.close()


@pytest.mark.asyncio
async def test_manager_refuses_remote_image_url(tmp_ws):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=ok_resp("x"))

    mgr = make_manager(handler, tmp_ws,
                       vision_models=["DeepSeek-V4.1-Flash"])
    with pytest.raises(InvalidModelRequest, match="remote URLs"):
        await mgr.chat([{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "https://example.com/x.png"}}]}])
    assert not calls
    await mgr.aclose(); mgr.db.close()


def test_ui_chip_labels_remote_send():
    html = pathlib.Path("nova/static/index.html").read_text()
    assert "image sent to remote model only if it is" in html
    assert "vision_models" in html
    assert "No OCR is performed" in html
