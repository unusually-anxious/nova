"""Original photos, no resizing (Kai's direction 2027-01-02).

Photos are sent byte-identical to the file picked: the browser does
not resize/recompress, the server does not re-encode. Bounded caps:
5 attachments, photos 20 MiB each, non-images 2 MiB each, chat body
sized to 5 x 20 MiB base64; other endpoints keep the 1 MB cap.
"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
from nova.core.chat_extras import (
    MAX_IMAGE_BYTES, parse_attachment, parse_attachments)
from nova.credentials import SecretStore
from nova.dashboard import AgentState, create_app

DASHBOARD_TOKEN = "test-dashboard-token-123"
HTML = (Path(dashboard_module.__file__).parent
        / "static" / "index.html").read_text(encoding="utf-8")


@pytest.fixture()
def seeded_secrets(tmp_ws):
    store = SecretStore(tmp_ws / "config" / "secrets.json")
    data = store._read()
    data["dashboard_token_salt"] = "ef" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)


@pytest.fixture()
def client(tmp_ws, seeded_secrets, monkeypatch):
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    with TestClient(create_app()) as c:
        yield c


def _login(client):
    resp = client.post("/api/login", json={"token": DASHBOARD_TOKEN})
    assert resp.status_code == 200, resp.text


def _photo(nbytes, name="photo.jpg", mime="image/jpeg"):
    # JPEG magic + deterministic filler (not a decodable image; the
    # server validates magic bytes, never decodes/resizes).
    data = b"\xff\xd8\xff\xe0" + bytes(
        (i * 37) % 251 for i in range(nbytes - 4))
    return data, {"name": name, "mime": mime, "size": len(data),
                  "data_base64": base64.b64encode(data).decode()}


def test_original_bytes_byte_identical_through_parse():
    data, att = _photo(3 * 1024 * 1024 + 12345)
    parsed = parse_attachment(att)
    uri = parsed["_image_data_uri"]
    assert uri.startswith("data:image/jpeg;base64,")
    roundtrip = base64.b64decode(uri.split(",", 1)[1])
    assert hashlib.sha256(roundtrip).hexdigest() == \
        hashlib.sha256(data).hexdigest()
    # The client's original base64 is reused verbatim (no re-encode).
    assert uri.split(",", 1)[1] == att["data_base64"]
    assert parsed["size"] == len(data)


def test_photo_over_old_2mib_cap_accepted_up_to_20mib():
    _data, att = _photo(MAX_IMAGE_BYTES)
    parsed = parse_attachments([att])
    assert parsed[0]["kind"] == "image"
    assert parsed[0]["size"] == MAX_IMAGE_BYTES


def test_photo_over_20mib_refused_with_clear_message():
    _data, att = _photo(MAX_IMAGE_BYTES + 1)
    with pytest.raises(ValueError, match="20 MiB"):
        parse_attachment(att)


def test_non_image_keeps_2mib_cap():
    data = b"%PDF-1.4" + b"x" * (3 * 1024 * 1024)
    att = {"name": "doc.pdf", "mime": "application/pdf",
           "size": len(data),
           "data_base64": base64.b64encode(data).decode()}
    with pytest.raises(ValueError, match="2 MiB"):
        parse_attachment(att)
    # A big binary disguised as a photo is refused by magic bytes.
    att2 = {"name": "photo.jpg", "mime": "image/jpeg",
            "size": len(data),
            "data_base64": base64.b64encode(data).decode()}
    with pytest.raises(ValueError):
        parse_attachment(att2)


def test_browser_sends_original_no_resize_path():
    assert "resizeImageFile" not in HTML
    assert "createImageBitmap" not in HTML
    assert "toBlob" not in HTML
    assert "PHOTO_MAX_BYTES = 20 * 1024 * 1024" in HTML
    assert "20 MiB" in HTML
    assert "original" in HTML.lower()
    # HEIC still refused honestly; failure preserves attachments,
    # including degraded provider-rejection replies.
    assert "heic" in HTML.lower()
    assert "sentAttachments" in HTML
    assert "out.degraded && sentAttachments.length" in HTML
    assert "Attachments kept for retry" in HTML
    # One-file dashboard rules.
    assert HTML.count("<script") == 1
    assert "innerHTML" not in HTML
    assert "localStorage" not in HTML


def test_large_original_photo_chat_accepted(client):
    """>5 MB original photo: was resized/rejected, now 200 as-is."""
    _login(client)
    _data, att = _photo(6 * 1024 * 1024)
    resp = client.post("/api/chat", json={
        "message": "what is in this photo?", "attachments": [att]})
    assert resp.status_code == 200, resp.text[:500]


def test_five_max_photos_fit_chat_body_cap(client):
    _login(client)
    atts = [_photo(MAX_IMAGE_BYTES)[1] for _ in range(5)]
    resp = client.post("/api/chat", json={
        "message": "five originals", "attachments": atts})
    assert resp.status_code == 200, resp.text[:500]


def test_over_cap_photo_refused_and_non_chat_cap_unchanged(client):
    _login(client)
    _data, att = _photo(MAX_IMAGE_BYTES + 1024)
    resp = client.post("/api/chat", json={
        "message": "too big", "attachments": [att]})
    assert resp.status_code in (400, 413, 422), resp.text[:500]
    assert "20 MiB" in resp.text
    resp = client.post("/api/login",
                       json={"token": "x" * 1_100_000})
    assert resp.status_code == 413
