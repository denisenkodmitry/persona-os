"""Tests for persona_os.serving — FastAPI server layer.

Uses FastAPI's built-in TestClient (requires httpx).
"""
from __future__ import annotations

import json
import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("httpx", reason="httpx not installed")


from fastapi.testclient import TestClient  # noqa: E402

from persona_os.adapters.mock import MockAdapter  # noqa: E402
from persona_os.serving.server import PersonaServer  # noqa: E402


@pytest.fixture
def client(support_persona):
    adapter = MockAdapter(default="I can help you with that.")
    server = PersonaServer(support_persona, adapter)
    app = server.build()
    return TestClient(app)


# ---- health & info --------------------------------------------------------

def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "persona" in body
    assert "version" in body


def test_info(client):
    resp = client.get("/info")
    assert resp.status_code == 200
    body = resp.json()
    assert "persona" in body
    assert "active_sessions" in body
    assert isinstance(body["active_sessions"], int)


# ---- /chat ----------------------------------------------------------------

def test_chat_creates_session(client):
    resp = client.post("/chat", json={"message": "hello"})
    assert resp.status_code == 200
    body = resp.json()
    assert "text" in body
    assert body["text"] == "I can help you with that."
    assert "session_id" in body
    assert isinstance(body["session_id"], str)


def test_chat_reuses_session(client):
    # First turn — auto-created session
    r1 = client.post("/chat", json={"message": "hello"})
    sid = r1.json()["session_id"]

    # Second turn — same session
    r2 = client.post("/chat", json={"message": "follow up", "session_id": sid})
    assert r2.status_code == 200
    assert r2.json()["session_id"] == sid


def test_chat_response_fields(client):
    resp = client.post("/chat", json={"message": "test"})
    body = resp.json()
    assert "text" in body
    assert "session_id" in body
    assert "active_modes" in body
    assert isinstance(body["active_modes"], list)
    # drift_score may be None for mock adapter
    assert "drift_score" in body


# ---- /reset ---------------------------------------------------------------

def test_reset_existing_session(client):
    r1 = client.post("/chat", json={"message": "hello"})
    sid = r1.json()["session_id"]

    resp = client.post("/reset", json={"session_id": sid})
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_reset_unknown_session(client):
    resp = client.post("/reset", json={"session_id": "does-not-exist"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "not_found"


# ---- DELETE /session/{id} -------------------------------------------------

def test_delete_session(client):
    r1 = client.post("/chat", json={"message": "hi"})
    sid = r1.json()["session_id"]

    resp = client.delete(f"/session/{sid}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "deleted"


def test_delete_unknown_session(client):
    resp = client.delete("/session/nonexistent")
    assert resp.status_code == 200
    assert resp.json()["status"] == "not_found"


# ---- /stream (SSE) --------------------------------------------------------

def test_stream_returns_sse(client):
    with client.stream("POST", "/stream", json={"message": "stream test"}) as resp:
        assert resp.status_code == 200
        content_type = resp.headers.get("content-type", "")
        assert "text/event-stream" in content_type

        lines = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                lines.append(json.loads(line[6:]))

    assert len(lines) > 0
    # Last chunk must have done=True
    assert lines[-1]["done"] is True
    # All chunks must have session_id
    for chunk in lines:
        assert "session_id" in chunk
        assert "delta" in chunk
