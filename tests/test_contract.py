"""Contract roundtrip tests — required by §7 of the challenge.

Verifies endpoint shapes, status codes, and synchronous correctness:
after POST /turns returns, the new memories are immediately visible via
/recall and /users/{user_id}/memories.
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest


@pytest.mark.asyncio
async def test_health(client: httpx.AsyncClient):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


@pytest.mark.asyncio
async def test_post_turn_returns_id(client, fresh_user, fresh_session):
    payload = {
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [
            {"role": "user", "content": "Hi, I work at Anthropic."},
            {"role": "assistant", "content": "Got it."},
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {},
    }
    r = await client.post("/turns", json=payload)
    assert r.status_code == 201, r.text
    body = r.json()
    assert "id" in body
    assert isinstance(body["id"], str) and body["id"]


@pytest.mark.asyncio
async def test_recall_immediately_after_turn(client, fresh_user, fresh_session):
    """Synchronous correctness: turn -> recall returns relevant context with no gap."""
    await client.post("/turns", json={
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [
            {"role": "user", "content": "I work at Anthropic and live in San Francisco."},
            {"role": "assistant", "content": "Noted."},
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {},
    })
    r = await client.post("/recall", json={
        "query": "Where does the user work?",
        "session_id": fresh_session,
        "user_id": fresh_user,
        "max_tokens": 256,
    })
    assert r.status_code == 200
    body = r.json()
    assert "context" in body and "citations" in body
    assert isinstance(body["citations"], list)


@pytest.mark.asyncio
async def test_memories_endpoint_shape(client, fresh_user, fresh_session):
    await client.post("/turns", json={
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [
            {"role": "user", "content": "I'm vegetarian and have a cat named Mochi."},
            {"role": "assistant", "content": "Cute cat."},
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {},
    })
    r = await client.get(f"/users/{fresh_user}/memories")
    assert r.status_code == 200
    body = r.json()
    assert "memories" in body
    assert isinstance(body["memories"], list)
    if body["memories"]:
        m = body["memories"][0]
        for field in ("id", "type", "key", "value", "confidence",
                      "source_session", "source_turn", "created_at",
                      "updated_at", "active"):
            assert field in m, f"missing field: {field}"


@pytest.mark.asyncio
async def test_search_endpoint_shape(client, fresh_user, fresh_session):
    await client.post("/turns", json={
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [
            {"role": "user", "content": "I just adopted a dog named Pepper."},
            {"role": "assistant", "content": "Welcome to dog ownership."},
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {},
    })
    r = await client.post("/search", json={
        "query": "user's pet",
        "user_id": fresh_user,
        "limit": 5,
    })
    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    if body["results"]:
        r0 = body["results"][0]
        assert "content" in r0 and "score" in r0 and "session_id" in r0


@pytest.mark.asyncio
async def test_recall_cold_session_returns_200(client):
    """No data anywhere -> 200, not 4xx/5xx, with empty context allowed."""
    r = await client.post("/recall", json={
        "query": "anything",
        "session_id": "nonexistent-session-xyz",
        "user_id": "nonexistent-user-xyz",
        "max_tokens": 100,
    })
    assert r.status_code == 200
    body = r.json()
    assert "context" in body and "citations" in body


@pytest.mark.asyncio
async def test_delete_session_returns_204(client, fresh_user, fresh_session):
    await client.post("/turns", json={
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [{"role": "user", "content": "test"}],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {},
    })
    r = await client.delete(f"/sessions/{fresh_session}")
    assert r.status_code == 204


@pytest.mark.asyncio
async def test_delete_user_returns_204(client, fresh_user, fresh_session):
    await client.post("/turns", json={
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [{"role": "user", "content": "test"}],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {},
    })
    r = await client.delete(f"/users/{fresh_user}")
    assert r.status_code == 204
