"""Resilience tests — required by §7.

Service must not crash on malformed input, oversized payloads, or unicode oddities.
Errors should be 4xx, never 5xx unless the database is genuinely down.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest


@pytest.mark.asyncio
async def test_malformed_json_400(client):
    r = await client.post(
        "/turns",
        content=b"this is not json{",
        headers={"Content-Type": "application/json"},
    )
    assert 400 <= r.status_code < 500


@pytest.mark.asyncio
async def test_missing_required_fields_422(client):
    r = await client.post("/turns", json={"session_id": "x"})  # missing messages, timestamp
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_unicode_content_works(client, fresh_user, fresh_session):
    r = await client.post("/turns", json={
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [
            {"role": "user", "content": "Привет! 我喜欢咖啡 ☕ — мой пёс Биscuit 🐶"},
            {"role": "assistant", "content": "🦴"},
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {"language": "mixed"},
    })
    assert r.status_code == 201, r.text


@pytest.mark.asyncio
async def test_empty_messages_array_rejected(client, fresh_user, fresh_session):
    r = await client.post("/turns", json={
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    assert 400 <= r.status_code < 500


@pytest.mark.asyncio
async def test_query_with_punctuation_only(client, fresh_user, fresh_session):
    """An unusual but legal query should not crash recall."""
    r = await client.post("/recall", json={
        "query": "??? !!!",
        "session_id": fresh_session,
        "user_id": fresh_user,
        "max_tokens": 100,
    })
    assert r.status_code == 200
