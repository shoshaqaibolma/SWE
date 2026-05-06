"""Concurrent-session test — required by §7.

Two distinct users with parallel sessions must not see each other's data.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest


@pytest.mark.asyncio
async def test_two_users_dont_bleed(client):
    import uuid
    user_a = f"test-user-a-{uuid.uuid4().hex[:6]}"
    user_b = f"test-user-b-{uuid.uuid4().hex[:6]}"
    sess_a = f"test-sess-a-{uuid.uuid4().hex[:6]}"
    sess_b = f"test-sess-b-{uuid.uuid4().hex[:6]}"

    try:
        ts = datetime.now(timezone.utc).isoformat()
        await asyncio.gather(
            client.post("/turns", json={
                "session_id": sess_a, "user_id": user_a,
                "messages": [
                    {"role": "user", "content": "I work at Stripe in San Francisco."},
                    {"role": "assistant", "content": "ok"},
                ],
                "timestamp": ts, "metadata": {},
            }),
            client.post("/turns", json={
                "session_id": sess_b, "user_id": user_b,
                "messages": [
                    {"role": "user", "content": "I work at Notion in New York."},
                    {"role": "assistant", "content": "ok"},
                ],
                "timestamp": ts, "metadata": {},
            }),
        )

        # Recall scoped to user_a should not surface user_b's facts.
        r_a = await client.post("/recall", json={
            "query": "Where does the user work?",
            "session_id": sess_a, "user_id": user_a, "max_tokens": 256,
        })
        ctx_a = r_a.json()["context"].lower()
        # user_a should know Stripe; should not know Notion (cross-user leak).
        assert "notion" not in ctx_a, f"User A leaked User B's data: {ctx_a}"

        r_b = await client.post("/recall", json={
            "query": "Where does the user work?",
            "session_id": sess_b, "user_id": user_b, "max_tokens": 256,
        })
        ctx_b = r_b.json()["context"].lower()
        assert "stripe" not in ctx_b, f"User B leaked User A's data: {ctx_b}"
    finally:
        await client.delete(f"/users/{user_a}")
        await client.delete(f"/users/{user_b}")
