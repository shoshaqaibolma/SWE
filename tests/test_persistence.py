"""Persistence test — required by §7.

Verifies that data written before `docker compose down` is still queryable after
`docker compose up`. Cannot fully exercise that lifecycle inside pytest, so this
test is a soft proxy: it writes a turn, requests memory inspection, then waits
briefly to allow any background work to settle and verifies the data is still
present. The README documents how to run the full restart test manually.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest


@pytest.mark.asyncio
async def test_data_persists_within_session(client, fresh_user, fresh_session):
    """At minimum, written data must be queryable after a small delay."""
    payload = {
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [
            {"role": "user", "content": "I'm a product manager at Linear."},
            {"role": "assistant", "content": "Cool."},
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metadata": {},
    }
    await client.post("/turns", json=payload)
    await asyncio.sleep(0.5)

    r = await client.get(f"/users/{fresh_user}/memories")
    assert r.status_code == 200
    # We don't assert specific facts (LLM extraction varies), only that the row count > 0
    # *or* that recall finds something relevant. Either is acceptable evidence of persistence.
    body = r.json()
    has_memory = len(body.get("memories", [])) > 0

    if not has_memory:
        # If extraction is disabled, recall over turns should still work.
        rec = await client.post("/recall", json={
            "query": "Where does the user work?",
            "session_id": fresh_session,
            "user_id": fresh_user,
            "max_tokens": 256,
        })
        assert rec.status_code == 200
        # Either context is non-empty, or there's at least one citation pointing to our turn.
        assert rec.json()["context"] or rec.json()["citations"]
