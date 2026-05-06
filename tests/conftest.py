"""Pytest fixtures.

These tests run *against a live service* — assume `docker compose up` has been done
and the service is reachable at http://localhost:8080. The CI / smoke pattern is:

    docker compose up -d
    until curl -sf http://localhost:8080/health; do sleep 1; done
    pytest tests/

We avoid spinning Postgres up inside pytest because the production code path is
specific to pgvector and we want tests to exercise it.
"""

from __future__ import annotations

import os

import httpx
import pytest

BASE_URL = os.environ.get("MEMORY_SERVICE_URL", "http://localhost:8080")
AUTH_TOKEN = os.environ.get("MEMORY_AUTH_TOKEN", "")


@pytest.fixture(scope="session")
def base_url() -> str:
    return BASE_URL


@pytest.fixture
async def client(base_url: str):
    headers = {}
    if AUTH_TOKEN:
        headers["Authorization"] = f"Bearer {AUTH_TOKEN}"
    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=120.0) as c:
        yield c


@pytest.fixture
async def fresh_user(client: httpx.AsyncClient):
    """Yields a user_id and ensures it's deleted after the test."""
    import uuid
    user_id = f"test-user-{uuid.uuid4().hex[:8]}"
    yield user_id
    # Cleanup. 204 expected; ignore failures so test failures aren't masked.
    try:
        await client.delete(f"/users/{user_id}")
    except Exception:
        pass


@pytest.fixture
async def fresh_session(client: httpx.AsyncClient):
    import uuid
    session_id = f"test-session-{uuid.uuid4().hex[:8]}"
    yield session_id
    try:
        await client.delete(f"/sessions/{session_id}")
    except Exception:
        pass
