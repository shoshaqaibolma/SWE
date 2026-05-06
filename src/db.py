"""Asyncpg connection pool, schema migration, and pgvector codec setup."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, AsyncIterator

import asyncpg
from pgvector.asyncpg import register_vector

from .config import get_settings

logger = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Per-connection setup. Must run on every new connection acquired by the pool."""
    await register_vector(conn)


async def get_pool() -> asyncpg.Pool:
    """Lazily initialize the connection pool. Idempotent."""
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = await asyncpg.create_pool(
            dsn=settings.postgres_dsn,
            min_size=2,
            max_size=10,
            command_timeout=60,
            init=_init_connection,
        )
        logger.info("Postgres pool initialized")
    return _pool


async def close_pool() -> None:
    """Tear down the pool. Called from FastAPI shutdown handler."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        logger.info("Postgres pool closed")


async def run_migrations() -> None:
    """Apply schema.sql idempotently. Safe to call on every boot."""
    schema_path = Path(__file__).parent / "schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8")

    settings = get_settings()
    conn = await asyncpg.connect(dsn=settings.postgres_dsn, command_timeout=60)
    try:
        # Run before pool creation: pgvector's asyncpg codec can only be registered
        # after CREATE EXTENSION has made the public.vector type visible.
        await conn.execute(schema_sql)
    finally:
        await conn.close()
    logger.info("Schema migrations applied")


class Db:
    """Thin convenience wrapper around the pool for code that only needs a connection."""

    @staticmethod
    async def acquire() -> AsyncIterator[asyncpg.Connection]:
        pool = await get_pool()
        async with pool.acquire() as conn:
            yield conn

    @staticmethod
    async def fetch_one(query: str, *args: Any) -> asyncpg.Record | None:
        pool = await get_pool()
        async with pool.acquire() as conn:
            return await conn.fetchrow(query, *args)

    @staticmethod
    async def fetch_all(query: str, *args: Any) -> list[asyncpg.Record]:
        pool = await get_pool()
        async with pool.acquire() as conn:
            return await conn.fetch(query, *args)

    @staticmethod
    async def execute(query: str, *args: Any) -> str:
        pool = await get_pool()
        async with pool.acquire() as conn:
            return await conn.execute(query, *args)
