"""FastAPI entrypoint for the memory service.

Implements the seven-endpoint contract from §3 of the challenge spec:
  GET  /health
  POST /turns
  POST /recall
  POST /search
  GET  /users/{user_id}/memories
  DELETE /sessions/{session_id}
  DELETE /users/{user_id}

POST /turns runs synchronously: by the time it returns 201, the new memories
are already queryable via /recall and /users/{user_id}/memories. This is the
"synchronous correctness" hard constraint from the challenge.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from .assembly import assemble_context
from .associations import update_associations_for_episode
from .config import get_settings
from .db import close_pool, get_pool, run_migrations
from .embeddings import embed
from .episodes import assign_episode
from .extraction import process_turn_extraction
from .models import (
    MemoriesOut,
    MemoryView,
    RecallIn,
    RecallOut,
    SearchIn,
    SearchOut,
    SearchResult,
    TurnIn,
    TurnOut,
)
from .retrieval import retrieve_candidates, search_memories
from .utils import new_id, turn_to_text, utc_now


# ============================================================
# Logging
# ============================================================
logging.basicConfig(
    level=get_settings().log_level,
    format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Reduce noise from chatty third-party loggers without losing our own DEBUG signal.
for noisy in ("httpx", "httpcore", "openai._base_client", "asyncpg.pool"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


# ============================================================
# Lifespan: schema migration on boot
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Service starting up...")
    # Eager pool init + schema migration so /health only goes 200 once we're truly ready.
    await run_migrations()
    await get_pool()
    logger.info("Service ready.")
    yield
    await close_pool()
    logger.info("Service shut down.")


app = FastAPI(
    title="Memory Service",
    version="0.7.0",
    description="Memory service for AI agents — ingestion, extraction, recall.",
    lifespan=lifespan,
)


# ============================================================
# Per-request structured logging middleware
# ============================================================
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Attach a request_id and emit a structured access log line per request.

    Each line shows method/path/status/duration and a short request_id so traces
    can be correlated across the extraction LLM call, the embedding call, and the
    DB queries within a single /turns or /recall.
    """
    request_id = uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    start = time.monotonic()
    try:
        response = await call_next(request)
        elapsed_ms = (time.monotonic() - start) * 1000
        logger.info(
            "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
            request_id, request.method, request.url.path, response.status_code, elapsed_ms,
        )
        # Surface request_id back to the caller for client-side correlation.
        response.headers["X-Request-Id"] = request_id
        return response
    except Exception as exc:
        elapsed_ms = (time.monotonic() - start) * 1000
        logger.exception(
            "request_id=%s method=%s path=%s status=500 duration_ms=%.1f error=%s",
            request_id, request.method, request.url.path, elapsed_ms, exc,
        )
        raise


# ============================================================
# Auth dependency (optional)
# ============================================================
async def verify_auth(request: Request) -> None:
    settings = get_settings()
    if not settings.auth_required:
        return
    header = request.headers.get("authorization")
    if not header or not header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing or malformed Authorization header")
    token = header.split(" ", 1)[1].strip()
    if token != settings.memory_auth_token:
        raise HTTPException(status_code=401, detail="Invalid bearer token")


# ============================================================
# Error handling: never crash on bad input
# ============================================================
@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# ============================================================
# GET /health
# ============================================================
@app.get("/health")
async def health() -> dict[str, str]:
    """Readiness probe. Verifies DB pool is reachable."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"db unavailable: {exc!s}") from exc


# ============================================================
# POST /turns
# ============================================================
@app.post("/turns", status_code=status.HTTP_201_CREATED, response_model=TurnOut)
async def post_turns(turn: TurnIn, _: None = Depends(verify_auth)) -> TurnOut:
    """Ingest a completed conversation turn. Persist + extract synchronously."""
    flat_text = turn_to_text([m.model_dump() for m in turn.messages])
    if not flat_text.strip():
        raise HTTPException(status_code=400, detail="Turn contains no text content")

    turn_id = new_id("turn")
    pool = await get_pool()

    # 1. Embed turn text (used for both v1 fallback recall and episode drift detection).
    turn_emb = await embed(flat_text)

    # 2. Upsert user + session.
    async with pool.acquire() as conn:
        async with conn.transaction():
            if turn.user_id:
                await conn.execute(
                    "INSERT INTO users (user_id) VALUES ($1) ON CONFLICT DO NOTHING",
                    turn.user_id,
                )
            await conn.execute(
                """
                INSERT INTO sessions (session_id, user_id, last_turn_at)
                VALUES ($1, $2, $3)
                ON CONFLICT (session_id) DO UPDATE
                  SET last_turn_at = EXCLUDED.last_turn_at,
                      user_id = COALESCE(sessions.user_id, EXCLUDED.user_id)
                """,
                turn.session_id, turn.user_id, turn.timestamp,
            )

    # 3. Assign to an episode (creates new one if needed).
    episode_id, position = await assign_episode(turn.session_id, turn.timestamp, turn_emb)

    # 4. Insert turn row.
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO turns (turn_id, session_id, user_id, episode_id, position,
                               timestamp, messages, flat_text, metadata, embedding)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9::jsonb, $10::vector)
            """,
            turn_id, turn.session_id, turn.user_id, episode_id, position,
            turn.timestamp,
            __import__("json").dumps([m.model_dump() for m in turn.messages]),
            flat_text,
            __import__("json").dumps(turn.metadata),
            turn_emb,
        )

    # 5. Run extraction + update phase synchronously.
    new_memory_ids: list[str] = []
    if turn.user_id:
        try:
            new_memory_ids = await process_turn_extraction(
                user_id=turn.user_id,
                session_id=turn.session_id,
                turn_id=turn_id,
                episode_id=episode_id,
                turn_text=flat_text,
            )
        except Exception as exc:
            # Extraction failure must not lose the turn — log and proceed.
            logger.exception("Extraction failed for turn %s: %s", turn_id, exc)

    # 6. Update co-occurrence edges for the episode.
    if turn.user_id and new_memory_ids:
        try:
            await update_associations_for_episode(
                user_id=turn.user_id,
                episode_id=episode_id,
                new_memory_ids=new_memory_ids,
            )
        except Exception as exc:
            logger.exception("Association update failed: %s", exc)

    return TurnOut(id=turn_id)


# ============================================================
# POST /recall
# ============================================================
@app.post("/recall", response_model=RecallOut)
async def post_recall(req: RecallIn, _: None = Depends(verify_auth)) -> RecallOut:
    """Return formatted context for the upcoming agent turn."""
    settings = get_settings()
    candidates = await retrieve_candidates(
        query=req.query,
        user_id=req.user_id,
        session_id=req.session_id,
        candidate_k=settings.recall_candidate_k,
    )
    return await assemble_context(
        candidates=candidates,
        user_id=req.user_id,
        session_id=req.session_id,
        query=req.query,
        max_tokens=req.max_tokens,
    )


# ============================================================
# POST /search
# ============================================================
@app.post("/search", response_model=SearchOut)
async def post_search(req: SearchIn, _: None = Depends(verify_auth)) -> SearchOut:
    """Explicit search invoked by an agent tool call. Returns structured results."""
    rows = await search_memories(
        query=req.query, user_id=req.user_id, session_id=req.session_id, limit=req.limit
    )
    results = [
        SearchResult(
            content=r.get("snippet") or f"{r.get('key', '')}: {r.get('value', '')}",
            score=float(r.get("rerank_score", r.get("score", 0.0))),
            session_id=r.get("source_session", "") or "",
            timestamp=r.get("created_at") or utc_now(),
            metadata={
                "memory_id": r.get("memory_id"),
                "type": r.get("type"),
                "key": r.get("key"),
                "value": r.get("value"),
                "confidence": float(r.get("confidence") or 0.0),
                "active": bool(r.get("active", True)),
            },
        )
        for r in rows
    ]
    return SearchOut(results=results)


# ============================================================
# GET /users/{user_id}/memories
# ============================================================
@app.get("/users/{user_id}/memories", response_model=MemoriesOut)
async def get_user_memories(user_id: str, _: None = Depends(verify_auth)) -> MemoriesOut:
    """Inspectable dump of a user's stored memories. Used by reviewers."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, type, key, value, confidence, source_session, source_turn,
                   created_at, updated_at, supersedes, active
            FROM memories
            WHERE user_id = $1
            ORDER BY created_at DESC
            """,
            user_id,
        )
    memories = [
        MemoryView(
            id=r["id"],
            type=r["type"],
            key=r["key"],
            value=r["value"],
            confidence=float(r["confidence"]),
            source_session=r["source_session"],
            source_turn=r["source_turn"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            supersedes=r["supersedes"],
            active=r["active"],
        )
        for r in rows
    ]
    return MemoriesOut(memories=memories)


# ============================================================
# DELETE /sessions/{session_id}
# ============================================================
@app.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(session_id: str, _: None = Depends(verify_auth)) -> None:
    """Cascade-delete all data for a session. ON DELETE CASCADE handles dependents."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM sessions WHERE session_id = $1", session_id)


# ============================================================
# DELETE /users/{user_id}
# ============================================================
@app.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(user_id: str, _: None = Depends(verify_auth)) -> None:
    """Cascade-delete all data for a user."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM users WHERE user_id = $1", user_id)
