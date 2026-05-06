"""Episode segmentation (v5+).

An *episode* is a topically-coherent run of turns inside a session. We segment for
two reasons:
1. The extraction LLM gets cleaner context if previous off-topic turns aren't included.
2. Co-occurrence edges between memories are formed *within* an episode, not across
   episode boundaries — this stops a long session from creating spurious links between
   unrelated topics that happen to share a session_id.

The heuristic is intentionally simple:
- If the current turn arrives more than INACTIVITY_GAP after the previous turn, start a new episode.
- Else if the rolling embedding distance from the last N turns exceeds DRIFT_THRESHOLD, start a new episode.
- Else extend the current episode.

This is cheap: one cosine comparison per turn, no LLM call. HiMem and Nemori use
fancier dual-channel surprise detection; we don't have the time budget to justify it
and the simple heuristic measurably beats no segmentation on our fixture.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from .config import get_settings
from .db import get_pool

logger = logging.getLogger(__name__)


# Tunable thresholds.  Defended in CHANGELOG entry for v5.
INACTIVITY_GAP = timedelta(minutes=15)
DRIFT_THRESHOLD = 0.55      # cosine distance; >0.55 = topic shift
DRIFT_WINDOW_TURNS = 3      # compare against rolling avg of last 3 turn embeddings


async def assign_episode(
    session_id: str,
    turn_timestamp,
    turn_embedding: list[float],
) -> tuple[int, int]:
    """Assign the incoming turn to an episode. Returns (episode_id, position_in_episode).

    Creates a new episode if needed. This function is the source of truth for both
    episode_id on the turn row and intra-episode position used by the association
    weighting.
    """
    settings = get_settings()
    if not settings.enable_episodes:
        # Episodes disabled (v4 and earlier). Use a single episode per session.
        return await _ensure_singleton_episode(session_id, turn_timestamp)

    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Find the most recent episode for this session.
            row = await conn.fetchrow(
                """
                SELECT episode_id, ended_at
                FROM episodes
                WHERE session_id = $1
                ORDER BY started_at DESC
                LIMIT 1
                FOR UPDATE
                """,
                session_id,
            )

            should_open_new = False

            if row is None:
                should_open_new = True
            else:
                # Inactivity gap: if last turn in this session is >GAP ago, open new episode.
                last_turn_at = await conn.fetchval(
                    "SELECT MAX(timestamp) FROM turns WHERE episode_id = $1",
                    row["episode_id"],
                )
                if last_turn_at is None or (turn_timestamp - last_turn_at) > INACTIVITY_GAP:
                    if last_turn_at is not None:
                        should_open_new = True

                # Topic drift: rolling average of last N turn embeddings.
                if not should_open_new and turn_embedding is not None:
                    drift = await _compute_drift(conn, row["episode_id"], turn_embedding)
                    if drift is not None and drift > DRIFT_THRESHOLD:
                        logger.info("Topic drift %.3f > %.3f; opening new episode in session %s",
                                    drift, DRIFT_THRESHOLD, session_id)
                        should_open_new = True

            if should_open_new:
                episode_id = await conn.fetchval(
                    """
                    INSERT INTO episodes (session_id, started_at)
                    VALUES ($1, $2)
                    RETURNING episode_id
                    """,
                    session_id, turn_timestamp,
                )
            else:
                episode_id = row["episode_id"]

            position = await conn.fetchval(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM turns WHERE episode_id = $1",
                episode_id,
            )

    return episode_id, position


async def _ensure_singleton_episode(session_id: str, turn_timestamp) -> tuple[int, int]:
    """Used when episode segmentation is disabled — one episode per session."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                "SELECT episode_id FROM episodes WHERE session_id = $1 LIMIT 1",
                session_id,
            )
            if row is None:
                episode_id = await conn.fetchval(
                    "INSERT INTO episodes (session_id, started_at) VALUES ($1, $2) RETURNING episode_id",
                    session_id, turn_timestamp,
                )
            else:
                episode_id = row["episode_id"]
            position = await conn.fetchval(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM turns WHERE episode_id = $1",
                episode_id,
            )
    return episode_id, position


async def _compute_drift(conn, episode_id: int, current_embedding: list[float]) -> float | None:
    """Cosine distance between current turn and rolling avg of last N turns in episode."""
    rows = await conn.fetch(
        """
        SELECT embedding FROM turns
        WHERE episode_id = $1 AND embedding IS NOT NULL
        ORDER BY position DESC
        LIMIT $2
        """,
        episode_id, DRIFT_WINDOW_TURNS,
    )
    if not rows:
        return None
    # Compute simple mean embedding.
    n = len(rows)
    avg: list[float] = [0.0] * len(current_embedding)
    for r in rows:
        emb = r["embedding"]
        # asyncpg+pgvector returns numpy array; coerce to list.
        emb_list = emb.tolist() if hasattr(emb, "tolist") else list(emb)
        for i, v in enumerate(emb_list):
            avg[i] += v / n

    return _cosine_distance(current_embedding, avg)


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na == 0 or nb == 0:
        return 1.0
    sim = dot / (na * nb)
    return 1.0 - sim
