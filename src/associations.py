"""Associative edges (v4+) — co-occurrence-based linking with cross-session reinforcement.

This is our answer to the multi-hop problem. Each memory pair that co-occurs in the
same episode gets an undirected weighted edge. The weight is a combination of:
  - intra-episode proximity (1 / (1 + turn_distance))
  - cross-session reinforcement (Jaccard over the set of sessions where the pair appeared)

Inspired by HeLa-Mem's Hebbian linking and AriGraph's episodic edges, but with a
session-Jaccard scoring function instead of additive Hebbian counts. Jaccard is bounded
[0,1] and naturally penalizes pairs where one fact dominates (e.g. user identity
facts that co-occur with everything).
"""

from __future__ import annotations

import logging
from typing import Any

from .config import get_settings
from .db import get_pool

logger = logging.getLogger(__name__)


# Smallest weight increment we bother storing — saves edge bloat.
MIN_EDGE_WEIGHT = 0.05
# After this many turns apart in the same episode, don't form an edge at all.
MAX_TURN_DISTANCE = 8


async def update_associations_for_episode(
    *,
    user_id: str,
    episode_id: int,
    new_memory_ids: list[str],
) -> None:
    """For each new memory in this episode, form/strengthen edges with prior memories
    in the same episode, plus update cross-session presence stats.
    """
    settings = get_settings()
    if not settings.enable_associative_edges or not new_memory_ids or not user_id:
        return

    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            # All memories in this episode, with their source turn position.
            rows = await conn.fetch(
                """
                SELECT m.id AS mem_id, t.position AS pos, m.source_session
                FROM memories m
                JOIN turns t ON t.turn_id = m.source_turn
                WHERE m.source_episode = $1 AND m.user_id = $2
                """,
                episode_id, user_id,
            )

            mems = [(r["mem_id"], r["pos"], r["source_session"]) for r in rows]
            new_set = set(new_memory_ids)

            # For each new memory, edge to every other memory in the episode.
            for mem_id, pos, session_id in mems:
                if mem_id not in new_set:
                    continue
                for other_id, other_pos, _ in mems:
                    if other_id == mem_id:
                        continue
                    distance = abs(pos - other_pos)
                    if distance > MAX_TURN_DISTANCE:
                        continue
                    delta = 1.0 / (1.0 + distance)
                    if delta < MIN_EDGE_WEIGHT:
                        continue

                    # Canonical ordering for unique edges.
                    a, b = sorted([mem_id, other_id])
                    await conn.execute(
                        """
                        INSERT INTO associations
                            (user_id, a_id, b_id, cooccur_count, weight, sessions, last_seen)
                        VALUES ($1, $2, $3, 1, $4, ARRAY[$5]::TEXT[], NOW())
                        ON CONFLICT (user_id, a_id, b_id) DO UPDATE SET
                            cooccur_count = associations.cooccur_count + 1,
                            weight        = associations.weight + EXCLUDED.weight,
                            sessions      = (
                                SELECT ARRAY(SELECT DISTINCT unnest(associations.sessions || EXCLUDED.sessions))
                            ),
                            last_seen     = NOW()
                        """,
                        user_id, a, b, delta, session_id,
                    )

            # After raw weight updates, recompute Jaccard reinforcement for this episode's edges.
            if settings.enable_episodes:  # cross-session reinforcement is part of v5
                await _refresh_jaccard_for_memories(conn, user_id, list(new_set))


async def _refresh_jaccard_for_memories(conn, user_id: str, mem_ids: list[str]) -> None:
    """Recompute the Jaccard-style cross-session boost for all edges touching `mem_ids`.

    The stored weight is updated to:
        weight = raw_proximity_sum * (1 + jaccard(sessions_a, sessions_b))

    Where jaccard is over the set of sessions each fact has appeared in.
    """
    if not mem_ids:
        return

    rows = await conn.fetch(
        """
        SELECT a_id, b_id, weight, sessions
        FROM associations
        WHERE user_id = $1 AND (a_id = ANY($2::text[]) OR b_id = ANY($2::text[]))
        """,
        user_id, mem_ids,
    )
    for r in rows:
        a_sessions = await conn.fetchval(
            "SELECT ARRAY_AGG(DISTINCT session_id) FROM memory_session_presence WHERE memory_id = $1",
            r["a_id"],
        ) or []
        b_sessions = await conn.fetchval(
            "SELECT ARRAY_AGG(DISTINCT session_id) FROM memory_session_presence WHERE memory_id = $1",
            r["b_id"],
        ) or []
        sa, sb = set(a_sessions), set(b_sessions)
        union = sa | sb
        inter = sa & sb
        jaccard = (len(inter) / len(union)) if union else 0.0
        # We don't overwrite the raw weight; we store boosted weight as the canonical column.
        new_weight = float(r["weight"]) * (1.0 + jaccard)
        await conn.execute(
            "UPDATE associations SET weight = $1 WHERE user_id = $2 AND a_id = $3 AND b_id = $4",
            new_weight, user_id, r["a_id"], r["b_id"],
        )


async def neighbors(user_id: str, memory_ids: list[str], *, top_k: int = 20) -> list[dict[str, Any]]:
    """One-hop neighborhood of `memory_ids` along associative edges.

    Returns rows of {memory_id, total_weight} where memory_id is a *neighbor*
    (not in `memory_ids`) and total_weight is the summed weight of edges
    connecting it to any of the seed memories.
    """
    if not memory_ids:
        return []

    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            WITH edges AS (
                SELECT
                    CASE WHEN a_id = ANY($1::text[]) THEN b_id ELSE a_id END AS neighbor_id,
                    weight
                FROM associations
                WHERE user_id = $2
                  AND (a_id = ANY($1::text[]) OR b_id = ANY($1::text[]))
            )
            SELECT neighbor_id, SUM(weight) AS total_weight
            FROM edges
            WHERE neighbor_id <> ALL($1::text[])
            GROUP BY neighbor_id
            ORDER BY total_weight DESC
            LIMIT $3
            """,
            memory_ids, user_id, top_k,
        )
    return [{"memory_id": r["neighbor_id"], "weight": float(r["total_weight"])} for r in rows]
