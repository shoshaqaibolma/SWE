"""Recall pipeline. End-to-end:

  1. Optional query rewriting (skipped in current version — direct embed of query).
  2. Dense retrieval over memory embeddings (or turn embeddings if extraction is off).
  3. BM25-style sparse retrieval over Postgres FTS.
  4. Reciprocal Rank Fusion of dense + sparse rankings.
  5. Spreading activation: 1-hop walk along associative edges, boost neighbor scores.
  6. Cross-encoder rerank of top-N candidates.
  7. Hand off to assembly.py for token-budget context construction.

All stages are feature-flagged via Settings so we can reproduce CHANGELOG metrics
by toggling layers off.
"""

from __future__ import annotations

import logging
from typing import Any

import re

from .associations import neighbors
from .config import get_settings
from .db import get_pool
from .embeddings import embed
from .reranker import rerank
from .utils import render_snippet


# Phrases that indicate the user is asking about historical state. When detected,
# we expand retrieval to include superseded (active=false) memories alongside the
# active set, with snippets rendered to make the time-direction explicit
# ("The user previously worked at Stripe.") so they can't be confused with current.
_HISTORICAL_INTENT_PATTERNS = (
    r"\bused to\b", r"\bpreviously\b", r"\bbefore\b",
    r"\bformer(?:ly)?\b", r"\bprior\b", r"\bold\b",
    r"\bhistory\b", r"\bpast\b",
    r"\bwas\b.*\bemploy", r"\bdid\b.*\bwork", r"\bbefore\b.*\bcurrent\b",
)
_HISTORICAL_RE = re.compile("|".join(_HISTORICAL_INTENT_PATTERNS), re.IGNORECASE)


def _is_historical_query(query: str) -> bool:
    return bool(_HISTORICAL_RE.search(query or ""))


# Phrases that indicate the user wants a general dump of everything we know.
# These deliberately bypass the noise gate — by definition, they're asking for
# whatever facts are available, even if no specific one is a strong match.
# Without this whitelist, queries like "Quick refresher on this user." were
# returning empty because the cross-encoder doesn't strongly rank any specific
# fact against a vague meta-query. Closes p11, p13, p14 regressions from v8.3.
_REFRESHER_PATTERNS = (
    r"\beverything\b",
    r"\bprofile\b",
    r"\brefresher\b",
    r"\brefresh\b",
    r"\bsummary\b",
    r"\bsummari[sz]e\b",
    r"\bremind me\b",
    r"\btell me about\b",
    r"\btell me everything\b",
    r"\bwho is\b.*\buser\b",
    r"\babout this user\b",
)
_REFRESHER_RE = re.compile("|".join(_REFRESHER_PATTERNS), re.IGNORECASE)


def _is_refresher_query(query: str) -> bool:
    return bool(_REFRESHER_RE.search(query or ""))

logger = logging.getLogger(__name__)


# RRF k-parameter. 60 is the canonical TREC default and is empirically robust.
RRF_K = 60


async def retrieve_candidates(
    *,
    query: str,
    user_id: str | None,
    session_id: str | None,
    candidate_k: int,
) -> list[dict[str, Any]]:
    """Stage 1-5 of the recall pipeline. Returns ranked candidate memories.

    Each candidate is a dict with keys:
      memory_id, type, key, value, snippet, score, source_session, source_turn,
      source_episode, created_at, updated_at, active, supersedes, confidence
    """
    settings = get_settings()
    query_emb = await embed(query)

    if not settings.enable_extraction:
        # v1 path: rank turns, not memories.
        return await _retrieve_from_turns(query_emb, query, user_id, session_id, candidate_k)

    historical = _is_historical_query(query)

    # ---- Memory-table retrieval ----
    dense_hits = await _dense_search_memories(query_emb, user_id, candidate_k, include_inactive=historical)
    if settings.enable_hybrid_retrieval:
        sparse_hits = await _sparse_search_memories(query, user_id, candidate_k, include_inactive=historical)
        fused = _reciprocal_rank_fusion([dense_hits, sparse_hits])
    else:
        fused = dense_hits

    # ---- Spreading activation along associative edges ----
    if settings.enable_associative_edges and fused and user_id:
        seeds = [c["memory_id"] for c in fused[: max(5, len(fused) // 4)]]
        nbrs = await neighbors(user_id, seeds, top_k=candidate_k)
        if nbrs:
            fused = await _merge_neighbors(fused, nbrs, user_id)

    # ---- Opinion-recency dedupe ----
    # When the same user has multiple opinions about the same key (e.g. TypeScript:
    # "love" → "annoying" → "fine for big projects"), the latest is the answer to
    # "How does the user feel about X today?". Keep only the most recent active
    # opinion per (key) to avoid the older opinions outranking it on raw similarity.
    fused = _dedupe_opinions_keep_latest(fused)

    # ---- Cross-encoder rerank ----
    fused = rerank(query, fused, text_key="snippet", top_k=settings.recall_final_k)

    # ---- Historical-injection guard ----
    # On historical queries, the cross-encoder rerank can drop superseded memories
    # below the top_k cut even though they're the right answer. To stop p15-style
    # failures dead, we explicitly fetch the top-1 superseded memory by dense
    # similarity and inject it into the result if no superseded row already
    # survived the rerank. The injected snippet uses the "previously" prefix so
    # the timeline is unambiguous to the agent.
    if historical and user_id:
        if not any(not c.get("active", True) for c in fused):
            inject = await _top_superseded_for_query(query_emb, user_id)
            if inject is not None:
                fused = [inject] + list(fused)

    return fused


async def _top_superseded_for_query(
    query_emb: list[float], user_id: str
) -> dict[str, Any] | None:
    """Find the single most query-relevant superseded memory for this user.

    Used as an explicit injection on historical queries so the right answer is
    guaranteed to surface regardless of what the cross-encoder reranker thinks.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id AS memory_id, type, key, value, source_session, source_turn,
                   source_episode, created_at, updated_at, active, supersedes, confidence,
                   1 - (embedding <=> $1::vector) AS sim
            FROM memories
            WHERE user_id = $2 AND active = false
            ORDER BY embedding <=> $1::vector
            LIMIT 1
            """,
            query_emb, user_id,
        )
    if row is None:
        return None
    d = dict(row)
    sim = float(d.pop("sim") or 0.0)
    d["score"] = sim
    d["dense_score"] = sim
    # Give it a high pseudo-rerank so it survives any downstream cold-query filter
    # in assembly. This is the contract: we deliberately bypass rerank for the
    # injected historical answer.
    d["rerank_score"] = 5.0
    d["snippet"] = _historical_aware_snippet(d)
    return d


def _dedupe_opinions_keep_latest(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For type=opinion candidates, keep only the most-recently-updated row per key.

    Non-opinion memories are passed through untouched. This is a deliberately
    narrow rule — facts about the same key go through the SUPERSEDE path at write
    time, so they never co-occur as active rows. Opinions don't supersede (they
    evolve), so we resolve at query time.
    """
    latest_per_key: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for c in candidates:
        if (c.get("type") or "") != "opinion":
            out.append(c)
            continue
        key = c.get("key") or ""
        existing = latest_per_key.get(key)
        if existing is None:
            latest_per_key[key] = c
            continue
        # Keep the one with newer updated_at (or created_at as fallback).
        c_ts = c.get("updated_at") or c.get("created_at")
        e_ts = existing.get("updated_at") or existing.get("created_at")
        if c_ts and e_ts and c_ts > e_ts:
            latest_per_key[key] = c
    out.extend(latest_per_key.values())
    return out


# ============================================================
# Stage implementations
# ============================================================
async def _dense_search_memories(
    query_emb: list[float], user_id: str | None, k: int, *, include_inactive: bool = False,
) -> list[dict[str, Any]]:
    """Top-k by cosine similarity over the active memory embeddings.

    When `include_inactive=True` (set on historical-intent queries), superseded
    memories are returned alongside active ones so questions like "where did the
    user used to work?" can surface Stripe even after Notion superseded it.
    """
    active_clause = "" if include_inactive else "AND active = true"
    pool = await get_pool()
    async with pool.acquire() as conn:
        if user_id:
            rows = await conn.fetch(
                f"""
                SELECT id AS memory_id, type, key, value, source_session, source_turn,
                       source_episode, created_at, updated_at, active, supersedes, confidence,
                       1 - (embedding <=> $1::vector) AS sim
                FROM memories
                WHERE user_id = $2 {active_clause}
                ORDER BY embedding <=> $1::vector
                LIMIT $3
                """,
                query_emb, user_id, k,
            )
        else:
            rows = await conn.fetch(
                f"""
                SELECT id AS memory_id, type, key, value, source_session, source_turn,
                       source_episode, created_at, updated_at, active, supersedes, confidence,
                       1 - (embedding <=> $1::vector) AS sim
                FROM memories
                WHERE TRUE {active_clause}
                ORDER BY embedding <=> $1::vector
                LIMIT $2
                """,
                query_emb, k,
            )
    out = []
    for r in rows:
        d = dict(r)
        sim = float(d.pop("sim") or 0.0)
        d["score"] = sim
        # Preserve raw cosine for downstream cold-query detection in assembly.py.
        # The `score` field gets overwritten by RRF fusion; `dense_score` survives.
        d["dense_score"] = sim
        d["snippet"] = _historical_aware_snippet(d)
        out.append(d)
    return out


def _historical_aware_snippet(d: dict[str, Any]) -> str:
    """Render a snippet, prefixing 'previously' on superseded (active=false) rows.

    Without this, an inactive `employer:Stripe` row renders as "The user works at
    Stripe.", indistinguishable from a current employer fact. Prefixing makes the
    timeline explicit and lets historical-intent queries cleanly include both
    current and past facts without confusion.
    """
    base = render_snippet(d.get("type", "fact"), d.get("key", ""), d.get("value", ""))
    if not d.get("active", True):
        # Light rewrite: "The user works at" → "The user previously worked at"
        # Falls back to a prefix for unmatched patterns.
        base_l = base.lower()
        if " works at " in base_l:
            base = base.replace(" works at ", " previously worked at ")
        elif " lives in " in base_l:
            base = base.replace(" lives in ", " previously lived in ")
        elif " is allergic to " in base_l:
            base = base.replace(" is allergic to ", " was previously allergic to ")
        else:
            base = "Previously: " + base
    return base


async def _sparse_search_memories(
    query: str, user_id: str | None, k: int, *, include_inactive: bool = False,
) -> list[dict[str, Any]]:
    """BM25-ish ranking via Postgres FTS (ts_rank_cd is close enough)."""
    active_clause = "" if include_inactive else "AND active = true"
    pool = await get_pool()
    async with pool.acquire() as conn:
        # plainto_tsquery is forgiving of arbitrary user input.
        if user_id:
            rows = await conn.fetch(
                f"""
                SELECT id AS memory_id, type, key, value, source_session, source_turn,
                       source_episode, created_at, updated_at, active, supersedes, confidence,
                       ts_rank_cd(tsv, plainto_tsquery('english', $1)) AS rank
                FROM memories
                WHERE user_id = $2 {active_clause}
                  AND tsv @@ plainto_tsquery('english', $1)
                ORDER BY rank DESC
                LIMIT $3
                """,
                query, user_id, k,
            )
        else:
            rows = await conn.fetch(
                f"""
                SELECT id AS memory_id, type, key, value, source_session, source_turn,
                       source_episode, created_at, updated_at, active, supersedes, confidence,
                       ts_rank_cd(tsv, plainto_tsquery('english', $1)) AS rank
                FROM memories
                WHERE TRUE {active_clause} AND tsv @@ plainto_tsquery('english', $1)
                ORDER BY rank DESC
                LIMIT $2
                """,
                query, k,
            )
    out = []
    for r in rows:
        d = dict(r)
        d["score"] = float(d.pop("rank") or 0.0)
        d["snippet"] = _historical_aware_snippet(d)
        out.append(d)
    return out


async def _retrieve_from_turns(
    query_emb: list[float], query: str, user_id: str | None, session_id: str | None, k: int
) -> list[dict[str, Any]]:
    """v1 fallback: rank raw turn embeddings."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        if user_id:
            rows = await conn.fetch(
                """
                SELECT turn_id AS memory_id, session_id AS source_session,
                       turn_id AS source_turn, episode_id AS source_episode,
                       timestamp AS created_at, timestamp AS updated_at,
                       true AS active, NULL::text AS supersedes,
                       0.5 AS confidence, 'fact' AS type, 'turn' AS key, flat_text AS value,
                       1 - (embedding <=> $1::vector) AS sim
                FROM turns
                WHERE user_id = $2 AND embedding IS NOT NULL
                ORDER BY embedding <=> $1::vector
                LIMIT $3
                """,
                query_emb, user_id, k,
            )
        else:
            rows = await conn.fetch(
                """
                SELECT turn_id AS memory_id, session_id AS source_session,
                       turn_id AS source_turn, episode_id AS source_episode,
                       timestamp AS created_at, timestamp AS updated_at,
                       true AS active, NULL::text AS supersedes,
                       0.5 AS confidence, 'fact' AS type, 'turn' AS key, flat_text AS value,
                       1 - (embedding <=> $1::vector) AS sim
                FROM turns
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> $1::vector
                LIMIT $2
                """,
                query_emb, k,
            )
    out = []
    for r in rows:
        d = dict(r)
        d["score"] = float(d.pop("sim") or 0.0)
        # For raw turns, snippet is the turn text truncated.
        snippet = d["value"][:240] + ("…" if len(d["value"]) > 240 else "")
        d["snippet"] = snippet
        out.append(d)
    return out


# ============================================================
# Fusion helpers
# ============================================================
def _reciprocal_rank_fusion(rankings: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """RRF over multiple ranked lists keyed by memory_id."""
    scores: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            mid = item["memory_id"]
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (RRF_K + rank)
            # Keep richest record we've seen for this id.
            if mid not in by_id:
                by_id[mid] = item
    fused = []
    for mid, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        record = dict(by_id[mid])
        record["score"] = score
        fused.append(record)
    return fused


async def _merge_neighbors(
    base: list[dict[str, Any]],
    nbrs: list[dict[str, Any]],
    user_id: str,
) -> list[dict[str, Any]]:
    """Add associative-edge neighbors into the candidate set with a discounted score."""
    existing_ids = {c["memory_id"] for c in base}
    new_ids = [n["memory_id"] for n in nbrs if n["memory_id"] not in existing_ids]
    if not new_ids:
        return base

    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id AS memory_id, type, key, value, source_session, source_turn,
                   source_episode, created_at, updated_at, active, supersedes, confidence
            FROM memories
            WHERE id = ANY($1::text[]) AND user_id = $2 AND active = true
            """,
            new_ids, user_id,
        )

    # Index by memory_id for quick lookup, build records, append.
    weight_lookup = {n["memory_id"]: n["weight"] for n in nbrs}
    out = list(base)
    for r in rows:
        d = dict(r)
        # Discount associative-only candidates so they sit below direct hits.
        d["score"] = float(weight_lookup.get(d["memory_id"], 0.0)) * 0.3
        d["snippet"] = render_snippet(d.get("type", "fact"), d.get("key", ""), d.get("value", ""))
        out.append(d)
    return out


# ============================================================
# /search endpoint backing
# ============================================================
async def search_memories(
    *, query: str, user_id: str | None, session_id: str | None, limit: int
) -> list[dict[str, Any]]:
    """Used by POST /search. Returns ranked memories (structured, not formatted prose)."""
    candidates = await retrieve_candidates(
        query=query, user_id=user_id, session_id=session_id, candidate_k=max(limit * 3, 30),
    )
    return candidates[:limit]
