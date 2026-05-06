"""Extraction orchestration — turns conversation turns into structured memories.

Pipeline (v3+):
  1. LLM extracts candidate facts + entities + typed relations from the turn text.
  2. For each candidate fact, search for similar existing facts about the same user.
  3. LLM update phase decides ADD / UPDATE / SUPERSEDE / NOOP.
  4. Apply the decision atomically.
  5. Upsert entities and relations.

The whole pipeline runs synchronously inside POST /turns so that by the time
the endpoint returns 201, /recall already sees the new memories. The challenge
explicitly forbids eventual-consistency gaps.
"""

from __future__ import annotations

import logging
from typing import Any

import asyncpg

from .config import get_settings
from .db import get_pool
from .embeddings import embed_batch
from .llm import decide_update, extract_from_turn
from .models import (
    CandidateEntity,
    CandidateFact,
    CandidateRelation,
    ExtractionResult,
    UpdateDecision,
)
from .utils import new_id, normalize_entity_id, utc_now

logger = logging.getLogger(__name__)


# How many existing similar memories to consider in the update phase.
UPDATE_PHASE_K = 5


async def process_turn_extraction(
    *,
    user_id: str,
    session_id: str,
    turn_id: str,
    episode_id: int | None,
    turn_text: str,
) -> list[str]:
    """Run extraction + update phase for a turn. Returns ids of newly-stored memories."""
    settings = get_settings()
    if not settings.enable_extraction:
        # v1 mode: skip extraction entirely.
        return []
    if not user_id:
        # No user_id means we can't scope memories — skip extraction.
        # The contract allows user_id=null but extraction needs a user to attach to.
        return []

    extraction = await extract_from_turn(turn_text)
    if not extraction.facts and not extraction.entities and not extraction.relations:
        return []

    new_memory_ids: list[str] = []

    # ---- Process facts ----
    if extraction.facts:
        new_memory_ids = await _store_facts(
            user_id=user_id,
            session_id=session_id,
            turn_id=turn_id,
            episode_id=episode_id,
            facts=extraction.facts,
        )

    # ---- Process entities + relations (Mem0g typed graph layer) ----
    if settings.enable_typed_graph and (extraction.entities or extraction.relations):
        await _store_entities_and_relations(
            user_id=user_id,
            entities=extraction.entities,
            relations=extraction.relations,
            memory_ids=new_memory_ids,
        )

    return new_memory_ids


# ============================================================
# Facts
# ============================================================
async def _store_facts(
    *,
    user_id: str,
    session_id: str,
    turn_id: str,
    episode_id: int | None,
    facts: list[CandidateFact],
) -> list[str]:
    """Apply each candidate fact via the update phase, return ids of stored rows."""
    settings = get_settings()
    new_ids: list[str] = []

    # Embed all candidate facts in one batch call to amortize API cost.
    fact_texts = [_render_fact_for_embedding(f) for f in facts]
    embeddings = await embed_batch(fact_texts)

    pool = await get_pool()

    for cand, emb in zip(facts, embeddings):
        # Find similar existing memories about same user, same key.
        existing = await _find_similar_memories(user_id=user_id, candidate=cand, embedding=emb, limit=UPDATE_PHASE_K)

        decision: UpdateDecision = await decide_update(cand, existing) if existing else UpdateDecision(operation="ADD")

        # Defensive guard: never SUPERSEDE a high-confidence fact with a low-confidence
        # candidate. The trace from the Mitte-vs-Berlin failure showed the LLM happily
        # superseding lives_in:Berlin (conf 0.95) with lives_in:Mitte (conf 0.70)
        # extracted from "lunch spot near the office in Mitte" — which is not a residence
        # statement at all. A confidence gap > 0.15 in favor of the existing row reverts
        # SUPERSEDE to NOOP, preserving the authoritative earlier fact.
        if decision.operation == "SUPERSEDE" and decision.target_memory_id:
            existing_target = next(
                (m for m in existing if m["id"] == decision.target_memory_id),
                None,
            )
            if existing_target is not None:
                old_conf = float(existing_target.get("confidence") or 0.0)
                new_conf = float(cand.confidence)
                if old_conf >= 0.85 and new_conf < old_conf - 0.15:
                    logger.info(
                        "SUPERSEDE blocked: existing %s=%s (conf %.2f) outranks new "
                        "%s=%s (conf %.2f). Reverting to NOOP.",
                        existing_target["key"], existing_target["value"], old_conf,
                        cand.key, cand.value, new_conf,
                    )
                    decision = UpdateDecision(
                        operation="NOOP",
                        reason=f"Confidence guard: {old_conf:.2f} vs {new_conf:.2f}",
                    )

        if decision.operation == "NOOP":
            logger.debug("NOOP for candidate %s=%s: %s", cand.key, cand.value, decision.reason)
            continue

        async with pool.acquire() as conn:
            async with conn.transaction():
                if decision.operation == "ADD":
                    new_id_ = await _insert_memory(
                        conn, user_id, session_id, turn_id, episode_id, cand, emb
                    )
                    await _record_session_presence(conn, user_id, new_id_, session_id)
                    new_ids.append(new_id_)

                elif decision.operation == "UPDATE" and decision.target_memory_id:
                    # Refine the existing memory in place. We keep the existing id
                    # (so backreferences stay intact) and update value + confidence.
                    await conn.execute(
                        """
                        UPDATE memories
                        SET value = $1,
                            confidence = GREATEST(confidence, $2),
                            updated_at = NOW()
                        WHERE id = $3 AND user_id = $4
                        """,
                        cand.value, cand.confidence, decision.target_memory_id, user_id,
                    )
                    await _record_session_presence(conn, user_id, decision.target_memory_id, session_id)
                    new_ids.append(decision.target_memory_id)

                elif decision.operation == "SUPERSEDE" and decision.target_memory_id:
                    # Mark old inactive, insert new pointing back at old.
                    new_id_ = await _insert_memory(
                        conn, user_id, session_id, turn_id, episode_id, cand, emb,
                        supersedes=decision.target_memory_id,
                    )
                    await conn.execute(
                        """
                        UPDATE memories
                        SET active = false,
                            superseded_by = $1,
                            updated_at = NOW()
                        WHERE id = $2 AND user_id = $3
                        """,
                        new_id_, decision.target_memory_id, user_id,
                    )
                    await _record_session_presence(conn, user_id, new_id_, session_id)
                    new_ids.append(new_id_)

                else:
                    # Fallthrough — treat as ADD.
                    new_id_ = await _insert_memory(
                        conn, user_id, session_id, turn_id, episode_id, cand, emb
                    )
                    await _record_session_presence(conn, user_id, new_id_, session_id)
                    new_ids.append(new_id_)

    return new_ids


def _render_fact_for_embedding(cand: CandidateFact) -> str:
    """Render a fact as a natural-language sentence for embedding.

    Aligning embedding text and snippet text (used by the cross-encoder reranker)
    means dense retrieval and reranking score the same surface representation,
    which improves recall consistency.
    """
    from .utils import render_snippet  # local import to avoid circular dep
    return render_snippet(cand.type, cand.key, cand.value)


async def _find_similar_memories(
    *,
    user_id: str,
    candidate: CandidateFact,
    embedding: list[float],
    limit: int,
) -> list[dict[str, Any]]:
    """Pull existing active memories with same key OR high embedding similarity."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, type, key, value, confidence, active,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM memories
            WHERE user_id = $2
              AND (key = $3 OR 1 - (embedding <=> $1::vector) > 0.78)
              AND active = true
            ORDER BY similarity DESC
            LIMIT $4
            """,
            embedding, user_id, candidate.key, limit,
        )
    return [dict(r) for r in rows]


async def _insert_memory(
    conn: asyncpg.Connection,
    user_id: str,
    session_id: str,
    turn_id: str,
    episode_id: int | None,
    cand: CandidateFact,
    embedding: list[float],
    *,
    supersedes: str | None = None,
) -> str:
    mid = new_id("mem")
    await conn.execute(
        """
        INSERT INTO memories
            (id, user_id, type, key, value, confidence,
             source_session, source_turn, source_episode,
             supersedes, active, embedding)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, true, $11::vector)
        """,
        mid, user_id, cand.type, cand.key, cand.value, cand.confidence,
        session_id, turn_id, episode_id, supersedes, embedding,
    )
    return mid


async def _record_session_presence(
    conn: asyncpg.Connection, user_id: str, memory_id: str, session_id: str
) -> None:
    """Track which sessions a memory has appeared in (used for cross-session reinforcement)."""
    await conn.execute(
        """
        INSERT INTO memory_session_presence (user_id, memory_id, session_id)
        VALUES ($1, $2, $3)
        ON CONFLICT DO NOTHING
        """,
        user_id, memory_id, session_id,
    )


# ============================================================
# Entities + relations (Mem0g typed graph)
# ============================================================
async def _store_entities_and_relations(
    *,
    user_id: str,
    entities: list[CandidateEntity],
    relations: list[CandidateRelation],
    memory_ids: list[str],
) -> None:
    if not entities and not relations:
        return

    # Embed entity names so we can resolve fuzzy matches across sessions.
    name_lookup: dict[str, str] = {}  # name -> entity_id
    if entities:
        ent_texts = [f"{e.entity_type}: {e.name}" for e in entities]
        embeddings = await embed_batch(ent_texts)

        pool = await get_pool()
        async with pool.acquire() as conn:
            for ent, emb in zip(entities, embeddings):
                eid = normalize_entity_id(ent.name, ent.entity_type)
                name_lookup[ent.name.lower()] = eid
                await conn.execute(
                    """
                    INSERT INTO entities (id, user_id, name, entity_type, embedding)
                    VALUES ($1, $2, $3, $4, $5::vector)
                    ON CONFLICT (id) DO UPDATE SET
                        name = EXCLUDED.name,
                        entity_type = EXCLUDED.entity_type
                    """,
                    eid, user_id, ent.name, ent.entity_type, emb,
                )

    if relations:
        pool = await get_pool()
        async with pool.acquire() as conn:
            for rel in relations:
                subj_id = name_lookup.get(rel.subject.lower())
                obj_id = name_lookup.get(rel.object.lower())
                if not subj_id or not obj_id:
                    # Subject/object weren't extracted as entities — skip rather than guess.
                    logger.debug("Skipping relation with unresolved entities: %s", rel)
                    continue
                # Attach to first new memory if any (best-effort provenance).
                memory_id = memory_ids[0] if memory_ids else None
                try:
                    await conn.execute(
                        """
                        INSERT INTO relations (user_id, subject_id, predicate, object_id, memory_id)
                        VALUES ($1, $2, $3, $4, $5)
                        ON CONFLICT DO NOTHING
                        """,
                        user_id, subj_id, rel.predicate, obj_id, memory_id,
                    )
                except asyncpg.PostgresError as exc:
                    logger.warning("Failed to insert relation %s: %s", rel, exc)
