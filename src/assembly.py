"""Context assembly under a token budget.

`/recall` returns a single string ready to be injected into the agent's prompt.
Given a list of ranked candidates and `max_tokens`, we pick what to include
under three priority tiers:

  1. STABLE IDENTITY  — durable user attributes (employer, location, family, allergies).
                         These set the agent's mental model of who it is talking to.
  2. QUERY-RELEVANT   — top-scored memories from the retrieval ranking.
                         These directly answer the query.
  3. RECENT CONTEXT   — turns from the current session, in order.
                         Provides short-term continuity even when /recall is
                         asked something orthogonal to the current chat.

The split between tiers is roughly 30/50/20 of the budget, but we never
half-include a memory: each candidate is included only if its full token
cost fits in the remaining budget.

This priority is a design choice — defended in the README. Other reasonable
splits exist; this one is justified empirically on the fixture and follows the
"stable identity first" principle from the challenge doc.
"""

from __future__ import annotations

import logging
from typing import Any

from .config import get_settings
from .db import get_pool
from .models import Citation, RecallOut
from .utils import count_tokens

logger = logging.getLogger(__name__)


# Memory types that count as "stable identity".
IDENTITY_TYPES = {"fact", "preference"}
# Keys that get highest priority within stable identity.
IDENTITY_KEYS_PRIORITY = (
    "name", "employer", "occupation", "lives_in", "location",
    "diet", "allergic_to", "allergy", "has_pet", "family", "pronouns",
)


async def assemble_context(
    *,
    candidates: list[dict[str, Any]],
    user_id: str | None,
    session_id: str,
    query: str,
    max_tokens: int,
) -> RecallOut:
    """Build the formatted context string + citations under the token budget."""
    settings = get_settings()
    if not candidates and not user_id:
        return RecallOut(context="", citations=[])

    if not settings.enable_priority_assembly:
        return _flat_assembly(candidates, max_tokens)

    # ---- Tier budgets ----
    identity_budget = int(max_tokens * 0.30)
    relevant_budget = int(max_tokens * 0.50)
    recent_budget = max_tokens - identity_budget - relevant_budget

    citations: list[Citation] = []
    seen_ids: set[str] = set()

    # ---- Tier 1: Stable identity ----
    identity_lines: list[str] = []
    if user_id:
        identity = await _fetch_stable_identity(user_id)
        identity_text, used_ids, identity_tokens = _pack_facts(
            identity, identity_budget, citations,
        )
        seen_ids.update(used_ids)
        if identity_text.strip():
            identity_lines.append("## Known facts about this user")
            identity_lines.append(identity_text)

    # ---- Tier 2: Query-relevant memories ----
    relevant_lines: list[str] = []
    relevant_candidates = [c for c in candidates if c["memory_id"] not in seen_ids]
    relevant_text, used_ids, relevant_tokens = _pack_facts(
        relevant_candidates, relevant_budget, citations,
    )
    seen_ids.update(used_ids)
    if relevant_text.strip():
        relevant_lines.append("## Relevant from recent conversations")
        relevant_lines.append(relevant_text)

    # ---- Tier 3: Recent session context ----
    recent_lines: list[str] = []
    recent_text, recent_citations = await _recent_session_context(session_id, recent_budget)
    if recent_text.strip():
        recent_lines.append("## Recent conversation in this session")
        recent_lines.append(recent_text)
        citations.extend(recent_citations)

    sections = [s for s in [identity_lines, relevant_lines, recent_lines] if s]
    context = "\n".join("\n".join(section) for section in sections).strip()

    return RecallOut(context=context, citations=citations)


def _flat_assembly(candidates: list[dict], max_tokens: int) -> RecallOut:
    """v6 and earlier: just concatenate candidates until the budget runs out."""
    citations: list[Citation] = []
    text, _, _ = _pack_facts(candidates, max_tokens, citations)
    return RecallOut(context=text, citations=citations)


def _pack_facts(
    candidates: list[dict],
    budget: int,
    citations: list[Citation],
) -> tuple[str, list[str], int]:
    """Greedily pack candidates into `budget` tokens. Returns (text, used_ids, tokens_used)."""
    lines: list[str] = []
    used_ids: list[str] = []
    used = 0
    for c in candidates:
        line = _render_candidate(c)
        cost = count_tokens(line) + 1
        if used + cost > budget:
            continue
        lines.append(line)
        used += cost
        used_ids.append(c["memory_id"])
        # Citations point to source turns. /recall consumers want turn_id, not memory_id.
        citations.append(Citation(
            turn_id=c.get("source_turn") or c["memory_id"],
            score=float(c.get("rerank_score", c.get("score", 0.0))),
            snippet=c.get("snippet", line),
        ))
    return "\n".join(lines), used_ids, used


def _render_candidate(c: dict) -> str:
    """Format a candidate as a readable line."""
    # Preference and opinion get explicit prefixes for clarity.
    type_ = c.get("type", "fact")
    key = c.get("key", "")
    value = c.get("value", "")
    if type_ == "preference":
        return f"- prefers {key.replace('_', ' ')}: {value}"
    if type_ == "opinion":
        return f"- thinks {key.replace('_', ' ')}: {value}"
    if type_ == "event":
        return f"- [event] {key.replace('_', ' ')}: {value}"
    return f"- {key.replace('_', ' ')}: {value}"


async def _fetch_stable_identity(user_id: str) -> list[dict[str, Any]]:
    """Pull active identity-type memories for the user, prioritizing high-impact keys."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id AS memory_id, type, key, value, source_turn, confidence, updated_at
            FROM memories
            WHERE user_id = $1
              AND active = true
              AND type = ANY($2)
            ORDER BY
                CASE WHEN key = ANY($3) THEN 0 ELSE 1 END,
                confidence DESC,
                updated_at DESC
            LIMIT 25
            """,
            user_id, list(IDENTITY_TYPES), list(IDENTITY_KEYS_PRIORITY),
        )
    out = []
    for r in rows:
        d = dict(r)
        d["score"] = float(d["confidence"])
        d["snippet"] = f"{d['key']}: {d['value']}"
        out.append(d)
    return out


async def _recent_session_context(session_id: str, budget: int) -> tuple[str, list[Citation]]:
    """Fetch most recent turns in the session, render them, fit to budget."""
    if budget <= 0:
        return "", []
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT turn_id, flat_text, timestamp
            FROM turns
            WHERE session_id = $1
            ORDER BY timestamp DESC
            LIMIT 8
            """,
            session_id,
        )
    if not rows:
        return "", []

    # Newest last (reading order).
    rows = list(reversed(rows))
    lines: list[str] = []
    citations: list[Citation] = []
    used = 0
    for r in rows:
        snippet = r["flat_text"]
        # Trim very long turns aggressively in this tier — recency matters more than depth.
        snippet = snippet.replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:217] + "…"
        line = f"- [{r['timestamp']:%Y-%m-%d %H:%M}] {snippet}"
        cost = count_tokens(line) + 1
        if used + cost > budget:
            break
        lines.append(line)
        used += cost
        citations.append(Citation(
            turn_id=r["turn_id"],
            score=0.0,
            snippet=snippet,
        ))
    return "\n".join(lines), citations
