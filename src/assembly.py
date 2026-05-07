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
from .retrieval import _is_historical_query, _is_refresher_query
from .utils import count_tokens

logger = logging.getLogger(__name__)


# Memory types that count as "stable identity".
IDENTITY_TYPES = {"fact", "preference"}
# Keys that get highest priority within stable identity.
# Broad list because the extraction LLM picks key names freely — synonyms must all
# resolve to the same priority tier (so role/job_title/position all count as identity).
IDENTITY_KEYS_PRIORITY = (
    # name & demographics
    "name", "first_name", "last_name", "pronouns", "age", "birthday",
    # work
    "employer", "company", "occupation", "role", "job_title", "title", "position",
    "previous_employer", "previous_role",
    # location
    "lives_in", "location", "city", "country", "moved_from", "moved_to",
    # health / dietary
    "diet", "allergic_to", "allergy", "allergies", "medical_condition",
    # family / relationships
    "has_pet", "pet", "family", "spouse", "partner", "married_to", "children",
    # communication style preferences
    "communication_style", "writing_style", "email_style", "preferred_format",
)

# Cold-query threshold (dense cosine). Below this AND no positive cross-encoder hit
# means the query is likely off-topic. Used in cold_query detection below.
COLD_QUERY_SCORE_THRESHOLD = 0.15

# Hard noise gate has two paths:
# 1. STRONG: cross-encoder is very confident the query is unrelated to anything
#    we know (best rerank < -8). Triggers regardless of dense score, because the
#    cross-encoder is a more discriminating relevance signal than cosine.
# 2. WEAK: both signals weakly agree (rerank < -3 AND dense < 0.30). The AND is
#    important — it stops a vague-but-on-topic query like "Quick refresher" from
#    being misclassified as noise.
HARD_NOISE_RERANK_STRONG = -8.0
HARD_NOISE_RERANK_WEAK = -3.0
HARD_NOISE_DENSE_THRESHOLD = 0.30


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

    # ---- Cold-query detection ----
    # The previous version of this gate compared rerank_score against a positive
    # threshold, which misfired because cross-encoder scores are typically negative
    # even on relevant matches. We now use the dense cosine score (preserved on the
    # candidate dict before fusion when available) and require BOTH a low best score
    # AND a query that's plausibly off-topic (no candidate has a positive rerank).
    # A cold-query just downgrades the noise-resistance behavior: identity tier is
    # not suppressed, so identity-bearing queries still work, but if you genuinely
    # have nothing relevant the relevant-tier candidates won't be padded with garbage.
    best_dense = max(
        (
            float(c.get("dense_score") or 0.0)
            for c in candidates
            if c.get("dense_score") is not None
        ),
        default=None,
    )
    best_rerank = max(
        (float(c.get("rerank_score") or 0.0) for c in candidates),
        default=None,
    )
    # Treat as cold only if (a) we have dense scores at all, (b) best dense is below
    # the threshold, (c) no candidate had a positive cross-encoder hit. Used only as
    # a relevance filter inside the relevant tier, not as an identity-tier kill switch.
    cold_query = (
        best_dense is not None
        and best_dense < COLD_QUERY_SCORE_THRESHOLD
        and (best_rerank is None or best_rerank < 0)
    )

    # Historical-intent queries are NEVER treated as noise — they should always
    # surface superseded memories that retrieval was already configured to find.
    historical_query = _is_historical_query(query)

    # Refresher-intent queries ("give me a profile", "quick refresher", "tell me
    # everything about this user") are also NEVER treated as noise. They're vague
    # by design — no single fact directly answers them, so the cross-encoder
    # gives nothing a positive score, but the right behavior is to dump identity
    # and let the agent pick. Without this whitelist, p11/p13/p14 regressed in
    # v8.3 because the count-based noise gate fired on them.
    refresher_query = _is_refresher_query(query)

    # Hard noise gate, count-based.
    # Threshold-based gates (rerank < X AND dense < Y) are brittle: cross-encoder
    # score distributions vary by snippet length and topic, and a single weakly
    # matching identity memory can keep scores above any fixed threshold even
    # when the query is genuinely off-topic. The cleaner signal is whether ANY
    # candidate has a positive rerank score — a positive cross-encoder score is
    # a binary "the model thinks this is relevant" judgment.
    #
    # Rule: if (a) the query has no historical intent, AND (b) zero candidates
    # have a positive rerank score, AND (c) the best dense match is also weak
    # (<0.45, raised from 0.30), then the query is about a topic we have no
    # data on. Return empty.
    #
    # The dense threshold prevents false-positives on vague queries like
    # "Quick refresher on this user" where the cross-encoder may not score
    # any single fact above 0 but the embeddings still strongly cluster.
    positive_rerank_count = sum(
        1 for c in candidates
        if float(c.get("rerank_score") or 0.0) > 0.0
    )
    if (
        not historical_query
        and not refresher_query
        and positive_rerank_count == 0
        and (best_dense is None or best_dense < 0.45)
    ):
        return RecallOut(context="", citations=[])

    citations: list[Citation] = []
    seen_ids: set[str] = set()

    # ---- Tier 1: Stable identity ----
    # Always include identity when we have a user — the agent should know who it is
    # talking to even on tangential queries. Cold-query handling now lives in the
    # relevant tier (we filter out negative-scoring candidates instead).
    identity_lines: list[str] = []
    if user_id:
        identity = await _fetch_stable_identity(user_id)
        identity_text, used_ids, identity_tokens = _pack_facts(
            identity, identity_budget, citations,
        )
        seen_ids.update(used_ids)
        if identity_text.strip():
            # Use a tight header on small budgets so the section overhead doesn't
            # eat the room reserved for the actual facts.
            header = "Known about user:" if max_tokens < 200 else "## Known facts about this user"
            identity_lines.append(header)
            identity_lines.append(identity_text)

    # ---- Tier 2: Query-relevant memories ----
    # On a cold query, drop candidates whose rerank is non-positive (best signal we
    # have for genuine semantic match). Cold queries naturally collapse this tier
    # to empty, which is the right behavior for "What is the user's favorite movie?"
    # when we have no movie-related memories.
    #
    # EXCEPTION: historical queries always include their candidates. For
    # "where did the user used to work?", the Stripe (superseded) memory may
    # rerank slightly negatively because the cross-encoder doesn't strongly
    # connect "previously worked" to "used to work". We trust the historical-
    # intent regex over the rerank score in this case; without this carve-out
    # p15 fails because the right answer gets filtered out.
    relevant_lines: list[str] = []
    relevant_candidates = [c for c in candidates if c["memory_id"] not in seen_ids]
    if cold_query and not historical_query and not refresher_query:
        relevant_candidates = [
            c for c in relevant_candidates
            if float(c.get("rerank_score") or 0.0) > 0
        ]
    relevant_text, used_ids, relevant_tokens = _pack_facts(
        relevant_candidates, relevant_budget, citations,
    )
    seen_ids.update(used_ids)
    if relevant_text.strip():
        header = "Relevant:" if max_tokens < 200 else "## Relevant from recent conversations"
        relevant_lines.append(header)
        relevant_lines.append(relevant_text)

    # ---- Tier 3: Recent session context ----
    recent_lines: list[str] = []
    recent_text, recent_citations = await _recent_session_context(session_id, recent_budget)
    if recent_text.strip():
        header = "Recent:" if max_tokens < 200 else "## Recent conversation in this session"
        recent_lines.append(header)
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
