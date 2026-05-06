"""OpenAI Chat client wrapper for extraction and update-phase calls.

Uses GPT-4o-mini with JSON-schema response_format to guarantee parseable output.
Falls back to a no-op extractor when no API key is set (so contract tests pass
without external dependencies — but real eval requires a key).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from openai import AsyncOpenAI, APIConnectionError, RateLimitError

from .config import get_settings
from .models import (
    CandidateEntity,
    CandidateFact,
    CandidateRelation,
    ExtractionResult,
    UpdateDecision,
)

logger = logging.getLogger(__name__)

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI | None:
    global _client
    settings = get_settings()
    if not settings.openai_api_key:
        return None
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


# ============================================================
# Extraction prompt
# ============================================================
EXTRACTION_SYSTEM = """You are a memory extractor for a long-running conversational AI agent.
Given a conversation turn, identify durable user-relevant information that the agent
should remember in future sessions.

Extract:
- facts: stable, durable user attributes (employment, location, family, possessions, allergies, ...)
- preferences: stated likes/dislikes, communication style preferences
- opinions: subjective user views (which may evolve)
- events: noteworthy time-bounded happenings the user mentioned
- corrections: explicit user corrections of prior information

For each, also pull out:
- entities (people, companies, places, concepts, objects, events) referenced
- typed relations between those entities, framed as (subject_name, predicate, object_name)
  Predicates should be snake_case verbs/states like "employer_of", "lives_in", "has_pet",
  "allergic_to", "owns", "married_to".

CANONICAL KEY NAMES (use these exact snake_case keys when applicable):
  Identity:        name, pronouns, age, birthday
  Work:            employer, role, occupation, previous_employer, previous_role, company
  Location:        lives_in, city, country, moved_from, moved_to
  Health/diet:     diet, allergic_to, medical_condition
  Relationships:   has_pet, family, spouse, partner, children
  Style/comm:      communication_style, writing_style, email_style
  Topical opinion: opinion_about_<topic_snake_case>   e.g. opinion_about_typescript

When a user says "I'm a PM at Notion", emit BOTH:
  {type: fact, key: role, value: PM}
  {type: fact, key: employer, value: Notion}
NOT a single combined key. Atomic facts only.

When the user states a topical opinion ("TypeScript is fine for big projects"), use
key=opinion_about_typescript. This makes opinions about the same topic deduplicate
correctly across the conversation history.

CRITICAL RULES:
- Only extract things stated by the *user*, not the assistant or tool messages.
- Capture implicit facts: "walking Biscuit this morning" → has_pet (Biscuit).
- DO NOT echo the conversation. Output structured items, not message text.
- If nothing durable is in the turn, return empty arrays. Do not invent.
- Confidence: 0.95 = directly stated; 0.7 = strongly implied; 0.5 = guessed."""


EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "type": {"type": "string", "enum": ["fact", "preference", "opinion", "event", "correction"]},
                    "key": {"type": "string", "description": "Short snake_case attribute name, e.g. 'employer', 'diet', 'lives_in'."},
                    "value": {"type": "string", "description": "The attribute value, e.g. 'Notion', 'vegetarian', 'Berlin'."},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "rationale": {"type": "string"},
                },
                "required": ["type", "key", "value", "confidence", "rationale"],
            },
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "entity_type": {"type": "string", "enum": ["person", "company", "place", "concept", "object", "event"]},
                },
                "required": ["name", "entity_type"],
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                },
                "required": ["subject", "predicate", "object"],
            },
        },
    },
    "required": ["facts", "entities", "relations"],
}


async def extract_from_turn(turn_text: str, *, max_attempts: int = 2) -> ExtractionResult:
    """Run the extraction LLM call. Returns empty result on failure or no API key."""
    client = _get_client()
    if client is None:
        logger.debug("No OPENAI_API_KEY — skipping extraction (returning empty result)")
        return ExtractionResult()

    settings = get_settings()
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.chat.completions.create(
                model=settings.extraction_model,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM},
                    {"role": "user", "content": f"Conversation turn:\n\n{turn_text}\n\nExtract durable memories."},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "extraction",
                        "schema": EXTRACTION_SCHEMA,
                        "strict": True,
                    },
                },
                temperature=0.1,
            )
            content = response.choices[0].message.content or "{}"
            data = json.loads(content)
            return ExtractionResult(
                facts=[CandidateFact(**f) for f in data.get("facts", [])],
                entities=[CandidateEntity(**e) for e in data.get("entities", [])],
                relations=[CandidateRelation(**r) for r in data.get("relations", [])],
            )
        except (RateLimitError, APIConnectionError) as exc:
            last_exc = exc
            await asyncio.sleep(0.5 * attempt)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Extraction returned malformed JSON: %s", exc)
            return ExtractionResult()

    logger.error("Extraction failed after %d attempts: %s", max_attempts, last_exc)
    return ExtractionResult()


# ============================================================
# Update phase: ADD / UPDATE / SUPERSEDE / NOOP decision
# ============================================================
UPDATE_SYSTEM = """You decide how to integrate a newly-extracted fact into a memory store
that already contains some related facts about the same user.

You will receive:
- a candidate fact (newly extracted)
- a small list of similar existing facts (already stored)

Choose ONE operation:
- ADD: the candidate is new information not represented by any existing fact.
- UPDATE: the candidate refines/augments an existing fact (more detail, narrower scope) without contradicting it. Provide target_memory_id.
- SUPERSEDE: the candidate directly contradicts an existing active fact about the same attribute. Provide target_memory_id of the fact being replaced. The old fact will be marked inactive but kept for history.
- NOOP: the candidate is already represented by an existing fact and adds no information.

Be conservative: when in doubt between ADD and UPDATE/SUPERSEDE, prefer ADD.
Only choose SUPERSEDE when the same `key` is being replaced by an incompatible `value`."""

UPDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "operation": {"type": "string", "enum": ["ADD", "UPDATE", "SUPERSEDE", "NOOP"]},
        "target_memory_id": {"type": ["string", "null"]},
        "reason": {"type": "string"},
    },
    "required": ["operation", "target_memory_id", "reason"],
}


async def decide_update(
    candidate: CandidateFact,
    existing: list[dict[str, Any]],
) -> UpdateDecision:
    """Ask the LLM to choose ADD/UPDATE/SUPERSEDE/NOOP. Falls back to ADD on failure."""
    client = _get_client()
    if client is None or not existing:
        return UpdateDecision(operation="ADD", reason="No existing similar memories or no LLM client.")

    settings = get_settings()
    user_prompt = (
        f"Candidate fact:\n"
        f"  type={candidate.type}, key={candidate.key}, value={candidate.value}, "
        f"confidence={candidate.confidence}\n\n"
        f"Existing similar memories:\n"
        + "\n".join(
            f"  - id={m['id']}, type={m['type']}, key={m['key']}, value={m['value']}, "
            f"active={m.get('active', True)}"
            for m in existing
        )
    )

    try:
        response = await client.chat.completions.create(
            model=settings.extraction_model,
            messages=[
                {"role": "system", "content": UPDATE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "update_decision", "schema": UPDATE_SCHEMA, "strict": True},
            },
            temperature=0.0,
        )
        data = json.loads(response.choices[0].message.content or "{}")
        return UpdateDecision(**data)
    except Exception as exc:
        logger.warning("Update phase LLM call failed: %s — defaulting to ADD", exc)
        return UpdateDecision(operation="ADD", reason=f"LLM failure: {exc!s}")
