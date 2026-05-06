"""Small utilities — id generation, token counting, text helpers."""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone

import tiktoken

_ENCODER = None


def get_encoder():
    """tiktoken encoder for GPT-4o family. Cached at module level."""
    global _ENCODER
    if _ENCODER is None:
        # cl100k_base is fine for both gpt-4o-mini and embedding models we use.
        _ENCODER = tiktoken.get_encoding("cl100k_base")
    return _ENCODER


def count_tokens(text: str) -> int:
    """Approximate token count for budget calculations."""
    return len(get_encoder().encode(text))


def new_id(prefix: str = "mem") -> str:
    """Short readable id with a prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def normalize_entity_id(name: str, entity_type: str) -> str:
    """Canonical entity id from (name, type). Used to dedupe across sessions."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slug:
        slug = hashlib.sha1(name.encode()).hexdigest()[:8]
    return f"{entity_type}:{slug}"


def turn_to_text(messages: list[dict]) -> str:
    """Flatten a turn's messages into a single readable string for embedding/FTS.

    Skips tool messages from the embedding text since they're typically machine output.
    """
    parts = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "tool":
            continue
        if role and content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Hard-truncate `text` to fit `max_tokens` (approximate)."""
    enc = get_encoder()
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return enc.decode(tokens[:max_tokens])


# ============================================================
# Snippet rendering — natural sentences for the cross-encoder
# ============================================================
# Cross-encoders (ms-marco trained) score natural prose far better than
# "key: value" tuples. Pre-fix, every rerank score in the eval was around -11
# (essentially noise); after this rendering, scores fall in the normal -3..+5
# range and the reranker does real work.
#
# Each entry maps (type, key) → format string with {value} placeholder.
# A generic fallback handles unknown keys gracefully.

_FACT_TEMPLATES: dict[str, str] = {
    "name":               "The user's name is {value}.",
    "first_name":         "The user's first name is {value}.",
    "last_name":          "The user's last name is {value}.",
    "pronouns":           "The user uses pronouns {value}.",
    "age":                "The user is {value} years old.",
    "birthday":           "The user's birthday is {value}.",
    "employer":           "The user works at {value}.",
    "company":            "The user works at {value}.",
    "previous_employer":  "The user previously worked at {value}.",
    "occupation":         "The user's occupation is {value}.",
    "role":               "The user's role is {value}.",
    "job_title":          "The user's job title is {value}.",
    "title":              "The user's job title is {value}.",
    "position":           "The user's position is {value}.",
    "previous_role":      "The user's previous role was {value}.",
    "lives_in":           "The user lives in {value}.",
    "city":               "The user lives in the city of {value}.",
    "country":            "The user lives in {value}.",
    "neighborhood":       "The user is associated with the neighborhood of {value}.",
    "moved_from":         "The user previously lived in {value}.",
    "moved_to":           "The user recently moved to {value}.",
    "diet":               "The user's diet is {value}.",
    "allergic_to":        "The user is allergic to {value}.",
    "allergy":            "The user has an allergy to {value}.",
    "medical_condition":  "The user has a medical condition: {value}.",
    "has_pet":            "The user has a pet named {value}.",
    "pet":                "The user's pet is {value}.",
    "family":             "The user's family includes {value}.",
    "spouse":             "The user's spouse is {value}.",
    "partner":            "The user's partner is {value}.",
    "married_to":         "The user is married to {value}.",
    "children":           "The user has children: {value}.",
}

_PREFERENCE_TEMPLATES: dict[str, str] = {
    "communication_style": "The user prefers {value} communication style.",
    "writing_style":       "The user prefers their writing to be {value}.",
    "email_style":         "The user prefers their emails to be {value}.",
    "preferred_format":    "The user prefers the format: {value}.",
}


def render_snippet(type_: str, key: str, value: str) -> str:
    """Render a structured memory as a natural sentence for cross-encoder scoring.

    Examples:
        ("fact", "lives_in", "Berlin")            → "The user lives in Berlin."
        ("fact", "has_pet", "Biscuit")            → "The user has a pet named Biscuit."
        ("preference", "writing_style", "concise") → "The user prefers their writing to be concise."
        ("opinion", "opinion_about_typescript", "fine for big projects")
            → "On TypeScript, the user thinks: fine for big projects."
        ("event", "preparing_for_event", "system design interview")
            → "The user is preparing for: system design interview."

    Unknown keys fall back to a generic template with `_` replaced by spaces.
    """
    if not key:
        return value or ""
    type_ = (type_ or "fact").lower()
    key = key.lower()

    if type_ == "fact":
        template = _FACT_TEMPLATES.get(key)
        if template:
            return template.format(value=value)
        # Generic fact fallback.
        return f"The user's {key.replace('_', ' ')} is {value}."

    if type_ == "preference":
        template = _PREFERENCE_TEMPLATES.get(key)
        if template:
            return template.format(value=value)
        return f"The user prefers {key.replace('_', ' ')}: {value}."

    if type_ == "opinion":
        if key.startswith("opinion_about_"):
            topic = key[len("opinion_about_"):].replace("_", " ")
            return f"On {topic}, the user thinks: {value}."
        return f"The user thinks {key.replace('_', ' ')}: {value}."

    if type_ == "event":
        if key.startswith("preparing_for_"):
            return f"The user is preparing for: {value}."
        if key in ("moved_to", "moved_from"):
            # Already rendered as facts; events use the same templates.
            template = _FACT_TEMPLATES.get(key)
            if template:
                return template.format(value=value)
        return f"The user mentioned ({key.replace('_', ' ')}): {value}."

    if type_ == "correction":
        return f"The user corrected an earlier statement: {key.replace('_', ' ')} is now {value}."

    return f"{key.replace('_', ' ')}: {value}"
