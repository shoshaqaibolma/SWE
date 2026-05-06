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
