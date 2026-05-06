"""Pydantic models — request/response shapes for the HTTP contract."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


# ============================================================
# POST /turns
# ============================================================
class Message(BaseModel):
    """One message inside a conversation turn."""
    role: Literal["user", "assistant", "tool"]
    content: str
    name: str | None = None  # populated for role="tool"


class TurnIn(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=256)
    user_id: str | None = None
    messages: list[Message] = Field(..., min_length=1)
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnOut(BaseModel):
    id: str


# ============================================================
# POST /recall
# ============================================================
class RecallIn(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str
    user_id: str | None = None
    max_tokens: int = Field(default=1024, gt=0, le=32_000)


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallOut(BaseModel):
    context: str
    citations: list[Citation]


# ============================================================
# POST /search
# ============================================================
class SearchIn(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str | None = None
    user_id: str | None = None
    limit: int = Field(default=10, gt=0, le=100)


class SearchResult(BaseModel):
    content: str
    score: float
    session_id: str
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchOut(BaseModel):
    results: list[SearchResult]


# ============================================================
# GET /users/{user_id}/memories
# ============================================================
class MemoryView(BaseModel):
    """Inspectable representation of a stored memory.

    Mirrors the schema from §3 of the challenge contract. Used only for
    human/eval inspection — not part of the recall pipeline.
    """
    id: str
    type: Literal["fact", "preference", "opinion", "event", "correction"]
    key: str
    value: str
    confidence: float
    source_session: str
    source_turn: str
    created_at: datetime
    updated_at: datetime
    supersedes: str | None = None
    active: bool = True


class MemoriesOut(BaseModel):
    memories: list[MemoryView]


# ============================================================
# Internal models (not exposed via HTTP, but typed for clarity)
# ============================================================
class CandidateFact(BaseModel):
    """A fact proposed by the extraction LLM, before the update phase."""
    type: Literal["fact", "preference", "opinion", "event", "correction"]
    key: str
    value: str
    confidence: float = 0.8
    rationale: str | None = None


class CandidateEntity(BaseModel):
    name: str
    entity_type: Literal["person", "company", "place", "concept", "object", "event"]


class CandidateRelation(BaseModel):
    subject: str          # entity name (will be resolved to id)
    predicate: str        # e.g. "employer_of", "lives_in"
    object: str           # entity name


class ExtractionResult(BaseModel):
    """Full output of the extraction LLM call."""
    facts: list[CandidateFact] = Field(default_factory=list)
    entities: list[CandidateEntity] = Field(default_factory=list)
    relations: list[CandidateRelation] = Field(default_factory=list)


class UpdateDecision(BaseModel):
    """Decision returned by the update phase for one candidate fact."""
    operation: Literal["ADD", "UPDATE", "SUPERSEDE", "NOOP"]
    target_memory_id: str | None = None  # for UPDATE/SUPERSEDE
    reason: str | None = None
