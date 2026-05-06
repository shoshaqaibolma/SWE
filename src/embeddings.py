"""OpenAI embeddings client with batching, retry, and a deterministic offline fallback.

The fallback exists so the test suite and the basic smoke test work without an API key.
The README is explicit that production runs require OPENAI_API_KEY.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from typing import Sequence

from openai import AsyncOpenAI, APIConnectionError, RateLimitError

from .config import get_settings

logger = logging.getLogger(__name__)


_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI | None:
    """Return a singleton OpenAI client, or None if no API key is configured."""
    global _client
    settings = get_settings()
    if not settings.openai_api_key:
        return None
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


def _deterministic_fallback(text: str, dim: int) -> list[float]:
    """Deterministic, content-addressed pseudo-embedding for offline testing.

    Quality is poor on purpose — this is *only* useful for shape/contract
    tests, never for evaluating recall quality. The README warns about it.
    """
    # Hash the text and unfold the digest into `dim` floats in [-1, 1].
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    # Repeat / extend the digest to fill `dim` bytes.
    needed = dim * 2  # use 2 bytes per float
    raw = (digest * ((needed // len(digest)) + 1))[:needed]
    floats = []
    for i in range(0, needed, 2):
        v = int.from_bytes(raw[i : i + 2], "big", signed=False)
        # Map [0, 65535] -> [-1, 1]
        floats.append((v / 65535.0) * 2 - 1)
    # L2-normalize so cosine similarity behaves.
    norm = math.sqrt(sum(x * x for x in floats)) or 1.0
    return [x / norm for x in floats]


async def embed(text: str) -> list[float]:
    """Single-text embedding."""
    return (await embed_batch([text]))[0]


async def embed_batch(texts: Sequence[str], *, max_attempts: int = 3) -> list[list[float]]:
    """Batched embedding with linear backoff. Falls back to deterministic stubs offline."""
    settings = get_settings()
    client = _get_client()
    if client is None:
        logger.warning(
            "OPENAI_API_KEY not set — using deterministic fallback embeddings. "
            "Recall quality will be poor; this mode is only useful for contract tests."
        )
        return [_deterministic_fallback(t, settings.embedding_dim) for t in texts]

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.embeddings.create(
                model=settings.embedding_model,
                input=list(texts),
            )
            return [item.embedding for item in response.data]
        except (RateLimitError, APIConnectionError) as exc:
            last_exc = exc
            wait = 0.5 * attempt
            logger.warning("Embedding attempt %d/%d failed: %s — retrying in %.1fs",
                           attempt, max_attempts, exc, wait)
            await asyncio.sleep(wait)
    # Exhausted retries — fall back rather than 500 the user's request.
    logger.error("Embedding API failed after %d attempts; falling back to stubs.", max_attempts, exc_info=last_exc)
    return [_deterministic_fallback(t, settings.embedding_dim) for t in texts]
