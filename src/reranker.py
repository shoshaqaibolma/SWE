"""Cross-encoder reranker.

We use a small cross-encoder model (~22M params) loaded lazily on first use.
This adds 200-400ms p50 to /recall but consistently improves ranking quality
on the fixture by 0.05-0.10 in recall@10.

Loaded inside the container at image-build time (see Dockerfile) so production
cold-start doesn't pay for the download.
"""

from __future__ import annotations

import logging
import threading

from .config import get_settings

logger = logging.getLogger(__name__)


_model = None
_lock = threading.Lock()


def _get_model():
    """Lazy singleton loader. The first call may take a few seconds."""
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        try:
            from sentence_transformers import CrossEncoder
            _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logger.info("Cross-encoder loaded.")
        except Exception as exc:
            logger.warning("Failed to load cross-encoder: %s — reranking disabled.", exc)
            _model = False  # sentinel
    return _model


def rerank(query: str, candidates: list[dict], *, text_key: str = "snippet", top_k: int = 10) -> list[dict]:
    """Rerank candidates by cross-encoder score. Pass-through if model can't load."""
    settings = get_settings()
    if not settings.enable_reranker or not candidates:
        return candidates[:top_k]

    model = _get_model()
    if not model:
        return candidates[:top_k]

    pairs = [(query, c[text_key]) for c in candidates]
    try:
        scores = model.predict(pairs, show_progress_bar=False)
    except Exception as exc:
        logger.warning("Cross-encoder predict failed: %s — passing through.", exc)
        return candidates[:top_k]

    ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
    out = []
    for cand, score in ranked[:top_k]:
        cand = dict(cand)
        cand["rerank_score"] = float(score)
        out.append(cand)
    return out
