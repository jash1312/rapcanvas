"""
pipeline/rerank.py — Embedding-based reranking using sentence-transformers.

Model: sentence-transformers/all-mpnet-base-v2 (local, no API calls).
Entry point: _async_rerank(post, results, top_k=8) -> list[SearchResult]
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

from models import Post, SearchResult, Signals, DebugInfo, DebugSearchEntry

logger = logging.getLogger(__name__)

# ── Model loaded once at import time (not per-request) ───────────────────────
_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
logger.info("rerank.load_model model=%s", _MODEL_NAME)
_model = SentenceTransformer(_MODEL_NAME)


def _get_model() -> SentenceTransformer:
    return _model


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two 1-D vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _embed_sync(texts: list[str]) -> list[np.ndarray]:
    """Encode a list of texts in one batched call — much faster than one-by-one."""
    model = _get_model()
    embeddings = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [embeddings[i] for i in range(len(embeddings))]


async def _async_rerank(
    signals: Signals,
    results: list[SearchResult],
    top_k: int = 5,
    *,
    debug_info: Optional[DebugInfo] = None,
) -> list[SearchResult]:
    """Async rerank: embed signal-based query + snippets locally, sort by cosine similarity."""
    if not results:
        return results

    # Cap input to top 10 by Tavily score before embedding — limits CPU work
    candidates = sorted(results, key=lambda r: r.score or 0.0, reverse=True)[:10]

    # Skip rerank if we already have very few results
    if len(candidates) <= top_k:
        logger.info("rerank.skip candidates=%d <= top_k=%d", len(candidates), top_k)
        return candidates[:top_k]

    # Build embedding query: signals with importance > 0.5 + intent
    query_parts = signals.texts_above(0.5)
    if signals.intent:
        query_parts.append(signals.intent)
    query_text = " ".join(query_parts) if query_parts else "general context"

    # Skip rerank if top Tavily scores are already high (saves ~2-3s)
    top_scores = [r.score or 0.0 for r in candidates[:top_k]]
    if top_scores and min(top_scores) >= 0.7:
        logger.info("rerank.skip_high_scores min_score=%.2f", min(top_scores))
        return candidates[:top_k]

    logger.info(
        "rerank.start candidates=%d top_k=%d query=%r",
        len(candidates), top_k, query_text[:80],
    )

    snippets = [r.snippet for r in candidates]
    all_texts = [query_text] + snippets

    # Batched CPU encoding off the event loop
    embeddings: list[np.ndarray] = await asyncio.to_thread(_embed_sync, all_texts)
    query_emb = embeddings[0]
    snippet_embs = embeddings[1:]

    scored: list[tuple[float, SearchResult]] = []
    for emb, result in zip(snippet_embs, candidates):
        sim = _cosine_similarity(query_emb, emb)
        scored.append((sim, result.model_copy(update={"rerank_score": round(sim, 6)})))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_results = [r for _, r in scored[:top_k]]

    logger.info(
        "rerank.done kept=%d/%d top_score=%.4f",
        len(top_results), len(results),
        scored[0][0] if scored else 0.0,
    )

    if debug_info is not None:
        debug_info.search_after_rerank = [
            DebugSearchEntry(
                query=r.query,
                title=r.title,
                url=r.url,
                snippet=r.snippet[:150],
                score=r.score,
                rerank_score=r.rerank_score,
            )
            for r in top_results
        ]

    return top_results


# Synchronous wrapper for non-async contexts (e.g. standalone tests)
def rerank(
    signals: Signals,
    results: list[SearchResult],
    top_k: int = 8,
) -> list[SearchResult]:
    return asyncio.run(_async_rerank(signals, results, top_k))


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from models import Signal
    signals = Signals(
        signals=[
            Signal(text="AT Protocol", type="entity", importance=0.95),
            Signal(text="decentralized identity", type="concept", importance=0.85),
            Signal(text="DID", type="concept", importance=0.80),
        ],
        intent="technical explanation",
    )

    results = [
        SearchResult(
            query="AT Protocol",
            title="AT Protocol Overview",
            url="https://atproto.com/",
            snippet="The AT Protocol is a decentralized social networking protocol that uses DIDs.",
            score=0.9,
        ),
        SearchResult(
            query="AT Protocol",
            title="Unrelated: Best Pizza Recipes",
            url="https://pizza.example.com/",
            snippet="Thin crust pizza with mozzarella cheese and tomato sauce.",
            score=0.3,
        ),
        SearchResult(
            query="AT Protocol",
            title="Bluesky and Federated Identity",
            url="https://bsky.social/about",
            snippet="Bluesky uses the AT Protocol for federated identity and data portability.",
            score=0.85,
        ),
    ]

    reranked = rerank(signals, results, top_k=2)
    print("Reranked results (top 2):")
    for r in reranked:
        print(f"  rerank_score={r.rerank_score:.4f}  title={r.title!r}")

    titles = [r.title for r in reranked]
    assert "Best Pizza Recipes" not in " ".join(titles), "Pizza should be ranked out"
    print("\nrerank test passed.")
