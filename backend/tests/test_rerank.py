"""
Unit tests for pipeline/rerank.py
"""

from __future__ import annotations

import sys
import os
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Signal, Signals, SearchResult
from pipeline.rerank import _async_rerank, _cosine_similarity


def make_signals() -> Signals:
    return Signals(
        signals=[
            Signal(text="AT Protocol", type="entity", importance=0.95),
            Signal(text="decentralized identity", type="concept", importance=0.85),
            Signal(text="DID", type="concept", importance=0.80),
        ],
        intent="technical explanation",
    )


def make_results() -> list[SearchResult]:
    # Scores kept below 0.7 so the high-score skip condition is not triggered
    return [
        SearchResult(
            query="AT Protocol",
            title="AT Protocol Overview",
            url="https://atproto.com/",
            snippet="AT Protocol uses DIDs for decentralized identity in social networks.",
            score=0.6,
        ),
        SearchResult(
            query="AT Protocol",
            title="Pizza Guide",
            url="https://pizza.example.com/",
            snippet="Best pizza recipes use 00 flour and fresh mozzarella.",
            score=0.5,
        ),
        SearchResult(
            query="AT Protocol",
            title="Bluesky Social Network",
            url="https://bsky.social/",
            snippet="Bluesky is a federated social network built on the AT Protocol and DIDs.",
            score=0.55,
        ),
    ]


# ── cosine similarity ──────────────────────────────────────────────────────────

def test_cosine_similarity_identical() -> None:
    a = np.array([1.0, 0.0, 0.0])
    assert _cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-6)


def test_cosine_similarity_orthogonal() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert _cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)


def test_cosine_similarity_zero_vector() -> None:
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 2.0])
    assert _cosine_similarity(a, b) == 0.0


# ── rerank ordering ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_rerank_orders_by_relevance() -> None:
    """Relevant snippets should rank higher than irrelevant ones."""
    dim = 8
    query_emb = np.ones(dim, dtype=np.float32)
    query_emb /= np.linalg.norm(query_emb)

    at_emb = np.ones(dim, dtype=np.float32)
    at_emb /= np.linalg.norm(at_emb)          # high sim → AT Protocol (score=0.60)

    bsky_emb = np.ones(dim, dtype=np.float32) * 0.9
    bsky_emb /= np.linalg.norm(bsky_emb)       # high sim → Bluesky (score=0.55)

    pizza_emb = np.zeros(dim, dtype=np.float32)
    pizza_emb[0] = -1.0                         # low sim  → Pizza Guide (score=0.50)

    # Order must match sorted-by-Tavily-score candidates: AT(0.6), Bluesky(0.55), Pizza(0.5)
    fake_embeddings = [query_emb, at_emb, bsky_emb, pizza_emb]

    with patch("pipeline.rerank._embed_sync", return_value=fake_embeddings):
        reranked = await _async_rerank(make_signals(), make_results(), top_k=2)

    assert len(reranked) == 2
    assert "Pizza Guide" not in [r.title for r in reranked]


@pytest.mark.asyncio
async def test_rerank_sets_rerank_score() -> None:
    """rerank_score field should be set on returned results."""
    dim = 8
    embs = [np.random.rand(dim).astype(np.float32) for _ in range(len(make_results()) + 1)]
    for e in embs:
        e /= np.linalg.norm(e)

    with patch("pipeline.rerank._embed_sync", return_value=embs):
        reranked = await _async_rerank(make_signals(), make_results(), top_k=2)

    for r in reranked:
        assert r.rerank_score is not None
        assert 0.0 <= r.rerank_score <= 1.0


@pytest.mark.asyncio
async def test_rerank_empty_results() -> None:
    reranked = await _async_rerank(make_signals(), [], top_k=5)
    assert reranked == []
