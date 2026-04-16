"""
Unit tests for pipeline/synthesize.py
"""

from __future__ import annotations

import sys
import os
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Post, CompressedFact
from pipeline.synthesize import synthesize


def make_post() -> Post:
    return Post(
        url="https://bsky.app/profile/pfrazee.com/post/abc",
        handle="pfrazee.com",
        display_name="Paul Frazee",
        text="AT Protocol uses DIDs for decentralized identity.",
        images=[],
        created_at=datetime.now(tz=timezone.utc),
    )


def make_facts() -> list[CompressedFact]:
    return [
        CompressedFact(
            source_url="https://atproto.com/",
            source_title="AT Protocol",
            fact="The AT Protocol uses W3C DIDs for decentralized user identity.",
        ),
        CompressedFact(
            source_url="https://bsky.social/",
            source_title="Bluesky",
            fact="Bluesky is a social platform built on the AT Protocol.",
        ),
    ]


def make_mock_completion(content: dict) -> MagicMock:
    mock_msg = MagicMock()
    mock_msg.content = json.dumps(content)
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    return mock_resp


@pytest.mark.asyncio
async def test_synthesize_returns_explanation_and_citation_ids(tmp_path) -> None:
    """synthesize() returns (explanation_str, list[int])."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        mock_resp = {
            "explanation": "AT Protocol explains decentralized social identity [1]. Bluesky is built on it [2].",
            "citations": [1, 2],
        }

        with patch("pipeline.synthesize.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(mock_resp)
            )
            explanation, citation_ids = await synthesize(make_post(), make_facts(), None, None)

        assert isinstance(explanation, str)
        assert "decentralized" in explanation
        assert isinstance(citation_ids, list)
        assert 1 in citation_ids
        assert 2 in citation_ids
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_synthesize_inline_citations_merged_with_top_level(tmp_path) -> None:
    """Inline [N] markers in explanation are merged with top-level citations."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        mock_resp = {
            "explanation": "The protocol uses DIDs [1] for identity portability.",
            "citations": [2],  # top-level adds [2]
        }

        with patch("pipeline.synthesize.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(mock_resp)
            )
            _, citation_ids = await synthesize(make_post(), make_facts(), None, None)

        assert citation_ids == [1, 2]
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_synthesize_filters_out_of_range_citation_ids(tmp_path) -> None:
    """Citation IDs outside [1, len(facts)] are filtered out."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        mock_resp = {
            "explanation": "Some explanation.",
            "citations": [1, 99, 0, -1],  # only 1 is valid for 2 facts
        }

        with patch("pipeline.synthesize.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(mock_resp)
            )
            _, citation_ids = await synthesize(make_post(), make_facts(), None, None)

        assert citation_ids == [1]
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_synthesize_empty_facts_returns_empty() -> None:
    explanation, citation_ids = await synthesize(make_post(), [], None, None)
    assert explanation == ""
    assert citation_ids == []


@pytest.mark.asyncio
async def test_synthesize_no_citations_returns_empty_list(tmp_path) -> None:
    """If LLM returns no citations and no inline markers, citation_ids is empty."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        mock_resp = {
            "explanation": "A plain explanation with no citation markers.",
            "citations": [],
        }

        with patch("pipeline.synthesize.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(mock_resp)
            )
            explanation, citation_ids = await synthesize(make_post(), make_facts(), None, None)

        assert "plain explanation" in explanation
        assert citation_ids == []
    finally:
        cache_module.cache = original
