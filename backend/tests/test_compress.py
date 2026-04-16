"""
Unit tests for pipeline/compress.py
"""

from __future__ import annotations

import sys
import os
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Post, SearchResult, CompressedFact
from pipeline.compress import compress_snippets


def make_post() -> Post:
    return Post(
        url="https://bsky.app/profile/pfrazee.com/post/abc",
        handle="pfrazee.com",
        display_name="Paul Frazee",
        text="AT Protocol uses DIDs for decentralized identity.",
        images=[],
        created_at=datetime.now(tz=timezone.utc),
    )


def make_search_result(title: str, url: str, snippet: str) -> SearchResult:
    return SearchResult(query="test", title=title, url=url, snippet=snippet, score=0.9)


def make_mock_completion(content: str) -> MagicMock:
    mock_msg = MagicMock()
    mock_msg.content = content
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    return mock_resp


@pytest.mark.asyncio
async def test_compress_keeps_relevant(tmp_path) -> None:
    """Relevant snippets should be kept as CompressedFacts."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        post = make_post()
        results = [
            make_search_result(
                "AT Protocol",
                "https://atproto.com/",
                "DIDs enable decentralized identity in AT Protocol.",
            )
        ]

        with patch("pipeline.compress.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(
                    "DIDs enable decentralized identity in the AT Protocol."
                )
            )
            facts = await compress_snippets(post, results)

        assert len(facts) == 1
        assert isinstance(facts[0], CompressedFact)
        assert facts[0].source_url == "https://atproto.com/"
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_compress_filters_irrelevant(tmp_path) -> None:
    """Snippets tagged IRRELEVANT should be filtered out."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        post = make_post()
        results = [
            make_search_result(
                "Pizza Guide",
                "https://pizza.example.com/",
                "Best pizza uses 00 flour.",
            )
        ]

        with patch("pipeline.compress.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion("IRRELEVANT")
            )
            facts = await compress_snippets(post, results)

        assert len(facts) == 0
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_compress_mixed_results(tmp_path) -> None:
    """Should keep only the relevant snippets from a mixed list."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        post = make_post()
        results = [
            make_search_result("Good Source", "https://good.com/", "AT Protocol DIDs."),
            make_search_result("Irrelevant", "https://bad.com/", "Unrelated content."),
        ]

        responses = [
            make_mock_completion("AT Protocol uses DIDs for identity."),
            make_mock_completion("IRRELEVANT"),
        ]

        with patch("pipeline.compress.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=responses)
            facts = await compress_snippets(post, results)

        assert len(facts) == 1
        assert facts[0].source_url == "https://good.com/"
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_compress_empty_results() -> None:
    post = make_post()
    facts = await compress_snippets(post, [])
    assert facts == []
