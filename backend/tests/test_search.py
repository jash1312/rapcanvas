"""
Unit tests for pipeline/search.py
"""

from __future__ import annotations

import sys
import os
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import SearchResult
from pipeline.search import search


MOCK_TAVILY_RESULTS = [
    {
        "title": "AT Protocol Overview",
        "url": "https://atproto.com/",
        "content": "The AT Protocol is a decentralized social networking protocol.",
        "score": 0.95,
    },
    {
        "title": "Bluesky Social",
        "url": "https://bsky.social/",
        "content": "Bluesky is built on the AT Protocol.",
        "score": 0.87,
    },
]


@pytest.mark.asyncio
async def test_search_returns_results(tmp_path) -> None:
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.search._get_tavily") as mock_get:
            mock_client = MagicMock()
            mock_client.search = MagicMock(return_value={"results": MOCK_TAVILY_RESULTS})
            mock_get.return_value = mock_client

            results = await search(["AT Protocol decentralized"])

        assert len(results) > 0
        assert all(isinstance(r, SearchResult) for r in results)
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_search_deduplicates_urls(tmp_path) -> None:
    """Duplicate URLs across queries should only appear once."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.search._get_tavily") as mock_get:
            mock_client = MagicMock()
            # Both queries return the same URL
            mock_client.search = MagicMock(return_value={"results": MOCK_TAVILY_RESULTS})
            mock_get.return_value = mock_client

            results = await search(["query one", "query two"])

        urls = [r.url for r in results]
        assert len(urls) == len(set(urls)), "Duplicate URLs should be removed"
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_search_empty_queries(tmp_path) -> None:
    """Empty query list should return empty results."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        results = await search([])
        assert results == []
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_search_tags_results_with_query(tmp_path) -> None:
    """Each result should be tagged with the query that produced it."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.search._get_tavily") as mock_get:
            mock_client = MagicMock()
            mock_client.search = MagicMock(return_value={"results": MOCK_TAVILY_RESULTS[:1]})
            mock_get.return_value = mock_client

            results = await search(["specific test query"])

        assert results[0].query == "specific test query"
    finally:
        cache_module.cache = original
