"""
pipeline/search.py — Tavily web search with caching and deduplication.

Entry point: search(queries: list[str]) -> list[SearchResult]
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from tavily import TavilyClient  # type: ignore[import-untyped]

from config import TAVILY_API_KEY, TAVILY_MAX_RESULTS, CACHE_TTL_SEARCH
from cache import cached_search
from costs import get_cost
from models import SearchResult, DebugInfo, DebugSearchEntry

logger = logging.getLogger(__name__)

_tavily: "TavilyClient | None" = None


def _get_tavily() -> TavilyClient:
    global _tavily
    if _tavily is None:
        _tavily = TavilyClient(api_key=TAVILY_API_KEY)
    return _tavily


def _search_one_sync(query: str) -> list[dict[str, Any]]:
    """Synchronous Tavily call (run via asyncio.to_thread)."""
    client = _get_tavily()
    logger.info("search.tavily_call query=%r", query[:80])
    response = client.search(
        query=query,
        search_depth="advanced",
        max_results=TAVILY_MAX_RESULTS,
        include_answer=False,
    )
    results: list[dict[str, Any]] = response.get("results", [])
    logger.debug("search.tavily_results query=%r count=%d", query[:60], len(results))
    return results


async def _search_one(query: str) -> list[dict[str, Any]]:
    """Async wrapper around the synchronous Tavily call."""
    return await asyncio.to_thread(_search_one_sync, query)


async def search(
    queries: list[str],
    *,
    use_cache: bool = True,
    debug_info: Optional[DebugInfo] = None,
) -> list[SearchResult]:
    """
    Run Tavily searches for all *queries*, caching each individually.
    Returns a deduplicated (by URL), flattened list of SearchResult.
    """
    async def _fetch_one(query: str) -> list[dict[str, Any]]:
        cache_key = f"tavily:{query}"
        async def _call() -> list[dict[str, Any]]:
            get_cost().add_tavily()
            return await _search_one(query)
        return await cached_search(cache_key, _call, ttl=CACHE_TTL_SEARCH, bypass=not use_cache)

    # All queries fire in parallel — saves ~10-15s vs sequential
    per_query_results: list[list[dict[str, Any]]] = await asyncio.gather(
        *[_fetch_one(q) for q in queries]
    )

    seen_urls: set[str] = set()
    all_results: list[SearchResult] = []

    for query, raw_results in zip(queries, per_query_results):
        for item in raw_results:
            url: str = item.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            all_results.append(
                SearchResult(
                    query=query,
                    title=item.get("title", ""),
                    url=url,
                    snippet=item.get("content", item.get("snippet", "")),
                    score=item.get("score"),
                )
            )

    logger.info("search.done total_results=%d from queries=%d", len(all_results), len(queries))

    # ── Debug ──────────────────────────────────────────────────────────────────
    if debug_info is not None:
        debug_info.search_before_rerank = [
            DebugSearchEntry(
                query=r.query,
                title=r.title,
                url=r.url,
                snippet=r.snippet[:150],
                score=r.score,
            )
            for r in all_results
        ]

    return all_results


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio

    async def _main() -> None:
        test_queries = [
            "AT Protocol decentralized social networking",
            "Bluesky decentralized identity DID",
            "Paul Frazee AT Protocol creator origin",
        ]

        print("Running search for test queries...")
        results = await search(test_queries)
        print(f"Got {len(results)} deduplicated results\n")
        for r in results[:5]:
            print(f"  [{r.query[:40]!r}]")
            print(f"    title  : {r.title[:70]}")
            print(f"    url    : {r.url}")
            print(f"    snippet: {r.snippet[:100]!r}")
            print(f"    score  : {r.score}")
            print()

        assert len(results) > 0, "Expected at least 1 result"
        # Verify deduplication: no duplicate URLs
        urls = [r.url for r in results]
        assert len(urls) == len(set(urls)), "Duplicate URLs found!"
        print("search test passed.")

    asyncio.run(_main())
