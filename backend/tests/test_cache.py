"""
Unit tests for cache.py
"""

from __future__ import annotations

import asyncio
import time
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cache import Cache, cached_search, cached_llm


@pytest.fixture()
def tmp_cache(tmp_path):
    """Provide a fresh Cache instance backed by a temp directory."""
    return Cache(cache_dir=str(tmp_path / "cache"))


# ── get / set ─────────────────────────────────────────────────────────────────

def test_set_and_get(tmp_cache: Cache) -> None:
    tmp_cache.set("k1", "hello", ttl=60)
    assert tmp_cache.get("k1") == "hello"


def test_get_missing_returns_none(tmp_cache: Cache) -> None:
    assert tmp_cache.get("nonexistent") is None


def test_ttl_expiry(tmp_cache: Cache) -> None:
    tmp_cache.set("k2", "bye", ttl=1)
    time.sleep(1.1)
    assert tmp_cache.get("k2") is None


def test_overwrite(tmp_cache: Cache) -> None:
    tmp_cache.set("k3", "first", ttl=60)
    tmp_cache.set("k3", "second", ttl=60)
    assert tmp_cache.get("k3") == "second"


def test_make_key_deterministic(tmp_cache: Cache) -> None:
    k1 = Cache.make_key("hello world")
    k2 = Cache.make_key("hello world")
    assert k1 == k2
    assert len(k1) == 64  # sha256 hex


def test_stats(tmp_cache: Cache) -> None:
    tmp_cache.set("a", "1", ttl=60)
    tmp_cache.set("b", "2", ttl=60)
    stats = tmp_cache.stats()
    assert stats["active_entries"] >= 2
    assert "db_path" in stats


def test_hit_counter(tmp_cache: Cache) -> None:
    tmp_cache.set("h", "val", ttl=60)
    tmp_cache.reset_hits()
    tmp_cache.get("h")
    tmp_cache.get("h")
    assert tmp_cache._hits == 2
    hits = tmp_cache.pop_hits()
    assert hits == 2
    assert tmp_cache._hits == 0


# ── async helpers ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_cached_search_calls_fn_once(tmp_path) -> None:
    """cached_search should call the underlying fn exactly once."""
    import cache as cache_module
    original_cache = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path / "cs"))
    try:
        calls = 0

        async def fn() -> list[str]:
            nonlocal calls
            calls += 1
            return ["result"]

        r1 = await cached_search("test_q", fn, ttl=60)
        r2 = await cached_search("test_q", fn, ttl=60)
        assert r1 == r2 == ["result"]
        assert calls == 1
    finally:
        cache_module.cache = original_cache


@pytest.mark.asyncio
async def test_cached_llm_calls_fn_once(tmp_path) -> None:
    """cached_llm should call the underlying fn exactly once."""
    import cache as cache_module
    original_cache = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path / "cl"))
    try:
        calls = 0

        async def fn() -> dict:
            nonlocal calls
            calls += 1
            return {"response": "ok"}

        r1 = await cached_llm("test_prompt", fn, ttl=60)
        r2 = await cached_llm("test_prompt", fn, ttl=60)
        assert r1 == r2 == {"response": "ok"}
        assert calls == 1
    finally:
        cache_module.cache = original_cache
