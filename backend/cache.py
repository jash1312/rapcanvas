"""
SQLite-backed key-value cache for search results and LLM responses.

Design:
- Key  : sha256 of the logical input (query string, model+prompt, etc.)
- Value: JSON-serialised string
- TTL  : per-entry, checked on read (expired entries are lazily removed)
- Singleton: module-level `cache` instance imported by all consumers
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Awaitable, Optional

from config import CACHE_DIR, CACHE_TTL_SEARCH, CACHE_TTL_LLM

logger = logging.getLogger(__name__)


class Cache:
    """Thread-safe, async-compatible SQLite KV cache."""

    def __init__(self, cache_dir: str = CACHE_DIR) -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._dir / "cache.db"
        self._hits: int = 0
        self._conn: sqlite3.Connection = sqlite3.connect(
            str(self._db_path), check_same_thread=False
        )
        self._init_db()

    # ── internals ─────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kv (
                key        TEXT PRIMARY KEY,
                value      TEXT NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    # ── public API ────────────────────────────────────────────────────────────

    @staticmethod
    def make_key(raw: str) -> str:
        """Return hex-encoded sha256 of *raw*."""
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> Optional[str]:
        """Return cached value or None if missing / expired."""
        row = self._conn.execute(
            "SELECT value, expires_at FROM kv WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        value, expires_at = row
        if time.time() > expires_at:
            self._conn.execute("DELETE FROM kv WHERE key = ?", (key,))
            self._conn.commit()
            logger.debug("cache.expired key=%s", key[:16])
            return None
        self._hits += 1
        logger.debug("cache.hit key=%s", key[:16])
        return value

    def set(self, key: str, value: str, ttl: int) -> None:
        """Upsert *value* with a TTL in seconds."""
        expires_at = time.time() + ttl
        self._conn.execute(
            "INSERT OR REPLACE INTO kv (key, value, expires_at) VALUES (?, ?, ?)",
            (key, value, expires_at),
        )
        self._conn.commit()
        logger.debug("cache.set key=%s ttl=%ds", key[:16], ttl)

    def reset_hits(self) -> None:
        self._hits = 0

    def pop_hits(self) -> int:
        """Return and reset the hit counter."""
        hits = self._hits
        self._hits = 0
        return hits

    def stats(self) -> dict[str, Any]:
        total: int = self._conn.execute("SELECT COUNT(*) FROM kv").fetchone()[0]
        expired: int = self._conn.execute(
            "SELECT COUNT(*) FROM kv WHERE expires_at < ?", (time.time(),)
        ).fetchone()[0]
        return {
            "total_entries": total,
            "expired_entries": expired,
            "active_entries": total - expired,
            "db_path": str(self._db_path),
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
cache = Cache()


# ── Convenience wrappers ──────────────────────────────────────────────────────

async def cached_search(
    raw_key: str,
    fn: Callable[[], Awaitable[Any]],
    ttl: int = CACHE_TTL_SEARCH,
    bypass: bool = False,
) -> Any:
    """Return cached JSON-parsed result or call *fn* and cache its output.

    If *bypass* is True, skip both read and write (force a fresh call).
    """
    if not bypass:
        key = Cache.make_key(raw_key)
        cached = cache.get(key)
        if cached is not None:
            return json.loads(cached)
    result = await fn()
    if not bypass:
        cache.set(Cache.make_key(raw_key), json.dumps(result), ttl)
    return result


async def cached_llm(
    raw_key: str,
    fn: Callable[[], Awaitable[Any]],
    ttl: int = CACHE_TTL_LLM,
    bypass: bool = False,
) -> Any:
    """Return cached JSON-parsed result or call *fn* and cache its output.

    If *bypass* is True, skip both read and write (force a fresh call).
    """
    if not bypass:
        key = Cache.make_key(raw_key)
        cached = cache.get(key)
        if cached is not None:
            return json.loads(cached)
    result = await fn()
    if not bypass:
        cache.set(Cache.make_key(raw_key), json.dumps(result), ttl)
    return result


# ── Standalone smoke-test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio

    c = Cache(cache_dir="/tmp/test_cache")

    # Happy path
    c.set("k1", "hello", ttl=60)
    assert c.get("k1") == "hello", "get after set should return value"
    print("hit counter:", c._hits)

    # TTL expiry
    c.set("k2", "bye", ttl=1)
    time.sleep(2)
    assert c.get("k2") is None, "expired entry should return None"

    # Stats
    print("stats:", c.stats())

    # Async helpers
    async def _test() -> None:
        calls = 0

        async def fn() -> list[str]:
            nonlocal calls
            calls += 1
            return ["result"]

        r1 = await cached_search("q1", fn, ttl=60)
        r2 = await cached_search("q1", fn, ttl=60)
        assert r1 == r2 == ["result"]
        assert calls == 1, f"fn should be called once, got {calls}"
        print("async cache test passed")

    asyncio.run(_test())
    print("All cache tests passed.")
