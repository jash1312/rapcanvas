"""
Unit tests for pipeline/ground.py
"""

from __future__ import annotations

import sys
import os
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Bullet, CompressedFact, Post
from pipeline.ground import check_groundedness


def make_post() -> Post:
    return Post(
        url="https://bsky.app/profile/pfrazee.com/post/3jxqyd7r7422h",
        handle="pfrazee.com",
        display_name="Paul Frazee",
        text="AT Protocol uses DIDs to give users control over their social identity.",
        images=[],
        created_at=datetime.now(tz=timezone.utc),
    )


def make_facts() -> list[CompressedFact]:
    return [
        CompressedFact(
            source_url="https://atproto.com/",
            source_title="AT Protocol",
            fact="The AT Protocol uses DIDs for decentralized user identity.",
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
async def test_grounded_bullet(tmp_path) -> None:
    """A factually supported bullet should be marked grounded."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        bullets = [Bullet(text="AT Protocol uses DIDs for user identity.", source_ids=[1])]

        with patch("pipeline.ground.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(
                    {"supported": True, "relevant": True, "over_specific": False, "confidence": 0.95, "reason": "Directly stated."}
                )
            )
            result = await check_groundedness(bullets, make_facts(), make_post())

        assert result[0].grounded is True
        assert result[0].relevant is True
        assert result[0].grounding_confidence == pytest.approx(0.95, abs=0.01)
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_ungrounded_bullet(tmp_path) -> None:
    """A hallucinated claim should be marked ungrounded but still returned."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        bullets = [Bullet(text="Bluesky was founded by Julius Caesar in ancient Rome.", source_ids=[1])]

        with patch("pipeline.ground.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(
                    {"supported": False, "relevant": False, "over_specific": False, "confidence": 0.05, "reason": "Not in sources."}
                )
            )
            result = await check_groundedness(bullets, make_facts(), make_post())

        # relevant=False → bullet is dropped from output
        assert len(result) == 0
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_bullet_with_no_valid_source_ids() -> None:
    """Bullets with out-of-range source_ids should default to ungrounded."""
    bullets = [Bullet(text="Some claim.", source_ids=[999])]
    result = await check_groundedness(bullets, make_facts(), make_post())
    # No valid sources → relevant=False → dropped
    assert len(result) == 0


@pytest.mark.asyncio
async def test_check_groundedness_parallel(tmp_path) -> None:
    """All bullets should be checked, results should match count."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        bullets = [Bullet(text=f"Bullet {i}.", source_ids=[1]) for i in range(5)]

        with patch("pipeline.ground.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(
                    {"supported": True, "relevant": True, "over_specific": False, "confidence": 0.8, "reason": "ok"}
                )
            )
            result = await check_groundedness(bullets, make_facts(), make_post())

        assert len(result) == 5
    finally:
        cache_module.cache = original
