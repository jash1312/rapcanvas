"""
Unit tests for pipeline/extract.py
"""

from __future__ import annotations

import json
import sys
import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Post, Signals
from pipeline.extract import extract_signals


def make_post(text: str = "Test post.") -> Post:
    return Post(
        url="https://bsky.app/profile/test/post/abc",
        handle="test",
        text=text,
        images=[],
        created_at=datetime.now(tz=timezone.utc),
    )


MOCK_SIGNALS = {
    "signals": [
        {"text": "Donald Trump", "type": "entity", "importance": 0.95},
        {"text": "executive order", "type": "concept", "importance": 0.80},
        {"text": "TikTok", "type": "entity", "importance": 0.70},
        {"text": "protest banner", "type": "visual", "importance": 0.90},
        {"text": "#MAGA", "type": "hashtag", "importance": 0.25},
    ],
    "intent": "political criticism",
}


def make_mock_completion(content: dict) -> MagicMock:
    mock_msg = MagicMock()
    mock_msg.content = json.dumps(content)
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    return mock_resp


@pytest.mark.asyncio
async def test_extract_returns_signals(tmp_path) -> None:
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.extract.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(MOCK_SIGNALS)
            )
            signals = await extract_signals(make_post("Trump signs TikTok ban."), [])

        assert isinstance(signals, Signals)
        assert len(signals.signals) > 0
        assert signals.intent == "political criticism"
        # Sorted by importance
        importances = [s.importance for s in signals.signals]
        assert importances == sorted(importances, reverse=True)
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_extract_importance_filter(tmp_path) -> None:
    """above() helper should correctly filter by threshold."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.extract.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(MOCK_SIGNALS)
            )
            signals = await extract_signals(make_post(), [])

        high = signals.above(0.5)
        assert all(s.importance >= 0.5 for s in high)
        # #MAGA (0.25) should be filtered out
        assert not any(s.text == "#MAGA" for s in high)
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_extract_includes_image_descriptions(tmp_path) -> None:
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        captured = []

        async def capture(**kwargs):
            captured.append(kwargs.get("messages", []))
            return make_mock_completion(MOCK_SIGNALS)

        with patch("pipeline.extract.openai_client") as mock_client:
            mock_client.chat.completions.create = capture
            await extract_signals(make_post(), ["A banner reading 'No More War'"])

        user_content = captured[0][1]["content"]
        assert "No More War" in user_content
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_extract_handles_partial_response(tmp_path) -> None:
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.extract.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(
                    {"signals": [{"text": "Trump", "type": "entity", "importance": 0.9}], "intent": "criticism"}
                )
            )
            signals = await extract_signals(make_post(), [])

        assert signals.signals[0].text == "Trump"
        assert signals.intent == "criticism"
    finally:
        cache_module.cache = original
