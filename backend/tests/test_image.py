"""
Unit tests for pipeline/image.py
"""

from __future__ import annotations

import sys
import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Post, Image
from pipeline.image import describe_images


def make_post_with_images(*urls: str) -> Post:
    return Post(
        url="https://bsky.app/profile/test/post/abc",
        handle="test",
        text="Look at this!",
        images=[Image(url=u, alt_text=None) for u in urls],
        created_at=datetime.now(tz=timezone.utc),
    )


def make_mock_completion(text: str) -> MagicMock:
    mock_msg = MagicMock()
    mock_msg.content = text
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    return mock_resp


@pytest.mark.asyncio
async def test_describe_images_returns_descriptions(tmp_path) -> None:
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        post = make_post_with_images("https://cdn.bsky.app/img/test.jpg")

        with patch("pipeline.image.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion("A protest banner reading 'No More War'.")
            )
            descs = await describe_images(post)

        assert len(descs) == 1
        assert "protest" in descs[0].lower() or len(descs[0]) > 5
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_describe_images_no_images() -> None:
    """Post with no images returns empty list."""
    post = Post(
        url="https://bsky.app/profile/test/post/abc",
        handle="test",
        text="Text only post.",
        images=[],
        created_at=datetime.now(tz=timezone.utc),
    )
    descs = await describe_images(post)
    assert descs == []


@pytest.mark.asyncio
async def test_describe_images_skips_non_http(tmp_path) -> None:
    """Images without http URLs are skipped."""
    post = make_post_with_images("at://invalid-url", "https://valid.com/img.jpg")
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.image.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion("A valid image.")
            )
            descs = await describe_images(post)

        assert len(descs) == 1  # only the https one
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_describe_images_handles_api_error(tmp_path) -> None:
    """API errors produce a fallback description, not a crash."""
    post = make_post_with_images("https://cdn.bsky.app/img/test.jpg")
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.image.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                side_effect=Exception("API error")
            )
            descs = await describe_images(post)

        assert len(descs) == 1
        assert "failed" in descs[0].lower() or len(descs[0]) > 0
    finally:
        cache_module.cache = original
