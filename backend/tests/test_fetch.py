"""
Unit tests for pipeline/fetch.py
"""

from __future__ import annotations

import sys
import os
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pipeline.fetch import fetch_post, PostNotFoundError, _detect_platform


# ── Platform detection ────────────────────────────────────────────────────────

def test_detect_platform_bluesky() -> None:
    assert _detect_platform("https://bsky.app/profile/pfrazee.com/post/3jxqyd7r7422h") == "bluesky"


def test_detect_platform_reddit() -> None:
    assert _detect_platform("https://www.reddit.com/r/python/comments/abc123/title/") == "reddit"


def test_detect_platform_twitter() -> None:
    assert _detect_platform("https://twitter.com/user/status/12345") == "twitter"
    assert _detect_platform("https://x.com/user/status/12345") == "twitter"


def test_detect_platform_instagram() -> None:
    assert _detect_platform("https://www.instagram.com/p/ABC123/") == "instagram"
    assert _detect_platform("https://www.instagram.com/reel/ABC123/") == "instagram"


def test_detect_platform_unknown() -> None:
    assert _detect_platform("https://example.com/some/post") == "unknown"


def test_fetch_post_unsupported_url() -> None:
    """Unsupported URLs raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported URL"):
        import asyncio
        asyncio.run(fetch_post("https://linkedin.com/posts/someone_abc123"))


# ── Bluesky fetch ─────────────────────────────────────────────────────────────

MOCK_RESOLVE_RESPONSE = {"did": "did:plc:abc123"}

MOCK_POSTS_RESPONSE = {
    "posts": [
        {
            "uri": "at://did:plc:abc123/app.bsky.feed.post/3jxqyd7r7422h",
            "author": {"handle": "pfrazee.com", "displayName": "Paul Frazee"},
            "record": {
                "$type": "app.bsky.feed.post",
                "text": "Hello from AT Protocol!",
                "createdAt": "2023-05-01T12:00:00.000Z",
            },
            "embed": {},
        }
    ]
}


def make_mock_response(json_data: dict, status_code: int = 200):
    mock = AsyncMock()
    mock.status_code = status_code
    mock.json = lambda: json_data
    return mock


@pytest.mark.asyncio
async def test_fetch_post_bluesky_happy_path() -> None:
    with patch("pipeline.fetch.httpx.AsyncClient") as MockClient:
        instance = MockClient.return_value.__aenter__.return_value
        instance.get = AsyncMock(side_effect=[
            make_mock_response(MOCK_RESOLVE_RESPONSE),
            make_mock_response(MOCK_POSTS_RESPONSE),
        ])
        post = await fetch_post("https://bsky.app/profile/pfrazee.com/post/3jxqyd7r7422h")

    assert post.handle == "pfrazee.com"
    assert post.display_name == "Paul Frazee"
    assert post.text == "Hello from AT Protocol!"
    assert post.images == []
    assert post.platform == "bluesky"


@pytest.mark.asyncio
async def test_fetch_post_not_found() -> None:
    # getPosts returns empty → falls back to getPostThread → also empty → PostNotFoundError
    with patch("pipeline.fetch.httpx.AsyncClient") as MockClient:
        instance = MockClient.return_value.__aenter__.return_value
        instance.get = AsyncMock(side_effect=[
            make_mock_response(MOCK_RESOLVE_RESPONSE),            # resolveHandle
            make_mock_response({"posts": []}),                    # getPosts → empty
            make_mock_response({"thread": {}}),                   # getPostThread → no post key
        ])
        with pytest.raises(PostNotFoundError):
            await fetch_post("https://bsky.app/profile/pfrazee.com/post/3jxqyd7r7422h")


@pytest.mark.asyncio
async def test_fetch_post_handle_resolve_failure() -> None:
    with patch("pipeline.fetch.httpx.AsyncClient") as MockClient:
        instance = MockClient.return_value.__aenter__.return_value
        instance.get = AsyncMock(return_value=make_mock_response({}, status_code=400))
        with pytest.raises(PostNotFoundError):
            await fetch_post("https://bsky.app/profile/unknownuser.bsky.social/post/abc123")


# ── Reddit fetch ──────────────────────────────────────────────────────────────

MOCK_REDDIT_RESPONSE = [
    {
        "data": {
            "children": [{
                "data": {
                    "title": "Cool post title",
                    "selftext": "Body text here.",
                    "author": "testuser",
                    "permalink": "/r/test/comments/abc123/cool_post/",
                    "created_utc": 1700000000,
                    "is_video": False,
                    "preview": {},
                    "url": "https://www.reddit.com/r/test/comments/abc123/cool_post/",
                }
            }]
        }
    }
]


@pytest.mark.asyncio
async def test_fetch_post_reddit_happy_path() -> None:
    with patch("pipeline.fetch.httpx.AsyncClient") as MockClient:
        instance = MockClient.return_value.__aenter__.return_value
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = lambda: MOCK_REDDIT_RESPONSE
        instance.get = AsyncMock(return_value=mock_resp)
        post = await fetch_post("https://www.reddit.com/r/test/comments/abc123/cool_post/")

    assert post.platform == "reddit"
    assert "Cool post title" in post.text
    assert "Body text here." in post.text
    assert post.handle == "u/testuser"


# ── Twitter fetch ─────────────────────────────────────────────────────────────

MOCK_TWITTER_OEMBED = {
    "html": '<blockquote><p lang="en">This is the tweet text</p>&mdash; Test User (@testuser) <a href="...">date</a></blockquote>',
    "author_name": "Test User",
    "author_url": "https://twitter.com/testuser",
}


@pytest.mark.asyncio
async def test_fetch_post_twitter_happy_path() -> None:
    with patch("pipeline.fetch.httpx.AsyncClient") as MockClient:
        instance = MockClient.return_value.__aenter__.return_value
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = lambda: MOCK_TWITTER_OEMBED
        instance.get = AsyncMock(return_value=mock_resp)
        post = await fetch_post("https://twitter.com/testuser/status/123456789")

    assert post.platform == "twitter"
    assert post.handle == "testuser"
    assert "tweet text" in post.text
    assert post.images == []
    assert post.videos == []
    assert post.media_note != ""  # should note media unavailability
