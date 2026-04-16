"""
pipeline/fetch.py — Fetch a social media post from its public URL.

Supported platforms:
  • Bluesky    — AT Protocol public API (text + images)
  • Reddit     — public JSON API (text + images + video thumbnail)
  • Twitter/X  — oEmbed (text only; images/video not available)
  • Instagram  — Graph API oEmbed (requires INSTAGRAM_ACCESS_TOKEN in .env)

Entry point: fetch_post(url: str) -> Post
"""

from __future__ import annotations

import html as _html
import logging
import re
from datetime import datetime, timezone
from typing import Optional

import httpx

from config import INSTAGRAM_ACCESS_TOKEN
from models import Image, Post, VideoAsset

logger = logging.getLogger(__name__)


class PostNotFoundError(Exception):
    """Raised when the requested post cannot be found or fetched."""


# ── Platform detection ────────────────────────────────────────────────────────

_BSKY_RE      = re.compile(r"https?://bsky\.app/profile/(?P<handle>[^/]+)/post/(?P<rkey>[^/?#]+)")
_REDDIT_RE    = re.compile(r"https?://(?:www\.)?reddit\.com/r/[^/]+/comments/[^/?#]+")
_TWITTER_RE   = re.compile(r"https?://(?:www\.)?(?:twitter|x)\.com/[^/]+/status/\d+")
_INSTAGRAM_RE = re.compile(r"https?://(?:www\.)?instagram\.com/(?:p|reel|tv)/[^/?#]+")


def _detect_platform(url: str) -> str:
    if _BSKY_RE.match(url):
        return "bluesky"
    if _REDDIT_RE.match(url):
        return "reddit"
    if _TWITTER_RE.match(url):
        return "twitter"
    if _INSTAGRAM_RE.match(url):
        return "instagram"
    return "unknown"


# ── Bluesky fetcher ───────────────────────────────────────────────────────────

BSKY_PUBLIC_API = "https://public.api.bsky.app/xrpc"
BSKY_SOCIAL_API = "https://bsky.social/xrpc"


async def _resolve_bsky_handle(client: httpx.AsyncClient, handle: str) -> str:
    """Resolve a Bluesky handle to a DID, trying two endpoints for resilience."""
    endpoints = [BSKY_PUBLIC_API, BSKY_SOCIAL_API]
    last_exc: Exception = Exception("unknown")
    for base in endpoints:
        try:
            resp = await client.get(
                f"{base}/com.atproto.identity.resolveHandle",
                params={"handle": handle},
                timeout=20,
            )
            if resp.status_code == 200:
                return resp.json()["did"]
            logger.warning("resolve_handle status=%d base=%s", resp.status_code, base)
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ConnectError) as exc:
            logger.warning("resolve_handle timeout/error base=%s: %s", base, exc)
            last_exc = exc
    raise PostNotFoundError(
        f"Could not resolve Bluesky handle {handle!r} — both API endpoints failed. Try again."
    )


def _parse_bsky_post_view(post_view: dict, depth: int = 0) -> Post:
    record: dict = post_view.get("record", {})
    author: dict = post_view.get("author", {})
    handle: str = author.get("handle", "unknown")
    display_name: Optional[str] = author.get("displayName")
    text: str = record.get("text", "")
    created_at_raw: str = record.get("createdAt", "")

    try:
        created_at = datetime.fromisoformat(created_at_raw.replace("Z", "+00:00"))
    except ValueError:
        created_at = datetime.now(tz=timezone.utc)

    embed = record.get("embed", {})
    embed_type = embed.get("$type", "")
    uri: str = post_view.get("uri", "")
    did = uri.split("/")[2] if uri.startswith("at://") else ""

    images: list[Image] = []
    if embed_type == "app.bsky.embed.images":
        for img in embed.get("images", []):
            cid = (
                img.get("image", {}).get("ref", {}).get("$link", "")
                or img.get("image", {}).get("ref", {}).get("link", "")
            )
            img_url = (
                f"https://cdn.bsky.app/img/feed_fullsize/plain/{did}/{cid}@jpeg"
                if did and cid else cid
            )
            images.append(Image(url=img_url, alt_text=img.get("alt")))

    view_embed = post_view.get("embed", {})
    view_embed_type = view_embed.get("$type", "")
    if view_embed_type == "app.bsky.embed.images#view" and not images:
        for img in view_embed.get("images", []):
            images.append(Image(
                url=img.get("fullsize", img.get("thumb", "")),
                alt_text=img.get("alt"),
            ))

    quoted_post: Optional[Post] = None
    if depth == 0:
        if embed_type == "app.bsky.embed.record":
            inner = embed.get("record", {})
            if inner.get("$type") == "app.bsky.feed.post":
                try:
                    quoted_post = Post(
                        url="", handle=inner.get("author", {}).get("handle", "unknown"),
                        text=inner.get("text", ""), images=[],
                        created_at=datetime.now(tz=timezone.utc),
                    )
                except Exception:
                    pass

        if view_embed_type in ("app.bsky.embed.record#view", "app.bsky.embed.recordWithMedia#view"):
            inner_view = (
                view_embed.get("record", {}).get("record", {})
                if view_embed_type == "app.bsky.embed.recordWithMedia#view"
                else view_embed.get("record", {})
            )
            if inner_view.get("$type") == "app.bsky.feed.defs#postView":
                try:
                    quoted_post = _parse_bsky_post_view(inner_view, depth=1)
                except Exception as exc:
                    logger.warning("fetch.bsky.quoted_post parse error: %s", exc)

    post_url = (
        f"https://bsky.app/profile/{handle}/post/{uri.split('/')[-1]}"
        if uri else ""
    )

    return Post(
        url=post_url,
        handle=handle,
        display_name=display_name,
        text=text,
        images=images,
        platform="bluesky",
        quoted_post=quoted_post,
        created_at=created_at,
    )


_NOT_FOUND_ERRORS = {"NotFound", "RecordNotFound", "InvalidRequest"}


async def _fetch_post_view(
    client: httpx.AsyncClient, at_uri: str
) -> tuple[Optional[dict], str]:
    """
    Fetch a single post view from the public Bluesky API.

    Returns (post_view_dict | None, failure_reason).
    failure_reason is one of: "not_found", "api_unavailable", or "" (success).

    Strategy (public API only — bsky.social requires auth for these):
      1. getPosts  — fastest, direct lookup
      2. getPostThread — fallback if getPosts times out or returns empty
    """
    api_errors = 0  # count of non-404 API failures

    # ── Attempt 1: getPosts ───────────────────────────────────────────────────
    try:
        resp = await client.get(
            f"{BSKY_PUBLIC_API}/app.bsky.feed.getPosts",
            params={"uris": at_uri},
            timeout=20,
        )
        if resp.status_code == 200:
            posts = resp.json().get("posts", [])
            if posts:
                logger.info("fetch.getPosts.ok uri=%s", at_uri)
                return posts[0], ""
            # empty list → post not indexed yet or deleted; try thread
        elif resp.status_code in (400, 404):
            error_code = resp.json().get("error", "")
            if error_code in _NOT_FOUND_ERRORS:
                return None, "not_found"
            api_errors += 1
            logger.warning("getPosts status=%d error=%s", resp.status_code, error_code)
        else:
            api_errors += 1
            logger.warning("getPosts status=%d", resp.status_code)
    except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ConnectError) as exc:
        api_errors += 1
        logger.warning("getPosts timeout — falling back to getPostThread: %s", exc)

    # ── Attempt 2: getPostThread (public, no auth needed) ─────────────────────
    try:
        resp = await client.get(
            f"{BSKY_PUBLIC_API}/app.bsky.feed.getPostThread",
            params={"uri": at_uri, "depth": 0},
            timeout=20,
        )
        if resp.status_code == 200:
            thread = resp.json().get("thread", {})
            post_view = thread.get("post")
            if post_view:
                logger.info("fetch.getPostThread.ok uri=%s", at_uri)
                return post_view, ""
        elif resp.status_code in (400, 404):
            error_code = resp.json().get("error", "")
            if error_code in _NOT_FOUND_ERRORS:
                return None, "not_found"
            api_errors += 1
            logger.warning("getPostThread status=%d error=%s", resp.status_code, error_code)
        else:
            api_errors += 1
            logger.warning("getPostThread status=%d", resp.status_code)
    except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ConnectError) as exc:
        api_errors += 1
        logger.warning("getPostThread timeout: %s", exc)

    reason = "api_unavailable" if api_errors > 0 else "not_found"
    return None, reason


async def _fetch_bluesky(url: str) -> Post:
    m = _BSKY_RE.match(url.strip())
    if not m:
        raise ValueError(f"Not a valid bsky.app post URL: {url!r}")
    handle, rkey = m.group("handle"), m.group("rkey")
    logger.info("fetch.bluesky handle=%s rkey=%s", handle, rkey)

    async with httpx.AsyncClient() as client:
        did = await _resolve_bsky_handle(client, handle)
        at_uri = f"at://{did}/app.bsky.feed.post/{rkey}"

        post_view, reason = await _fetch_post_view(client, at_uri)
        if post_view is None:
            if reason == "not_found":
                raise PostNotFoundError(
                    f"Post not found at {url!r} — it may have been deleted."
                )
            raise PostNotFoundError(
                f"Could not load post at {url!r} — Bluesky API unavailable, please try again."
            )

        post = _parse_bsky_post_view(post_view)
        post = post.model_copy(update={"url": url})
        logger.info("fetch.bluesky.done handle=%s images=%d", post.handle, len(post.images))
        return post


# ── Reddit fetcher ────────────────────────────────────────────────────────────

async def _fetch_reddit(url: str) -> Post:
    """Fetch via Reddit's public JSON API (no auth required)."""
    clean_url = url.split("?")[0].rstrip("/")
    json_url = clean_url + ".json"
    logger.info("fetch.reddit url=%s", clean_url)

    async with httpx.AsyncClient(
        headers={"User-Agent": "PostExplainer/1.0"},
        follow_redirects=True,
    ) as client:
        resp = await client.get(json_url, timeout=15)

    if resp.status_code != 200:
        raise PostNotFoundError(f"Reddit returned HTTP {resp.status_code} for {url}")

    try:
        listing = resp.json()
        post_data: dict = listing[0]["data"]["children"][0]["data"]
    except (KeyError, IndexError, ValueError) as exc:
        raise PostNotFoundError(f"Could not parse Reddit response: {exc}") from exc

    title: str = post_data.get("title", "")
    selftext: str = post_data.get("selftext", "")
    text = f"{title}\n\n{selftext}".strip() if selftext else title
    author: str = post_data.get("author", "unknown")
    created_at = datetime.fromtimestamp(
        post_data.get("created_utc", 0), tz=timezone.utc
    )

    images: list[Image] = []
    videos: list[VideoAsset] = []
    is_video: bool = bool(post_data.get("is_video"))
    preview: dict = post_data.get("preview", {})

    # Preview images (also used as video thumbnail)
    preview_images = preview.get("images", [])
    if preview_images:
        thumb_url = _html.unescape(
            preview_images[0].get("source", {}).get("url", "")
        )
    else:
        thumb_url = _html.unescape(post_data.get("thumbnail", ""))

    if is_video:
        reddit_video: dict = post_data.get("media", {}).get("reddit_video", {})
        videos.append(VideoAsset(
            url=reddit_video.get("fallback_url", url),
            thumbnail_url=thumb_url if thumb_url.startswith("http") else None,
            duration_seconds=reddit_video.get("duration"),
        ))
    else:
        # Regular image post
        for img_data in preview_images:
            img_url = _html.unescape(img_data.get("source", {}).get("url", ""))
            if img_url.startswith("http"):
                images.append(Image(url=img_url))

        # Direct image link (e.g. i.redd.it)
        post_url_field = post_data.get("url", "")
        if not images and post_url_field.endswith((".jpg", ".jpeg", ".png", ".gif", ".webp")):
            images.append(Image(url=post_url_field))

    logger.info(
        "fetch.reddit.done author=%s images=%d videos=%d",
        author, len(images), len(videos),
    )
    return Post(
        url=url,
        handle=f"u/{author}",
        display_name=author,
        text=text,
        images=images,
        videos=videos,
        platform="reddit",
        created_at=created_at,
    )


# ── Twitter / X fetcher ───────────────────────────────────────────────────────

_TWEET_TEXT_RE = re.compile(r"<p[^>]*>(.*?)</p>", re.DOTALL)
_HTML_TAG_RE   = re.compile(r"<[^>]+>")


def _extract_tweet_text(html_str: str) -> str:
    """Pull raw tweet text from oEmbed HTML."""
    m = _TWEET_TEXT_RE.search(html_str)
    raw = m.group(1) if m else html_str
    text = _HTML_TAG_RE.sub(" ", raw)
    text = _html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


async def _fetch_twitter(url: str) -> Post:
    """Fetch via Twitter/X oEmbed — text only, no images or video."""
    oembed_url = "https://publish.twitter.com/oembed"
    logger.info("fetch.twitter url=%s", url)

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            oembed_url,
            params={"url": url, "omit_script": "true"},
            timeout=15,
        )

    if resp.status_code != 200:
        raise PostNotFoundError(
            f"Twitter oEmbed returned HTTP {resp.status_code}. "
            "The tweet may be private, deleted, or the URL may be invalid."
        )

    data = resp.json()
    text = _extract_tweet_text(data.get("html", ""))
    author_name: str = data.get("author_name", "unknown")
    author_url: str  = data.get("author_url", "")
    handle = author_url.rstrip("/").split("/")[-1] if author_url else author_name

    logger.info("fetch.twitter.done handle=%s text_len=%d", handle, len(text))
    return Post(
        url=url,
        handle=handle,
        display_name=author_name,
        text=text,
        images=[],
        videos=[],
        platform="twitter",
        media_note="Images and video are not available for Twitter/X posts.",
        created_at=datetime.now(tz=timezone.utc),
    )


# ── Instagram fetcher ─────────────────────────────────────────────────────────

async def _fetch_instagram(url: str) -> Post:
    """
    Fetch via Instagram Graph API oEmbed.
    Requires INSTAGRAM_ACCESS_TOKEN in .env.
    Format: <app-id>|<app-secret>  OR a long-lived user access token.
    """
    token = INSTAGRAM_ACCESS_TOKEN
    if not token:
        raise PostNotFoundError(
            "INSTAGRAM_ACCESS_TOKEN is not set. "
            "Add it to your .env file to enable Instagram support."
        )

    logger.info("fetch.instagram url=%s", url)
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            "https://graph.facebook.com/v18.0/instagram_oembed",
            params={
                "url": url,
                "access_token": token,
                "fields": "title,author_name,thumbnail_url,media_type",
            },
            timeout=15,
        )

    if resp.status_code != 200:
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        err = body.get("error", {}).get("message", resp.text[:200])
        raise PostNotFoundError(f"Instagram API error: {err}")

    data = resp.json()
    caption: str    = data.get("title", "")
    author: str     = data.get("author_name", "unknown")
    thumbnail: str  = data.get("thumbnail_url", "")
    media_type: str = data.get("media_type", "IMAGE").upper()

    images: list[Image] = []
    videos: list[VideoAsset] = []

    if media_type == "VIDEO":
        videos.append(VideoAsset(
            url=url,
            thumbnail_url=thumbnail if thumbnail.startswith("http") else None,
        ))
    elif thumbnail.startswith("http"):
        images.append(Image(url=thumbnail))

    logger.info(
        "fetch.instagram.done author=%s media_type=%s images=%d videos=%d",
        author, media_type, len(images), len(videos),
    )
    return Post(
        url=url,
        handle=author,
        display_name=author,
        text=caption,
        images=images,
        videos=videos,
        platform="instagram",
        created_at=datetime.now(tz=timezone.utc),
    )


# ── Public entry point ────────────────────────────────────────────────────────

async def fetch_post(url: str) -> Post:
    """
    Fetch a social media post by URL.

    Supported: Bluesky, Reddit, Twitter/X, Instagram.
    Raises:
        ValueError: unsupported or malformed URL.
        PostNotFoundError: post cannot be fetched.
    """
    url = url.strip()
    platform = _detect_platform(url)
    logger.info("fetch.dispatch platform=%s url=%s", platform, url[:80])

    if platform == "bluesky":
        return await _fetch_bluesky(url)
    if platform == "reddit":
        return await _fetch_reddit(url)
    if platform == "twitter":
        return await _fetch_twitter(url)
    if platform == "instagram":
        return await _fetch_instagram(url)

    raise ValueError(
        f"Unsupported URL: {url!r}\n"
        "Supported platforms: Bluesky (bsky.app), Reddit, Twitter/X, Instagram."
    )
