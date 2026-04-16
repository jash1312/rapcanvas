"""
pipeline/image.py — Describe post images and videos using GPT-4o vision.

Entry point: describe_media(post, *, use_cache) -> tuple[list[str], list[str]]
  Returns (image_descriptions, video_descriptions)

Video descriptions are MANDATORY — always included even if thumbnail is unavailable.
Image descriptions are best-effort.
"""

from __future__ import annotations

import asyncio
import logging

from config import LLM_MODEL, openai_client, CACHE_TTL_LLM
from cache import cached_llm
from costs import get_cost
from models import Post

logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────────

_IMAGE_PROMPT = """\
Describe the image in 1-2 sentences focusing only on content
relevant to understanding a social media post.

Prioritize:
- text visible in the image (signs, banners, captions, overlays)
- actions depicted (protest, meme format, celebration, violence, etc.)
- famous people or places — name them if recognisable

If no text or action is present, give a factual description of the main subject.
Ignore background details unless they carry meaning.
Be concise and objective. Do not speculate."""

_VIDEO_PROMPT = """\
You are describing a video from a social media post. You are shown a thumbnail frame.

Give a COMPREHENSIVE description covering:
1. Any text, captions, or overlays visible
2. People — who they are if recognisable, their expressions, actions
3. Setting / location / context
4. Objects, symbols, or visual elements that carry meaning
5. What the video likely covers or is arguing based on this frame

Be thorough — this description replaces watching the actual video.
Do not hedge with "the video might be about". State what you see and infer clearly.
Do not speculate beyond what the thumbnail reasonably implies."""


# ── Per-item describers ───────────────────────────────────────────────────────

async def _describe_image(image_url: str, *, use_cache: bool = True) -> str:
    cache_key_raw = f"image_v2:{LLM_MODEL}:{image_url}"

    async def _call() -> str:
        logger.info("image.describe url=%s", image_url[:80])
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url, "detail": "low"}},
                    {"type": "text", "text": _IMAGE_PROMPT},
                ],
            }],
            max_tokens=150,
            temperature=0.0,
        )
        get_cost().add_llm(response.usage, label="image")
        logger.info("image.tokens in=%d out=%d", response.usage.prompt_tokens, response.usage.completion_tokens)
        return (response.choices[0].message.content or "").strip() or "(image could not be described)"

    result: str = await cached_llm(cache_key_raw, _call, ttl=CACHE_TTL_LLM, bypass=not use_cache)
    logger.debug("image.result url=%s desc=%r", image_url[:60], result[:80])
    return result


async def _describe_video(thumbnail_url: str | None, video_url: str, *, use_cache: bool = True) -> str:
    """
    Describe a video using its thumbnail. Always returns a non-empty string.
    If no thumbnail is available, returns a note indicating a video was present.
    """
    if not thumbnail_url or not thumbnail_url.startswith("http"):
        logger.info("video.no_thumbnail url=%s", video_url[:80])
        return "(video post — no thumbnail available; visual content cannot be described)"

    cache_key_raw = f"video_v1:{LLM_MODEL}:{thumbnail_url}"

    async def _call() -> str:
        logger.info("video.describe thumbnail=%s", thumbnail_url[:80])
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": thumbnail_url, "detail": "high"}},
                    {"type": "text", "text": _VIDEO_PROMPT},
                ],
            }],
            max_tokens=300,
            temperature=0.0,
        )
        get_cost().add_llm(response.usage, label="video")
        logger.info("video.tokens in=%d out=%d", response.usage.prompt_tokens, response.usage.completion_tokens)
        return (response.choices[0].message.content or "").strip() or "(video thumbnail could not be described)"

    result: str = await cached_llm(cache_key_raw, _call, ttl=CACHE_TTL_LLM, bypass=not use_cache)
    logger.debug("video.result thumbnail=%s desc=%r", thumbnail_url[:60], result[:120])
    return f"[VIDEO] {result}"


# ── Public entry point ────────────────────────────────────────────────────────

async def describe_media(
    post: Post,
    *,
    use_cache: bool = True,
) -> tuple[list[str], list[str]]:
    """
    Describe all images and videos in *post* in parallel.

    Returns:
        (image_descriptions, video_descriptions)
        - image_descriptions: best-effort, empty list if no images
        - video_descriptions: MANDATORY — always one entry per video
    """
    valid_images = [img for img in post.images if img.url and img.url.startswith("http")]
    videos = post.videos  # all videos, even those without thumbnails

    if not valid_images and not videos:
        return [], []

    logger.info(
        "media.start platform=%s images=%d videos=%d",
        post.platform, len(valid_images), len(videos),
    )

    # Build coroutines
    image_coros = [_describe_image(img.url, use_cache=use_cache) for img in valid_images]
    video_coros = [
        _describe_video(v.thumbnail_url, v.url, use_cache=use_cache)
        for v in videos
    ]

    all_results = await asyncio.gather(
        *image_coros, *video_coros,
        return_exceptions=True,
    )

    n_images = len(image_coros)
    img_results = all_results[:n_images]
    vid_results = all_results[n_images:]

    image_descriptions: list[str] = []
    for img, res in zip(valid_images, img_results):
        if isinstance(res, Exception):
            logger.warning("image.error url=%s err=%s", img.url[:60], res)
            image_descriptions.append("(image description failed)")
        else:
            image_descriptions.append(str(res))

    video_descriptions: list[str] = []
    for v, res in zip(videos, vid_results):
        if isinstance(res, Exception):
            logger.warning("video.error url=%s err=%s", v.url[:60], res)
            # Mandatory — include fallback note rather than dropping
            video_descriptions.append(
                f"[VIDEO] Description failed for video at {v.url[:60]}"
            )
        else:
            video_descriptions.append(str(res))

    logger.info(
        "media.done image_descs=%d video_descs=%d",
        len(image_descriptions), len(video_descriptions),
    )
    return image_descriptions, video_descriptions


# Backward-compat alias used by older tests
async def describe_images(post: Post, *, use_cache: bool = True) -> list[str]:
    img_descs, _ = await describe_media(post, use_cache=use_cache)
    return img_descs
