"""
pipeline/extract.py — Extract importance-weighted signals from a post + image descriptions.

Entry point: extract_signals(post, image_descriptions, *, use_cache) -> Signals

Each signal has: text, type (entity/visual/hashtag/concept), importance (0–1).
These drive query planning, reranking, and synthesis.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from config import LLM_MODEL, openai_client, CACHE_TTL_LLM
from cache import cached_llm
from costs import get_cost
from models import Post, Signal, Signals

logger = logging.getLogger(__name__)

_EXTRACT_SYSTEM = """\
You are analyzing a social media post.

Extract signals from:
- image description
- caption text
- hashtags

For each signal, assign an importance score (0–1).

Guidelines:
- Treat ALL inputs equally (image, caption, hashtags)
- Increase importance if:
  - it appears in multiple places
  - it strongly influences meaning
  - it explains the intent of the post
- Decrease importance if:
  - it is weakly connected or unclear
  - it does not help explain the post

Return JSON:
{
  "signals": [
    {"text": "...", "type": "entity|visual|hashtag|concept", "importance": 0.0}
  ],
  "intent": "one short phrase describing the post's purpose or tone"
}"""


async def extract_signals(
    post: Post,
    image_descriptions: list[str],
    *,
    use_cache: bool = True,
) -> Signals:
    """Extract importance-weighted signals from post text + image descriptions."""
    hashtags = [w for w in post.text.split() if w.startswith("#")]

    image_block = ""
    if image_descriptions:
        image_block = "\n\nImage descriptions:\n" + "\n".join(f"- {d}" for d in image_descriptions)

    quoted_block = ""
    if post.quoted_post:
        quoted_block = f"\n\nQuoted post by @{post.quoted_post.handle}: {post.quoted_post.text}"

    user_message = (
        f"Post by @{post.handle}:\n{post.text}"
        + (f"\n\nHashtags: {', '.join(hashtags)}" if hashtags else "")
        + image_block
        + quoted_block
    )

    cache_key_raw = (
        f"extract_v2:{LLM_MODEL}:{post.text[:300]}:"
        + ":".join(image_descriptions)[:200]
    )

    async def _call() -> dict[str, Any]:
        logger.info("extract.llm_call model=%s", LLM_MODEL)
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _EXTRACT_SYSTEM},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        get_cost().add_llm(response.usage, label="extract")
        logger.info("extract.tokens in=%d out=%d", response.usage.prompt_tokens, response.usage.completion_tokens)
        raw = response.choices[0].message.content or "{}"
        return json.loads(raw)

    result: dict[str, Any] = await cached_llm(
        cache_key_raw, _call, ttl=CACHE_TTL_LLM, bypass=not use_cache
    )

    raw_signals: list[dict[str, Any]] = result.get("signals", [])
    signals_list: list[Signal] = []
    for item in raw_signals:
        try:
            signals_list.append(Signal(
                text=str(item.get("text", "")),
                type=str(item.get("type", "entity")),
                importance=float(item.get("importance", 0.5)),
            ))
        except (ValueError, TypeError) as e:
            logger.warning("extract.bad_signal item=%s err=%s", item, e)

    # Sort by importance descending for easy slicing
    signals_list.sort(key=lambda s: s.importance, reverse=True)

    signals = Signals(
        signals=signals_list,
        intent=str(result.get("intent", "")),
    )

    logger.info(
        "extract.done signals=%d top=%s intent=%r",
        len(signals.signals),
        [str(s) for s in signals.signals[:3]],
        signals.intent,
    )
    return signals


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio
    from datetime import datetime, timezone

    post = Post(
        url="https://bsky.app/profile/test/post/abc",
        handle="test",
        text="Trump just signed a new executive order banning TikTok. #Trump #TikTok #ban",
        images=[],
        created_at=datetime.now(tz=timezone.utc),
    )

    async def _main() -> None:
        signals = await extract_signals(post, ["Protest banner reading 'Ban TikTok Now'"])
        print(f"Intent: {signals.intent}")
        print("Signals (sorted by importance):")
        for s in signals.signals:
            print(f"  [{s.importance:.2f}] ({s.type}) {s.text}")
        assert len(signals.signals) > 0
        print("\nextract test passed.")

    asyncio.run(_main())
