"""
pipeline/ground.py — Check whether each bullet is supported by its cited sources.

Entry point: check_groundedness(bullets, facts) -> list[Bullet]
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from config import LLM_MODEL_LIGHT, openai_client, CACHE_TTL_LLM
from cache import cached_llm
from models import Bullet, CompressedFact, Post, DebugInfo, DebugGroundEntry

logger = logging.getLogger(__name__)

_GROUND_SYSTEM = """\
You are a fact-checking assistant.

Given a claim, the original post, and the cited sources, evaluate three things:

1. Is the claim supported by the cited sources?
2. Is the claim relevant to explaining the post?
3. Is the claim more specific than the post actually justifies?

Return ONLY valid JSON in this exact format:
{
  "supported": true,
  "relevant": true,
  "over_specific": false,
  "confidence": 0.95,
  "reason": "brief explanation"
}

- "supported": true if every part of the claim is grounded in the cited sources.
  IMPORTANT: Information directly visible in the post (image text, caption, hashtags, video content)
  counts as supported even if not in the external sources — the post itself is a valid source.
- "relevant": true if the claim actually helps explain the post (not just generally true).
- "over_specific": true if the claim asserts a specific event/person/date that the post does not explicitly reference (e.g. post mentions a protest, claim names a specific protest from 2023).
- "confidence": a float from 0.0 to 1.0.
- "reason": one short sentence covering all three dimensions.

If a claim is supported but not relevant, mark relevant=false.
Do NOT add any commentary outside the JSON."""


async def _check_one(
    bullet: Bullet,
    facts: list[CompressedFact],
    post: Post,
    *,
    use_cache: bool = True,
) -> tuple[Bullet, DebugGroundEntry]:
    """Run the groundedness + relevance check for a single bullet."""
    cited_facts = [
        facts[sid - 1] for sid in bullet.source_ids if 1 <= sid <= len(facts)
    ]
    if not cited_facts:
        entry = DebugGroundEntry(
            bullet=bullet.text[:100],
            supported=False,
            relevant=False,
            over_specific=False,
            confidence=0.0,
            reason="No valid cited sources found.",
        )
        return bullet.model_copy(
            update={"grounded": False, "grounding_confidence": 0.0, "relevant": False, "over_specific": False}
        ), entry

    sources_block = "\n".join(
        f"[{i+1}] {f.source_title}: {f.fact}" for i, f in enumerate(cited_facts)
    )

    prompt = (
        f"Post: {post.text}\n\n"
        f"Claim: {bullet.text}\n\n"
        f"Cited sources:\n{sources_block}\n\n"
        "Is the claim supported by the sources AND relevant to explaining the post?"
    )

    cache_key_raw = (
        f"ground_v2:{LLM_MODEL_LIGHT}:{post.text[:100]}:{bullet.text}:"
        + ":".join(f.fact[:100] for f in cited_facts)
    )

    async def _call() -> dict[str, Any]:
        logger.debug("ground.llm_call claim=%r", bullet.text[:60])
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL_LIGHT,
            messages=[
                {"role": "system", "content": _GROUND_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        return json.loads(raw)

    result: dict[str, Any] = await cached_llm(
        cache_key_raw, _call, ttl=CACHE_TTL_LLM, bypass=not use_cache
    )

    supported: bool = bool(result.get("supported", False))
    relevant: bool = bool(result.get("relevant", True))
    over_specific: bool = bool(result.get("over_specific", False))
    confidence: float = float(result.get("confidence", 0.0))
    reason: str = str(result.get("reason", ""))

    logger.debug(
        "ground.result supported=%s relevant=%s over_specific=%s confidence=%.2f claim=%r",
        supported, relevant, over_specific, confidence, bullet.text[:60],
    )

    entry = DebugGroundEntry(
        bullet=bullet.text[:100],
        supported=supported,
        relevant=relevant,
        over_specific=over_specific,
        confidence=round(confidence, 4),
        reason=reason,
    )
    return bullet.model_copy(
        update={
            "grounded": supported,
            "grounding_confidence": round(confidence, 4),
            "relevant": relevant,
            "over_specific": over_specific,
        }
    ), entry


async def check_groundedness(
    bullets: list[Bullet],
    facts: list[CompressedFact],
    post: Post,
    *,
    use_cache: bool = True,
    debug_info: Optional[DebugInfo] = None,
) -> list[Bullet]:
    """
    Check all bullets in parallel, setting grounded, relevant, and grounding_confidence.
    Ungrounded/irrelevant bullets are still returned (UI shows warning badges).
    """
    logger.info("ground.start bullets=%d", len(bullets))
    pairs = await asyncio.gather(*[_check_one(b, facts, post, use_cache=use_cache) for b in bullets])

    all_bullets = [b for b, _ in pairs]
    all_entries = [entry for _, entry in pairs]

    # Drop bullets that are not relevant to the post
    kept = [b for b in all_bullets if b.relevant]
    dropped = len(all_bullets) - len(kept)

    grounded_count = sum(1 for b in kept if b.grounded)
    logger.info(
        "ground.done kept=%d dropped_irrelevant=%d grounded=%d/%d (%.0f%%)",
        len(kept), dropped, grounded_count, len(kept),
        100 * grounded_count / len(kept) if kept else 0,
    )
    if dropped:
        logger.warning("ground.dropped %d irrelevant bullets", dropped)

    if debug_info is not None:
        debug_info.ground_entries = all_entries
        debug_info.ground_dropped = dropped

    return kept


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio as _asyncio

    facts = [
        CompressedFact(
            source_url="https://atproto.com/guides/identity",
            source_title="AT Protocol Identity",
            fact="The AT Protocol uses DIDs so users can move between providers.",
        ),
        CompressedFact(
            source_url="https://pizza.example.com",
            source_title="Pizza Guide",
            fact="Use 00 flour for authentic Neapolitan pizza.",
        ),
    ]

    bullets = [
        Bullet(
            text="The AT Protocol enables users to move between social media providers by using DIDs.",
            source_ids=[1],
        ),
        Bullet(
            text="Bluesky was invented in ancient Rome by Julius Caesar.",  # clearly wrong
            source_ids=[1],
        ),
    ]

    async def _main() -> None:
        result = await check_groundedness(bullets, facts)
        print("Groundedness results:")
        for b in result:
            status = "GROUNDED" if b.grounded else "UNVERIFIED"
            print(f"  [{status} {b.grounding_confidence:.2f}] {b.text[:80]}")

        assert result[0].grounded, "First bullet should be grounded"
        assert not result[1].grounded, "Julius Caesar bullet should not be grounded"
        print("\nground test passed.")

    _asyncio.run(_main())
