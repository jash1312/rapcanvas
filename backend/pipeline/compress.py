"""
pipeline/compress.py — Extract post-relevant claims from search snippets.

Entry point: compress_snippets(post, results) -> list[CompressedFact]
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from config import LLM_MODEL_LIGHT, openai_client, CACHE_TTL_LLM
from cache import cached_llm
from costs import get_cost
from models import Post, SearchResult, CompressedFact, DebugInfo, DebugCompressEntry

logger = logging.getLogger(__name__)

_COMPRESS_SYSTEM = """\
You are a precise information extractor.

Given a social media post and a web snippet, extract 1-2 sentences
that provide GENERAL CONTEXT needed to understand the post.

STRICT RULES:
- Prefer sources that directly explain the scenario, concept, or person in the post.
- Avoid generic definitions unless no better explanation is available.
- Prefer general explanations over specific incidents.
- Ignore details about single events unless the post explicitly refers to that event.
- Extract only information that helps explain the broader meaning of the post.
- If the snippet is not useful for explaining the post, respond exactly: IRRELEVANT
- Do NOT add information not present in the snippet.
- Do NOT speculate."""


async def _compress_one(
    post: Post,
    result: SearchResult,
    *,
    use_cache: bool = True,
) -> tuple[Optional[CompressedFact], DebugCompressEntry]:
    """
    Call gpt-4o-mini to extract the relevant claim from a single snippet.
    Returns None if the snippet is irrelevant.
    """
    prompt = (
        f"Post: {post.text}\n\n"
        f"Snippet from {result.title!r} ({result.url}):\n"
        f"{result.snippet}\n\n"
        "Extract 1-2 sentences directly relevant to explaining the post. "
        "If irrelevant, respond IRRELEVANT."
    )

    cache_key_raw = f"compress:{LLM_MODEL_LIGHT}:{post.text[:200]}:{result.url}:{result.snippet[:200]}"

    async def _call() -> str:
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL_LIGHT,
            messages=[
                {"role": "system", "content": _COMPRESS_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=200,
        )
        get_cost().add_llm(response.usage, label="compress")
        return (response.choices[0].message.content or "IRRELEVANT").strip()

    fact_text: str = await cached_llm(
        cache_key_raw, _call, ttl=CACHE_TTL_LLM, bypass=not use_cache
    )

    debug_entry = DebugCompressEntry(
        title=result.title,
        url=result.url,
        snippet=result.snippet[:120],
        kept=not fact_text.upper().startswith("IRRELEVANT"),
        result=fact_text[:200],
    )

    if fact_text.upper().startswith("IRRELEVANT"):
        logger.debug("compress.irrelevant url=%s", result.url)
        return None, debug_entry

    logger.debug("compress.kept url=%s fact=%r", result.url, fact_text[:80])
    return CompressedFact(
        source_url=result.url,
        source_title=result.title,
        fact=fact_text,
    ), debug_entry


async def compress_snippets(
    post: Post,
    results: list[SearchResult],
    *,
    use_cache: bool = True,
    debug_info: Optional[DebugInfo] = None,
) -> list[CompressedFact]:
    """
    Compress all search snippets in parallel, filtering out irrelevant ones.
    """
    logger.info("compress.start snippets=%d", len(results))
    tasks = [_compress_one(post, r, use_cache=use_cache) for r in results]
    pairs: list[tuple[Optional[CompressedFact], DebugCompressEntry]] = await asyncio.gather(*tasks)

    facts: list[CompressedFact] = []
    debug_entries: list[DebugCompressEntry] = []
    for fact, entry in pairs:
        debug_entries.append(entry)
        if fact is not None:
            facts.append(fact)

    logger.info("compress.done kept=%d/%d", len(facts), len(results))

    if debug_info is not None:
        debug_info.compress_entries = debug_entries

    return facts


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio as _asyncio
    from datetime import datetime, timezone

    post = Post(
        url="https://bsky.app/profile/pfrazee.com/post/3jxqyd7r7422h",
        handle="pfrazee.com",
        display_name="Paul Frazee",
        text="AT Protocol uses DIDs to give users control over their social identity.",
        images=[],
        created_at=datetime.now(tz=timezone.utc),
    )

    results = [
        SearchResult(
            query="AT Protocol DID",
            title="AT Protocol: Decentralized Identifiers",
            url="https://atproto.com/guides/identity",
            snippet=(
                "The AT Protocol uses W3C Decentralized Identifiers (DIDs) as the "
                "root of user identity. DIDs allow users to move between providers "
                "without losing their followers or content."
            ),
            score=0.9,
        ),
        SearchResult(
            query="AT Protocol DID",
            title="Pizza Making Guide",
            url="https://pizza.example.com/guide",
            snippet="To make great pizza, use 00 flour and let the dough rise for 24 hours.",
            score=0.1,
        ),
    ]

    async def _main() -> None:
        facts = await compress_snippets(post, results)
        print(f"Compressed to {len(facts)} relevant facts:")
        for f in facts:
            print(f"  [{f.source_title}]: {f.fact}")

        assert len(facts) == 1, f"Expected 1 fact (pizza should be filtered), got {len(facts)}"
        assert "DID" in facts[0].fact or "AT Protocol" in facts[0].fact or "identifier" in facts[0].fact.lower()
        print("\ncompress test passed.")

    _asyncio.run(_main())
