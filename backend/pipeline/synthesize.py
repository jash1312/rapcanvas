"""
pipeline/synthesize.py — Generate a cited explanation paragraph, then lightly
verify it contains only information present in the provided sources.

Entry point: synthesize(post, facts) -> tuple[str, list[int]]
"""

from __future__ import annotations

import json
import logging
import re as _re
from typing import Any, Optional

from config import LLM_MODEL, LLM_MODEL_LIGHT, openai_client, CACHE_TTL_LLM
from cache import cached_llm
from costs import get_cost
from models import Post, CompressedFact, Signals, DebugInfo

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
Your goal is to explain the meaning of the post, not just describe its components.

CORE RULES:
- Start with one clear sentence stating what the post is about.
- Use the post (image, caption, hashtags) as the primary source of truth.
- Explain all key signals mentioned; do not ignore important hashtags or elements.
- Do not assume identities or relationships unless clearly supported by sources or the post itself; stay neutral if unsure.
- Add only the minimum context needed to understand the post; avoid general background padding.

IMAGE TEXT:
- If the image contains explicit text (e.g. a news headline, a sign, a breaking news graphic),
  use THAT text's exact language — do NOT substitute softer synonyms from sources.
  Example: if image says "SHOT BY UNKNOWN GUNMEN", say "shot by unknown gunmen" — not "hospitalized".
- Observations from the image or caption do NOT require a source citation.

CAPTION TONE:
- A minimal or cryptic caption (e.g. "ahem ahem", "well well well") signals a sarcastic or knowing
  reaction — explain what the poster is reacting TO and HOW.
- Do not treat the caption as the main topic if the image carries the real meaning.

HUMOR AND WORDPLAY:
- If the post uses wordplay or a visual joke, explain the mechanism explicitly.

HASHTAGS:
- Address every significant hashtag, even without a matching source.

For factual claims about the world, cite a source [N]. Do NOT invent facts; omit if unsure.

Write a concise paragraph (3–5 sentences). Include inline citations [N].

Return ONLY valid JSON:
{"explanation": "...", "citations": [1, 2, 3]}"""

_GROUND_CHECK_SYSTEM = """\
You are a strict fact-checker. Your only job is to remove unsupported factual claims.

Given an explanation and the sources it should be based on:
- KEEP sentences supported by the sources
- KEEP sentences that describe what is directly visible/readable in the post (caption, image text, hashtags).
- KEEP sentences that explain the caption's tone (sarcasm, irony, reaction).
- KEEP sentences that explain humor, wordplay, or visual jokes observable in the post.
- KEEP sentences that note what a hashtag likely refers to, as long as they don't assert unsourced facts.
- REMOVE sentences that assert specific world facts NOT found in the sources and NOT directly observable.
- Do NOT add, rewrite, or rephrase sentences — only keep or drop them.
- Return the filtered explanation as plain text (no JSON, no commentary).
- If all sentences are supported, return the explanation unchanged."""


async def _light_grounding_check(
    explanation: str,
    sources_block: str,
    post_text: str,
    *,
    use_cache: bool = True,
) -> str:
    """
    Fast gpt-4o-mini pass: drop any sentence not grounded in sources or the post itself.
    Returns the filtered explanation (or original if the model returns empty).
    """
    if not explanation:
        return explanation

    prompt = (
        f"Post text: {post_text}\n\n"
        f"Sources:\n{sources_block}\n\n"
        f"Explanation to check:\n{explanation}"
    )
    cache_key_raw = (
        f"ground_light_v1:{LLM_MODEL_LIGHT}:{explanation[:200]}:{sources_block[:300]}"
    )

    async def _call() -> str:
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL_LIGHT,
            messages=[
                {"role": "system", "content": _GROUND_CHECK_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=400,
        )
        get_cost().add_llm(response.usage, label="ground_check")
        logger.info(
            "ground_check.tokens in=%d out=%d",
            response.usage.prompt_tokens, response.usage.completion_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    result: str = await cached_llm(
        cache_key_raw, _call, ttl=CACHE_TTL_LLM, bypass=not use_cache
    )
    return result or explanation  # never return empty


async def synthesize(
    post: Post,
    facts: list[CompressedFact],
    signals: Optional[Signals] = None,
    image_descriptions: Optional[list[str]] = None,
    *,
    use_cache: bool = True,
    debug_info: Optional[DebugInfo] = None,
) -> tuple[str, list[int]]:
    """
    Call GPT-4o to synthesize a grounded explanation paragraph from *facts*,
    then run a light gpt-4o-mini grounding check to strip unsupported claims.
    Returns (explanation, citation_ids) where citation_ids are 1-based indices into facts.
    """
    if not facts:
        logger.warning("synthesize.no_facts — returning empty explanation")
        return "", []

    # Build numbered sources block
    sources_block = "\n".join(
        f"[{i}] {f.source_title} ({f.source_url}):\n    {f.fact}"
        for i, f in enumerate(facts, 1)
    )

    # Image/video context
    image_desc = ""
    if image_descriptions:
        image_desc = "\nImage context: " + " | ".join(image_descriptions)
    elif post.images:
        alts = [img.alt_text for img in post.images if img.alt_text]
        if alts:
            image_desc = f"\nImages: {', '.join(alts)}"

    quoted_block = ""
    if post.quoted_post:
        quoted_block = (
            f"\nQuoted post by @{post.quoted_post.handle}: "
            f"{post.quoted_post.text}"
        )

    signals_block = ""
    if signals and signals.signals:
        top = signals.texts_above(0.5)
        if top:
            signals_block = f"\nKey signals: {', '.join(top[:6])}"
        visual = [s.text for s in signals.signals if s.type == "visual" and s.importance >= 0.5]
        if visual:
            signals_block += f"\nVisual context: {', '.join(visual)}"
        if signals.intent:
            signals_block += f"\nPost intent: {signals.intent}"

    user_message = (
        f"Post by @{post.handle}:\n{post.text}"
        + image_desc
        + quoted_block
        + signals_block
        + f"\n\nSources (use ONLY these — do not add outside knowledge):\n{sources_block}"
    )

    cache_key_raw = (
        f"synthesize_v2:{LLM_MODEL}:{post.text[:200]}:"
        + ":".join(f"{f.source_url}:{f.fact[:100]}" for f in facts)
    )

    async def _call() -> dict[str, Any]:
        logger.info("synthesize.llm_call model=%s facts=%d", LLM_MODEL, len(facts))
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        get_cost().add_llm(response.usage, label="synthesize")
        logger.info(
            "synthesize.tokens in=%d out=%d",
            response.usage.prompt_tokens, response.usage.completion_tokens,
        )
        raw = response.choices[0].message.content or "{}"
        return json.loads(raw)

    if debug_info is not None:
        debug_info.synthesize_prompt_preview = user_message[:400]
        debug_info.synthesize_sources_count = len(facts)

    result: dict[str, Any] = await cached_llm(
        cache_key_raw, _call, ttl=CACHE_TTL_LLM, bypass=not use_cache
    )

    explanation: str = result.get("explanation", "").strip()

    # ── Light grounding check ─────────────────────────────────────────────────
    if explanation:
        before = explanation
        explanation = await _light_grounding_check(
            explanation, sources_block, post.text, use_cache=use_cache
        )
        if explanation != before:
            logger.info("ground_check.modified before=%d chars after=%d chars",
                        len(before), len(explanation))

    # Collect citation IDs: top-level list + inline [N] markers
    raw_citations: list[int] = [
        int(c) for c in result.get("citations", [])
        if str(c).lstrip("-").isdigit() and 1 <= int(c) <= len(facts)
    ]
    inline_ids = [int(m) for m in _re.findall(r"\[(\d+)\]", explanation)
                  if 1 <= int(m) <= len(facts)]
    citation_ids = sorted(set(raw_citations + inline_ids))

    logger.info("synthesize.done explanation_chars=%d citations=%s",
                len(explanation), citation_ids)
    return explanation, citation_ids
