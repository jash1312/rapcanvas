"""
pipeline/plan.py — Generate and rank web-search queries from weighted signals.

Flow:
  1. Filter signals above importance threshold (> 0.3)
  2. Ask LLM for 6–8 diverse queries tagged with priority
  3. Score each query by summing importance of signals it references
  4. Keep top 3–5 by score

Entry point: plan_queries(signals: Signals) -> list[str]
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from config import LLM_MODEL, openai_client, CACHE_TTL_LLM
from cache import cached_llm
from costs import get_cost
from models import Signals, DebugInfo, DebugQueryItem

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are planning web searches to explain a social media post to someone unfamiliar with its context.

Generate EXACTLY 3 search queries. For each query:
- Assign a query type: DEFINITION | ORIGIN | CONTEXT | GENERALIZED
- Assign a priority: high (covers primary signals) | medium (secondary context)

Generate ONLY queries that directly help explain the post.

AVOID:
- general history or broad background topics
- unrelated expansions of a signal
- queries that explain things not visible in the post

PREFER:
- specific concepts, people, or symbols directly visible in the post
- explanation-focused queries ("what is X", "why does X matter", "X meaning context")
- queries a curious reader would ask after seeing this exact post

STRICT RULES:
- Focus on high-importance signals only
- Each query must cover a different angle — no overlapping intent
- Do NOT assume specific events unless explicitly mentioned in the signals

Return ONLY valid JSON:
{
  "queries": [
    {"type": "DEFINITION|ORIGIN|CONTEXT|GENERALIZED", "query": "...", "priority": "high|medium"}
  ]
}"""


def _score_query(query: str, signals: Signals) -> float:
    """Sum importance of signals whose text appears in the query (case-insensitive)."""
    q_lower = query.lower()
    return sum(s.importance for s in signals.signals if s.text.lower() in q_lower)


async def plan_queries(
    signals: Signals,
    *,
    use_cache: bool = True,
    debug_info: Optional[DebugInfo] = None,
) -> list[str]:
    """Generate and rank 3-5 search queries from the extracted signals."""

    # Only surface signals above the noise floor for the LLM
    relevant = signals.above(0.3)
    if not relevant:
        # Absolute fallback — use whatever we have
        relevant = signals.signals[:5]

    signals_block = "\n".join(
        f"- {s.text} ({s.importance:.2f}) [{s.type}]"
        for s in relevant
    )

    user_message = (
        f"Top signals (importance > 0.3):\n{signals_block}\n\n"
        f"Intent: {signals.intent or '(unknown)'}"
    )

    cache_key_raw = (
        f"plan_v4:{LLM_MODEL}:"
        + ":".join(f"{s.text}:{s.importance:.2f}" for s in relevant[:6])
        + f":{signals.intent}"
    )

    async def _call_llm() -> dict[str, Any]:
        logger.info("plan.llm_call model=%s signals=%d", LLM_MODEL, len(relevant))
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        get_cost().add_llm(response.usage, label="plan")
        logger.info("plan.tokens in=%d out=%d", response.usage.prompt_tokens, response.usage.completion_tokens)
        raw = response.choices[0].message.content or "{}"
        return json.loads(raw)

    result: dict[str, Any] = await cached_llm(
        cache_key_raw, _call_llm, ttl=CACHE_TTL_LLM, bypass=not use_cache
    )

    raw_items: list[dict[str, Any]] = result.get("queries", [])

    # Score and rank: sum signal importances for signals referenced in the query
    scored: list[tuple[float, dict[str, Any]]] = []
    for item in raw_items:
        q = item.get("query", "").strip()
        if not q:
            continue
        sc = _score_query(q, signals)
        # Boost high-priority queries slightly so ties break toward them
        if item.get("priority") == "high":
            sc += 0.01
        scored.append((sc, item))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Keep top 3 max
    top = [item for _, item in scored[:3]] or raw_items[:3]

    # Enforce minimum of 2
    if len(top) < 2 and raw_items:
        top = raw_items[:3]

    queries: list[str] = [item["query"].strip() for item in top if item.get("query", "").strip()]

    if not queries:
        fallback_text = " ".join(signals.texts_above(0.5)[:3]) or "social media post context"
        queries = [f"{fallback_text} explained", f"{fallback_text} background"]
        logger.warning("plan.fallback queries=%s", queries)

    logger.info(
        "plan.done queries=%d (from %d generated) scores=%s",
        len(queries), len(raw_items),
        [round(sc, 2) for sc, _ in scored[:len(queries)]],
    )

    # ── Debug ──────────────────────────────────────────────────────────────────
    if debug_info is not None:
        debug_info.plan_prompt_preview = user_message
        debug_info.plan_queries_typed = [
            DebugQueryItem(
                type=item.get("type", "?"),
                query=item.get("query", ""),
                priority=item.get("priority", ""),
                score=round(sc, 3),
            )
            for sc, item in scored[:len(queries)]
            if item.get("query")
        ]

    return queries


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio
    from models import Signal

    signals = Signals(
        signals=[
            Signal(text="Donald Trump", type="entity", importance=0.95),
            Signal(text="protest banner", type="visual", importance=0.90),
            Signal(text="Epstein", type="entity", importance=0.60),
            Signal(text="Iran", type="hashtag", importance=0.30),
        ],
        intent="political criticism",
    )

    async def _main() -> None:
        queries = await plan_queries(signals)
        print(f"Generated {len(queries)} queries:")
        for i, q in enumerate(queries, 1):
            print(f"  {i}. {q}")
        assert 1 <= len(queries) <= 3
        print("\nplan test passed.")

    asyncio.run(_main())
