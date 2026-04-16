"""
eval/judge.py — LLM-as-judge scoring using GPT-4o.

Scores each explanation on two dimensions (1–5):
  - faithfulness:      are claims backed by cited sources?
  - explanation_score: average of meaning + context + clarity

N_TRIALS = 1 (single call per case to keep eval cost low).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import LLM_MODEL, openai_client  # noqa: E402

logger = logging.getLogger(__name__)

N_TRIALS = 1

_JUDGE_SYSTEM = """\
You are an expert evaluator of AI-generated explanations for social media posts.
Score the explanation on the following dimensions, each from 1 (worst) to 5 (best):

1. faithfulness   — Are all factual claims backed by the provided sources? No hallucinations?
2. meaning        — Does the explanation correctly interpret what the post is about?
3. context        — Does it add useful background knowledge beyond the post text/image itself?
4. clarity        — Is it easy to understand for a general audience?

Scoring guide:
  5 = excellent, no issues
  4 = good with minor issues
  3 = acceptable but noticeable flaws
  2 = significant problems
  1 = fails entirely

Return ONLY valid JSON:
{"faithfulness": N, "meaning": N, "context": N, "clarity": N, "reasoning": "one sentence"}"""


async def judge_one(
    post_text: str,
    explanation: str,
    sources: list[dict[str, Any]],
    image_description: str = "",
) -> dict[str, float]:
    """
    Run a single judge call and return faithfulness + explanation_score.

    explanation_score = mean(meaning, context, clarity).
    image_description is included so the judge understands image-heavy posts
    where the caption alone (e.g. "lol") gives no context.
    """
    sources_text = "\n".join(
        f"[{i+1}] {s.get('source_title', '')}: {s.get('fact', '')}"
        for i, s in enumerate(sources)
    )

    post_block = f"CAPTION: {post_text}" if post_text.strip() else "(no caption)"
    if image_description:
        post_block += f"\nIMAGE: {image_description}"

    user_message = (
        f"POST:\n{post_block}\n\n"
        f"SOURCES USED:\n{sources_text or '(none)'}\n\n"
        f"GENERATED EXPLANATION:\n{explanation}"
    )

    try:
        response = await openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        scores = json.loads(raw)

        faithfulness = float(scores.get("faithfulness", 0))
        meaning = float(scores.get("meaning", 0))
        context_ = float(scores.get("context", 0))
        clarity = float(scores.get("clarity", 0))
        explanation_score = round((meaning + context_ + clarity) / 3, 3)

        logger.info(
            "judge.done faithfulness=%.2f meaning=%.2f context=%.2f clarity=%.2f → explanation_score=%.2f",
            faithfulness, meaning, context_, clarity, explanation_score,
        )
        return {
            "faithfulness": faithfulness,
            "explanation_score": explanation_score,
            "reasoning": scores.get("reasoning", ""),
        }

    except Exception as exc:
        logger.warning("judge.failed error=%s", exc)
        return {"faithfulness": 0.0, "explanation_score": 0.0, "reasoning": "error"}


if __name__ == "__main__":
    import asyncio

    async def _main() -> None:
        sample_sources = [
            {"source_title": "AT Protocol", "fact": "AT Protocol uses W3C DIDs for identity."},
            {"source_title": "Bluesky", "fact": "Bluesky is built on AT Protocol."},
        ]
        scores = await judge_one(
            post_text="Building a decentralized social graph on AT Protocol",
            image_description="",
            explanation="This post discusses AT Protocol [1], a decentralized social networking protocol that uses DIDs for identity. Bluesky is built on top of it [2].",
            sources=sample_sources,
        )
        print("Judge scores:")
        for k, v in scores.items():
            print(f"  {k}: {v}")

    asyncio.run(_main())
