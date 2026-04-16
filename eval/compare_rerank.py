"""
eval/compare_rerank.py — Ablation study: pipeline with vs. without rerank step.

For each post in posts.jsonl, runs the pipeline twice:
  Mode A: skip rerank (pass Tavily results directly to compress)
  Mode B: with rerank

Compares faithfulness scores from LLM judge.
Outputs a markdown table to stdout and results/rerank_ablation_{timestamp}.md.

Usage:
  python compare_rerank.py [--only post_001,post_002]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import LLM_MODEL, openai_client  # noqa: E402
from judge import judge_one  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)

API_BASE = "http://localhost:8000"
POSTS_FILE = Path(__file__).parent / "posts.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


def load_posts(only_ids: list[str] | None = None) -> list[dict[str, Any]]:
    posts = []
    with open(POSTS_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if only_ids and entry["id"] not in only_ids:
                continue
            posts.append(entry)
    return posts


async def run_pipeline_no_rerank(
    post_url: str,
) -> dict[str, Any] | None:
    """
    Run the pipeline bypassing the rerank step by calling backend modules directly.
    """
    try:
        # Import here so the eval script can run standalone
        from pipeline.fetch import fetch_post
        from pipeline.plan import plan_queries
        from pipeline.search import search
        from pipeline.compress import compress_snippets
        from pipeline.synthesize import synthesize
        from pipeline.ground import check_groundedness
        from cache import cache

        cache.reset_hits()
        post = await fetch_post(post_url)
        queries = await plan_queries(post)
        results = await search(queries)
        # SKIP rerank — pass all results directly
        facts = await compress_snippets(post, results)
        bullets = await synthesize(post, facts)
        bullets = await check_groundedness(bullets, facts)

        return {
            "post": post.model_dump(mode="json"),
            "bullets": [b.model_dump() for b in bullets],
            "sources": [f.model_dump() for f in facts],
            "queries_used": queries,
            "cache_hits": cache.pop_hits(),
        }
    except Exception as exc:
        logger.warning("no_rerank.error url=%s: %s", post_url, exc)
        return None


async def run_pipeline_with_rerank(
    client: httpx.AsyncClient, post_url: str
) -> dict[str, Any] | None:
    """Use the regular /explain endpoint (which includes rerank)."""
    try:
        resp = await client.post(
            f"{API_BASE}/explain",
            json={"url": post_url},
            timeout=120.0,
        )
        if resp.status_code == 200:
            return resp.json()
        logger.warning("with_rerank.error url=%s status=%d", post_url, resp.status_code)
        return None
    except Exception as exc:
        logger.warning("with_rerank.exception url=%s: %s", post_url, exc)
        return None


def build_markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Post ID | Category | Without Rerank (faithfulness) | With Rerank (faithfulness) | Delta |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        post_id = row["id"]
        category = row["category"]
        no_r = row.get("no_rerank_faithfulness")
        with_r = row.get("with_rerank_faithfulness")

        def fmt(v: float | None) -> str:
            return f"{v:.2f}" if v is not None else "N/A"

        delta = ""
        if no_r is not None and with_r is not None:
            d = with_r - no_r
            delta = f"{d:+.2f}"

        lines.append(f"| {post_id} | {category} | {fmt(no_r)} | {fmt(with_r)} | {delta} |")
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="Comma-separated post IDs", default="")
    args = parser.parse_args()

    only_ids = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    posts = load_posts(only_ids)

    if not posts:
        logger.error("No posts to evaluate.")
        sys.exit(1)

    logger.info("ablation.start posts=%d", len(posts))
    rows: list[dict[str, Any]] = []

    async with httpx.AsyncClient() as client:
        for post_meta in posts:
            pid = post_meta["id"]
            url = post_meta["url"]
            ref_facts = post_meta.get("reference_facts", [])

            logger.info("ablation.post id=%s", pid)

            # Run both modes
            no_rerank_result, with_rerank_result = await asyncio.gather(
                run_pipeline_no_rerank(url),
                run_pipeline_with_rerank(client, url),
            )

            row: dict[str, Any] = {
                "id": pid,
                "category": post_meta.get("category", ""),
            }

            # Judge no-rerank
            if no_rerank_result:
                scores_a = await judge_one(
                    no_rerank_result.get("post", {}).get("text", ""),
                    no_rerank_result.get("bullets", []),
                    no_rerank_result.get("sources", []),
                    ref_facts,
                )
                row["no_rerank_faithfulness"] = scores_a.get("faithfulness_mean")
            else:
                row["no_rerank_faithfulness"] = None

            # Judge with-rerank
            if with_rerank_result:
                scores_b = await judge_one(
                    with_rerank_result.get("post", {}).get("text", ""),
                    with_rerank_result.get("bullets", []),
                    with_rerank_result.get("sources", []),
                    ref_facts,
                )
                row["with_rerank_faithfulness"] = scores_b.get("faithfulness_mean")
            else:
                row["with_rerank_faithfulness"] = None

            rows.append(row)

    # Print table
    table = build_markdown_table(rows)
    print("\n## Rerank Ablation Study — Faithfulness Comparison\n")
    print(table)

    # Compute average delta
    deltas = [
        r["with_rerank_faithfulness"] - r["no_rerank_faithfulness"]
        for r in rows
        if r.get("no_rerank_faithfulness") is not None
        and r.get("with_rerank_faithfulness") is not None
    ]
    if deltas:
        avg_delta = sum(deltas) / len(deltas)
        print(f"\n**Average faithfulness delta (rerank - no_rerank): {avg_delta:+.2f}**")

    # Write to file
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"rerank_ablation_{ts}.md"
    report = f"# Rerank Ablation Study\nGenerated: {datetime.now()}\n\n{table}\n"
    if deltas:
        report += f"\n**Average delta: {sum(deltas)/len(deltas):+.2f}**\n"
    out_path.write_text(report)
    logger.info("ablation.done output=%s", out_path)


if __name__ == "__main__":
    asyncio.run(main())
