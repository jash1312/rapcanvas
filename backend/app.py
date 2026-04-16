"""
app.py — FastAPI entry point for the Bluesky Post Explainer.

Pipeline: fetch → image → extract → plan → search → rerank → compress → synthesize → ground

Endpoints:
  POST /explain  -> ExplainResponse
  GET  /health   -> {"status": "ok"}
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Generator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import ExplainRequest, ExplainResponse, DebugInfo, RequestCostInfo
from cache import cache
from pipeline.fetch import fetch_post, PostNotFoundError
from pipeline.image import describe_media
from pipeline.extract import extract_signals
from pipeline.plan import plan_queries
from pipeline.search import search
from pipeline.rerank import _async_rerank
from pipeline.compress import compress_snippets
from pipeline.synthesize import synthesize
from config import TOP_K_RERANK, MAX_SOURCES_SYNTHESIZE
from costs import reset_cost

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Bluesky Post Explainer",
    description="AI-powered context explanations for Bluesky posts.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@contextmanager
def timer(stage: str, timings: dict[str, int]) -> Generator[None, None, None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        timings[stage] = elapsed_ms
        logger.info("stage.%s elapsed_ms=%d", stage, elapsed_ms)


@app.post("/explain", response_model=ExplainResponse)
async def explain(req: ExplainRequest) -> ExplainResponse:
    """
    Full pipeline:
      fetch → image_describe → extract_signals → plan_queries
      → search → rerank → compress → synthesize → ground
    """
    logger.info("explain.start url=%s use_cache=%s debug=%s", req.url, req.use_cache, req.debug)
    timings: dict[str, int] = {}
    cache.reset_hits()
    cost = reset_cost()

    debug_info: DebugInfo | None = DebugInfo() if req.debug else None
    uc = req.use_cache

    # ── Fetch ──────────────────────────────────────────────────────────────────
    try:
        with timer("fetch", timings):
            post = await fetch_post(req.url)
    except PostNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        if "timeout" in str(exc).lower() or "Timeout" in type(exc).__name__:
            raise HTTPException(status_code=503, detail="The platform API timed out. Please try again.")
        raise

    # ── Image descriptions first, then signal extraction ──────────────────────
    # describe_media MUST complete before extract_signals: for image-dominant
    # posts (e.g. "ahem ahem" + breaking news image) the caption alone gives
    # no useful signal — the image description drives query planning.
    import asyncio as _asyncio
    t0 = time.perf_counter()
    image_descriptions, video_descriptions = await describe_media(post, use_cache=uc)
    timings["image"] = int((time.perf_counter() - t0) * 1000)

    t1 = time.perf_counter()
    signals = await extract_signals(post, image_descriptions, use_cache=uc)
    timings["extract"] = int((time.perf_counter() - t1) * 1000)

    logger.info(
        "stage.image elapsed_ms=%d stage.extract elapsed_ms=%d",
        timings["image"], timings["extract"],
    )

    all_media = video_descriptions + image_descriptions

    if debug_info is not None:
        debug_info.image_descriptions = image_descriptions
        debug_info.video_descriptions = video_descriptions
        debug_info.signals = signals

    # ── Query planning ─────────────────────────────────────────────────────────
    with timer("plan", timings):
        queries = await plan_queries(signals, use_cache=uc, debug_info=debug_info)

    # ── Web search ─────────────────────────────────────────────────────────────
    with timer("search", timings):
        results = await search(queries, use_cache=uc, debug_info=debug_info)

    # ── Rerank ─────────────────────────────────────────────────────────────────
    with timer("rerank", timings):
        reranked = await _async_rerank(signals, results, top_k=TOP_K_RERANK, debug_info=debug_info)

    # ── Compress ───────────────────────────────────────────────────────────────
    with timer("compress", timings):
        facts = await compress_snippets(post, reranked, use_cache=uc, debug_info=debug_info)

    # ── Cap sources before synthesize (fewer tokens = faster + cheaper) ────────
    facts = facts[:MAX_SOURCES_SYNTHESIZE]

    # ── Synthesize ─────────────────────────────────────────────────────────────
    with timer("synthesize", timings):
        explanation, citation_ids = await synthesize(
            post, facts, signals, all_media,
            use_cache=uc, debug_info=debug_info,
        )

    cache_hits = cache.pop_hits()

    logger.info(
        "explain.done url=%s citations=%d sources=%d cache_hits=%d total_ms=%d",
        req.url, len(citation_ids), len(facts), cache_hits, sum(timings.values()),
    )
    logger.info(cost.summary())

    cost_info = RequestCostInfo(
        total_usd=round(cost.total_usd, 4),
        llm_cost_usd=round(cost.llm_cost_usd, 4),
        tavily_cost_usd=round(cost.tavily_cost_usd, 4),
        input_tokens=cost.input_tokens,
        output_tokens=cost.output_tokens,
        tavily_calls=cost.tavily_calls,
    )

    return ExplainResponse(
        post=post,
        explanation=explanation,
        citation_ids=citation_ids,
        sources=facts,
        queries_used=queries,
        signals=signals,
        timing_ms=timings,
        cache_hits=cache_hits,
        cost=cost_info,
        debug_info=debug_info,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
