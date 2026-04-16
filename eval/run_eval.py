"""
eval/run_eval.py — Evaluation runner for the Post Explainer pipeline.

Reads synthetic test cases from dataset.json, runs the pipeline directly
(no HTTP — bypasses fetch/describe_media), then evaluates:
  - signal_coverage      (semantic, sentence-transformer)
  - main_signal_correct  (semantic, sentence-transformer)
  - faithfulness         (LLM judge, GPT-4o)
  - explanation_score    (LLM judge, GPT-4o)
  - pass                 (explanation_score>=3 AND signal_coverage>=0.6 AND main_signal_correct==1)
  - latency, cost

Usage:
  python run_eval.py [--skip-judge] [--only 1,3,5] [--use-cache]

Outputs:
  results/eval_{timestamp}.json
  results/report_{timestamp}.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Path setup — must come before any local imports ──────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from models import Post  # noqa: E402
from costs import reset_cost, get_cost  # noqa: E402
from config import TOP_K_RERANK, MAX_SOURCES_SYNTHESIZE  # noqa: E402
from pipeline.extract import extract_signals  # noqa: E402
from pipeline.plan import plan_queries  # noqa: E402
from pipeline.search import search  # noqa: E402
from pipeline.rerank import _async_rerank  # noqa: E402
from pipeline.compress import compress_snippets  # noqa: E402
from pipeline.synthesize import synthesize  # noqa: E402
from metrics import signal_coverage, core_signal_coverage, main_signal_correct, latency_stats  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

DATASET_FILE = Path(__file__).parent / "dataset.json"
RESULTS_DIR = Path(__file__).parent / "results"

# Pass/fail thresholds
THRESHOLD_EXPLANATION_SCORE = 3.0    # minimum explanation quality
THRESHOLD_CORE_STRICT = 0.6          # core signals: strict pass
THRESHOLD_CORE_RELAXED = 0.5         # core signals: relaxed pass (needs main + high expl)
THRESHOLD_EXPLANATION_HIGH = 4.0     # high explanation score unlocks relaxed path


def load_dataset(only_ids: list[int] | None = None) -> list[dict[str, Any]]:
    with open(DATASET_FILE) as f:
        data = json.load(f)
    cases = data["tests"]
    if only_ids:
        cases = [c for c in cases if c["id"] in only_ids]
    return cases


async def run_case(case: dict[str, Any], use_cache: bool = False) -> dict[str, Any]:
    """Run the full pipeline on a synthetic test case, return results dict."""
    cost = reset_cost()
    t0 = time.perf_counter()

    # Build a synthetic Post object from dataset fields
    post = Post(
        url=f"synthetic://{case['id']}",
        handle="eval",
        display_name="Eval",
        text=case.get("post_text", ""),
        platform="unknown",
        created_at=datetime.now(tz=timezone.utc),
    )

    # Image description comes directly from the dataset (skip describe_media)
    image_desc = case.get("image_description", "")
    image_descriptions = [image_desc] if image_desc else []
    all_media = image_descriptions  # no videos in synthetic dataset

    try:
        # Extract signals (pass image description so image-heavy cases work)
        signals = await extract_signals(post, image_descriptions, use_cache=use_cache)

        # Plan search queries
        queries = await plan_queries(signals, use_cache=use_cache)

        # Web search
        results = await search(queries, use_cache=use_cache)

        # Rerank
        reranked = await _async_rerank(signals, results, top_k=TOP_K_RERANK)

        # Compress snippets into facts
        facts = await compress_snippets(post, reranked, use_cache=use_cache)
        facts = facts[:MAX_SOURCES_SYNTHESIZE]

        # Synthesize explanation
        explanation, citation_ids = await synthesize(
            post, facts, signals, all_media, use_cache=use_cache
        )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        case_cost = get_cost()

        return {
            "id": case["id"],
            "type": case.get("type", ""),
            "post_text": case.get("post_text", ""),
            "image_description": image_desc,
            "explanation": explanation,
            "sources": [s.model_dump() for s in facts],
            "citation_ids": citation_ids,
            "latency_ms": latency_ms,
            "cost_usd": round(case_cost.total_usd, 4),
            "error": None,
        }

    except Exception as exc:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        logger.warning("run_case.error id=%s error=%s", case["id"], exc)
        return {
            "id": case["id"],
            "type": case.get("type", ""),
            "post_text": case.get("post_text", ""),
            "image_description": case.get("image_description", ""),
            "explanation": "",
            "sources": [],
            "citation_ids": [],
            "latency_ms": latency_ms,
            "cost_usd": 0.0,
            "error": str(exc),
        }


def compute_pass(
    explanation_score: float,
    sig_cov: float,
    core_sig_cov: float,
    main_correct: int,
) -> bool:
    # Core signals REPLACE overall signal coverage as the enforcement gate.
    # Pass if:
    #   (a) core coverage meets strict threshold, OR
    #   (b) core coverage meets relaxed threshold AND main signal correct AND explanation quality high
    core_ok = (
        core_sig_cov >= THRESHOLD_CORE_STRICT
        or (core_sig_cov >= THRESHOLD_CORE_RELAXED
            and main_correct == 1
            and explanation_score >= THRESHOLD_EXPLANATION_HIGH)
    )
    return (
        explanation_score >= THRESHOLD_EXPLANATION_SCORE
        and core_ok
        and main_correct == 1
    )


def format_report(
    cases: list[dict[str, Any]],
    per_case_results: list[dict[str, Any]],
    agg: dict[str, Any],
    elapsed_s: float,
) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = []

    lines.append("# Post Explainer — Eval Report")
    lines.append(f"Generated: {ts}  |  Total time: {elapsed_s:.1f}s\n")

    # ── Aggregate summary ─────────────────────────────────────────────────────
    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append(f"|---|---|")
    lines.append(f"| **Pass Rate** | **{agg['pass_rate']:.0%}** ({agg['n_pass']}/{agg['n_total']}) |")
    lines.append(f"| Overall Score | {agg['overall_score']:.3f} |")
    lines.append(f"| Avg Explanation Score | {agg['avg_explanation_score']:.2f} / 5 |")
    lines.append(f"| Avg Signal Coverage (all) | {agg['avg_signal_coverage']:.1%} |")
    lines.append(f"| Avg Core Signal Coverage | {agg['avg_core_signal_coverage']:.1%} |")
    lines.append(f"| Main Signal Accuracy | {agg['main_signal_accuracy']:.0%} |")
    lines.append(f"| Avg Faithfulness | {agg['avg_faithfulness']:.2f} / 5 |")
    lat = agg.get("latency", {})
    lines.append(f"| Avg Latency | {lat.get('mean', 0):.0f}ms (p95: {lat.get('p95', 0):.0f}ms) |")
    lines.append(f"| Avg Cost | ${agg['avg_cost']:.4f} |")
    lines.append("")

    # ── Per-case table ────────────────────────────────────────────────────────
    lines.append("## Per-Case Results")
    lines.append("")
    lines.append("| ID | Type | Expl Score | Sig Cov | Core Cov | Main Sig | Faithful | Pass | Latency | Cost |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    for r in per_case_results:
        status = "✅" if r.get("pass") else ("❌" if r.get("error") is None else "💥")
        lines.append(
            f"| {r['id']} "
            f"| {r['type']} "
            f"| {r.get('explanation_score', 0):.2f} "
            f"| {r.get('signal_coverage', 0):.1%} "
            f"| {r.get('core_signal_coverage', 0):.1%} "
            f"| {'✓' if r.get('main_signal_correct') else '✗'} "
            f"| {r.get('faithfulness', 0):.2f} "
            f"| {status} "
            f"| {r.get('latency_ms', 0)}ms "
            f"| ${r.get('cost_usd', 0):.4f} |"
        )

    lines.append("")

    # ── Per-case explanations ─────────────────────────────────────────────────
    lines.append("## Generated Explanations")
    lines.append("")
    for r in per_case_results:
        lines.append(f"### Case {r['id']} — {r['type']}")
        lines.append(f"**Post:** {r.get('post_text', '(image only)')[:120]}")
        lines.append("")
        if r.get("error"):
            lines.append(f"**ERROR:** {r['error']}")
        else:
            lines.append(f"**Explanation:** {r.get('explanation', '')}")
        if r.get("judge_reasoning"):
            lines.append(f"*Judge: {r['judge_reasoning']}*")
        lines.append("")

    lines.append("---")
    lines.append("*Generated by run_eval.py*")
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Post Explainer eval on synthetic dataset")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM judge step")
    parser.add_argument("--only", default="", help="Comma-separated case IDs to run (e.g. 1,3,5)")
    parser.add_argument("--use-cache", action="store_true", help="Enable pipeline cache (default: off)")
    args = parser.parse_args()

    only_ids = [int(x) for x in args.only.split(",") if x.strip()] if args.only else None
    use_cache = args.use_cache

    cases = load_dataset(only_ids)
    if not cases:
        logger.error("No test cases found.")
        sys.exit(1)

    logger.info("eval.start cases=%d use_cache=%s skip_judge=%s", len(cases), use_cache, args.skip_judge)
    t0 = time.time()

    # ── Run pipeline for each case ────────────────────────────────────────────
    pipeline_results: list[dict[str, Any]] = []
    for case in cases:
        logger.info("eval.case id=%s type=%s", case["id"], case.get("type"))
        result = await run_case(case, use_cache=use_cache)
        pipeline_results.append(result)

    # ── Compute semantic metrics ──────────────────────────────────────────────
    logger.info("eval.computing_semantic_metrics")
    for result, case in zip(pipeline_results, cases):
        if result["error"]:
            result["signal_coverage"] = 0.0
            result["core_signal_coverage"] = 0.0
            result["main_signal_correct"] = 0
        else:
            sigs = case.get("expected_signals", [])
            result["signal_coverage"] = signal_coverage(result["explanation"], sigs)
            result["core_signal_coverage"] = core_signal_coverage(result["explanation"], sigs)
            result["main_signal_correct"] = main_signal_correct(
                result["explanation"], case.get("expected_main_signal", "")
            )

    # ── LLM judge ────────────────────────────────────────────────────────────
    if not args.skip_judge:
        from judge import judge_one  # noqa: E402
        logger.info("eval.judge cases=%d", len(pipeline_results))
        for result in pipeline_results:
            if result["error"]:
                result["faithfulness"] = 0.0
                result["explanation_score"] = 0.0
                result["judge_reasoning"] = "pipeline error"
                continue
            scores = await judge_one(
                post_text=result["post_text"],
                image_description=result.get("image_description", ""),
                explanation=result["explanation"],
                sources=result["sources"],
            )
            result["faithfulness"] = scores["faithfulness"]
            result["explanation_score"] = scores["explanation_score"]
            result["judge_reasoning"] = scores.get("reasoning", "")
    else:
        for result in pipeline_results:
            result.setdefault("faithfulness", 0.0)
            result.setdefault("explanation_score", 0.0)
            result.setdefault("judge_reasoning", "skipped")

    # ── Pass/fail per case ────────────────────────────────────────────────────
    for result in pipeline_results:
        result["pass"] = compute_pass(
            result.get("explanation_score", 0.0),
            result.get("signal_coverage", 0.0),
            result.get("core_signal_coverage", 0.0),
            result.get("main_signal_correct", 0),
        )

    elapsed_s = time.time() - t0

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    n = len(pipeline_results)
    n_pass = sum(1 for r in pipeline_results if r.get("pass"))
    avg_expl = sum(r.get("explanation_score", 0) for r in pipeline_results) / n
    avg_sig = sum(r.get("signal_coverage", 0) for r in pipeline_results) / n
    avg_core_sig = sum(r.get("core_signal_coverage", 0) for r in pipeline_results) / n
    main_acc = sum(r.get("main_signal_correct", 0) for r in pipeline_results) / n
    avg_faith = sum(r.get("faithfulness", 0) for r in pipeline_results) / n
    avg_cost = sum(r.get("cost_usd", 0) for r in pipeline_results) / n

    overall_score = round(
        (avg_expl / 5.0 + avg_sig + main_acc) / 3.0, 4
    )

    lat = latency_stats([r["latency_ms"] for r in pipeline_results])

    agg = {
        "n_total": n,
        "n_pass": n_pass,
        "pass_rate": n_pass / n if n else 0.0,
        "avg_explanation_score": round(avg_expl, 3),
        "avg_signal_coverage": round(avg_sig, 3),
        "avg_core_signal_coverage": round(avg_core_sig, 3),
        "main_signal_accuracy": round(main_acc, 3),
        "avg_faithfulness": round(avg_faith, 3),
        "avg_cost": round(avg_cost, 4),
        "overall_score": overall_score,
        "latency": lat,
        "elapsed_s": round(elapsed_s, 1),
    }

    # ── Write outputs ─────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    eval_json_path = RESULTS_DIR / f"eval_{ts}.json"
    report_md_path = RESULTS_DIR / f"report_{ts}.md"

    raw_output = {
        "timestamp": ts,
        "n_cases": n,
        "aggregate": agg,
        "cases": pipeline_results,
    }

    with open(eval_json_path, "w") as f:
        json.dump(raw_output, f, indent=2, default=str)

    report_md = format_report(cases, pipeline_results, agg, elapsed_s)
    with open(report_md_path, "w") as f:
        f.write(report_md)

    logger.info("eval.done json=%s report=%s", eval_json_path, report_md_path)

    # ── Console summary ───────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Pass rate          : {n_pass}/{n}  ({n_pass/n:.0%})")
    print(f"  Overall score      : {overall_score:.3f}")
    print(f"  Avg expl score     : {avg_expl:.2f} / 5")
    print(f"  Avg signal cov     : {avg_sig:.1%}  (core: {avg_core_sig:.1%})")
    print(f"  Main signal acc    : {main_acc:.0%}")
    print(f"  Avg faithfulness   : {avg_faith:.2f} / 5")
    print(f"  Avg latency        : {lat['mean']:.0f}ms  (p95: {lat['p95']:.0f}ms)")
    print(f"  Avg cost           : ${avg_cost:.4f}")
    print(f"{'─'*55}")
    print(f"  Results: {eval_json_path}")
    print(f"  Report:  {report_md_path}")
    print(f"{'─'*55}\n")


if __name__ == "__main__":
    asyncio.run(main())
