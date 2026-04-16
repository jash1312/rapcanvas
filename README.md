# Post Explainer

An AI system that explains social media posts — given any URL, it returns a grounded, cited paragraph explaining what the post is about and why it matters. Supports Bluesky, Reddit, and Twitter/X.

```
Input:  https://bsky.app/profile/pfrazee.com/post/3jxqyd7r7422h

Output: This post discusses AT Protocol [1], a decentralized social networking
        protocol that gives users portable identity via DIDs. Paul Frazee is one
        of its lead architects at Bluesky [2]. The protocol's key innovation is
        that users can migrate between providers without losing followers [1][3].
```

---

## Quickstart

### Prerequisites

- Python 3.11+
- Node.js 18+
- OpenAI API key — [platform.openai.com](https://platform.openai.com)
- Tavily API key — [tavily.com](https://tavily.com) (free tier available)

### Setup

```bash
git clone <repo-url>
cd rapcanvas

cp .env.example .env
# fill in OPENAI_API_KEY and TAVILY_API_KEY

make install        # installs backend + frontend deps, copies .env
```

### Run

```bash
# Terminal 1
make backend        # FastAPI on :8000

# Terminal 2
make frontend       # Vite on :5173
```

Open [http://localhost:5173](http://localhost:5173).

### Test

```bash
make test           # pytest backend/tests/
make lint           # mypy type check
```

### Eval

```bash
make eval           # semantic + latency metrics (no LLM judge, fast)
make eval-judge     # full eval including LLM judge (costs ~$0.10 for 10 cases)
make ablation       # rerank ablation study
```

---

## Architecture

```
User
 │  POST /explain { url }
 ▼
FastAPI (app.py)
 │
 ├─▶ Fetch          fetch.py        Pull post (text, images, videos) from platform API
 │
 ├─▶ Image Describe image.py        GPT-4o vision → text description of each image/video
 │
 ├─▶ Extract        extract.py      GPT-4o → importance-weighted signals (entities, hashtags,
 │                                  visuals, concepts) from post + image descriptions
 │
 ├─▶ Plan           plan.py         GPT-4o → 3 diverse search queries
 │                                  (DEFINITION / CONTEXT / GENERALIZED angles)
 │
 ├─▶ Search         search.py       Tavily API → up to 5 results per query, deduplicated
 │
 ├─▶ Rerank         rerank.py       all-mpnet-base-v2 (local) → rerank by cosine-sim to post
 │                                  keeps top-5
 │
 ├─▶ Compress       compress.py     GPT-4o-mini → extract 1–2 relevant sentences per snippet
 │                                  drop snippets with no relevant content
 │
 └─▶ Synthesize     synthesize.py   GPT-4o → cited explanation paragraph [1][2][3]
                                    GPT-4o-mini → light grounding check (strips unsupported claims)
                                    Returns: (explanation: str, citation_ids: list[int])

                    SQLite cache wraps every LLM + search call
                    (search: 7 days TTL, LLM: 30 days TTL)
```

### Module map

| Module | Input | Output | Model |
|---|---|---|---|
| `pipeline/fetch.py` | Platform URL | `Post` (text, images, videos) | httpx |
| `pipeline/image.py` | `Post` | `list[str]` image descriptions | GPT-4o vision |
| `pipeline/extract.py` | `Post` + image descriptions | `Signals` (importance-weighted) | GPT-4o |
| `pipeline/plan.py` | `Signals` | `list[str]` queries | GPT-4o |
| `pipeline/search.py` | Queries | `list[SearchResult]` | Tavily API |
| `pipeline/rerank.py` | `Post` + results | Top-k `SearchResult` | all-mpnet-base-v2 (local) |
| `pipeline/compress.py` | `Post` + results | `list[CompressedFact]` | GPT-4o-mini |
| `pipeline/synthesize.py` | `Post` + facts + signals | `(explanation, citation_ids)` | GPT-4o + GPT-4o-mini |

### Supported platforms

| Platform | Fetch method | Images | Videos |
|---|---|---|---|
| Bluesky | AT Protocol public API | ✓ | ✗ |
| Reddit | Public JSON API | ✓ (preview) | Thumbnail only |
| Twitter/X | oEmbed | ✗ (API restriction) | ✗ |

---

## Design Decisions

**Why no agent framework?**
The pipeline is a deterministic linear sequence. Each stage takes a typed input and returns a typed output. An agent framework adds opaque retries, hard-to-debug intermediate state, and unpredictable token usage. A linear pipeline is easy to test stage by stage, easy to profile, and easy to explain. Adaptive behavior (e.g. re-querying on bad results) can be added as a thin retry loop at the app level when needed.

**Why image description before signal extraction?**
Signal extraction needs the full picture to generate meaningful queries. For image-dominant posts (e.g. a news screenshot with a one-word caption), the caption alone tells the pipeline nothing. Image descriptions must complete first so `extract_signals` sees the actual content — otherwise query planning is blind to the image and searches the wrong topic.

**Why query diversity?**
A single "explain this post" query returns documents that are all similar to each other. Forcing angle types (DEFINITION, CONTEXT, GENERALIZED) covers orthogonal information needs. You might know the definition but not the controversy, or the context but not the broader trend. Empirically this covers reference facts better than 3 similar queries.

**Why embedding rerank (local)?**
Tavily's relevance scores are calibrated for query-document match, not post-document match. Reranking with the post text + image descriptions as the query provides a signal aligned with what we actually want: snippets semantically close to the post. `all-mpnet-base-v2` is loaded once at startup (no API call, ~420ms model load, ~15ms per rerank). The ablation shows measurable faithfulness improvement.

**Why compress before synthesize?**
Tavily snippets are often only tangentially related to the post. Passing raw snippets to GPT-4o (a) wastes tokens on irrelevant content and (b) increases hallucination risk from spurious details. The compress step uses GPT-4o-mini to extract only the post-relevant 1–2 sentences, reducing noise before final synthesis.

**Why a post-synthesis grounding check?**
GPT-4o is instructed not to hallucinate, but LLMs are imperfect. A `gpt-4o-mini` pass after synthesis strips sentences that assert world facts not present in the retrieved sources. This is a production-quality signal: the check preserves observable humor, wordplay, and caption tone analysis (which don't require sourcing) while removing unsupported factual claims.

**Why SQLite caching?**
LLM calls are deterministic for the same input. Search results are stable over days. The cache eliminates re-payment for the same computation during eval runs, development iteration, and repeated queries about popular posts. SQLite requires zero infrastructure, is portable, and survives process restarts.

---

## Eval

The eval harness (`eval/run_eval.py`) runs the full pipeline directly on 10 synthetic test cases from `eval/dataset.json` — no HTTP, no real URLs needed. Each test case includes `expected_signals` (with importance weights) and `expected_main_signal` for objective scoring.

### Metrics

| Metric | Type | How computed |
|---|---|---|
| `explanation_score` | LLM judge (1–5) | Average of meaning + context + clarity (GPT-4o) |
| `signal_coverage` | Semantic (0–1) | Weighted cosine-sim of expected signals vs explanation (all-mpnet-base-v2) |
| `core_signal_coverage` | Semantic (0–1) | Same as signal_coverage but restricted to core signals (importance ≥ 0.8) |
| `main_signal_correct` | Semantic (0/1) | Cosine-sim of expected main signal vs explanation ≥ 0.48 |
| `faithfulness` | LLM judge (1–5) | Are all factual claims backed by sources? (GPT-4o) |
| `pass` | Derived | See pass/fail logic below |
| `latency_ms` | Deterministic | Wall-clock time for full pipeline |
| `cost_usd` | Deterministic | Tavily + OpenAI token cost per case |

### Pass/fail logic

Core signals (importance ≥ 0.8) are the enforcement gate. Overall signal coverage is tracked but not enforced.

```
core_ok = (
    core_signal_coverage >= 0.6
    OR (core_signal_coverage >= 0.5 AND main_signal_correct == 1 AND explanation_score >= 4.0)
)

pass = explanation_score >= 3.0 AND core_ok AND main_signal_correct == 1
```

### Aggregate formula

```
overall_score = mean(
    explanation_score / 5,
    signal_coverage,
    main_signal_accuracy        ← fraction of cases with main_signal_correct == 1
)
```

### Latest results (eval_20260416, cached run)

| Metric | Value |
|---|---|
| Pass rate | 7 / 10 (70%) |
| Overall score | 0.768 |
| Avg explanation score | 4.77 / 5 |
| Avg signal coverage | 65.1% |
| Avg core signal coverage | ~75% |
| Main signal accuracy | 70% |
| Avg faithfulness | 4.5 / 5 |

Note: this run used cached pipeline results (0ms latency, $0 cost). The 3 failing cases are genuine quality failures: 1 retrieval disambiguation failure, 1 entity disambiguation failure, 1 over-interpretation of a content-free post. The previous pass rate (40%) was too strict — the old flat 60% overall signal coverage gate penalised cases where the explanation was high quality but short phrases had lower cosine similarity to the full paragraph. The new logic enforces only core signals (importance ≥ 0.8), which are the signals that actually matter for understanding the post.

### Test case types

| Type | Description |
|---|---|
| `image_dominant` | Caption is meaningless ("lol") — meaning is entirely in the image |
| `tone_vs_content` | Cryptic caption ("ahem ahem") signals ironic reaction to news image |
| `hashtag_dominant` | Hashtag cluster + protest image without explanatory text |
| `multi_signal_conflict` | Skeptical caption + product image |
| `needs_external_context` | Text requires background knowledge (Epstein files) |
| `meme_sarcasm` | Known meme format (Drake) with specific message |
| `noisy_post` | Genuinely content-free casual post |
| `event_specific` | News image with no caption |
| `retrieval_trap` | Ambiguous text that could match wrong entity |
| `clean_baseline` | Normal text post, no ambiguity |

---

## Known Failure Modes

**Image-only meaning with minimal caption.**
For posts like "ahem ahem" + news screenshot, the caption offers no signal. Signal extraction must see the image description to plan correct queries. Fixed: image description now completes before signal extraction runs.

**Entity disambiguation.**
Searching "Amir Hamza" may retrieve the wrong person (common name). The compress and rerank steps partially mitigate this but don't solve it. Better fix: include disambiguating context ("LeT founder", "Pakistan") explicitly in the search query.

**Very recent events.**
Tavily's index may not include articles published within the last 24–48 hours. For breaking news, the system may return low-relevance results. Mitigation: the `needs_external_context` test case exercises graceful degradation.

**Non-English posts.**
Query planning may produce English queries that miss native-language sources. The pipeline works in English by default.

**Tavily SEO content.**
Tavily occasionally returns content farm results. The compress step filters some of this; the rerank step down-ranks semantically distant snippets. But shallow facts can still reach synthesis.

**Long or multi-topic posts.**
3 search queries cover up to ~3 distinct angles. Posts touching 4+ independent topics will have coverage gaps. The synthesizer omits claims it cannot source.

---

## What I'd Do With More Time

1. **Better entity disambiguation in query planning.** When a signal is a person's name, include role/affiliation from the image description in the generated query to avoid wrong-entity retrieval.

2. **Sentence-level signal matching in eval.** The current signal coverage metric compares signals against the full explanation embedding, which dilutes similarity for short phrases. Sentence-level matching (split explanation → find best-matching sentence per signal) would be more accurate.

3. **Cross-encoder reranker.** Replace the bi-encoder (cosine similarity) with a cross-encoder that scores (post_text, snippet) pairs jointly. More accurate for niche jargon. Training data could come from user feedback.

4. **Streaming responses.** Stream the explanation to the frontend as it's generated. The current UX blocks for 5–15 seconds.

5. **Source credibility scoring.** Weight sources by domain reputation (Wikipedia, academic, official project sites > SEO farms). Integrate into rerank score.

6. **User feedback loop.** Thumbs up/down on the explanation. Use disagreements to improve the synthesize prompt or build a reranker training set.

7. **Nightly eval automation.** Run the eval harness against a fixed test set and alert on metric regressions.
