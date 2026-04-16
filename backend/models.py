"""
Pydantic data models shared across the entire backend.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class Image(BaseModel):
    url: str
    alt_text: Optional[str] = None


class VideoAsset(BaseModel):
    url: str                              # video page / direct URL
    thumbnail_url: Optional[str] = None  # frame to describe via vision
    duration_seconds: Optional[int] = None
    alt_text: str = ""


class Post(BaseModel):
    url: str
    handle: str
    display_name: Optional[str] = None
    text: str
    images: list[Image] = Field(default_factory=list)
    videos: list[VideoAsset] = Field(default_factory=list)
    platform: str = "bluesky"            # bluesky | reddit | twitter | instagram
    media_note: str = ""                 # shown when platform doesn't expose media
    quoted_post: Optional["Post"] = None
    created_at: datetime


# Allow self-referential model
Post.model_rebuild()


class SearchResult(BaseModel):
    query: str
    title: str
    url: str
    snippet: str
    score: Optional[float] = None        # Tavily relevance score
    rerank_score: Optional[float] = None  # Added after embedding rerank


class CompressedFact(BaseModel):
    source_url: str
    source_title: str
    fact: str  # 1-2 sentence distilled claim


class Bullet(BaseModel):
    text: str
    source_ids: list[int]                # 1-based indices into sources list
    grounded: bool = False
    grounding_confidence: float = 0.0
    relevant: bool = True                # False → dropped after ground check
    over_specific: bool = False          # True → more specific than post justifies


# ── Signals model (importance-weighted ranked list) ───────────────────────────

class Signal(BaseModel):
    text: str
    type: str          # "entity" | "visual" | "hashtag" | "concept" | ...
    importance: float  # 0.0 – 1.0

    def __str__(self) -> str:
        return f"{self.text} ({self.importance:.2f})"


class Signals(BaseModel):
    signals: list[Signal] = Field(default_factory=list)
    intent: str = ""

    # ── Convenience filters ───────────────────────────────────────────────────
    def above(self, threshold: float) -> list[Signal]:
        return [s for s in self.signals if s.importance >= threshold]

    def texts_above(self, threshold: float) -> list[str]:
        return [s.text for s in self.signals if s.importance >= threshold]


# ── Debug models ──────────────────────────────────────────────────────────────

class DebugQueryItem(BaseModel):
    type: str          # query angle (DEFINITION, CONTEXT, …)
    query: str
    priority: str = "" # high / medium from LLM
    score: float = 0.0 # computed signal-importance score


class DebugSearchEntry(BaseModel):
    query: str
    title: str
    url: str
    snippet: str          # first 150 chars
    score: Optional[float] = None
    rerank_score: Optional[float] = None


class DebugCompressEntry(BaseModel):
    title: str
    url: str
    snippet: str          # first 120 chars
    kept: bool
    result: str           # fact text or "IRRELEVANT"


class DebugGroundEntry(BaseModel):
    bullet: str           # first 100 chars
    supported: bool
    relevant: bool
    over_specific: bool
    confidence: float
    reason: str


class DebugInfo(BaseModel):
    image_descriptions: list[str] = Field(default_factory=list)
    video_descriptions: list[str] = Field(default_factory=list)
    signals: Optional[Signals] = None
    plan_prompt_preview: str = ""
    plan_queries_typed: list[DebugQueryItem] = Field(default_factory=list)
    search_before_rerank: list[DebugSearchEntry] = Field(default_factory=list)
    search_after_rerank: list[DebugSearchEntry] = Field(default_factory=list)
    compress_entries: list[DebugCompressEntry] = Field(default_factory=list)
    synthesize_prompt_preview: str = ""
    synthesize_sources_count: int = 0
    ground_entries: list[DebugGroundEntry] = Field(default_factory=list)
    ground_dropped: int = 0


# ── Request / Response ────────────────────────────────────────────────────────

class ExplainRequest(BaseModel):
    url: str
    use_cache: bool = True
    debug: bool = True   # on by default


class RequestCostInfo(BaseModel):
    total_usd: float
    llm_cost_usd: float
    tavily_cost_usd: float
    input_tokens: int
    output_tokens: int
    tavily_calls: int


class ExplainResponse(BaseModel):
    post: Post
    explanation: str = ""
    citation_ids: list[int] = Field(default_factory=list)
    sources: list[CompressedFact]
    queries_used: list[str]
    signals: Optional[Signals] = None
    timing_ms: dict[str, int]
    cache_hits: int
    cost: Optional[RequestCostInfo] = None
    debug_info: Optional[DebugInfo] = None
