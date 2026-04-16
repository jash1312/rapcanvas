"""
Configuration: loads environment variables and exposes typed constants.
All pipeline modules import from here — no os.getenv calls scattered elsewhere.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load .env from repo root (two levels up from this file)
_env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=_env_path, override=False)

# ── API keys ──────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
# Instagram Basic Display / Graph API — required for Instagram post fetching
# Format: <app-id>|<app-secret>  OR a long-lived user access token
INSTAGRAM_ACCESS_TOKEN: str = os.getenv("INSTAGRAM_ACCESS_TOKEN", "")

# ── Model names ───────────────────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o")
LLM_MODEL_LIGHT: str = os.getenv("LLM_MODEL_LIGHT", "gpt-4o-mini")
# Embeddings: sentence-transformers/all-mpnet-base-v2 loaded locally in pipeline/rerank.py
# No OpenAI embedding API calls are made.

# ── Cache ─────────────────────────────────────────────────────────────────────
CACHE_DIR: str = os.getenv("CACHE_DIR", "./.cache")
CACHE_TTL_SEARCH: int = 604_800   # 7 days in seconds
CACHE_TTL_LLM: int = 2_592_000   # 30 days in seconds

# ── Pipeline tuning ───────────────────────────────────────────────────────────
TAVILY_MAX_RESULTS: int = 5
TOP_K_RERANK: int = 5            # rerank → top 5 → compress 5 calls max
MAX_SOURCES_SYNTHESIZE: int = 3  # cap facts fed to synthesize

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

# ── Shared OpenAI client (initialised once) ───────────────────────────────────
import openai  # noqa: E402  (import after env load)

openai_client = openai.AsyncOpenAI(api_key=OPENAI_API_KEY)
