"""
Unit tests for pipeline/plan.py
"""

from __future__ import annotations

import json
import sys
import os
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import Signal, Signals
from pipeline.plan import plan_queries


def make_signals(**kwargs) -> Signals:
    signals = kwargs.get("signals", [
        Signal(text="AT Protocol", type="entity", importance=0.95),
        Signal(text="decentralized identity", type="concept", importance=0.85),
        Signal(text="Bluesky", type="entity", importance=0.70),
        Signal(text="Jack Dorsey", type="entity", importance=0.60),
        Signal(text="#atproto", type="hashtag", importance=0.25),
    ])
    intent = kwargs.get("intent", "technical explanation")
    return Signals(signals=signals, intent=intent)


MOCK_LLM_RESPONSE = {
    "queries": [
        {"type": "DEFINITION", "query": "what is AT Protocol decentralized social", "priority": "high"},
        {"type": "ORIGIN", "query": "AT Protocol origin Jack Dorsey Bluesky history", "priority": "high"},
        {"type": "CONTEXT", "query": "AT Protocol controversy federation debate", "priority": "medium"},
        {"type": "GENERALIZED", "query": "why decentralized social media matters", "priority": "medium"},
    ]
}


def make_mock_completion(content: dict):
    mock_msg = MagicMock()
    mock_msg.content = json.dumps(content)
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    return mock_resp


@pytest.mark.asyncio
async def test_plan_queries_returns_list(tmp_path) -> None:
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.plan.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(MOCK_LLM_RESPONSE)
            )
            queries = await plan_queries(make_signals())

        assert isinstance(queries, list)
        assert len(queries) >= 3
        assert all(isinstance(q, str) for q in queries)
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_plan_queries_diversity(tmp_path) -> None:
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.plan.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion(MOCK_LLM_RESPONSE)
            )
            queries = await plan_queries(make_signals())

        assert len(queries) == len(set(queries)), "Queries should be unique"
        assert len(queries) <= 5
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_plan_queries_fallback_on_empty(tmp_path) -> None:
    """Falls back gracefully when LLM returns empty queries."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        with patch("pipeline.plan.openai_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(
                return_value=make_mock_completion({"queries": []})
            )
            queries = await plan_queries(make_signals(signals=[Signal(text="obscure concept", type="concept", importance=0.8)]))

        assert len(queries) >= 1
    finally:
        cache_module.cache = original


@pytest.mark.asyncio
async def test_plan_queries_uses_signals_in_prompt(tmp_path) -> None:
    """Primary and visual signals should appear in the user message sent to the LLM."""
    import cache as cache_module
    from cache import Cache
    original = cache_module.cache
    cache_module.cache = Cache(cache_dir=str(tmp_path))
    try:
        captured = []

        async def capture_create(**kwargs):
            captured.append(kwargs.get("messages", []))
            return make_mock_completion(MOCK_LLM_RESPONSE)

        with patch("pipeline.plan.openai_client") as mock_client:
            mock_client.chat.completions.create = capture_create
            signals = make_signals(signals=[
                Signal(text="Donald Trump", type="entity", importance=0.95),
                Signal(text="protest banner saying people hate Trump", type="visual", importance=0.85),
            ])
            await plan_queries(signals)

        user_msg_content = captured[0][1]["content"]
        assert "Donald Trump" in user_msg_content
        assert "protest banner" in user_msg_content
    finally:
        cache_module.cache = original
