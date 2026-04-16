"""
costs.py — Per-request token and cost accumulator.

Usage
-----
In app.py at the start of each request:
    cost = reset_cost()

In any pipeline function after an OpenAI call:
    from costs import get_cost
    get_cost().add_llm(response.usage, label="compress")

In search.py after a Tavily call:
    get_cost().add_tavily()

In app.py at the end:
    logger.info(cost.summary())

ContextVar ensures each concurrent async request has its own tracker.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# Pricing (USD)
_OPENAI_INPUT_PER_1K  = 0.005
_OPENAI_OUTPUT_PER_1K = 0.015
_TAVILY_PER_CALL      = 0.0075


@dataclass
class RequestCost:
    input_tokens:  int = 0
    output_tokens: int = 0
    tavily_calls:  int = 0
    # per-stage breakdown for logging
    _stages: dict[str, dict[str, int]] = field(default_factory=dict)

    def add_llm(self, usage: Any, label: str = "") -> None:
        """Record OpenAI token usage. *usage* is response.usage (may be None)."""
        if usage is None:
            return
        inp = getattr(usage, "prompt_tokens", 0) or 0
        out = getattr(usage, "completion_tokens", 0) or 0
        self.input_tokens  += inp
        self.output_tokens += out
        if label:
            s = self._stages.setdefault(label, {"in": 0, "out": 0})
            s["in"]  += inp
            s["out"] += out

    def add_tavily(self, n: int = 1) -> None:
        self.tavily_calls += n

    @property
    def llm_cost_usd(self) -> float:
        return (self.input_tokens  / 1_000 * _OPENAI_INPUT_PER_1K
              + self.output_tokens / 1_000 * _OPENAI_OUTPUT_PER_1K)

    @property
    def tavily_cost_usd(self) -> float:
        return self.tavily_calls * _TAVILY_PER_CALL

    @property
    def total_usd(self) -> float:
        return self.llm_cost_usd + self.tavily_cost_usd

    def summary(self) -> str:
        stage_parts = " | ".join(
            f"{k} in={v['in']} out={v['out']}"
            for k, v in self._stages.items()
        )
        return (
            f"COST  total=${self.total_usd:.4f}  "
            f"llm=${self.llm_cost_usd:.4f}  "
            f"tavily=${self.tavily_cost_usd:.4f}  "
            f"tokens_in={self.input_tokens}  tokens_out={self.output_tokens}  "
            f"tavily_calls={self.tavily_calls}"
            + (f"  stages=[{stage_parts}]" if stage_parts else "")
        )


_request_cost: ContextVar[RequestCost] = ContextVar("request_cost")


def reset_cost() -> RequestCost:
    """Call at the start of each request. Returns the fresh tracker."""
    c = RequestCost()
    _request_cost.set(c)
    return c


def get_cost() -> RequestCost:
    """Return the current request's tracker. Returns a no-op stub if called outside a request."""
    try:
        return _request_cost.get()
    except LookupError:
        return RequestCost()  # no-op stub
