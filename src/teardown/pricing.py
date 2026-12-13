"""Per-million-token prices used to turn Bedrock's reported token counts into dollars.

Claude Haiku 5.5: Anthropic list price $0.10 input / $0.50 output per million tokens for prompts up
to 100K tokens (all prompts here are far below that), read 2026-12-13 from the claude-api reference
cached 2026-11-03, plus the 10% premium Bedrock charges for cross-region (``us.``) inference
profiles. Cache write is 1.25x input and cache read 0.1x input. The Bedrock pricing page did not
render Claude rows when checked; the same figures were used in this portfolio's
agent-eval-reliability study. Count-tokens calls are not billed.
"""

from __future__ import annotations

from typing import Any

PRICES_PER_MTOK: dict[str, dict[str, float]] = {
    "us.anthropic.claude-haiku-5-5": {"input": 0.11, "output": 0.55, "cache_write": 0.1375, "cache_read": 0.011},
}
PRICE_SOURCE = (
    "Anthropic list price for Claude Haiku 5.5 ($0.10 / $0.50 per MTok) plus the 10% Bedrock "
    "cross-region inference premium; cache write 1.25x, cache read 0.1x input; read 2026-12-13."
)


def call_cost(model_id: str, usage: dict[str, Any] | None) -> float:
    if not usage:
        return 0.0
    p = PRICES_PER_MTOK.get(model_id)
    if p is None:
        raise KeyError(f"no price for {model_id}")
    return (
        usage.get("inputTokens", 0) * p["input"]
        + usage.get("outputTokens", 0) * p["output"]
        + usage.get("cacheWriteInputTokens", 0) * p["cache_write"]
        + usage.get("cacheReadInputTokens", 0) * p["cache_read"]
    ) / 1e6
