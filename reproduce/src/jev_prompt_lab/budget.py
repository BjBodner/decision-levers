"""Budget guard: refuse cells that would blow their cap, freeze new work at $137, hard stop at $150."""
from __future__ import annotations

from .cache import Cache
from .config import CHARS_PER_TOKEN, FREEZE_USD, HARD_STOP_USD, ModelSpec
from .types import Request
import json
import os


class BudgetError(RuntimeError):
    pass


def estimate_tokens(req: Request, model_id: str = "") -> int:
    n_chars = len(json.dumps(req.wire(model_id), ensure_ascii=False))
    if model_id.startswith("jev-"):
        # Fitted on 300 live S0 calls (2026-11-07): tokens = 292 + chars/6.98, residual SD 2.8 tokens.
        # Jev bills a fixed ~292-token wrapper per call. Refit when S0 public sets and images are in.
        return int(292 + n_chars / 6.98)
    return max(1, int(n_chars / CHARS_PER_TOKEN))


def cost_usd(spec: ModelSpec, tin: int, tout: int = 0) -> float:
    return tin * spec.price_in / 1e6 + tout * spec.price_out / 1e6


class BudgetGuard:
    def __init__(self, cache: Cache, freeze: float = FREEZE_USD, hard_stop: float = HARD_STOP_USD,
                 ceiling: float | None = None):
        self.cache, self.freeze, self.hard_stop = cache, freeze, hard_stop
        # Absolute spend ceiling for an autonomous session (env JPL_SPEND_CEILING_USD), checked on EVERY send,
        # so techniques running in parallel share one limit.
        env = os.environ.get("JPL_SPEND_CEILING_USD")
        self.ceiling = ceiling if ceiling is not None else (float(env) if env else None)

    def check(self, stage: str, extra_usd: float = 0.0) -> None:
        spent = self.cache.total_spend()
        if self.ceiling is not None and spent + extra_usd > self.ceiling:
            raise BudgetError(f"SESSION CEILING: spent ${spent:.2f} + ${extra_usd:.2f} would pass ${self.ceiling:.2f}")
        if spent + extra_usd > self.hard_stop:
            raise BudgetError(f"HARD STOP: spent ${spent:.2f} + ${extra_usd:.2f} would pass ${self.hard_stop:.0f}")
        # After $137 only S3 (confirmation) may continue.
        if spent + extra_usd > self.freeze and stage != "S3":
            raise BudgetError(f"FREEZE: spent ${spent:.2f} passes ${self.freeze:.0f}; only stage S3 may run")
