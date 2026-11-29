"""Laya via local `laya-serve` (Jev-compatible endpoint). Truncation logging is added when the server is set up.

Plan: 512-token budget, each option cut to ~48 tokens; log the truncated text and drop arms where
truncation changes the content. Not exercised until S4.
"""
from __future__ import annotations

import os

from ..types import Record, Request
from .base import Backend, BackendError, parse_decision_response, timed


class LayaBackend(Backend):
    async def send(self, req: Request) -> Record:
        base = os.environ.get("LAYA_BASE_URL", "http://localhost:8000").rstrip("/")
        t0 = timed()
        r = await self.post(f"{base}/v1/systemone", {"Content-Type": "application/json"}, req.wire(self.spec.model_id))
        if r.status_code != 200:
            raise BackendError(f"Laya HTTP {r.status_code}: {r.text[:300]}")
        return parse_decision_response(req, r.json(), timed() - t0)
