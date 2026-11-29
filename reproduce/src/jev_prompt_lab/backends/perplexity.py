"""Perplexity Decisions API. POST https://api.perplexity.ai/v1/decisions, Bearer auth.

Gotchas from the docs: unknown top-level fields -> 400; images only as data: URLs inside `state`
(image_url parts); the response echoes the model name you SENT, so the returned-ID check cannot apply;
we always send ONE question per request (v1.2 groups questions, Flash bills state per question).
"""
from __future__ import annotations

from ..types import Record, Request
from .base import Backend, BackendError, parse_decision_response, timed

URL = "https://api.perplexity.ai/v1/decisions"


class PerplexityBackend(Backend):
    def body(self, req: Request) -> dict:
        if req.assets:
            raise BackendError("Perplexity images go inside `state` as image_url parts (images module, not wired yet)")
        return {"model": self.spec.model_id, "state": req.state, "questions": {"q": req.question()}}

    async def send(self, req: Request) -> Record:
        t0 = timed()
        h = {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}
        r = await self.post(URL, h, self.body(req))
        if r.status_code != 200:
            raise BackendError(f"Perplexity HTTP {r.status_code}: {r.text[:300]}")
        return parse_decision_response(req, r.json(), timed() - t0)
