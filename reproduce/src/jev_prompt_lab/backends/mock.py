"""Deterministic offline backend for tests and dry runs. Costs nothing, knows nothing about gold labels."""
from __future__ import annotations

import hashlib
import json

from ..config import ModelSpec
from ..types import Record, Request, now
from .base import Backend


class MockBackend(Backend):
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.calls = 0

    async def send(self, req: Request) -> Record:
        self.calls += 1
        names = req.option_names()
        seed = hashlib.sha256(json.dumps(req.wire(self.spec.model_id)).encode()).digest()
        raw = [1 + seed[i % len(seed)] for i in range(len(names))]
        # peaky distribution on a grid of 0.01, like Jev
        raw = [r ** 3 for r in raw]
        z = sum(raw)
        probs = {n: round(r / z, 2) for n, r in zip(names, raw)}
        tokens = max(1, len(json.dumps(req.wire(self.spec.model_id))) // 4)
        return Record(probs=probs, model_returned=self.spec.model_id, input_tokens=tokens, latency_s=0.0, ts=now())

    async def aclose(self) -> None:
        pass
