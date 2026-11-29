"""Backend base: shared HTTP with retry, plus the typed-decision response parser."""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx

from ..config import ModelSpec
from ..types import Record, Request, now


class BackendError(RuntimeError):
    pass


class ModelIdMismatch(BackendError):
    """Response reported a different model ID than requested: fail the run (plan: pinning and logging)."""


class LogprobsUnavailable(BackendError):
    pass


RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}


class Backend:
    def __init__(self, spec: ModelSpec, client: httpx.AsyncClient | None = None):
        self.spec = spec
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(90.0))

    def api_key(self) -> str:
        from ..config import load_env
        load_env()   # idempotent; lets any entry point (stages, notebooks) find .env
        key = os.environ.get(self.spec.key_env or "", "")
        if not key:
            raise BackendError(f"{self.spec.key_env} is not set (run scripts\\setup_keys.ps1)")
        return key

    async def post(self, url: str, headers: dict, body: Any, retries: int = 6) -> httpx.Response:
        delay = 1.0
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = await self.client.post(url, headers=headers, json=body)
            except (httpx.HTTPError, OSError) as e:   # network blips incl. raw ssl.SSLError (an OSError) from anyio
                last = e
            else:
                if r.status_code not in RETRY_STATUS:
                    return r
                last = BackendError(f"HTTP {r.status_code}: {r.text[:200]}")
                ra = r.headers.get("retry-after")
                if ra and ra.replace(".", "", 1).isdigit():
                    delay = max(delay, float(ra))
            if attempt < retries:
                await asyncio.sleep(min(delay, 30.0))
                delay *= 2
        raise BackendError(f"gave up after {retries + 1} attempts: {last}")

    def check_model(self, returned: str) -> None:
        if self.spec.check_returned_id and returned != self.spec.model_id:
            raise ModelIdMismatch(f"requested {self.spec.model_id}, response says {returned}")

    async def send(self, req: Request) -> Record:  # pragma: no cover - interface
        raise NotImplementedError

    async def aclose(self) -> None:
        await self.client.aclose()


def parse_decision_response(req: Request, data: dict, latency: float) -> Record:
    """Parse the Jev / Decider response for the single question named 'q' into option-name -> probability."""
    ans = data["answers"]["q"]
    t = ans["type"]
    if t == "choice":
        probs = {k: float(v) for k, v in ans["probabilities"].items()}
    elif t == "score":
        probs = {str(k): float(v) for k, v in ans["probabilities"].items()}
    elif t == "noul":
        p = float(ans["noul"])
        probs = {"true": p, "false": 1.0 - p}
    elif t == "box":
        raise BackendError("box answers are parsed by the image module, not parse_decision_response")
    else:
        raise BackendError(f"unknown answer type {t!r}")
    u = data.get("usage", {})
    return Record(probs=probs, model_returned=data.get("model", ""), input_tokens=int(u.get("input_tokens", 0)),
                  output_tokens=int(u.get("output_tokens", 0)), latency_s=latency, ts=now())


def timed() -> float:
    return time.perf_counter()
