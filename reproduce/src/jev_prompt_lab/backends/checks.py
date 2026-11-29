"""Backend wrappers that add Run 5 safety checks without editing the frozen backends.

* Fatal: an error class the Run 5 send loop treats as STOP-THIS-MODEL (not a per-request failure).
* PerplexityCheckedBackend: the frozen PerplexityBackend body, plus two checks on every request and response:
  (1) the body carries exactly {model, state, questions}: no `mode` field, so web grounding ($0.001 per search) is OFF;
  (2) the response carries no `search_results` / `fetched_results` (grounding did not run anyway).
* SystemOneCompatBackend: the TypeSafe wire format sent to a configurable URL (Azure Foundry Microsoft-Decision-1, or a local
  /v1/systemone server such as Kev or Winnow). UNVERIFIED until its 20-request pilot passes: URL, auth header and key come from
  the environment variables named in the registry entry.
"""
from __future__ import annotations

import os

from ..types import Record, Request
from .base import Backend, BackendError, parse_decision_response, timed
from .perplexity import URL as PPLX_URL
from .perplexity import PerplexityBackend


class Fatal(BackendError):
    pass


PPLX_KEYS = {"model", "state", "questions"}


def perplexity_body_ok(body: dict) -> bool:
    return set(body) == PPLX_KEYS and "mode" not in body


class PerplexityCheckedBackend(PerplexityBackend):
    async def send(self, req: Request) -> Record:
        body = self.body(req)
        if not perplexity_body_ok(body):
            raise Fatal(f"Perplexity body has fields {sorted(body)}: web grounding must be OFF (no 'mode')")
        t0 = timed()
        h = {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}
        r = await self.post(PPLX_URL, h, body)
        if r.status_code != 200:
            raise BackendError(f"Perplexity HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        if data.get("search_results") or data.get("fetched_results"):
            raise Fatal("Perplexity response carries search results: web grounding ran (billed $0.001 per search)")
        return parse_decision_response(req, data, timed() - t0)


class SystemOneCompatBackend(Backend):
    """spec.key_env names the key; '<KEY_ENV>_URL' the full endpoint URL; '<KEY_ENV>_AUTH' the header ('bearer' default, or
    a header name such as 'api-key')."""

    def url(self) -> str:
        u = os.environ.get(f"{self.spec.key_env}_URL", "")
        if not u:
            raise Fatal(f"{self.spec.key_env}_URL is not set (endpoint of {self.spec.alias})")
        return u

    def headers(self) -> dict:
        how = os.environ.get(f"{self.spec.key_env}_AUTH", "bearer")
        k = self.api_key()
        h = {"Content-Type": "application/json"}
        h.update({"Authorization": f"Bearer {k}"} if how.lower() == "bearer" else {how: k})
        return h

    async def send(self, req: Request) -> Record:
        t0 = timed()
        r = await self.post(self.url(), self.headers(), req.wire(self.spec.model_id))
        if r.status_code != 200:
            raise BackendError(f"{self.spec.alias} HTTP {r.status_code}: {r.text[:300]}")
        return parse_decision_response(req, r.json(), timed() - t0)
