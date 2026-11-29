"""TypeSafe Jev. POST https://api.typesafe.ai/v1/systemone, Bearer auth (docs.typesafe.ai)."""
from __future__ import annotations

from ..types import Record, Request
from .base import Backend, BackendError, parse_decision_response, timed

URL = "https://api.typesafe.ai/v1/systemone"
MODELS_URL = "https://api.typesafe.ai/v1/models"


class TypeSafeBackend(Backend):
    def headers(self, req: Request) -> dict:
        h = {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}
        if req.assets or req.qtype == "box":
            h["TypeSafe-Danger-Zone-Images"] = "true"   # required for images and Box
        return h

    async def send(self, req: Request) -> Record:
        t0 = timed()
        r = await self.post(URL, self.headers(req), req.wire(self.spec.model_id))
        if r.status_code != 200:
            raise BackendError(f"TypeSafe HTTP {r.status_code}: {r.text[:300]}")
        rec = parse_decision_response(req, r.json(), timed() - t0)
        self.check_model(rec.model_returned)
        return rec

    async def auth_check(self) -> tuple[bool, str]:
        """Free: GET /v1/models. Confirms the key without spending anything."""
        r = await self.client.get(MODELS_URL, headers={"Authorization": f"Bearer {self.api_key()}"})
        return r.status_code == 200, f"HTTP {r.status_code}"
