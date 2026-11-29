"""Backends for decision models served by OpenRouter (System One) and Cloudflare Workers AI (Clef). Docs read 2026-11-09.

OpenRouter System One (openrouter.ai/docs/guides/community/typesafe-sdk; model pages say Mercury Decide, d1-ultra and the
OpenRouter Decisions models "use the same /v1/systemone schema as Jev"):
  POST https://openrouter.ai/api/v1/systemone, Authorization: Bearer <OPENROUTER_API_KEY>
  body = the TypeSafe wire {model, state, questions: {q: {type, instructions, criteria: {option: description|null}}}}
         + "provider": {"allow_fallbacks": false} (OpenRouter routing; no silent failover to another host)
  response = {id, model (resolved, dated canonical id, e.g. typesafe/jev-1.13-20260917), provider, answers, usage{input_tokens,
             output_tokens, cost}}
  Pinning: OpenRouter's decisions skill says to pin the canonical (versioned) slug, never an alias. We send the model `id`
  (requesting a dated slug is not documented) and REQUIRE the returned `model` to be the pinned canonical slug or the id itself
  (ModelIdMismatch otherwise); before each launch the stage re-reads the public catalogue
  (GET /api/v1/models?output_modalities=decisions) and refuses if the id's canonical_slug is no longer the pinned one. The
  returned model and provider are stored as "<model>|<provider>" in Record.model_returned.
  usage.cost (USD) is recorded per call; the Run 5 pilot compares it with the registry price.

Cloudflare Workers AI, Clef / Clef-flash (developers.cloudflare.com/workers-ai/models/clef-flash/):
  POST https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/cloudflare/clef-flash,
  Authorization: Bearer <CLOUDFLARE_API_TOKEN>
  body = {model: "clef-flash" | "clef" (required, pattern ^(clef|clef-flash)$), state, questions: {id: {type, instructions,
         criteria}}} (1-64 questions); choice criteria = {option: description}; "Long text state is truncated to fit the model's
         token limit" (24,576 tokens for Clef-flash; Run 5 requests are < 3,000 tokens, so nothing is truncated)
  response = the REST envelope {result: {model, answers, usage}, success, errors}; "a probability for every allowed option"
  No version pinning exists on Workers AI: the returned `model` is recorded and must start with the requested name.

Faithfulness: both take the same state / instructions / criteria-with-descriptions as Jev, so every Run 5 lever is expressible.
The schema field names of the RESPONSE answers are parsed tolerantly (type optional, probabilities as a map or a list); the
20-request pilot fails the model if a response cannot be read.
"""
from __future__ import annotations

import os

from ..types import Record, Request, now
from .base import Backend, BackendError, ModelIdMismatch, timed
from .checks import Fatal

OPENROUTER_URL = "https://openrouter.ai/api/v1/systemone"
# OpenRouter's Decisions API (Alpha): the catalogue lists ONLY this endpoint for every decision model, including those that also
# answer on /api/v1/systemone. Same envelope (model, state, questions{type, instructions, criteria}) per the SDK docs.
OPENROUTER_ALPHA_DECISIONS = "https://openrouter.ai/api/alpha/decisions"
OPENROUTER_CATALOGUE = "https://openrouter.ai/api/v1/models?output_modalities=decisions"


def openrouter_catalogue(timeout: float = 30.0) -> dict[str, dict]:
    """FREE, public, no key: OpenRouter's decision-model catalogue -> {id: {canonical_slug, price_in_per_M}}."""
    import httpx
    r = httpx.get(OPENROUTER_CATALOGUE, timeout=timeout)
    r.raise_for_status()
    out = {}
    for m in r.json().get("data", []):
        p = (m.get("pricing") or {}).get("prompt")
        out[str(m.get("id"))] = {"canonical_slug": str(m.get("canonical_slug") or ""),
                                 "price_in_per_M": float(p) * 1e6 if p not in (None, "") else None}
    return out


def openrouter_balance(timeout: float = 30.0) -> tuple[float | None, str]:
    """Remaining OpenRouter credit in USD, and how it was measured. Free GET calls; the key is never printed.
    1. GET /api/v1/credits (needs a MANAGEMENT key, env OPENROUTER_MANAGEMENT_KEY): total_credits - total_usage (account-wide).
    2. Else GET /api/v1/key with the normal key: data.limit_remaining when the key has a spending limit (set one in the
       OpenRouter dashboard, e.g. $8, to make this authoritative);
    3. else OPENROUTER_CREDIT_USD (the account's credit as entered by the author, e.g. 20) - data.usage of this key (an
       estimate: other keys of the account are not seen)."""
    import httpx
    mk = os.environ.get("OPENROUTER_MANAGEMENT_KEY", "")
    if mk:
        r = httpx.get("https://openrouter.ai/api/v1/credits", headers={"Authorization": f"Bearer {mk}"}, timeout=timeout)
        if r.status_code == 200:
            d = r.json().get("data", {})
            return float(d["total_credits"]) - float(d["total_usage"]), "credits endpoint (account-wide)"
    k = os.environ.get("OPENROUTER_API_KEY", "")
    if not k:
        return None, "OPENROUTER_API_KEY not set"
    r = httpx.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {k}"}, timeout=timeout)
    if r.status_code != 200:
        return None, f"key endpoint HTTP {r.status_code}"
    d = r.json().get("data", {})
    total = os.environ.get("OPENROUTER_CREDIT_USD", "")
    est = float(total) - float(d.get("usage") or 0.0) if total else None
    lim = float(d["limit_remaining"]) if d.get("limit_remaining") is not None else None
    if lim is not None and est is not None:          # a key limit can exceed the account's credit: take the smaller
        return min(lim, est), (f"min(key limit remaining ${lim:.2f}, OPENROUTER_CREDIT_USD - key usage ${est:.2f})")
    if lim is not None:
        return lim, "key spending limit remaining (may exceed the account's credit: set OPENROUTER_CREDIT_USD)"
    if est is None:
        return None, "no key limit and OPENROUTER_CREDIT_USD not set: cannot measure the balance"
    return est, "OPENROUTER_CREDIT_USD minus this key's usage (estimate)"


def check_pins(entries, catalogue: dict) -> list[str]:
    """Problems: an id not in the catalogue, a canonical slug different from the pin, a price above the registry's."""
    probs = []
    for e in entries:
        c = catalogue.get(e.spec.model_id)
        if c is None:
            probs.append(f"{e.alias}: {e.spec.model_id} is not in OpenRouter's decisions catalogue")
            continue
        if (c["canonical_slug"] or "") != (e.pin or ""):
            probs.append(f"{e.alias}: canonical_slug is {c['canonical_slug'] or '(none)'}, pinned {e.pin or '(none)'}")
        if c["price_in_per_M"] is not None and c["price_in_per_M"] > e.spec.price_in * 1.0001:
            probs.append(f"{e.alias}: listed price ${c['price_in_per_M']:.4f}/M is above the registry's ${e.spec.price_in}/M")
    return probs
CF_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"


def parse_answer(req: Request, data: dict, latency: float, model_returned: str) -> Record:
    ans = (data.get("answers") or {}).get("q")
    if ans is None:
        raise BackendError(f"no answer 'q' in response (keys {sorted(data)[:8]})")
    probs_raw = ans.get("probabilities")
    t = ans.get("type") or ("noul" if "noul" in ans else "choice" if probs_raw is not None else "?")
    if t == "noul":
        p = float(ans["noul"] if "noul" in ans else ans.get("probability"))
        probs = {"true": p, "false": 1.0 - p}
    elif t in ("choice", "score"):
        if isinstance(probs_raw, list):
            probs_raw = {str(x.get("value", x.get("label"))): x["probability"] for x in probs_raw}
        got = {str(k): float(v) for k, v in (probs_raw or {}).items()}
        names = req.option_names()
        if not got or any(n not in got for n in names):
            raise BackendError(f"probabilities missing for {sum(n not in got for n in names)} of {len(names)} options")
        probs = {n: got[n] for n in names}
    else:
        raise BackendError(f"unreadable answer {str(ans)[:120]}")
    u = data.get("usage", {}) or {}
    return Record(probs=probs, model_returned=model_returned, input_tokens=int(u.get("input_tokens", u.get("prompt_tokens", 0)) or 0),
                  output_tokens=int(u.get("output_tokens", 0) or 0), latency_s=latency, ts=now())


class OpenRouterSystemOneBackend(Backend):
    """spec.model_id = the OpenRouter id sent; the registry's `pin` (canonical dated slug) is passed as self.pin."""
    pin: str = ""

    def __init__(self, spec, client=None, pin: str = "", url: str = ""):
        super().__init__(spec, client)
        self.pin = pin
        self.url = url             # "" = /api/v1/systemone; OPENROUTER_ALPHA_DECISIONS for models that refuse System One
        self.cost_of: dict[int, float] = {}

    async def send(self, req: Request) -> Record:
        if req.assets:
            raise BackendError("images are not wired for OpenRouter")
        body = dict(req.wire(self.spec.model_id))
        body["provider"] = {"allow_fallbacks": False}
        h = {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json",
             "X-Title": "jev-prompt-lab run5"}
        t0 = timed()
        r = await self.post(self.url or os.environ.get("OPENROUTER_SYSTEMONE_URL", OPENROUTER_URL), h, body)
        if r.status_code != 200:
            raise BackendError(f"OpenRouter HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        ret = str(data.get("model", ""))
        # Accept the pinned canonical slug, or the id itself (OpenRouter documents the resolved dated id in responses, but
        # does not document that a dated slug can be REQUESTED). Anything else (another version or family) stops the model.
        # The canonical slug behind the id is also re-checked against OpenRouter's public catalogue before each launch.
        ok = {self.pin, self.spec.model_id} - {""}
        if ret not in ok:
            raise ModelIdMismatch(f"pinned {self.pin or self.spec.model_id}, OpenRouter served {ret or '?'}")
        rec = parse_answer(req, data, timed() - t0, f"{ret}|{data.get('provider', '')}")
        c = (data.get("usage") or {}).get("cost")
        if c is not None:
            self.cost_of[id(rec)] = float(c)
        return rec


class CloudflareClefBackend(Backend):
    """spec.model_id = '@cf/cloudflare/clef-flash' (or '@cf/cloudflare/clef'); the body's `model` is the short name."""

    def __init__(self, spec, client=None, pin: str = ""):
        super().__init__(spec, client)
        self.pin = pin

    async def send(self, req: Request) -> Record:
        if req.assets:
            raise BackendError("images are not wired for Clef")
        acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        if not acct:
            raise Fatal("CLOUDFLARE_ACCOUNT_ID is not set")
        short = self.spec.model_id.rsplit("/", 1)[-1]
        body = {"model": short, "state": req.state, "questions": {"q": req.question()}}
        h = {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}
        t0 = timed()
        r = await self.post(CF_URL.format(account=acct, model=self.spec.model_id), h, body)
        if r.status_code != 200:
            raise BackendError(f"Cloudflare HTTP {r.status_code}: {r.text[:300]}")
        env = r.json()
        if env.get("success") is False:
            raise BackendError(f"Cloudflare error: {str(env.get('errors'))[:200]}")
        data = env.get("result", env)
        ret = str(data.get("model", ""))
        if ret and not ret.endswith(short) and short not in ret:
            raise ModelIdMismatch(f"requested {short}, Workers AI says {ret}")
        return parse_answer(req, data, timed() - t0, ret or short)
