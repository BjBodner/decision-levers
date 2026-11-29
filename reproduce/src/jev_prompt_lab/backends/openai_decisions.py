"""OpenAI Decisions API (typed decisions, GA). POST https://api.openai.com/v1/decisions, Bearer auth. Model: gpt-6-luna only.

Docs read 2026-11-09: developers.openai.com/api/docs/guides/decisions.md and
developers.openai.com/api/reference/resources/decisions/methods/create.

Request:  {"model", "input": str | [messages], "questions": [1..400 of {type: predicate|choice|score, name, instructions,
           choices: [{value, description?}] (2..255, unique) | levels: [{label, description?}] (2..10)}]}
Response: {"model", "answers": [{type, name, choice, confidence, probabilities: [{value, probability}]} | {type: "refusal"}],
           "usage": {input_tokens, output_tokens, input_tokens_details: {cached_tokens, cache_write_tokens}, ...}}
Pricing:  $0.10 per 1M uncached input tokens (cached input discounted); output tokens are not charged.

Mapping of our Request (types.Request) onto the API, as faithfully as the schema allows:

* state            -> `input`. A string goes as is. A dict / list goes as one user message with an `input_json` part (the docs list
                      `input_json` parts with a `data` field; this shape is NOT exercised by Run 5, whose states are strings).
* instructions     -> the question's `instructions` (a string). If None, the fixed text DEFAULT_INSTRUCTIONS is sent (the API
                      lists `instructions` as a field of every question type).
* criteria (choice)-> `choices`, in the SAME ORDER (the option-order lever survives): {"value": name} plus "description" when the
                      description is not None. Per-option descriptions are native, so every lever that lives in the option
                      descriptions (kNN examples, wrong labels, definitions) maps 1:1.
* criteria (score) -> `levels` [{label: "0".., description}], probabilities read back by level index.
* noul             -> `predicate`. The predicate type has NO true/false description fields, so criteria {"true","false"} cannot
                      be expressed natively: they are appended to the instructions as "True means: ... False means: ...".
                      This lever is NOT faithfully expressible (not used by Run 5).
* assets / images  -> not wired (raises), as for the other backends.
* ONE question per request, named "q" (as for Jev and Perplexity), so no cross-question interference.

Readout: `probabilities` -> {option name: probability}. The docs' example lists every supplied option but the schema does not
promise it; an option missing from the response is filled with 0.0 and counted in MISSING_OPTIONS (Run 5 reports the count;
the dry / canary check shows whether it ever happens). A refusal raises DecisionRefused (the request is counted as failed).
"""
from __future__ import annotations

import json
import os
from collections import Counter

from ..types import Record, Request, now
from .base import Backend, BackendError, ModelIdMismatch, timed

DEFAULT_BASE = "https://api.openai.com/v1"
DEFAULT_INSTRUCTIONS = "Choose the option that best fits."
MISSING_OPTIONS: Counter = Counter()          # model -> number of options absent from returned probabilities


class DecisionRefused(BackendError):
    pass


def to_input(state):
    if isinstance(state, str):
        return state
    return [{"role": "user", "content": [{"type": "input_json", "data": state}]}]


def to_question(req: Request) -> dict:
    instr = req.instructions if req.instructions is not None else DEFAULT_INSTRUCTIONS
    if req.qtype == "choice":
        crit = req.criteria or {}
        choices = [({"value": n, "description": d} if d is not None else {"value": n}) for n, d in crit.items()]
        return {"type": "choice", "name": "q", "instructions": instr, "choices": choices}
    if req.qtype == "score":
        levels = [({"label": str(i), "description": d} if d is not None else {"label": str(i)})
                  for i, d in enumerate(req.criteria or [])]
        return {"type": "score", "name": "q", "instructions": instr, "levels": levels}
    if req.qtype == "noul":
        c = req.criteria or {}
        extra = " ".join(f"{'True' if k == 'true' else 'False'} means: {c[k]}" for k in ("true", "false") if c.get(k))
        return {"type": "predicate", "name": "q", "instructions": (instr + (" " + extra if extra else "")).strip()}
    raise BackendError(f"qtype {req.qtype!r} is not supported by the OpenAI Decisions backend")


def to_body(req: Request, model: str) -> dict:
    if req.assets:
        raise BackendError("images for the OpenAI Decisions backend are not wired yet")
    return {"model": model, "input": to_input(req.state), "questions": [to_question(req)]}


def body_chars(req: Request, model: str = "gpt-6-luna") -> int:
    return len(json.dumps(to_body(req, model), ensure_ascii=False))


def parse(req: Request, data: dict, latency: float, model: str) -> Record:
    ans = (data.get("answers") or [None])[0]
    if not ans:
        raise BackendError("no answer in response")
    t = ans.get("type")
    if t == "refusal":
        raise DecisionRefused("the model refused the question")
    if t == "choice":
        got = {str(p["value"]): float(p["probability"]) for p in ans.get("probabilities", [])}
        names = req.option_names()
        miss = [n for n in names if n not in got]
        if miss:
            MISSING_OPTIONS[model] += len(miss)
        probs = {n: got.get(n, 0.0) for n in names}
    elif t == "score":
        got = {str(p.get("label", p.get("value"))): float(p["probability"]) for p in ans.get("probabilities", [])}
        probs = {n: got.get(n, 0.0) for n in req.option_names()}
    elif t == "predicate":
        p = float(ans["probability"])
        probs = {"true": p, "false": 1.0 - p}
    else:
        raise BackendError(f"unknown answer type {t!r}")
    u = data.get("usage", {})
    return Record(probs=probs, model_returned=data.get("model", ""), input_tokens=int(u.get("input_tokens", 0)),
                  output_tokens=int(u.get("output_tokens", 0)), latency_s=latency, ts=now())


class OpenAIDecisionsBackend(Backend):
    """spec.model_id is the WIRE model ('gpt-6-luna'). The response model must start with it (a snapshot suffix is allowed)."""

    def base_url(self) -> str:
        return os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE).rstrip("/")

    async def send(self, req: Request) -> Record:
        t0 = timed()
        h = {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}
        r = await self.post(f"{self.base_url()}/decisions", h, to_body(req, self.spec.model_id))
        if r.status_code != 200:
            raise BackendError(f"OpenAI decisions HTTP {r.status_code}: {r.text[:300]}")
        rec = parse(req, r.json(), timed() - t0, self.spec.model_id)
        if rec.model_returned and not rec.model_returned.startswith(self.spec.model_id):
            raise ModelIdMismatch(f"requested {self.spec.model_id}, response says {rec.model_returned}")
        return rec
