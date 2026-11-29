"""Log-probability option scorer via /chat/completions for CURRENT OpenAI models (GPT-5.x / GPT-6.x).

Why a new module instead of editing openai_compat.py: openai_compat.py (and config.py) are hashed by the freeze manifests of
the first Gate, Gate 2, Run 3 and Run 4; editing them makes those manifests fail and the frozen stages refuse to run. This
subclass keeps openai_compat.render_prompt and its readout, and changes only the request body:

* `max_completion_tokens: 1` instead of `max_tokens: 1` (max_tokens is deprecated and rejected by reasoning models:
  "Unsupported parameter 'max_tokens' ... use 'max_completion_tokens'");
* `reasoning_effort: "none"` for gpt-5.x / gpt-6.x models. OpenAI's GPT-6 migration guide says to remove `logprobs` /
  `top_logprobs` / `temperature` when reasoning effort is not `none`, and that GPT-6 Luna, GPT-6 Sol and GPT-6.1 Terra
  support `none` (GPT-6 Astra and GPT-6.1 Sol do not). Whether logprobs are actually returned at `none` is NOT documented
  per model: scripts/check_keys_run5.py --paid-probe tests it with one tiny call.
* a hard failure if the response bills reasoning tokens (the 1-token budget would then be spent on reasoning).

Older non-reasoning models (gpt-4.1*, gpt-4o*) get no reasoning_effort field (they reject it).
"""
from __future__ import annotations

import math

from ..types import Record, Request, now
from .base import BackendError, LogprobsUnavailable, ModelIdMismatch, timed
from .openai_compat import OpenAICompatBackend, render_prompt

REASONING_PREFIXES = ("gpt-5.", "gpt-6")
NO_NONE = ("gpt-6-astra", "gpt-6.1-sol")       # documented: these do not accept reasoning_effort "none"


def chat_body(req: Request, model: str) -> tuple[dict, dict]:
    prompt, letters = render_prompt(req)
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_completion_tokens": 1,
            "temperature": 0, "seed": 0, "logprobs": True, "top_logprobs": 20}
    if model.startswith(REASONING_PREFIXES):
        if model.startswith(NO_NONE):
            raise LogprobsUnavailable(f"{model} does not support reasoning_effort 'none', so it returns no logprobs")
        body["reasoning_effort"] = "none"
    return body, letters


class OpenAILogprobBackend(OpenAICompatBackend):
    async def send(self, req: Request) -> Record:
        if req.assets:
            raise BackendError("image inputs are not wired for the log-prob scorer")
        if len(req.option_names()) > 20:
            raise BackendError("more than 20 options: top_logprobs (max 20) cannot cover every option letter")
        body, letters = chat_body(req, self.spec.model_id)
        t0 = timed()
        r = await self.post(f"{self.base_url()}/chat/completions",
                            {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}, body)
        if r.status_code != 200:
            raise BackendError(f"{self.spec.alias} HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        u = data.get("usage", {}) or {}
        rt = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        if rt > 0:
            raise LogprobsUnavailable(f"{self.spec.model_id} billed {rt} reasoning tokens (reasoning_effort 'none' not honoured)")
        try:
            top = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError):
            raise LogprobsUnavailable(f"{self.spec.model_id} returned no token logprobs") from None
        ret = data.get("model", "")
        if ret and not ret.startswith(self.spec.model_id):
            raise ModelIdMismatch(f"requested {self.spec.model_id}, response says {ret}")
        mass = {n: 0.0 for n in letters.values()}
        for t in top:
            tok = t["token"].strip().upper()
            if tok in letters:
                mass[letters[tok]] += math.exp(t["logprob"])
        z = sum(mass.values())
        if z <= 0:
            raise BackendError(f"no option letter among top logprobs: {[t['token'] for t in top][:5]}")
        return Record(probs={k: v / z for k, v in mass.items()}, model_returned=ret,
                      input_tokens=int(u.get("prompt_tokens", 0)), output_tokens=int(u.get("completion_tokens", 0)),
                      latency_s=timed() - t0, ts=now())


def prompt_chars(req: Request) -> int:
    return len(render_prompt(req)[0])
