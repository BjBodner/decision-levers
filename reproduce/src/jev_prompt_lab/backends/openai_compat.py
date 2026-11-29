"""LLM / VLM baseline via any OpenAI-compatible /chat/completions endpoint that returns logprobs.

Readout: the model answers with ONE letter; we take the top-20 logprobs of the first token, keep the
option letters, and renormalise. If the provider returns no logprobs we raise LogprobsUnavailable
(plan open item: GPT-6 Luna logprobs; fallback is a local open-weights model).
"""
from __future__ import annotations

import math
import os
import string

from ..types import Record, Request, now
from .base import Backend, BackendError, LogprobsUnavailable, timed

DEFAULT_BASE = "https://api.openai.com/v1"


def render_prompt(req: Request) -> tuple[str, dict[str, str]]:
    """Lettered multiple-choice prompt. Returns (prompt, letter -> option name)."""
    names = req.option_names()
    if req.qtype == "score" and isinstance(req.criteria, list):
        descs = {str(i): d for i, d in enumerate(req.criteria)}
    elif req.qtype == "noul":
        c = req.criteria or {}
        descs = {"true": c.get("true"), "false": c.get("false")}
    else:
        descs = dict(req.criteria or {})
    letters = {string.ascii_uppercase[i]: n for i, n in enumerate(names)}
    lines = [f"{L}. {n}" + (f": {descs[n]}" if descs.get(n) else "") for L, n in letters.items()]
    state = req.state if isinstance(req.state, str) else str(req.state)
    prompt = (f"{state}\n\n{req.instructions or ''}\n\nOptions:\n" + "\n".join(lines) +
              "\n\nAnswer with the single letter of the best option and nothing else.")
    return prompt, letters


class OpenAICompatBackend(Backend):
    def base_url(self) -> str:
        if self.spec.alias == "vlm":
            return os.environ.get("VLM_BASE_URL", "").rstrip("/") or DEFAULT_BASE
        return os.environ.get("LLM_BASE_URL", DEFAULT_BASE).rstrip("/")

    async def send(self, req: Request) -> Record:
        if req.assets:
            raise BackendError("image inputs for the VLM baseline are not wired yet (images module)")
        prompt, letters = render_prompt(req)
        body = {"model": self.spec.model_id, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1, "temperature": 0, "seed": 0, "logprobs": True, "top_logprobs": 20}
        t0 = timed()
        r = await self.post(f"{self.base_url()}/chat/completions",
                            {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}, body)
        if r.status_code != 200:
            raise BackendError(f"{self.spec.alias} HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            top = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError):
            raise LogprobsUnavailable(f"{self.spec.model_id} returned no token logprobs") from None
        mass = {n: 0.0 for n in letters.values()}
        for t in top:
            tok = t["token"].strip().upper()
            if tok in letters:
                mass[letters[tok]] += math.exp(t["logprob"])
        z = sum(mass.values())
        if z <= 0:
            raise BackendError(f"no option letter among top logprobs: {[t['token'] for t in top][:5]}")
        u = data.get("usage", {})
        return Record(probs={k: v / z for k, v in mass.items()}, model_returned=data.get("model", ""),
                      input_tokens=int(u.get("prompt_tokens", 0)), output_tokens=int(u.get("completion_tokens", 0)),
                      latency_s=timed() - t0, ts=now())
