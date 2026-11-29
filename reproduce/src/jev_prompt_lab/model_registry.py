"""Model registry for the cross-model runs (Run 5 onward): one ModelEntry per decision model, plus the bundles.

config.py is hashed by every freeze manifest, so models are registered HERE (no earlier manifest freezes this module).
To add a model: write or reuse a backend class, add one ModelEntry, and put its alias in a bundle with a tier. To drop one,
remove it from the bundle (or pass --models). stages/run5_crossmodel.py needs no other change.

Status: "ready" = backend written and key verified (coordinator, 2026-11-09); "unverified" = backend written but the endpoint,
auth and price are not yet verified (its 20-request pilot decides); "pending" = no backend yet (interface not verified):
costed in --dry only, --live refuses; "import" = local model, results imported ($0).

Prices: USD per 1M tokens. Verified by me on 2026-11-09 from the providers' pages: TypeSafe (config.py), Perplexity
(docs.perplexity.ai/docs/getting-started/pricing), OpenAI Decisions (developers.openai.com/api/docs/guides/decisions) and OpenAI
chat (developers.openai.com/api/docs/pricing; NB config.py's 'llm' $0.05 / $0.25 is the BATCH price, frozen, overridden here).
OpenRouter model pages (openrouter.ai/<slug>/api, 2026-11-09): Microsoft-Decision-1 $0.042 / $0, d1-ultra $0.042 / $0;
Mercury Decide $0.02 / $0 (search snippet of its OpenRouter page; one third-party listing says $0.10 / $0.35). Cloudflare's
Clef-flash page: $0.038, output not billed. Clef $0.24 is from third-party pages only (full bundle).

`cache_id` is the model id in the response-cache key. It differs whenever the READOUT differs, even for the same wire model.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass

from .config import ModelSpec, models

TIERS = ("minimal", "standard", "full")
CAP_MULT = 1.5                      # per-model spend cap = 1.5 x that model's dry-run estimate


@dataclass(frozen=True)
class ModelEntry:
    alias: str
    spec: ModelSpec
    cache_id: str
    provider: str                   # typesafe | perplexity | openai | azure | cloudflare | liquid | openrouter | import
    backend_cls: str                # "module:Class" under jev_prompt_lab.backends; "" = no backend (pending / import)
    max_options: int | None         # datasets with more options are skipped for this model
    concurrency: int
    est: str                        # token estimator: jev_billed | decisions | chat_letter | none
    status: str = "ready"           # ready | unverified | pending | import | reference
    out_tokens_per_call: int = 0    # BILLED output tokens per request
    pin: str = ""                   # the returned model id REQUIRED (OpenRouter canonical dated slug); "" = backend's own check
    keys: tuple = ()                # every environment variable the backend needs
    url: str = ""                   # endpoint override for the backend ("" = the backend's default)
    note: str = ""

    def backend(self, mock: bool = False):
        if mock:
            from .backends.mock import MockBackend
            return MockBackend(self.spec)
        if not self.backend_cls:
            raise RuntimeError(f"{self.alias} has no backend ({self.status}); it cannot be sent live")
        mod, cls = self.backend_cls.split(":")
        k = getattr(importlib.import_module(f"jev_prompt_lab.backends.{mod}"), cls)
        if mod == "decision_vendors":
            return k(self.spec, pin=self.pin, url=self.url) if cls == "OpenRouterSystemOneBackend" else k(self.spec, pin=self.pin)
        return k(self.spec)

    def cost(self, tin: int, tout: int) -> float:
        return tin * self.spec.price_in / 1e6 + tout * self.spec.price_out / 1e6

    @property
    def required_keys(self) -> tuple:
        return self.keys or ((self.spec.key_env,) if self.spec.key_env else ())

    @property
    def sendable(self) -> bool:
        return bool(self.backend_cls) and self.status in ("ready", "unverified", "reference")


def _entries() -> dict[str, ModelEntry]:
    cfg = models()
    S = ModelSpec
    e = [
        ModelEntry("jev-1.13", cfg["jev-1.13"], "jev-1.13.0", "typesafe", "typesafe:TypeSafeBackend", None, 24, "jev_billed",
                   status="reference", note="cached REFERENCE; no new request expected"),
        ModelEntry("jev-1.14", cfg["jev-1.14"], "jev-1.14.0", "typesafe", "typesafe:TypeSafeBackend", None, 24, "jev_billed",
                   note="pinned jev-1.14.0; returned id checked on every response"),
        ModelEntry("decider", S("decider", "perplexity", "pplx-decider-v1.2", 0.02, 0.0, key_env="PERPLEXITY_API_KEY"),
                   "pplx-decider-v1.2", "perplexity", "checks:PerplexityCheckedBackend", 255, 6, "jev_billed",
                   note="pinned versioned name (not -latest); response echoes the name sent; grounding OFF checked per call"),
        ModelEntry("decider-flash", S("decider-flash", "perplexity", "pplx-decider-flash-v1.2", 0.01, 0.0,
                                      key_env="PERPLEXITY_API_KEY"),
                   "pplx-decider-flash-v1.2", "perplexity", "checks:PerplexityCheckedBackend", 255, 6, "jev_billed",
                   note="10 requests/s per organisation shared with v1.2; 4M tokens/min"),
        ModelEntry("luna-decisions", S("luna-decisions", "openai_decisions", "gpt-6-luna", 0.10, 0.0, key_env="OPENAI_API_KEY"),
                   "gpt-6-luna#decisions", "openai", "openai_decisions:OpenAIDecisionsBackend", 255, 8, "decisions",
                   note="only snapshot gpt-6-luna; output not charged; cached input discount ignored in the estimate"),
        ModelEntry("luna-logprob", S("luna-logprob", "openai", "gpt-6-luna", 0.10, 0.50, key_env="OPENAI_API_KEY"),
                   "gpt-6-luna#chat-lp20-none", "openai", "openai_logprob:OpenAILogprobBackend", 20, 8, "chat_letter",
                   out_tokens_per_call=1,
                   note="EXPLORATORY readout control (generation, not a typed decision); <= 20 options; needs the logprob probe"),
        # OpenRouter System One (/api/v1/systemone, the Jev schema): Microsoft-Decision-1, d1-ultra, Kev-4B, Clef-flash. One key.
        # ids, canonical slugs and prices from GET https://openrouter.ai/api/v1/models?output_modalities=decisions (2026-11-09).
        # Pinning: we send the id; the response `model` must be the canonical slug (or, where OpenRouter echoes it, the id).
        ModelEntry("ms-decision-1", S("ms-decision-1", "openrouter", "microsoft/microsoft-decision-1", 0.042, 0.0,
                                      key_env="OPENROUTER_API_KEY"),
                   "microsoft/microsoft-decision-1-20261009", "openrouter", "decision_vendors:OpenRouterSystemOneBackend", 255, 8,
                   "jev_billed", status="unverified", pin="microsoft/microsoft-decision-1-20261009", keys=("OPENROUTER_API_KEY",),
                   note="via OpenRouter (no Azure subscription needed); $0.042 in / $0 out; 33K context; text only"),
        ModelEntry("d1-ultra", S("d1-ultra", "openrouter", "liquid/d1-ultra", 0.042, 0.0, key_env="OPENROUTER_API_KEY"),
                   "liquid/d1-ultra-20261015", "openrouter", "decision_vendors:OpenRouterSystemOneBackend", 255, 8, "jev_billed",
                   status="unverified", pin="liquid/d1-ultra-20261015", keys=("OPENROUTER_API_KEY",),
                   note="via OpenRouter (no Liquid key needed); $0.042 / $0; 33K context. Liquid documents {name: description} "
                        "criteria only for d1-2B; OpenRouter serves d1-ultra on the shared /v1/systemone schema, which carries them"),
        # Jev 1.14 through OpenRouter (added 2026-11-11 for Run 10, while api.typesafe.ai was unreachable). Same weights as
        # TypeSafe's jev-1.14.0 per OpenRouter's catalogue slug; cached separately (own cache id), so never mixed with jev-1.14.
        ModelEntry("jev-1.14-or", S("jev-1.14-or", "openrouter", "typesafe/jev-1.14", 0.042, 0.0, key_env="OPENROUTER_API_KEY"),
                   "typesafe/jev-1.14-20261014", "openrouter", "decision_vendors:OpenRouterSystemOneBackend", 255, 8, "jev_billed",
                   status="unverified", pin="typesafe/jev-1.14-20261014", keys=("OPENROUTER_API_KEY",),
                   note="Jev 1.14 via OpenRouter; $0.042 assumed as on TypeSafe (vendor-reported cost is logged)"),
        # Kev-4B: open-weights Jev clone (Apache-2.0), hosted on OpenRouter at $0.042 (continues the local Kev-0.8B pilot).
        ModelEntry("kev-4b", S("kev-4b", "openrouter", "jaredpalmer/kev-4b", 0.042, 0.0, key_env="OPENROUTER_API_KEY"),
                   "jaredpalmer/kev-4b-20260924", "openrouter", "decision_vendors:OpenRouterSystemOneBackend", 255, 8, "jev_billed",
                   status="unverified", pin="jaredpalmer/kev-4b-20260924", keys=("OPENROUTER_API_KEY",),
                   note="hosted open-weights Jev clone (Qwen3.5 + LoRA + pointer head); $0.042 per OpenRouter's decisions list"),
        # Clef-flash through OpenRouter (no Cloudflare account). Its canonical_slug is the id itself (no dated slug, checked
        # 2026-11-09 in the decisions catalogue): a silent version change cannot be detected (as for Perplexity).
        # DROPPED from the bundle 2026-11-09: the paid probe on /api/v1/systemone returned HTTP 400 unsupported_api ("This model
        # does not support /v1/decisions"). The catalogue lists /api/alpha/decisions for it (url below), which is untested.
        ModelEntry("clef-flash", S("clef-flash", "openrouter", "cloudflare/clef-flash", 0.038, 0.0, key_env="OPENROUTER_API_KEY"),
                   "cloudflare/clef-flash#openrouter-alpha", "openrouter", "decision_vendors:OpenRouterSystemOneBackend", 255, 8,
                   "jev_billed", status="unverified", pin="cloudflare/clef-flash", keys=("OPENROUTER_API_KEY",),
                   url="https://openrouter.ai/api/alpha/decisions",
                   note="via OpenRouter; $0.038 (3.8e-8 per token on OpenRouter's decisions list); 9B; 24,576-token context on "
                        "Workers AI (state beyond it is truncated; Run 5 requests are < 3,000 tokens)"),
        # Upstage Solar Decide (Solar Mini 4 backbone, not Qwen): "served as a System One endpoint ... uses the same /v1/systemone
        # schema as Jev" (openrouter.ai/upstage/solar-decide/api); catalogue canonical slug upstage/solar-decide-20260928, $0.05.
        ModelEntry("solar-decide", S("solar-decide", "openrouter", "upstage/solar-decide", 0.05, 0.0, key_env="OPENROUTER_API_KEY"),
                   "upstage/solar-decide-20260928", "openrouter", "decision_vendors:OpenRouterSystemOneBackend", 255, 8,
                   "jev_billed", status="unverified", pin="upstage/solar-decide-20260928", keys=("OPENROUTER_API_KEY",),
                   note="Upstage Solar Mini 4 backbone; 524K context; text only; $0.05 / $0"),
        # Nace.AI Drex v2.0 (35B MoE, 3B active): fallback if Solar fails; catalogue canonical nace-ai/drex-v2.0-20261009, $0.06.
        ModelEntry("drex-v2", S("drex-v2", "openrouter", "nace-ai/drex-v2.0", 0.06, 0.0, key_env="OPENROUTER_API_KEY"),
                   "nace-ai/drex-v2.0-20261009", "openrouter", "decision_vendors:OpenRouterSystemOneBackend", 255, 8,
                   "jev_billed", status="unverified", pin="nace-ai/drex-v2.0-20261009", keys=("OPENROUTER_API_KEY",),
                   note="fallback for the 7th slot; 131K context; text only; $0.06 / $0"),
        ModelEntry("mercury-decide", S("mercury-decide", "openrouter", "inception/mercury-decide", 0.02, 0.0,
                                       key_env="OPENROUTER_API_KEY"),
                   "inception/mercury-decide-20260930", "openrouter", "", 255, 6, "jev_billed", status="pending",
                   keys=("OPENROUTER_API_KEY",),
                   note="DROPPED 2026-11-09: not listed in OpenRouter's decision-model catalogue (?output_modalities=decisions)"),
        ModelEntry("clef-flash-workers", S("clef-flash-workers", "cloudflare", "@cf/cloudflare/clef-flash", 0.038, 0.0,
                                           key_env="CLOUDFLARE_API_TOKEN"),
                   "@cf/cloudflare/clef-flash", "cloudflare", "decision_vendors:CloudflareClefBackend", 255, 6, "jev_billed",
                   status="unverified", keys=("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"),
                   note="NOT USED (author dropped the Cloudflare account): the same model on Workers AI directly"),
        ModelEntry("clef", S("clef", "cloudflare", "@cf/cloudflare/clef", 0.24, 0.0, key_env="CLOUDFLARE_API_TOKEN"),
                   "@cf/cloudflare/clef", "cloudflare", "decision_vendors:CloudflareClefBackend", 255, 6, "jev_billed",
                   status="unverified", keys=("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"),
                   note="full bundle only; $0.24; shares Perplexity's Qwen3.8-27B base"),
    ]
    for a in ("kev", "openjev", "laya-local", "strands-2b"):
        e.append(ModelEntry(a, S(a, "import", f"ext:{a}", 0.0, 0.0), f"ext:{a}", "import", "", None, 1, "none",
                            status="import", note="local model; results imported from JSONL (--import-results)"))
    return {x.alias: x for x in e}


REGISTRY: dict[str, ModelEntry] = _entries()
REFERENCE = "jev-1.13"

# Bundles: alias -> tier. The author picks one before the freeze; the frozen request list records it.
BUNDLES: dict[str, dict[str, str]] = {
    "minimal": {"jev-1.14": "minimal", "decider": "minimal", "decider-flash": "minimal", "luna-decisions": "minimal"},
    "recommended": {"jev-1.14": "minimal", "decider": "standard", "decider-flash": "standard", "luna-decisions": "standard",
                    "ms-decision-1": "standard", "d1-ultra": "standard", "kev-4b": "standard", "solar-decide": "standard"},
    # 7th slot: clef-flash failed its probe (System One unsupported) -> solar-decide, pending ITS probe (drex-v2 if it fails).
    # recommended = the author's final list (2026-11-09): 7 non-Jev models + Jev 1.14 as the version anchor. Mercury Decide
    # dropped (not on OpenRouter's decisions list); Clef-flash through OpenRouter, not Workers AI.
    "full": {"jev-1.14": "full", "decider": "full", "decider-flash": "full", "luna-decisions": "full", "ms-decision-1": "full",
             "clef-flash": "full", "d1-ultra": "full", "kev-4b": "full", "clef": "full"},
}
DEFAULT_BUNDLE = "minimal"


def get(alias: str) -> ModelEntry:
    if alias not in REGISTRY:
        raise KeyError(f"unknown model alias {alias!r}; registered: {', '.join(REGISTRY)}")
    return REGISTRY[alias]
