"""Run 5 key and model check. FREE by default; never prints a key (only OK / FAIL, HTTP status codes, token counts).

    python scripts/check_keys_run5.py [--bundle recommended]               # free checks for the bundle's models
    python scripts/check_keys_run5.py --bundle recommended --paid-probe    # ALSO one tiny paid call per model (approval needed)

Free checks (no billable model call):
* TypeSafe    GET  https://api.typesafe.ai/v1/models                                  (key)
* Perplexity  POST https://api.perplexity.ai/v1/decisions with an EMPTY body: 400 = key authenticated, body rejected before
              any model runs (unbilled); 401 = bad key. (Perplexity's GET /v1/models is unauthenticated: it cannot test a key.)
* OpenAI      GET  https://api.openai.com/v1/models/gpt-6-luna                         (key + model exists)
* OpenRouter  GET  https://openrouter.ai/api/v1/key                                    (key; credit left is NOT printed)
              GET  https://openrouter.ai/api/v1/models?output_modalities=decisions (public): each id is listed, its
                   canonical_slug equals the registry pin, and its listed input price is not above the registry price
* Cloudflare  GET  https://api.cloudflare.com/client/v4/user/tokens/verify             (token active)
              GET  https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/models/search?search=clef  (model listed)

--paid-probe (FLAGGED, off by default; well under $0.001 in total): one tiny 3-option decision per model, through the Run 5
backend itself (pinning, grounding and readout checks included). Spend goes to the project ledger (stage RUN5_PROBE).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from jev_prompt_lab import model_registry as MR  # noqa: E402
from jev_prompt_lab.config import data_dir, load_env  # noqa: E402
from jev_prompt_lab.types import Request  # noqa: E402

TINY = Request(state="Our invoice was charged twice this month.", qtype="choice", instructions="Which team should handle this?",
               criteria={"billing": "Payments, invoices and refunds.", "technical": "Bugs, outages and errors.", "sales": None})


def line(name: str, ok, msg: str = "") -> None:
    mark = {True: "OK  ", False: "FAIL", None: "skip"}[ok]
    print(f"[{mark}] {name:<34} {msg}")


async def free_checks(aliases: list[str]) -> int:
    rc = 0
    prov = {MR.get(a).provider for a in aliases}
    env = os.environ.get
    async with httpx.AsyncClient(timeout=30) as c:
        async def get(name, url, headers=None, ok_codes=(200,)):
            nonlocal rc
            try:
                r = await c.get(url, headers=headers or {})
                ok = r.status_code in ok_codes
                line(name, ok, f"HTTP {r.status_code}")
                rc |= not ok
                return r if ok else None
            except httpx.HTTPError as e:
                line(name, False, type(e).__name__)
                rc |= 1
                return None
        if "typesafe" in prov:
            if env("TYPESAFE_API_KEY"):
                await get("TypeSafe key", "https://api.typesafe.ai/v1/models", {"Authorization": f"Bearer {env('TYPESAFE_API_KEY')}"})
            else:
                line("TypeSafe key", False, "TYPESAFE_API_KEY not set"); rc = 1
        if "perplexity" in prov:
            if env("PERPLEXITY_API_KEY"):
                r = await c.post("https://api.perplexity.ai/v1/decisions", json={},
                                 headers={"Authorization": f"Bearer {env('PERPLEXITY_API_KEY')}", "Content-Type": "application/json"})
                ok = r.status_code == 400
                line("Perplexity key (empty body)", ok, f"HTTP {r.status_code} ({'authenticated, unbilled' if ok else 'expected 400'})")
                rc |= not ok
            else:
                line("Perplexity key", False, "PERPLEXITY_API_KEY not set"); rc = 1
        if "openai" in prov:
            if env("OPENAI_API_KEY"):
                await get("OpenAI model gpt-6-luna", "https://api.openai.com/v1/models/gpt-6-luna",
                          {"Authorization": f"Bearer {env('OPENAI_API_KEY')}"})
            else:
                line("OpenAI key", False, "OPENAI_API_KEY not set"); rc = 1
        if "openrouter" in prov:
            if env("OPENROUTER_API_KEY"):
                await get("OpenRouter key", "https://openrouter.ai/api/v1/key", {"Authorization": f"Bearer {env('OPENROUTER_API_KEY')}"})
            else:
                line("OpenRouter key", False, "OPENROUTER_API_KEY not set"); rc = 1
            from jev_prompt_lab.backends.decision_vendors import OPENROUTER_CATALOGUE
            r = await get("OpenRouter decisions catalogue (public)", OPENROUTER_CATALOGUE)
            if r is not None:
                cat = {}
                for m in r.json().get("data", []):
                    p = (m.get("pricing") or {}).get("prompt")
                    cat[str(m.get("id"))] = (str(m.get("canonical_slug") or ""), float(p) * 1e6 if p not in (None, "") else None)
                for a in aliases:
                    e = MR.get(a)
                    if e.provider != "openrouter":
                        continue
                    c = cat.get(e.spec.model_id)
                    if c is None:
                        line(f"  {e.spec.model_id}", False, "NOT listed"); rc = 1
                        continue
                    slug_ok = c[0] == (e.pin or "")
                    price_ok = c[1] is None or c[1] <= e.spec.price_in * 1.0001
                    line(f"  {e.spec.model_id}", slug_ok and price_ok,
                         f"listed; canonical_slug {c[0] or '(none)'} {'= pin' if slug_ok else '!= pin ' + (e.pin or '(none)')}; "
                         f"${c[1]:.4f}/M {'<= registry' if price_ok else '> registry $' + str(e.spec.price_in)}" if c[1] is not None
                         else f"listed; canonical_slug {c[0] or '(none)'}; price not listed")
                    rc |= not (slug_ok and price_ok)
        if "cloudflare" in prov:
            if env("CLOUDFLARE_API_TOKEN") and env("CLOUDFLARE_ACCOUNT_ID"):
                h = {"Authorization": f"Bearer {env('CLOUDFLARE_API_TOKEN')}"}
                await get("Cloudflare token", "https://api.cloudflare.com/client/v4/user/tokens/verify", h)
                r = await get("Cloudflare Workers AI catalogue",
                              f"https://api.cloudflare.com/client/v4/accounts/{env('CLOUDFLARE_ACCOUNT_ID')}/ai/models/search?search=clef", h)
                if r is not None:
                    names = {str(m.get("name")) for m in r.json().get("result", [])}
                    for a in aliases:
                        e = MR.get(a)
                        if e.provider == "cloudflare":
                            ok = e.spec.model_id in names
                            line(f"  model {e.spec.model_id}", ok, "listed" if ok else "NOT listed")
                            rc |= not ok
            else:
                line("Cloudflare", False, "CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must both be set"); rc = 1
    return rc


async def paid_probes(aliases: list[str]) -> int:
    from jev_prompt_lab.cache import Cache
    rc = 0
    cache = Cache(data_dir() / "cache.sqlite")
    try:
        for alias in aliases:
            e = MR.get(alias)
            if not e.sendable:
                line(f"probe {alias}", None, f"status {e.status}")
                continue
            miss = [k for k in e.required_keys if not os.environ.get(k)]
            if miss:
                line(f"probe {alias}", False, f"{', '.join(miss)} not set"); rc = 1
                continue
            be = e.backend()
            try:
                rec = await be.send(TINY)
                rep = getattr(be, "cost_of", {}).pop(id(rec), None)
                usd = max(e.cost(rec.input_tokens, rec.output_tokens), rep or 0.0)
                cache.add_spend(rec.ts, alias, "RUN5_PROBE", rec.input_tokens, rec.output_tokens, usd)
                line(f"probe {alias}", True, f"{rec.input_tokens} in / {rec.output_tokens} out tokens, ${usd:.7f}, returned "
                                             f"{rec.model_returned or '-'}, argmax {rec.argmax()}")
            except Exception as ex:  # noqa: BLE001
                line(f"probe {alias}", False, f"{type(ex).__name__}: {str(ex)[:160]}"); rc = 1
            finally:
                await be.aclose()
    finally:
        cache.close()
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", choices=sorted(MR.BUNDLES), default="recommended")
    ap.add_argument("--models", default="", help="comma list (default: the bundle's sendable models)")
    ap.add_argument("--paid-probe", action="store_true", help="PAID (< $0.001 total): one tiny call per model")
    a = ap.parse_args(argv)
    load_env()
    aliases = [x.strip() for x in a.models.split(",") if x.strip()] or [m for m in MR.BUNDLES[a.bundle] if MR.get(m).sendable]
    print("keys required by " + ", ".join(aliases) + ": " + ", ".join(sorted({k for x in aliases for k in MR.get(x).required_keys})))
    rc = asyncio.run(free_checks(aliases))
    if a.paid_probe:
        rc |= asyncio.run(paid_probes(aliases))
    else:
        line("paid probes", None, "not run (pass --paid-probe once approved)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
