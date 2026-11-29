"""Run 9: generate the CLOSED synthetic datasets (pilot and full), then de-duplicate and validate them. Design and costs:
reports/run9/design.md. Specs: stages/run9_specs.py (WITHHELD from the public package; see the note below).

PUBLIC PACKAGE NOTE (decision-levers reproduce/, 2026-11-28). The generation code and its prompt templates are published
here unchanged except for this note and the guarded import below. The dataset specifications (stages/run9_specs.py: label
sets, one-line definitions and the private generation briefs) are WITHHELD, because the generators copied some of their
wording into the private items, which stay private. To build fresh private sets, write your own run9_specs.py next to this
file. It must define
    SPECS = {key: spec} for the keys kitchen80, opsdeck24, scotlease25, beamdesk14, where spec has "key", "title", "kind"
        (intent | tool | clause | routing), "instr" (two instruction wordings), "context", "glossary", "length"
        ({"unit", "buckets": [[lo, hi, weight], ...], "cap_chars"}), "personas", "styles", "test_shares" and "classes":
        a list of {"name", "definition", "brief", "near": [neighbour names]} (OpsDeck classes also carry "brand" and
        "function", the two words of the tool name);
    PILOT_CLASSES = {key: [three class names]};
    check_specs() -> list of problems (empty when the specs are consistent).
stages/run9.py reads the same SPECS (option names, instructions, OpsDeck name words).

    python -m jev_prompt_lab.stages.run9_generate --check-specs           # no API call
    python -m jev_prompt_lab.stages.run9_generate --plan                  # item counts and generation cost estimate; no call
    python -m jev_prompt_lab.stages.run9_generate --check-names           # D2 tool names vs PyPI / npm / open corpora (free GETs)
    python -m jev_prompt_lab.stages.run9_generate --probe                 # one tiny call per model (cents), checks params/billing
    python -m jev_prompt_lab.stages.run9_generate --pilot --cap 1.00      # PAID pilot: 3 classes per dataset, both generators
    python -m jev_prompt_lab.stages.run9_generate --full --approved-by-author --cap <usd>   # PAID full run (needs approval)

Models (OpenRouter chat completions; prices USD per 1M tokens read from openrouter.ai/api/v1/models on 2026-11-10 and
re-checked against the live catalogue before every paid run):
    generator A  anthropic/claude-haiku-5.5       0.10 / 0.50   (family Anthropic: backbone of no tested decision model)
    generator B  google/gemini-3.1-flash-lite     0.25 / 1.50   (family Google: backbone of no tested decision model)
    validator V  mistralai/mistral-large-2512     0.50 / 1.50   (a third family; labels every item blind)
Neither OpenAI (gpt-6-luna backs OpenAI Decisions and the chat model) nor Qwen (Decider, Microsoft-Decision-1, Kev-4B) is used.
Jev 1.13's backbone is undisclosed: the residual risk is in design.md Section 4.2.

Label rule (majority of three, per item): intended label (the generator's target), V's blind label and, only when V
disagrees, a blind label by the OTHER generator family (C). final = the label at least two of {intended, V, C} agree on;
relabelled if that is not the intended label; dropped if all three differ or the majority is UNCLEAR.

Leakage firewall: every OpenRouter request carries provider.data_collection = "deny" (only providers that do not store or
train on prompts); items are written only under --out (default experiments/run9_closed/); the item texts are never
printed in full by this module (logs show ids and counts) except the pilot's 5 examples per dataset written to examples.md
for the author. Spend: every call is written to the project spend ledger (cache.sqlite, stage RUN9_GEN_PILOT or RUN9_GEN,
alias gen:<model>) and to <out>/spend.jsonl; a run stops before any call that could take its own spend past --cap.
API keys are read from the environment / .env and never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..config import ROOT, data_dir, load_env
try:
    from .run9_specs import PILOT_CLASSES, SPECS, check_specs
except ImportError:     # withheld from the public package (see the note in the docstring)
    PILOT_CLASSES, SPECS = {}, {}
    SPECS_WITHHELD = ("stages/run9_specs.py is withheld from the public package: the generation briefs stay private because "
                      "the generators copied their wording into the private items. Write your own run9_specs.py (structure "
                      "in the module docstring) to build fresh private sets.")

    def check_specs() -> list[str]:
        return [SPECS_WITHHELD]

OR_CHAT = "https://openrouter.ai/api/v1/chat/completions"
OR_MODELS = "https://openrouter.ai/api/v1/models"
OUT_DEFAULT = ROOT / "experiments" / "run9_closed"

MODELS = {
    # pilot 1 (2026-11-10): Haiku spent 82,084 of 94,013 output tokens on reasoning and truncated its JSON; reasoning off
    "A": {"slug": "anthropic/claude-haiku-5.5", "family": "anthropic", "price_in": 0.10, "price_out": 0.50, "temperature": None,
          "reasoning_override": {"enabled": False}},
    # reasoning effort "low" spent 45 of 50 output tokens on reasoning in the probe (2026-11-10); "minimal" spends 0
    "B": {"slug": "google/gemini-3.1-flash-lite", "family": "google", "price_in": 0.25, "price_out": 1.50, "temperature": 1.0,
          "reasoning_override": {"effort": "minimal"}},
    "V": {"slug": "mistralai/mistral-large-2512", "family": "mistral", "price_in": 0.50, "price_out": 1.50, "temperature": 0.0},
}
OTHER = {"A": "B", "B": "A"}
TYPOS = {"intent": [("correct spelling", .70), ("one or two natural typos", .20), ("careless typing: several typos, no apostrophes", .10)],
         "tool": [("correct spelling", .75), ("one or two natural typos", .20), ("careless typing: several typos", .05)],
         "clause": [("correct spelling", .97), ("one small typo", .03)],
         "routing": [("correct spelling", .80), ("one or two natural typos", .15), ("careless typing: several typos", .05)]}
BATCH = {"intent": 10, "tool": 10, "clause": 6, "routing": 6}
MAXTOK = {"intent": 1200, "tool": 1800, "clause": 4000, "routing": 4500}
NEAR_FRAC = 0.30            # share of batches that are near-miss batches
SECONDARY_P = 0.05          # share of items asked to mention a second topic in passing (kept low; flagged)
TEST_N, POOL_PER_CLASS, OVERGEN = 1000, 100, 1.35
COS_TFIDF, COS_EMB, COS_OPEN = 0.90, 0.95, 0.90
UNCLEAR = "UNCLEAR"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(*parts) -> str:
    return hashlib.sha256("/".join(map(str, parts)).encode("utf-8")).hexdigest()


def rng(*parts) -> random.Random:
    return random.Random(int(sha("run9", *parts)[:16], 16))


def wchoice(r: random.Random, pairs):
    x, acc = r.random(), 0.0
    for v, w in pairs:
        acc += w
        if x <= acc:
            return v
    return pairs[-1][0]


# ------------------------------------------------------------------------------------------ sizes and shares

def test_quotas(spec: dict, n: int = TEST_N, min_per: int = 8) -> dict[str, int]:
    """Test items per class: balanced, or Zipf-like natural shares over a seeded class ranking (min `min_per`)."""
    names = [c["name"] for c in spec["classes"]]
    ts = spec["test_shares"]
    if ts == "balanced":
        w = {c: 1.0 for c in names}
    else:
        order = list(names)
        rng(spec["key"], "share-rank").shuffle(order)
        w = {c: 1.0 / (i + 1) ** ts["zipf"] for i, c in enumerate(order)}
    z = sum(w.values())
    q = {c: max(min_per, int(n * w[c] / z)) for c in names}
    # largest remainders to hit n exactly (only classes above the floor give or take)
    diff = n - sum(q.values())
    order = sorted(names, key=lambda c: -(n * w[c] / z - int(n * w[c] / z)))
    i = 0
    while diff != 0 and i < 10 * len(names):
        c = order[i % len(names)]
        if diff > 0:
            q[c] += 1; diff -= 1
        elif q[c] > min_per:
            q[c] -= 1; diff += 1
        i += 1
    return q


def plan_counts(overgen: float = OVERGEN) -> list[dict]:
    rows = []
    for k, s in SPECS.items():
        q = test_quotas(s)
        K = len(s["classes"])
        kept = TEST_N + POOL_PER_CLASS * K
        rows.append({"dataset": k, "classes": K, "test": TEST_N, "pool": POOL_PER_CLASS * K, "kept_target": kept,
                     "generate": int(math.ceil(kept * overgen)), "test_min": min(q.values()), "test_max": max(q.values()),
                     "kind": s["kind"]})
    return rows


# token assumptions for --plan (replaced by pilot measurements in design.md)
GEN_IN_PER_CALL = {"intent": 900, "tool": 1000, "clause": 1300, "routing": 1300}
OUT_PER_ITEM = {"intent": 22, "tool": 40, "clause": 150, "routing": 160}
VAL_IN_PER_CALL = {"intent": 4200, "tool": 1700, "clause": 2400, "routing": 1500}
VAL_BATCH = {"intent": 15, "tool": 15, "clause": 8, "routing": 8}


def plan_costs(overgen: float = OVERGEN, second_judge_rate: float = 0.20) -> list[dict]:
    rows = []
    for r in plan_counts(overgen):
        kind = r["kind"]
        n = r["generate"]
        calls = math.ceil(n / BATCH[kind])
        for g in ("A", "B"):
            m = MODELS[g]
            c = calls / 2
            tin, tout = c * GEN_IN_PER_CALL[kind], (n / 2) * (OUT_PER_ITEM[kind] + 12)
            rows.append({"dataset": r["dataset"], "step": f"generate ({m['slug']})", "items": n // 2, "calls": int(c),
                         "usd": tin * m["price_in"] / 1e6 + tout * m["price_out"] / 1e6})
        vcalls = math.ceil(n / VAL_BATCH[kind])
        vin = vcalls * (VAL_IN_PER_CALL[kind] + VAL_BATCH[kind] * OUT_PER_ITEM[kind])
        vout = n * 12
        m = MODELS["V"]
        rows.append({"dataset": r["dataset"], "step": f"validate ({m['slug']})", "items": n, "calls": vcalls,
                     "usd": vin * m["price_in"] / 1e6 + vout * m["price_out"] / 1e6})
        # second judge (the other generator) on the disagreements only
        sj = second_judge_rate
        p = (MODELS["A"]["price_in"] + MODELS["B"]["price_in"]) / 2
        po = (MODELS["A"]["price_out"] + MODELS["B"]["price_out"]) / 2
        rows.append({"dataset": r["dataset"], "step": "second judge (other generator, disagreements)", "items": int(n * sj),
                     "calls": int(vcalls * sj), "usd": sj * (vin * p / 1e6 + vout * po / 1e6)})
    return rows


# ------------------------------------------------------------------------------------------ spend ledger and guard

class Spend:
    """Per-run spend guard + ledger writer. The project ledger is the `spend` table of the response cache (cache.sqlite)."""

    def __init__(self, out: Path, stage: str, cap: float, write_ledger: bool = True):
        self.out, self.stage, self.cap = out, stage, cap
        self.run_usd = 0.0
        self.calls = 0
        self.cache = None
        if write_ledger:
            from ..cache import Cache
            self.cache = Cache(data_dir() / "cache.sqlite")
        self.path = out / "spend.jsonl"
        out.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()

    def ledger_total(self) -> float | None:
        if self.cache is None:
            return None
        return float(self.cache.db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0])

    def can_spend(self, est: float) -> bool:
        return self.run_usd + est <= self.cap

    async def add(self, role: str, slug: str, tin: int, tout: int, usd: float, reported: float | None, extra: dict):
        async with self.lock:
            self.run_usd += usd
            self.calls += 1
            if self.cache is not None:
                self.cache.add_spend(time.time(), f"gen:{slug}", self.stage, int(tin), int(tout), float(usd))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "stage": self.stage, "role": role, "model": slug, "in": tin, "out": tout,
                                    "usd": round(usd, 8), "usd_reported": reported, **extra}) + "\n")

    def close(self):
        if self.cache is not None:
            self.cache.close()


class CapReached(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ OpenRouter client

def _key() -> str:
    load_env()
    k = os.environ.get("OPENROUTER_API_KEY", "")
    if not k:
        raise RuntimeError("OPENROUTER_API_KEY is not set (run scripts\\setup_keys.ps1)")
    return k


def check_catalogue() -> list[str]:
    """FREE public GET: every model still listed, at a price no higher than MODELS (else refuse)."""
    import httpx
    d = {m["id"]: m for m in httpx.get(OR_MODELS, timeout=60).json()["data"]}
    probs = []
    for role, m in MODELS.items():
        e = d.get(m["slug"])
        if e is None:
            probs.append(f"{role} {m['slug']} not in the OpenRouter catalogue")
            continue
        p = e.get("pricing") or {}
        pin, pout = float(p.get("prompt") or 0) * 1e6, float(p.get("completion") or 0) * 1e6
        if pin > m["price_in"] + 1e-9 or pout > m["price_out"] + 1e-9:
            probs.append(f"{role} {m['slug']} price rose to {pin:.3f}/{pout:.3f}")
        m["canonical"] = e.get("canonical_slug", "")
    return probs


def _parse_json(txt: str):
    t = txt.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            return json.loads(m.group(0))
        raise


class Client:
    def __init__(self, spend: Spend, concurrency: int = 6):
        import httpx
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(120.0))
        self.sem = asyncio.Semaphore(concurrency)
        self.spend = spend
        self.key = _key()
        self.errors: list[dict] = []

    async def chat(self, role: str, system: str, user: str, max_tokens: int, seed: int, est_out: int, tag: dict) -> tuple[dict | None, dict]:
        m = MODELS[role]
        est = (len(system) + len(user)) / 3.5 * m["price_in"] / 1e6 + est_out * m["price_out"] / 1e6
        if not self.spend.can_spend(est * 1.5):
            raise CapReached(f"cap ${self.spend.cap:.2f}: run spend ${self.spend.run_usd:.4f} + est ${est:.4f}")
        body = {"model": m["slug"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": max_tokens, "response_format": {"type": "json_object"}, "seed": int(seed) % (2 ** 31 - 1),
                "provider": {"data_collection": "deny"}, "usage": {"include": True}}
        if m["temperature"] is not None:
            body["temperature"] = m["temperature"]
        if m.get("reasoning_override") is not None:
            body["reasoning"] = m["reasoning_override"]
        h = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "X-Title": "jev-prompt-lab run9"}
        ceil = os.environ.get("JPL_SPEND_CEILING_USD")
        if ceil and self.spend.cache is not None and self.spend.cache.total_spend() + est * 1.5 > float(ceil):
            raise CapReached(f"session ceiling ${float(ceil):.2f} (JPL_SPEND_CEILING_USD) reached")
        async with self.sem:
            data, meta = None, {}
            for attempt in range(7):
                try:
                    r = await self.http.post(OR_CHAT, headers=h, json=body)
                except Exception as e:           # network blip
                    meta = {"error": f"{type(e).__name__}"}
                    await asyncio.sleep(min(60, 2 ** (attempt + 1)))
                    continue
                if r.status_code in (408, 429, 500, 502, 503, 504):
                    meta = {"error": f"HTTP {r.status_code}"}
                    await asyncio.sleep(min(60, 2 ** (attempt + 1)) + random.random())
                    continue
                if r.status_code != 200:
                    meta = {"error": f"HTTP {r.status_code}: {r.text[:200]}"}
                    break
                data = r.json()
                break
        if data is None:
            self.errors.append({"role": role, **tag, **meta})
            return None, meta
        u = data.get("usage") or {}
        tin, tout = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        rtok = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        usd = tin * m["price_in"] / 1e6 + tout * m["price_out"] / 1e6
        rep = u.get("cost")
        rep = float(rep) if rep is not None else None
        await self.spend.add(role, m["slug"], tin, tout, max(usd, rep or 0.0), rep,
                             {"reasoning_tokens": rtok, "returned": data.get("model", ""), "provider": data.get("provider", ""),
                              **{k: v for k, v in tag.items() if k in ("dataset", "cls", "batch", "kind")}})
        meta = {"in": tin, "out": tout, "reasoning": rtok, "usd": usd, "usd_reported": rep, "returned": data.get("model", ""),
                "provider": data.get("provider", "")}
        try:
            content = data["choices"][0]["message"]["content"] or ""
            return _parse_json(content), meta
        except Exception as e:
            self.errors.append({"role": role, **tag, "error": f"parse: {type(e).__name__}"})
            return None, meta

    async def aclose(self):
        await self.http.aclose()


# ------------------------------------------------------------------------------------------ prompts

SYSTEM_GEN = ("You write realistic evaluation data for a text-classification benchmark. Every item you write must clearly "
              "belong to the target class. Write the way real people in the setting write, not the way the guidance is "
              "worded. Never use real brand, product, company, facility, court-case or person names: use only the invented "
              "names you are given, or generic words. Output JSON only.")

SYSTEM_VAL = ("You are a careful annotator. Assign each text to exactly one label from the label guide. Use the exact label "
              "names. If a text fits no label, or two labels equally well, answer UNCLEAR. Output JSON only.")

KIND_RULES = {
    "intent": "Each item is ONE message to the assistant with ONE request. No greetings longer than one word.",
    "tool": ("Each item is ONE request from an employee to the internal platform assistant. Do not name any tool from the "
             "catalogue; describe the need. Mention invented service or team names where natural."),
    "clause": ("Each item is ONE clause (or one numbered group of sub-clauses) of ONE type, without its heading. Use defined "
               "terms such as the Landlord, the Tenant, the Subjects, the Lease. Legal terms of art may appear as they "
               "would in a real lease, but do not add a heading or a label."),
    "routing": ("Each item is ONE support ticket written by the person named in its voice, describing their own problem. "
                "Do not say which team it should go to."),
}


def gen_prompt(spec: dict, cls: dict, n: int, slots: list[dict], near: str | None) -> str:
    unit = spec["length"]["unit"]
    nb = [c for c in spec["classes"] if c["name"] in cls["near"]]
    lines = [f"SETTING\n{spec['context']}\n{spec['glossary']}", "",
             f"TARGET CLASS: {cls['name']}", f"Private guidance (do not quote it): {cls['brief']}", "",
             "IT MUST NOT BE CONFUSED WITH:"]
    lines += [f"- {c['name']}: {c['definition']}" for c in nb]
    if near:
        nd = next(c for c in spec["classes"] if c["name"] == near)
        lines += ["", f"NEAR-MISS BATCH: every item must share vocabulary or context with '{near}' ({nd['definition']}), so "
                  "that a hasty reader might pick it, but a careful reader must still choose the target class without doubt."]
    lines += ["", f"WRITE {n} ITEMS, each with its own voice, style, length and spelling:"]
    for i, s in enumerate(slots, 1):
        extra = " It may mention one other topic in passing, but its purpose stays the target class." if s["secondary"] else ""
        lines.append(f"{i}. voice: {s['persona']}; style: {s['style']}; length: {s['lo']}-{s['hi']} {unit}; "
                     f"spelling: {s['typo']}.{extra}")
    lines += ["", "RULES: " + KIND_RULES[spec["kind"]] +
              " Vary vocabulary, openings, sentence structure and concrete details across items; no two items may start "
              "with the same three words; no quotation marks around the text; do not prefix an item with its item number "
              "from this list.",
              f'Return JSON: {{"items": [{{"text": "..."}}, ...]}} with exactly {n} items, in the order above.']
    return "\n".join(lines)


def val_prompt(spec: dict, texts: list[str]) -> str:
    g = [f"- {c['name']}: {c['definition']} Typical: {c['brief']}" for c in spec["classes"]]
    t = [f"[{i}] {x}" for i, x in enumerate(texts, 1)]
    return "\n".join([f"TASK: {spec['instr'][0]}", f"SETTING: {spec['context']}", "",
                      f"LABEL GUIDE ({len(spec['classes'])} labels):", *g, "", "TEXTS:", *t, "",
                      'Return JSON: {"labels": {"1": "<exact label name or UNCLEAR>", "2": "...", ...}} for every text.'])


# ------------------------------------------------------------------------------------------ generation

def make_slots(spec: dict, r: random.Random, n: int) -> list[dict]:
    out = []
    for _ in range(n):
        lo, hi, _w = wchoice(r, [((b[0], b[1], b[2]), b[2]) for b in spec["length"]["buckets"]])
        out.append({"persona": r.choice(spec["personas"]), "style": r.choice(spec["styles"]), "lo": lo, "hi": hi,
                    "typo": wchoice(r, TYPOS[spec["kind"]]), "secondary": r.random() < SECONDARY_P})
    return out


def batch_plan(spec: dict, cls: dict, gen: str, n_items: int, tag: str) -> list[dict]:
    """Batches for one (class, generator): size BATCH[kind]; NEAR_FRAC of them near-miss, cycling over `near`."""
    kind = spec["kind"]
    bs = BATCH[kind]
    nb = max(1, math.ceil(n_items / bs))
    r = rng(spec["key"], cls["name"], gen, tag, "plan")
    near_ix = set(r.sample(range(nb), k=max(1 if nb >= 2 else 0, round(nb * NEAR_FRAC))))
    out, left, j = [], n_items, 0
    for b in range(nb):
        n = min(bs, left)
        left -= n
        near = cls["near"][j % len(cls["near"])] if b in near_ix else None
        j += 1 if near else 0
        out.append({"dataset": spec["key"], "cls": cls["name"], "gen": gen, "batch": f"{tag}{b:03d}", "n": n, "near": near,
                    "slots": make_slots(spec, rng(spec["key"], cls["name"], gen, tag, b), n)})
    return out


async def run_batch(cl: Client, b: dict) -> list[dict]:
    spec = SPECS[b["dataset"]]
    cls = next(c for c in spec["classes"] if c["name"] == b["cls"])
    user = gen_prompt(spec, cls, b["n"], b["slots"], b["near"])
    seed = int(sha(b["dataset"], b["cls"], b["gen"], b["batch"])[:8], 16)
    est_out = b["n"] * (OUT_PER_ITEM[spec["kind"]] + 15)
    js, meta = await cl.chat(b["gen"], SYSTEM_GEN, user, MAXTOK[spec["kind"]], seed, est_out,
                             {"dataset": b["dataset"], "cls": b["cls"], "batch": b["batch"], "kind": "gen"})
    if not js:
        return []
    items = js.get("items") if isinstance(js, dict) else js
    out = []
    for i, it in enumerate(items or []):
        txt = it.get("text") if isinstance(it, dict) else (it if isinstance(it, str) else None)
        if not txt or not str(txt).strip():
            continue
        txt = " ".join(str(txt).split())
        cap = spec["length"]["cap_chars"]
        if len(txt) > cap:
            txt = txt[:cap].rsplit(" ", 1)[0] + " ..."
        s = b["slots"][i] if i < len(b["slots"]) else {}
        out.append({"uid": "r9-" + sha(b["dataset"], b["cls"], b["gen"], b["batch"], i)[:12], "dataset": b["dataset"],
                    "intended": b["cls"], "text": txt, "gen": b["gen"], "gen_model": MODELS[b["gen"]]["slug"],
                    "gen_returned": meta.get("returned", ""), "batch": b["batch"], "slot": i, "near_miss_of": b["near"],
                    "secondary_mention": bool(s.get("secondary")), "persona": s.get("persona"), "style": s.get("style"),
                    "len_target": [s.get("lo"), s.get("hi")], "typo": s.get("typo")})
    return out


# ------------------------------------------------------------------------------------------ open corpora (offline)

def open_texts(include_cfpb: bool = False) -> dict[str, list[str]]:
    """Texts of the open datasets the paper used, read offline from the local Hugging Face / download caches."""
    for v in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.setdefault(v, "1")
    from datasets import load_dataset
    from ..datasets import prod_ext as X
    out: dict[str, list[str]] = {}

    def hf(name, cfg, splits, col):
        txt = []
        for sp in splits:
            try:
                ds = load_dataset(name, cfg, split=sp) if cfg else load_dataset(name, split=sp)
                txt += [str(t) for t in ds[col]]
            except Exception as e:  # noqa: BLE001
                log(f"open corpus {name}/{sp}: {type(e).__name__}")
        return txt
    out["clinc150"] = hf("clinc/clinc_oos", "plus", ["train", "validation", "test"], "text")
    out["banking77"] = hf("PolyAI/banking77", None, ["train", "test"], "text")
    out["ledgar"] = hf("coastalcph/lex_glue", "ledgar", ["train", "validation", "test"], "text")
    out["tweetfin"] = hf("zeroshot/twitter-financial-news-topic", None, ["train", "validation"], "text")
    out["toxicchat"] = hf("lmsys/toxic-chat", "toxicchat0124", ["train", "test"], "user_input")
    try:
        out["massive_en"] = [t for t, _ in X._massive_all()["en"].values()]
    except Exception as e:  # noqa: BLE001
        log(f"open corpus massive: {type(e).__name__}")
    try:
        raw, _d, _k = X._raw_metatool(20)
        out["metatool"] = [t for t, _ in raw]
    except Exception as e:  # noqa: BLE001
        log(f"open corpus metatool: {type(e).__name__}")
    if include_cfpb:
        os.environ["HF_DATASETS_OFFLINE"] = "0"
        ds = load_dataset("Mouwiya/cfpb-consumer-complaints", split="train", streaming=True)
        out["cfpb"] = [str(r["consumer_complaint_narrative"]) for i, r in zip(range(80000), ds)
                       if r.get("consumer_complaint_narrative")]
    return out


# ------------------------------------------------------------------------------------------ QC: de-duplication

def dedupe(items: list[dict], open_corpus: dict[str, list[str]] | None, emb_dir: Path | None) -> dict:
    """Flags (never deletes) per item: exact / TF-IDF >= 0.9 duplicate of an earlier item of the same dataset (any class),
    embedding cos >= 0.95 duplicate, and TF-IDF >= 0.9 twin of any open-dataset text. Returns rates."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from ..datasets.prod import dedup_clusters, normalize_text
    stats = {}
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_ds[it["dataset"]].append(it)
    open_all = [t for v in (open_corpus or {}).values() for t in v]
    open_src = [k for k, v in (open_corpus or {}).items() for _ in v]
    vec = OT = None
    if open_all:                               # one vectorizer over every synthetic and open text
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
        vec.fit([it["text"] for it in items] + open_all)
        OT = vec.transform(open_all).tocsr().T.tocsc()
    emb = None
    if emb_dir is not None:
        try:
            from .r8_retrieval import DenseEmbedder
            emb = DenseEmbedder(cache_dir=emb_dir)
        except Exception as e:  # noqa: BLE001
            log(f"embedder unavailable ({type(e).__name__}); embedding de-dup skipped")
    for ds, its in by_ds.items():
        texts = [it["text"] for it in its]
        cid = dedup_clusters(texts, COS_TFIDF, cache=False)
        seen: dict[int, str] = {}
        for it, c in zip(its, cid):
            it["dup_of"] = seen.get(c)
            seen.setdefault(c, it["uid"])
            it["dup_cluster"] = f"{ds}-t{c}"
        n_tfidf = sum(1 for it in its if it["dup_of"])
        n_emb = n_emb90 = 0
        if emb is not None and len(its) > 1:
            V = emb.embed(texts)
            S = V @ V.T
            np.fill_diagonal(S, -1)
            for i, it in enumerate(its):
                j = int(np.argmax(S[i, :i])) if i > 0 else -1
                mx = float(S[i, j]) if j >= 0 else -1.0
                it["emb_max_prev"] = round(mx, 4)
                if mx >= COS_EMB and not it["dup_of"]:
                    it["dup_of"] = its[j]["uid"]; n_emb += 1
                full = float(S[i].max())
                it["emb_max_any"] = round(full, 4)
                n_emb90 += full >= 0.90
        n_open = 0
        if vec is not None:
            for s in range(0, len(its), 500):
                Sm = (vec.transform(texts[s:s + 500]).tocsr() @ OT).tocsr()
                for i, it in enumerate(its[s:s + 500]):
                    row = Sm.getrow(i)
                    if row.nnz:
                        j = int(row.indices[row.data.argmax()]); mx = float(row.data.max())
                    else:
                        j, mx = -1, 0.0
                    it["open_max_cos"] = round(mx, 4)
                    it["open_max_src"] = open_src[j] if j >= 0 else None
                    it["open_twin"] = mx >= COS_OPEN
                    n_open += it["open_twin"]
        n = len(its)
        stats[ds] = {"items": n, "dup_tfidf": n_tfidf, "dup_emb_extra": n_emb, "dup_rate": (n_tfidf + n_emb) / max(n, 1),
                     "emb_neighbour_ge_0.90_rate": n_emb90 / max(n, 1), "open_twins": n_open,
                     "open_max_cos_p50": _q([it.get("open_max_cos", 0) for it in its], .5),
                     "open_max_cos_p99": _q([it.get("open_max_cos", 0) for it in its], .99),
                     "exact_norm_dups": n - len({normalize_text(t) for t in texts})}
    return stats


def _q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


# ------------------------------------------------------------------------------------------ QC: label validation

async def label_batch(cl: Client, role: str, spec: dict, its: list[dict], key: str) -> None:
    names = {c["name"] for c in spec["classes"]}
    user = val_prompt(spec, [it["text"] for it in its])
    seed = int(sha(spec["key"], role, key)[:8], 16)
    try:
        js, _meta = await cl.chat(role, SYSTEM_VAL, user, 60 + 40 * len(its), seed, 15 * len(its),
                                  {"dataset": spec["key"], "batch": key, "kind": f"label-{role}"})
    except CapReached as e:
        log(f"STOP (labels): {e}")
        js = None
    labs = (js or {}).get("labels", {}) if isinstance(js, dict) else {}
    for i, it in enumerate(its, 1):
        v = labs.get(str(i)) if isinstance(labs, dict) else None
        v = str(v).strip() if v is not None else None
        if v not in names and v != UNCLEAR:
            # tolerate case / punctuation drift
            m = {re.sub(r"\W+", "", n.lower()): n for n in names}
            v = m.get(re.sub(r"\W+", "", (v or "").lower()), None if v is None else f"?{v}")
        it[f"label_{role}"] = v


async def validate(cl: Client, items: list[dict]) -> None:
    """V labels every non-duplicate item blind (batched, shuffled across classes); the other generator labels the
    items where V disagrees with the intended label; then the majority rule."""
    todo = [it for it in items if not it.get("dup_of") and not it.get("open_twin")]
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for it in todo:
        by_ds[it["dataset"]].append(it)
    jobs = []
    for ds, its in by_ds.items():
        spec = SPECS[ds]
        its = sorted(its, key=lambda x: sha("val", x["uid"]))
        bs = VAL_BATCH[spec["kind"]]
        jobs += [label_batch(cl, "V", spec, its[i:i + bs], f"V{i}") for i in range(0, len(its), bs)]
    await asyncio.gather(*jobs)
    # one retry pass for batches that failed (rate limits, parse errors), with smaller batches
    jobs = []
    for ds, its in by_ds.items():
        miss = [it for it in its if it.get("label_V") is None]
        if miss:
            log(f"[{ds}] re-validating {len(miss)} items whose V batch failed")
            jobs += [label_batch(cl, "V", SPECS[ds], miss[i:i + 5], f"Vr{i}") for i in range(0, len(miss), 5)]
    await asyncio.gather(*jobs)
    jobs = []
    for ds, its in by_ds.items():
        spec = SPECS[ds]
        bs = VAL_BATCH[spec["kind"]]
        for g in ("A", "B"):
            dis = sorted([it for it in its if it.get("label_V") != it["intended"] and OTHER[it["gen"]] == g],
                         key=lambda x: sha("val2", x["uid"]))
            jobs += [label_batch(cl, g, spec, dis[i:i + bs], f"C{g}{i}") for i in range(0, len(dis), bs)]
    await asyncio.gather(*jobs)
    for it in items:
        decide(it)


def decide(it: dict) -> None:
    if it.get("dup_of"):
        it["status"], it["final"] = "dup", None
        return
    if it.get("open_twin"):
        it["status"], it["final"] = "open_twin", None
        return
    v = it.get("label_V")
    if v is None:
        it["status"], it["final"] = "unvalidated", None
        return
    if v == it["intended"]:
        it["status"], it["final"], it["contested"] = "kept", it["intended"], False
        return
    c = it.get(f"label_{OTHER[it['gen']]}")
    votes = Counter(x for x in (it["intended"], v, c) if x)
    lab, k = votes.most_common(1)[0]
    if k >= 2 and lab != UNCLEAR and not str(lab).startswith("?"):
        it["final"] = lab
        it["status"] = "kept" if lab == it["intended"] else "relabelled"
        it["contested"] = True
    else:
        it["status"], it["final"], it["contested"] = "dropped", None, True


# ------------------------------------------------------------------------------------------ splits, reports

def assign_splits(items: list[dict], test_per_class: dict, pool_per_class: dict) -> None:
    """Within each (dataset, final class), kept items in a seeded order alternating generators: first the test quota,
    then the pool quota; the rest is surplus."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for it in items:
        if it.get("final"):
            by[(it["dataset"], it["final"])].append(it)
    for (ds, c), its in by.items():
        a = sorted([x for x in its if x["gen"] == "A"], key=lambda x: sha("split", x["uid"]))
        b = sorted([x for x in its if x["gen"] == "B"], key=lambda x: sha("split", x["uid"]))
        order = [x for pair in zip(a, b) for x in pair] + a[len(b):] + b[len(a):]
        nt, npool = test_per_class.get((ds, c), 0), pool_per_class.get((ds, c), 0)
        for i, it in enumerate(order):
            it["split"] = "test" if i < nt else ("pool" if i < nt + npool else "surplus")


def qc_report(items: list[dict], dstats: dict, spend: Spend | None, cl: Client | None) -> dict:
    rep = {"datasets": {}}
    for ds in sorted({it["dataset"] for it in items}):
        its = [it for it in items if it["dataset"] == ds]
        val = [it for it in its if it.get("label_V") is not None]
        agreeV = sum(it["label_V"] == it["intended"] for it in val)
        st = Counter(it["status"] for it in its)
        bygen = {}
        for g in ("A", "B"):
            vg = [it for it in val if it["gen"] == g]
            bygen[g] = {"generated": sum(it["gen"] == g for it in its), "validated": len(vg),
                        "agree_V": sum(it["label_V"] == it["intended"] for it in vg),
                        "agree_V_rate": (sum(it["label_V"] == it["intended"] for it in vg) / len(vg)) if vg else None,
                        "kept_final": sum(1 for it in its if it["gen"] == g and it.get("final"))}
        nm = [it for it in val if it.get("near_miss_of")]
        cls = Counter(it["final"] for it in its if it.get("final"))
        conf = Counter((it["intended"], it["label_V"]) for it in val if it["label_V"] != it["intended"])
        rep["datasets"][ds] = {
            "generated": len(its), "status": dict(st), "validated": len(val),
            "agree_V_rate": agreeV / len(val) if val else None,
            "near_miss_agree_V_rate": (sum(it["label_V"] == it["intended"] for it in nm) / len(nm)) if nm else None,
            "standard_agree_V_rate": ((agreeV - sum(it["label_V"] == it["intended"] for it in nm)) / (len(val) - len(nm)))
            if len(val) > len(nm) else None,
            "final_agree_rate": sum(1 for it in val if it.get("final") == it["intended"]) / len(val) if val else None,
            "kept_rate": sum(1 for it in its if it.get("final")) / len(its) if its else None,
            "by_generator": bygen, "class_balance_final": dict(cls),
            "disagreements": [{"intended": a, "validator": b, "n": n} for (a, b), n in conf.most_common(10)],
            "dedupe": dstats.get(ds, {}),
            "words_median": _q([len(it["text"].split()) for it in its], .5),
            "words_p10": _q([len(it["text"].split()) for it in its], .1),
            "words_p90": _q([len(it["text"].split()) for it in its], .9),
            "chars_median": _q([len(it["text"]) for it in its], .5)}
    if spend is not None:
        rep["spend_run_usd"] = round(spend.run_usd, 6)
        rep["calls"] = spend.calls
    if cl is not None:
        rep["errors"] = cl.errors[:50]
        rep["n_errors"] = len(cl.errors)
    return rep


def write_outputs(out: Path, items: list[dict], rep: dict, n_examples: int = 5) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    json.dump(rep, open(out / "qc_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # blind spot-check sheet for the author (label hidden; key in a separate file)
    kept = [it for it in items if it.get("final")]
    sheet = sorted(kept, key=lambda x: sha("sheet", x["uid"]))
    with open(out / "spotcheck_sheet.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "dataset", "text", "your_label"])
        for i, it in enumerate(sheet, 1):
            w.writerow([i, it["dataset"], it["text"], ""])
    with open(out / "spotcheck_key.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "uid", "dataset", "final", "intended", "gen", "near_miss_of", "status", "split"])
        for i, it in enumerate(sheet, 1):
            w.writerow([i, it["uid"], it["dataset"], it["final"], it["intended"], it["gen"], it.get("near_miss_of") or "",
                        it["status"], it.get("split", "")])
    # examples for the design doc: per dataset, seeded, mixing generators, one near-miss and one dropped/relabelled if any
    lines = ["# Run 9 pilot: example items (PRIVATE, do not publish)", ""]
    for ds in sorted({it["dataset"] for it in items}):
        its = [it for it in items if it["dataset"] == ds and it.get("status") in ("kept", "relabelled", "dropped")]
        r = rng(ds, "examples")
        pick = []
        for g in ("A", "B"):
            pool = [it for it in its if it["gen"] == g and it["status"] == "kept" and not it.get("near_miss_of")]
            pick += r.sample(pool, min(2, len(pool)))
        nm = [it for it in its if it["status"] == "kept" and it.get("near_miss_of") and it not in pick]
        bad = [it for it in its if it["status"] in ("dropped", "relabelled")]
        pick += r.sample(bad or nm, min(1, len(bad or nm)))
        lines.append(f"## {ds}")
        for it in pick[:n_examples]:
            tag = f"{it['status']}" + (f" -> {it['final']}" if it["status"] == "relabelled" else "")
            lines.append(f"* [{it['gen']}: {it['gen_model']}] intended **{it['intended']}**; validator {it.get('label_V')}"
                         + (f"; second judge {it.get('label_' + OTHER[it['gen']])}" if it.get('label_' + OTHER[it['gen']]) else "")
                         + (f"; near-miss of {it['near_miss_of']}" if it.get('near_miss_of') else "") + f"; {tag}")
            lines.append(f"  > {it['text']}")
        lines.append("")
    (out / "examples.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------------------------------ name collision check (D2)

def check_names(out: Path) -> list[dict]:
    """FREE GETs: does a D2 brand word or two-word name exist as a PyPI or npm package? Does it occur in any open corpus?"""
    import httpx
    spec = SPECS["opsdeck24"]
    corpus = " ".join(t.lower() for v in open_texts().values() for t in v)
    rows = []
    with httpx.Client(timeout=20) as h:
        for c in spec["classes"]:
            b, fn = c["brand"].lower(), c["function"].lower()
            cands = {"brand": b, "pair-hyphen": f"{b}-{fn}", "pair-joined": f"{b}{fn}"}
            row = {"name": c["name"]}
            for kind, q in cands.items():
                try:
                    row[f"pypi:{kind}"] = h.get(f"https://pypi.org/pypi/{q}/json").status_code == 200
                except Exception:  # noqa: BLE001
                    row[f"pypi:{kind}"] = None
                try:
                    row[f"npm:{kind}"] = h.get(f"https://registry.npmjs.org/{q}").status_code == 200
                except Exception:  # noqa: BLE001
                    row[f"npm:{kind}"] = None
            row["in_open_corpus:brand"] = re.search(rf"\b{re.escape(b)}\b", corpus) is not None
            row["in_open_corpus:pair"] = f"{b} {fn}" in corpus
            rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out / "name_check.json", "w", encoding="utf-8"), indent=1)
    return rows


# ------------------------------------------------------------------------------------------ drivers

def pilot_batches(extra_scale: int = 20) -> list[dict]:
    """Pilot: per dataset, 3 confusable classes; per (class, generator) 10 items (one standard and one near-miss batch of
    5, which split 5 test-like + 5 pool-like after QC). The FIRST class of each triple also gets `extra_scale` more items per
    generator (a scale probe for the duplicate rate at larger per-class counts)."""
    out = []
    for ds, classes in PILOT_CLASSES.items():
        spec = SPECS[ds]
        for ci, cname in enumerate(classes):
            cls = next(c for c in spec["classes"] if c["name"] == cname)
            for g in ("A", "B"):
                r = rng(ds, cname, g, "pilot")
                std = {"dataset": ds, "cls": cname, "gen": g, "batch": "p000", "n": 5, "near": None,
                       "slots": make_slots(spec, r, 5)}
                nm = {"dataset": ds, "cls": cname, "gen": g, "batch": "p001", "n": 5, "near": cls["near"][0],
                      "slots": make_slots(spec, r, 5)}
                out += [std, nm]
                if ci == 0 and extra_scale:
                    out += batch_plan(spec, cls, g, extra_scale, "s")
    return out


def full_batches(overgen: float = OVERGEN) -> list[dict]:
    out = []
    for ds, spec in SPECS.items():
        q = test_quotas(spec)
        for cls in spec["classes"]:
            need = int(math.ceil((q[cls["name"]] + POOL_PER_CLASS) * overgen))
            for g in ("A", "B"):
                out += batch_plan(spec, cls, g, int(math.ceil(need / 2)), "f")
    return out


async def generate(cl: Client, batches: list[dict]) -> list[dict]:
    items: list[dict] = []
    order = sorted(batches, key=lambda b: sha("order", b["dataset"], b["cls"], b["gen"], b["batch"]))

    done = [0]

    async def one(b):
        try:
            items.extend(await run_batch(cl, b))
        except CapReached as e:
            log(f"STOP: {e}")
        done[0] += 1
        if done[0] % 250 == 0:
            log(f"batches {done[0]}/{len(order)}; items {len(items)}; run spend ${cl.spend.run_usd:.4f}; errors {len(cl.errors)}")
    await asyncio.gather(*(one(b) for b in order))
    return items


async def probe(spend: Spend) -> None:
    cl = Client(spend, concurrency=3)
    try:
        for role in ("A", "B", "V"):
            js, meta = await cl.chat(role, "Output JSON only.", 'Return {"ok": true, "word": "<any English noun>"}', 50,
                                     1, 20, {"kind": "probe"})
            log(f"probe {role} {MODELS[role]['slug']}: parsed={bool(js)} in={meta.get('in')} out={meta.get('out')} "
                f"reasoning={meta.get('reasoning')} usd={meta.get('usd')} reported={meta.get('usd_reported')} "
                f"returned={meta.get('returned')} provider={meta.get('provider')} err={meta.get('error')}")
    finally:
        await cl.aclose()


async def pilot(out: Path, cap: float, open_corpus: bool = True) -> dict:
    spend = Spend(out, "RUN9_GEN_PILOT", cap)
    before = spend.ledger_total()
    from ..backends.decision_vendors import openrouter_balance
    bal0 = openrouter_balance()
    log(f"ledger before ${before:.6f}; OpenRouter balance before {bal0[0]} ({bal0[1]}); cap ${cap:.2f}")
    cl = Client(spend)
    try:
        items = await generate(cl, pilot_batches())
        log(f"generated {len(items)} items; run spend ${spend.run_usd:.4f}")
        json_lines(out / "raw.jsonl", items)
        oc = open_texts() if open_corpus else None
        dstats = dedupe(items, oc, Path.home() / ".jev-prompt-lab" / "run9_emb")
        await validate(cl, items)
        # pilot quotas: per class 10 test + rest pool (the scale-probe class keeps its extra items in the pool)
        tq = {(it["dataset"], it["final"]): 10 for it in items if it.get("final")}
        pq = {k: 10 ** 6 for k in tq}
        assign_splits(items, tq, pq)
        rep = qc_report(items, dstats, spend, cl)
    finally:
        await cl.aclose()
    after = spend.ledger_total()
    bal1 = openrouter_balance()
    rep.update({"ledger_before_usd": before, "ledger_after_usd": after, "openrouter_balance_before": bal0[0],
                "openrouter_balance_after": bal1[0], "openrouter_balance_method": bal1[1], "cap_usd": cap,
                "models": {k: {kk: vv for kk, vv in v.items()} for k, v in MODELS.items()}})
    n_kept = sum(1 for it in items if it.get("final"))
    rep["cost_per_generated_item_usd"] = spend.run_usd / max(len(items), 1)
    rep["cost_per_kept_item_usd"] = spend.run_usd / max(n_kept, 1)
    rep["cost_by_role"] = cost_by_role(out / "spend.jsonl")
    write_outputs(out, items, rep)
    spend.close()
    log(f"ledger after ${after:.6f}; run spend ${rep['spend_run_usd']:.4f}; OpenRouter balance after {bal1[0]}")
    return rep


def cost_by_role(path: Path) -> dict:
    agg: dict[str, dict] = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0, "usd": 0.0, "reasoning": 0})
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            a = agg[f"{r['role']}:{r['model']}:{r.get('kind', '')}"]
            a["calls"] += 1; a["in"] += r["in"]; a["out"] += r["out"]; a["usd"] += r["usd"]; a["reasoning"] += r.get("reasoning_tokens", 0)
    return dict(agg)


def json_lines(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


async def full(out: Path, cap: float) -> dict:
    spend = Spend(out, "RUN9_GEN", cap)
    log(f"ledger before ${spend.ledger_total():.6f}; cap ${cap:.2f}; ceiling {os.environ.get('JPL_SPEND_CEILING_USD')}")
    cl = Client(spend, concurrency=8)
    try:
        if (out / "raw.jsonl").exists():          # resume: generation already done
            items = [json.loads(l) for l in open(out / "raw.jsonl", encoding="utf-8")]
            log(f"resuming from raw.jsonl: {len(items)} items")
        else:
            items = await generate(cl, full_batches())
            json_lines(out / "raw.jsonl", items)
        log(f"generated {len(items)} items; run spend ${spend.run_usd:.4f}")
        try:
            oc = open_texts(include_cfpb=True)
        except Exception as e:  # noqa: BLE001
            log(f"CFPB stream unavailable ({type(e).__name__}); open-corpus check without CFPB")
            oc = open_texts(include_cfpb=False)
        dstats = dedupe(items, oc, Path.home() / ".jev-prompt-lab" / "run9_emb")
        log(f"dedupe done: {json.dumps(dstats)[:600]}")
        await validate(cl, items)
        json_lines(out / "validated.jsonl", items)
        tq, pq = {}, {}
        for ds, spec in SPECS.items():
            for c, n in test_quotas(spec).items():
                tq[(ds, c)] = n
                pq[(ds, c)] = POOL_PER_CLASS
        assign_splits(items, tq, pq)
        rep = qc_report(items, dstats, spend, cl)
    finally:
        await cl.aclose()
    write_outputs(out, items, rep)
    spend.close()
    return rep


def main(argv=None):
    if not SPECS:
        raise SystemExit(SPECS_WITHHELD)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-specs", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--check-names", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--approved-by-author", action="store_true")
    ap.add_argument("--cap", type=float, default=1.00)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-open-corpus", action="store_true")
    a = ap.parse_args(argv)
    if a.check_specs or a.plan:
        probs = check_specs()
        print("spec problems:", probs or "none")
        if a.plan:
            for r in plan_counts():
                print(r)
            tot = 0.0
            for r in plan_costs():
                tot += r["usd"]
                print(f"{r['dataset']:12s} {r['step']:52s} items={r['items']:6d} calls={r['calls']:5d} ${r['usd']:.3f}")
            print(f"TOTAL generation + validation estimate ${tot:.2f}")
        return
    if a.check_names:
        for r in check_names(a.out or OUT_DEFAULT):
            print(r)
        return
    if a.probe or a.pilot or a.full:
        probs = check_catalogue()
        if probs:
            raise SystemExit("catalogue check failed: " + "; ".join(probs))
    if a.probe:
        sp = Spend(a.out or OUT_DEFAULT / "pilot", "RUN9_GEN_PILOT", a.cap)
        asyncio.run(probe(sp))
        log(f"probe spend ${sp.run_usd:.6f}")
        sp.close()
        return
    if a.pilot:
        rep = asyncio.run(pilot(a.out or OUT_DEFAULT / "pilot", a.cap, open_corpus=not a.no_open_corpus))
        print(json.dumps({k: v for k, v in rep.items() if k != "datasets"}, indent=1, default=str))
        for ds, r in rep["datasets"].items():
            print(ds, {k: r[k] for k in ("generated", "status", "agree_V_rate", "near_miss_agree_V_rate", "final_agree_rate",
                                         "kept_rate")}, "dedupe:", r["dedupe"])
        return
    if a.full:
        if not a.approved_by_author:
            raise SystemExit("--full needs --approved-by-author (the author approves design.md and the cost table first)")
        rep = asyncio.run(full(a.out or OUT_DEFAULT / "full", a.cap))
        print(json.dumps({k: v for k, v in rep.items() if k != "datasets"}, indent=1, default=str))
        return
    ap.print_help()


if __name__ == "__main__":
    sys.exit(main())
