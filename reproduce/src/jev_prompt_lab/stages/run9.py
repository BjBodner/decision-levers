"""Run 9: open vs CLOSED (held-out synthetic) datasets on Jev 1.13, a starter battery of 8 techniques plus the names
experiment. LOCAL pre-registration: reports/preregistration_run9.md. Design: reports/run9/design.md.

Every request is built by Run 8's own builder (stages/run8.cond_arm) on a Run 8-style dataset object, so an arm is the SAME
definition on open and closed data, and every open request that Run 8 already sent is a cache hit (cost 0). Only the names
experiment (one-word / two-word names) adds builders here (`extra_arm`).

    python -m jev_prompt_lab.stages.run9 --blind-defs     # PAID (cents): blind one-line definitions from label names only
    python -m jev_prompt_lab.stages.run9 --dry            # build every request; cached vs new; cost; writes the manifest
    python -m jev_prompt_lab.stages.run9 --live           # PAID; refuses unless the manifest verifies; 20-request pilot
    python -m jev_prompt_lab.stages.run9 --analyze        # cache only: effects, tables, plots

Open datasets = Run 8's fresh items (CLINC-V 1,500; LEDGAR 555 in scope; MetaTool 399), built by run8.assemble('analyze').
Closed datasets = experiments/run9_closed/full/items.jsonl (test split; pool split = the kNN pool, 100 per class).

Observation tags use the key 'r9_item' (NOT 'item_id'), so the never-sent scans of Runs 3 to 8 (datasets/run3.sent_scan,
which read 'item_id') do not see Run 9's requests, and Run 8's --analyze stays reproducible.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env
from ..datasets.base import Item
from ..screen import rename_arm, single
from ..types import Request

STAGE, TAG, REF = "RUN9", "RUN9_", "jev-1.13"
OPEN = ("clinc_v", "ledgar", "metatool")
CLOSED = ("kitchen80", "opsdeck24", "scotlease25", "beamdesk14")
PAIR = {"kitchen80": "clinc_v", "opsdeck24": "metatool", "scotlease25": "ledgar", "beamdesk14": None}
LABEL = {"clinc_v": "CLINC150 (V)", "ledgar": "LEDGAR", "metatool": "MetaTool", "kitchen80": "KitchenOps-80",
         "opsdeck24": "OpsDeck-24", "scotlease25": "ScotLease-25", "beamdesk14": "BeamDesk-14"}
N_ALL = {"clinc_v": 1500}           # first n items (Run 8's Jev cells); others: every item
N_WRAP = 400                        # wrapper cells: first 400 items, paraphrase 0 (Run 8 arm 7)
PARAS = 2
CLOSED_DIR = ROOT / "experiments" / "run9_closed" / "full"
POST = ROOT / "registry_post" / "run9"
MANIFEST = POST / "run9_manifest.json"
BLIND_DEFS = POST / "run9_blind_definitions.json"
RESULTS = ROOT / "experiments" / "results"
REPORT = ROOT / "reports" / "run9"
FIG = ROOT / "experiments" / "figures" / "run9"
PILOT = 20
CONC = 24
B_WILD = 9999
SEED = 20261121
TARGET_USD = 30.0

X3C = ("x3_clean", "x3_dist2", "x3_dist3", "x3_same2", "x3_same3")
CORE = ("bare", "knn100", "ids", "nc30", "names_defs", "shares_true")
WRAP = tuple([f"persona_s{j}" for j in range(5)] + [f"polite_s{j}" for j in range(5)])
EXP2 = {"metatool": ("w1", "w2", "w2_defs", "ids_defs"), "opsdeck24": ("w1_func", "w1_brand", "ids_defs")}

# The 8 techniques (coordinator, 2026-11-10): treatment conds (mean) minus control conds (mean); 'wrap' = para 0 on the
# first N_WRAP items; 'x3' = items with exactly three gold-labelled examples shown (Run 4's X3 rule).
TECH = {
    "D1": ("Retrieved kNN-20 examples vs bare", ("knn100",), ("bare",), "all"),
    "D2": ("Cryptic ids vs readable names", ("ids",), ("bare",), "all"),
    "D3": ("Three wrong labels vs three correct (display)", ("x3_dist3",), ("x3_clean",), "x3"),
    "D4": ("One rival vs distinct rivals (k = 2, 3)", ("x3_same2", "x3_same3"), ("x3_dist2", "x3_dist3"), "x3"),
    "D5": ("30% confusable pool noise vs clean pool", ("nc30",), ("knn100",), "all"),
    "N1": ("Descriptions on readable names vs names", ("names_defs",), ("bare",), "all"),
    "N2": ("True class shares stated vs none", ("shares_true",), ("bare",), "all"),
    "N3": ("Persona and politeness wrappers vs bare", WRAP, ("bare",), "wrap"),
}
EXP2_TECH = {
    "metatool": {"E1": ("One-word vs two-word names", ("w1",), ("w2",)),
                 "E2": ("Two-word + description vs two-word", ("w2_defs",), ("w2",)),
                 "E3": ("Two-word vs original names", ("w2",), ("bare",)),
                 "E4": ("Ids + description vs names + description", ("ids_defs",), ("names_defs",))},
    "opsdeck24": {"E1": ("One-word (function word) vs two-word names", ("w1_func",), ("bare",)),
                  "E2": ("Two-word + description vs two-word", ("names_defs",), ("bare",)),
                  "E5": ("One-word (brand word) vs two-word names", ("w1_brand",), ("bare",)),
                  "E4": ("Ids + description vs names + description", ("ids_defs",), ("names_defs",))},
}

# MetaTool names (fixed before any Run 9 request): two-word = the CamelCase words, at most two content words, with 'Tool'
# kept when it is the only other word; one-word = the first content word, or the second when the first collides.
MT_TWO = {"ChartTool": "Chart Tool", "CourseTool": "Course Tool", "FinanceTool": "Finance Tool",
          "HousePurchasingTool": "House Purchasing", "HouseRentingTool": "House Renting", "JobTool": "Job Tool",
          "MusicTool": "Music Tool", "NewsTool": "News Tool", "PDF&URLTool": "PDF URL", "ProductSearch": "Product Search",
          "RepoTool": "Repo Tool", "ResearchFinder": "Research Finder", "ResearchHelper": "Research Helper",
          "SEOTool": "SEO Tool", "TripAdviceTool": "Trip Advice", "TripTool": "Trip Tool", "URLTool": "URL Tool",
          "VideoSummarizeTool": "Video Summarize", "WeatherTool": "Weather Tool", "WebsiteTool": "Website Tool"}
MT_ONE = {"ChartTool": "Chart", "CourseTool": "Course", "FinanceTool": "Finance", "HousePurchasingTool": "Purchasing",
          "HouseRentingTool": "Renting", "JobTool": "Job", "MusicTool": "Music", "NewsTool": "News", "PDF&URLTool": "PDF",
          "ProductSearch": "Product", "RepoTool": "Repo", "ResearchFinder": "Finder", "ResearchHelper": "Helper",
          "SEOTool": "SEO", "TripAdviceTool": "Advice", "TripTool": "Trip", "URLTool": "URL", "VideoSummarizeTool": "Video",
          "WeatherTool": "Weather", "WebsiteTool": "Website"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(*parts) -> str:
    return hashlib.sha256("/".join(map(str, parts)).encode("utf-8")).hexdigest()


def fhash(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


# ============================================================================================ blind definitions
BLIND_RULES = ("Write ONE plain sentence of at most 18 words for each label: what a text of that class is about or asks for. "
               "You see only the label names. Never write another label's name. Output JSON {\"definitions\": {label: sentence}}.")


async def _blind_defs_async(cap: float) -> dict:
    from . import run9_generate as G
    from .run9_specs import SPECS
    from . import run8 as R8
    tasks = {"clinc_v": ("intent labels of a virtual assistant (banking, travel, kitchen, home, work, small talk and more)",
                         R8.clinc_dev()["opts"])}
    for k in ("kitchen80", "scotlease25", "beamdesk14"):
        s = SPECS[k]
        tasks[k] = ({"kitchen80": "request types of staff messages to an assistant in commercial restaurant kitchens",
                     "scotlease25": "clause types of Scottish commercial leases",
                     "beamdesk14": "support teams that handle user tickets at a synchrotron light source"}[k],
                    [c["name"] for c in s["classes"]])
    sp = G.Spend(POST, "RUN9_DEFS", cap)
    cl = G.Client(sp, concurrency=4)
    out = {"_meta": {"procedure": "Run 3's blind procedure, by a model of a third family (mistralai/mistral-large-2512, via "
                                  "OpenRouter, data_collection deny): label NAMES only, one sentence of at most 18 words, no "
                                  "other label's name; checked here (a definition naming another label is dropped and its "
                                  "label falls back to a re-ask once, then to the label name itself).",
                     "date": time.strftime("%Y-%m-%d")}}
    try:
        for k, (what, names) in tasks.items():
            defs = {}
            for i in range(0, len(names), 40):
                chunk = names[i:i + 40]
                user = f"The labels are {what}.\n{BLIND_RULES}\nLABELS:\n" + "\n".join(chunk)
                js, _m = await cl.chat("V", "Output JSON only.", user, 3000, i + 1, 40 * 30, {"kind": "blind-defs", "dataset": k})
                got = (js or {}).get("definitions", {}) if isinstance(js, dict) else {}
                for n in chunk:
                    t = str(got.get(n, "")).strip()
                    others = [o for o in names if o != n and len(o) > 3 and o.lower() in t.lower()]
                    if t and not others:
                        defs[n] = t
            miss = [n for n in names if n not in defs]
            n_miss = len(miss)
            for rnd in range(3):            # re-ask, listing the words that must not appear (other labels' names)
                if not miss:
                    break
                ban = sorted({o for o in names if len(o) > 3})
                user = (f"The labels are {what}.\n{BLIND_RULES}\nThese words and phrases must NOT appear anywhere in a "
                        f"definition, except the label's own name: {', '.join(ban)}.\nLABELS:\n" + "\n".join(miss))
                js, _m = await cl.chat("V", "Output JSON only.", user, 3000, 999 + rnd, 40 * 30, {"kind": "blind-defs", "dataset": k})
                got = (js or {}).get("definitions", {}) if isinstance(js, dict) else {}
                for n in miss:
                    t = str(got.get(n, "")).strip()
                    others = [o for o in names if o != n and len(o) > 3 and o.lower() in t.lower()]
                    if t and not others:
                        defs[n] = t
                miss = [n for n in names if n not in defs]
            for n in miss:
                defs[n] = n.replace("_", " ")
            out["_meta"].setdefault("fallback_to_name", {})[k] = list(miss)
            miss = [None] * n_miss
            out[k] = {n: defs[n] for n in names}
            log(f"[{k}] {len(names)} blind definitions ({len(miss)} re-asked)")
    finally:
        await cl.aclose()
        sp.close()
    out["_meta"]["usd"] = sp.run_usd
    POST.mkdir(parents=True, exist_ok=True)
    BLIND_DEFS.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


# ============================================================================================ datasets
def closed_ds(key: str, emb):
    """Run 8 DS object for a closed dataset: dev namespace = (options in spec order, the two instructions, pool = the pool
    split, 100 per class), items = the test split in a seeded order. Gold = the validated final label."""
    from . import run8 as R8
    from .r8_retrieval import make_ns
    from .run9_specs import SPECS
    s = SPECS[key]
    opts = [c["name"] for c in s["classes"]]
    rows = [json.loads(l) for l in open(CLOSED_DIR / "items.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["dataset"] == key and r.get("final")]
    pool = {o: [] for o in opts}
    for r in sorted((r for r in rows if r.get("split") == "pool"), key=lambda r: sha("r9pool", r["uid"])):
        pool[r["final"]].append(r["text"])
    test = sorted((r for r in rows if r.get("split") == "test"), key=lambda r: sha("r9order", key, r["uid"]))
    dev = {"name": key, "opts": opts, "instr": list(s["instr"]), "pool": pool, "items": [], "license": "private (Run 9)",
           "note": s["title"]}
    crit = {o: None for o in opts}
    items = [Item(f"{key}-test-{r['uid']}", Request(state=r["text"], qtype="choice", instructions=s["instr"][0],
                                                     criteria=dict(crit)), r["final"], "private", "Run 9 closed synthetic",
                  {"cluster": r["final"], "gen": r["gen"], "near_miss_of": r.get("near_miss_of"),
                   "contested": bool(r.get("contested"))}) for r in test]
    d = R8.DS(key, dev, items, {"key": key, "src": str(CLOSED_DIR / "items.jsonl"), "pool_counts": {o: len(v) for o, v in pool.items()}})
    d.nt = make_ns(dev, "tfidf")
    d.nt.items = list(items)
    emb.embed([t for o in opts for t in pool[o]] + [it.request.state for it in items])
    d.nd = make_ns(dev, "dense", emb)
    d.nd.items = list(items)
    d.meta["sealed_texts"] = [it.request.state for it in items]
    from .run9_generate import test_quotas
    q = test_quotas(s)
    d.meta["design_shares"] = {o: q[o] / sum(q.values()) for o in opts}
    return d


def bundle(log=log):
    """Open DS objects exactly as Run 8 --analyze builds them, plus the closed ones; pools set up by run8.setup_pools."""
    from . import run8 as R8
    from .r8_retrieval import default_embedder
    from .run9_specs import SPECS
    bd = R8.assemble("analyze", keys=OPEN, log=log)
    emb = default_embedder()
    for k in CLOSED:
        if not (CLOSED_DIR / "items.jsonl").exists():
            log(f"[{k}] closed items not generated yet: skipped (test mode)")
            continue
        bd.ds[k] = closed_ds(k, emb)
        R8.setup_pools(bd, k, log)
        log(f"[{k}] {len(bd.ds[k].dev['opts'])} options; {len(bd.ds[k].items)} test items; pool "
            f"{sum(len(v) for v in bd.ds[k].dev['pool'].values())}")
    blind = json.loads(BLIND_DEFS.read_text(encoding="utf-8")) if BLIND_DEFS.exists() else {}
    for k, d in bd.ds.items():
        if k == "clinc_v":
            d.defs = blind.get("clinc_v")
            n = {o: len(v) for o, v in d.dev["pool"].items()}      # CLINC train is balanced: population shares = uniform
            z = sum(n.values())
            d.prior = {o: n[o] / z for o in d.dev["opts"]}
        elif k in CLOSED:
            if k == "opsdeck24":
                d.defs = {c["name"]: c["definition"] for c in SPECS[k]["classes"]}   # the catalogue descriptions
            else:
                d.defs = (blind.get(k) or None)
            d.meta["authored_defs"] = {c["name"]: c["definition"] for c in SPECS[k]["classes"]}
            d.prior = d.meta["design_shares"]
        # LEDGAR / MetaTool: d.defs and d.prior exactly as Run 8 (Run 3 blind definitions / MetaTool's own; class_prior3)
    for k in OPEN:
        if N_ALL.get(k):
            bd.ds[k].items = bd.ds[k].items[: N_ALL[k]]
    return bd


# ============================================================================================ requests
def extra_arm(d, cond: str, item, para: int):
    """Names experiment builders (new in Run 9). Probabilities come back keyed by the TRUE class."""
    b = d.nd.base(item, para)
    if d.key == "metatool":
        mp = {"w1": MT_ONE, "w2": MT_TWO, "w2_defs": MT_TWO}[cond]
        crit = {mp[o]: (d.defs[o] if cond == "w2_defs" else v) for o, v in b.criteria.items()}
    else:
        from .run9_specs import SPECS
        cl = {c["name"]: c for c in SPECS["opsdeck24"]["classes"]}
        att = {"w1_func": "function", "w1_brand": "brand"}[cond]
        mp = {o: cl[o][att] for o in b.criteria}
        crit = {mp[o]: v for o, v in b.criteria.items()}
    assert len(set(mp.values())) == len(mp), "renaming must be a bijection"
    return rename_arm(replace(b, criteria=crit), {v: k for k, v in mp.items()})


def arm_of(d, cond: str, item, para: int):
    from . import run8 as R8
    if cond in ("w1", "w2", "w2_defs", "w1_func", "w1_brand"):
        return extra_arm(d, cond, item, para)
    return R8.cond_arm(d, cond, item, para)


def conds_of(k: str) -> list[tuple[str, str, int]]:
    """(cond, item set, paras)."""
    out = [(c, "all", PARAS) for c in CORE] + [(c, "x3", PARAS) for c in X3C] + [(c, "wrap", 1) for c in WRAP]
    out += [(c, "all", PARAS) for c in EXP2.get(k, ())]
    return out


def items_of(bd, k: str, which: str) -> list:
    from . import run8 as R8
    d = bd.ds[k]
    if which == "wrap":
        return d.items[:N_WRAP]
    if which == "x3":
        return [it for it in d.items if R8.x3_feasible(d, it)]
    return d.items


def build_tasks(bd) -> dict:
    """key -> list of (cache key, request, rep, tag, cond, item id, para, arm)."""
    from . import run8 as R8
    cid = R8._entry(REF).cache_id
    out = {}
    for k in OPEN + CLOSED:
        if k not in bd.ds:
            continue
        d = bd.ds[k]
        rows = []
        for cond, which, paras in conds_of(k):
            if cond == "names_defs" and not d.defs:
                continue
            if cond == "shares_true" and not d.prior:
                continue
            for it in items_of(bd, k, which):
                for para in range(paras):
                    arm = arm_of(d, cond, it, para)
                    for j, rq in enumerate(arm.reqs):
                        tag = {"tech": f"{TAG}{k}_{cond}", "arm": "t", "k": j, "r9_item": it.id, "para": para, "gold": it.gold,
                               "rep": arm.rep, "model": REF}
                        rows.append((cache_key(cid, rq, arm.rep), rq, arm.rep, tag, cond, it.id, para, arm))
        out[k] = rows
        log(f"[{k}] {len(rows):,} requests")
    return out


def est_usd(rq) -> float:
    from ..budget import estimate_tokens
    return estimate_tokens(rq, "jev-1.13.0") * 0.042 / 1e6


# ============================================================================================ manifest
CODE = ("src/jev_prompt_lab/stages/run9.py", "src/jev_prompt_lab/stages/run9_generate.py",
        "src/jev_prompt_lab/stages/run9_specs.py", "src/jev_prompt_lab/stages/run8.py")


def manifest_of(bd, tasks) -> dict:
    m = {"stage": STAGE, "model": REF, "techniques": {k: list(v[:3]) for k, v in TECH.items()},
         "exp2": {k: {t: list(v) for t, v in d.items()} for k, d in EXP2_TECH.items()},
         "code": {p: fhash(ROOT / p) for p in CODE},
         "closed_items_sha256": fhash(CLOSED_DIR / "items.jsonl"),
         "blind_defs_sha256": fhash(BLIND_DEFS) if BLIND_DEFS.exists() else None, "datasets": {}}
    for k, rows in tasks.items():
        d = bd.ds[k]
        m["datasets"][k] = {"items": len(d.items), "item_ids_sha256": sha(*[it.id for it in d.items]),
                            "texts_sha256": sha(*[str(it.request.state) for it in d.items]),
                            "requests": len(rows), "unique_requests": len({r[0] for r in rows}),
                            "requests_sha256": sha(*sorted({r[0] for r in rows})),
                            "options": len(d.dev["opts"]), "has_defs": bool(d.defs), "has_prior": bool(d.prior)}
    return m


def write_manifest(m: dict) -> None:
    POST.mkdir(parents=True, exist_ok=True)
    m = dict(m, frozen_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    MANIFEST.write_text(json.dumps(m, indent=1), encoding="utf-8")


def verify_manifest(m_now: dict) -> list[str]:
    if not MANIFEST.exists():
        return ["no manifest: run --dry first"]
    fz = json.loads(MANIFEST.read_text(encoding="utf-8"))
    probs = []
    for p, h in fz["code"].items():
        if m_now["code"].get(p) != h:
            probs.append(f"code changed since the freeze: {p}")
    for key in ("closed_items_sha256", "blind_defs_sha256"):
        if fz[key] != m_now[key]:
            probs.append(f"{key} changed")
    for k, v in fz["datasets"].items():
        for f in ("item_ids_sha256", "texts_sha256", "requests_sha256"):
            if m_now["datasets"].get(k, {}).get(f) != v[f]:
                probs.append(f"{k}: {f} differs")
    return probs


# ============================================================================================ sending
async def send_all(bd, tasks, cache, cap_usd: float, on_done) -> dict:
    """ONE process, one event loop: every dataset's new requests at once (shared semaphore). The first PILOT new requests,
    stratified over datasets and conditions, go alone. When a dataset's requests are all in, on_done(key) analyses it."""
    from . import run8 as R8
    from ..budget import BudgetError, BudgetGuard
    e = R8._entry(REF)
    be = e.backend()
    guard = BudgetGuard(cache)
    sem = asyncio.Semaphore(CONC)
    spent = [0.0]
    stop = {"err": None}
    fails = Counter()
    seen = set()
    new = {}
    for k, rows in tasks.items():
        lst = []
        for r in rows:
            if r[0] in seen:
                continue
            seen.add(r[0])
            if cache.get(r[0]) is None:
                lst.append(r)
        random.Random(f"r9send/{k}").shuffle(lst)
        new[k] = lst
    log("new requests: " + ", ".join(f"{k} {len(v):,}" for k, v in new.items()))

    async def one(r, final=False):
        if stop["err"]:
            return False
        async with sem:
            try:
                guard.check(STAGE, 0.0)
                if spent[0] > cap_usd:
                    raise BudgetError(f"Run 9 cap ${cap_usd:.2f} reached (spent ${spent[0]:.4f})")
                rec = await be.send(r[1])
            except BudgetError as ex:
                stop["err"] = ex
                return False
            except Exception as ex:  # noqa: BLE001
                if type(ex).__name__ == "ModelIdMismatch":
                    stop["err"] = ex
                    return False
                fails[f"{type(ex).__name__}: {str(ex)[:100]}"] += 1
                return False
            usd = e.cost(rec.input_tokens, rec.output_tokens)
            cache.put(r[0], REF, e.cache_id, STAGE, r[3], rec)
            cache.add_spend(rec.ts, REF, STAGE, rec.input_tokens, rec.output_tokens, usd)
            spent[0] += usd
            return True

    def observe(k):
        for r in tasks[k]:
            cache.observe(STAGE, REF, r[0], r[3])
        cache.flush()

    try:
        # pilot: PILOT new requests, round-robin over (dataset, cond)
        by = defaultdict(list)
        for k, lst in new.items():
            for r in lst:
                by[(k, r[4])].append(r)
        pilot = []
        keys = sorted(by)
        while len(pilot) < min(PILOT, sum(len(v) for v in by.values())):
            for kk in keys:
                if by[kk] and len(pilot) < PILOT:
                    pilot.append(by[kk].pop(0))
        if pilot:
            ok = await asyncio.gather(*(one(r) for r in pilot))
            if stop["err"] or not all(ok):
                raise SystemExit(f"PILOT FAILED: {stop['err'] or dict(fails)}")
            log(f"pilot of {len(pilot)} OK; ${spent[0]:.5f}")
        pk = {r[0] for r in pilot}

        async def dataset(k):
            rest = [r for r in new[k] if r[0] not in pk]
            failed = []
            for i in range(0, len(rest), 400):
                chunk = rest[i:i + 400]
                res = await asyncio.gather(*(one(r) for r in chunk))
                failed += [r for r, okk in zip(chunk, res) if not okk]
                if stop["err"]:
                    return
            if failed and not stop["err"]:
                log(f"[{k}] re-sending {len(failed)} failed requests once")
                await asyncio.gather(*(one(r, True) for r in failed))
            observe(k)
            log(f"[{k}] done; run spend so far ${spent[0]:.4f}; failures {sum(fails.values())}")
            try:
                on_done(k)
            except Exception as ex:  # noqa: BLE001
                log(f"[{k}] progress analysis failed: {type(ex).__name__}: {ex}")
        order = sorted(new, key=lambda k: len(new[k]))
        await asyncio.gather(*(dataset(k) for k in order))
    finally:
        await be.aclose()
        cache.flush()
    if stop["err"]:
        raise SystemExit(f"STOPPED: {type(stop['err']).__name__}: {stop['err']}")
    return {"usd": spent[0], "failures": dict(fails)}


# ============================================================================================ analysis
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def _seed(*parts) -> int:
    return SEED + int(sha(*parts)[:8], 16) % 1000003


# --- wild cluster restricted bootstrap-t, COPIED from experiments/analysis_r17.py (wcr_t, webb_weights, wcr_ci, wcr_p,
# cr1_se; round 17 conventions). Not imported: that module installs an offline socket guard at import time.
def _inv(cl):
    u, inv = np.unique(np.asarray(cl, dtype=object).astype(str), return_inverse=True)
    return u, inv


def wcr_t(blocks, theta0, W_list):
    D = len(blocks)
    prep = []
    for b, W in zip(blocks, W_list):
        V = np.asarray(b["v"], float)
        V = V[:, None] if V.ndim == 1 else V
        u, inv = _inv(b["cls"])
        G = len(u)
        S = np.zeros((G, V.shape[1]))
        np.add.at(S, inv, V)
        ng = np.bincount(inv, minlength=G).astype(float)
        prep.append((V.shape[0], S, ng, G, W, V.mean(0)))
    theta = np.mean([p[5] for p in prep], 0)
    delta = theta - theta0
    se2_obs, num, se2 = 0.0, 0.0, 0.0
    for n, S, ng, G, W, yb in prep:
        U = S - ng[:, None] * yb[None, :]
        E = U + ng[:, None] * delta[None, :]
        c = G / (G - 1)
        a = 1.0 / (D * n)
        se2_obs = se2_obs + c * a * a * (U ** 2).sum(0)
        T = W @ E
        num = num + a * T
        Q1 = (W ** 2) @ (E ** 2)
        Q2 = (W * ng[None, :]) @ E
        se2 = se2 + c * a * a * (Q1 - 2.0 * T * Q2 / n + T ** 2 * (ng ** 2).sum() / n ** 2)
    t_obs = (theta - theta0) / np.sqrt(np.maximum(se2_obs, 1e-300))
    t_star = num / np.sqrt(np.maximum(se2, 1e-300))
    return t_obs, t_star


def webb_weights(blocks, draws, tag):
    out = []
    for b in blocks:
        G = len(set(map(str, b["cls"])))
        rng = np.random.default_rng(_seed("webb", tag, b["ds"]))
        out.append(WEBB[rng.integers(0, 6, size=(draws, G))])
    return out


def cr1_se(blocks) -> float:
    D = len(blocks)
    s2 = 0.0
    for b in blocks:
        v = np.asarray(b["v"], float)
        u, inv = _inv(b["cls"])
        U = np.bincount(inv, weights=v - v.mean(), minlength=len(u))
        s2 += len(u) / (len(u) - 1) * float((U ** 2).sum()) / (D * len(v)) ** 2
    return math.sqrt(s2)


def wcr_ci(blocks, draws=B_WILD, tag="") -> tuple[float, float]:
    if not blocks or min(len(set(map(str, b["cls"]))) for b in blocks) < 3:
        return float("nan"), float("nan")
    W = webb_weights(blocks, draws, tag)
    theta = float(np.mean([np.mean(b["v"]) for b in blocks]))
    _to, ts = wcr_t(blocks, theta, W)
    se = cr1_se(blocks)
    q = np.quantile(ts[:, 0], [0.05, 0.95])
    return theta - q[1] * se, theta - q[0] * se


def wcr_p_two(blocks, draws=B_WILD, tag="") -> float:
    if not blocks or min(len(set(map(str, b["cls"]))) for b in blocks) < 3:
        return float("nan")
    W = webb_weights(blocks, draws, tag)
    to, ts = wcr_t(blocks, 0.0, W)
    up = (1 + (ts[:, 0] >= to[0]).sum()) / (draws + 1)
    dn = (1 + (ts[:, 0] <= to[0]).sum()) / (draws + 1)
    return float(min(1.0, 2 * min(up, dn)))
# --- end of the copied block


def hits_of(bd, tasks, cache, k: str) -> dict:
    """cond -> item id -> {para: hit}; a para counts only when every request of its arm is cached."""
    by = defaultdict(lambda: defaultdict(dict))
    arms = {}
    for r in tasks[k]:
        arms.setdefault((r[4], r[5], r[6]), []).append(r)
    gold = {it.id: it.gold for it in bd.ds[k].items}
    for (cond, iid, para), rs in arms.items():
        arm = rs[0][7]
        got = [cache.get(r[0]) for r in rs]
        if any(g is None for g in got):
            continue
        pr = arm.combine([g.probs for g in got])
        by[cond][iid][para] = float(max(pr, key=pr.get) == gold[iid])
    return by


def cond_values(by, conds, ids, para=None):
    """Item value = mean over conds of the mean over paras (or one para) of the hit; None when incomplete."""
    out = {}
    for iid in ids:
        vals = []
        for c in conds:
            h = by.get(c, {}).get(iid)
            if not h:
                break
            if para is not None:
                if para not in h:
                    break
                vals.append(h[para])
            else:
                if len(h) < PARAS:
                    break
                vals.append(np.mean(list(h.values())))
        else:
            out[iid] = float(np.mean(vals))
    return out


def tech_block(bd, by, k: str, treat, ctrl, which: str) -> dict | None:
    d = bd.ds[k]
    from . import run8 as R8
    if which == "wrap":
        ids, para = [it.id for it in d.items[:N_WRAP]], 0
    elif which == "x3":
        ids, para = [it.id for it in d.items if R8.x3_feasible(d, it)], None
    else:
        ids, para = [it.id for it in d.items], None
    a, b = cond_values(by, treat, ids, para), cond_values(by, ctrl, ids, para)
    common = [i for i in ids if i in a and i in b]
    if len(common) < 20:
        return None
    gold = {it.id: it.gold for it in d.items}
    return {"ds": k, "v": np.array([a[i] - b[i] for i in common]), "cls": [gold[i] for i in common], "ids": common,
            "t": np.array([a[i] for i in common]), "c": np.array([b[i] for i in common])}


def summarise(blocks, tag) -> dict:
    if not blocks:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    est = float(np.mean([np.mean(b["v"]) for b in blocks]))
    lo, hi = wcr_ci(blocks, tag=tag)
    return {"est": est, "lo": lo, "hi": hi, "n": int(sum(len(b["v"]) for b in blocks)),
            "classes": int(sum(len(set(b["cls"])) for b in blocks)), "p_two": wcr_p_two(blocks, tag=tag)}


def contrast(blocks_a, blocks_b, tag) -> dict:
    """WCR for (dataset-equal mean of A) - (dataset-equal mean of B): blocks rescaled by D * (+1/|A| or -1/|B|), so the
    dataset-equal mean over all D blocks equals the contrast (independent datasets, classes resampled within each)."""
    if not blocks_a or not blocks_b:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_two": float("nan")}
    D = len(blocks_a) + len(blocks_b)
    bl = [dict(b, v=np.asarray(b["v"]) * D / len(blocks_a)) for b in blocks_a]
    bl += [dict(b, v=-np.asarray(b["v"]) * D / len(blocks_b)) for b in blocks_b]
    est = float(np.mean([np.mean(b["v"]) for b in blocks_a]) - np.mean([np.mean(b["v"]) for b in blocks_b]))
    lo, hi = wcr_ci(bl, tag=tag)
    return {"est": est, "lo": lo, "hi": hi, "p_two": wcr_p_two(bl, tag=tag)}


def bare_block(bd, by, k: str) -> dict | None:
    d = bd.ds[k]
    v = cond_values(by, ("bare",), [it.id for it in d.items])
    if not v:
        return None
    gold = {it.id: it.gold for it in d.items}
    ids = list(v)
    return {"ds": k, "v": np.array([v[i] for i in ids]), "cls": [gold[i] for i in ids]}


def dataset_rows(bd, tasks, cache, k: str) -> tuple[list[dict], dict]:
    by = hits_of(bd, tasks, cache, k)
    rows, blocks = [], {}
    for t, (desc, treat, ctrl, which) in TECH.items():
        bl = tech_block(bd, by, k, treat, ctrl, which)
        blocks[t] = bl
        s = summarise([bl] if bl else [], f"{k}/{t}")
        rows.append({"dataset": k, "side": "open" if k in OPEN else "closed", "technique": t, "desc": desc,
                     "effect_pts": 100 * s["est"], "lo_pts": 100 * s["lo"], "hi_pts": 100 * s["hi"],
                     "p_two_wcr": s.get("p_two"), "n_items": s["n"], "classes": s.get("classes"),
                     "treat_acc": 100 * float(np.mean(bl["t"])) if bl else float("nan"),
                     "ctrl_acc": 100 * float(np.mean(bl["c"])) if bl else float("nan")})
    for t, (desc, treat, ctrl) in EXP2_TECH.get(k, {}).items():
        bl = tech_block(bd, by, k, treat, ctrl, "all")
        blocks[t] = bl
        s = summarise([bl] if bl else [], f"{k}/{t}")
        rows.append({"dataset": k, "side": "open" if k in OPEN else "closed", "technique": t, "desc": desc,
                     "effect_pts": 100 * s["est"], "lo_pts": 100 * s["lo"], "hi_pts": 100 * s["hi"],
                     "p_two_wcr": s.get("p_two"), "n_items": s["n"], "classes": s.get("classes"),
                     "treat_acc": 100 * float(np.mean(bl["t"])) if bl else float("nan"),
                     "ctrl_acc": 100 * float(np.mean(bl["c"])) if bl else float("nan")})
    bb = bare_block(bd, by, k)
    blocks["bare"] = bb
    s = summarise([bb] if bb else [], f"{k}/bare")
    rows.append({"dataset": k, "side": "open" if k in OPEN else "closed", "technique": "BARE", "desc": "Bare-call accuracy",
                 "effect_pts": 100 * s["est"], "lo_pts": 100 * s["lo"], "hi_pts": 100 * s["hi"], "n_items": s["n"],
                 "classes": s.get("classes")})
    return rows, blocks


def fmt(e, lo, hi) -> str:
    if not np.isfinite(e):
        return "n/a"
    return f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}]" if np.isfinite(lo) else f"{e:+.1f}"


def progress_block(k: str, rows: list[dict]) -> str:
    r = {x["technique"]: x for x in rows}
    bare = r["BARE"]
    lines = [f"### {LABEL[k]} ({'open' if k in OPEN else 'closed'}; {time.strftime('%Y-%m-%d %H:%M')} local)", "",
             f"Bare accuracy {bare['effect_pts']:.1f}% [{bare['lo_pts']:.1f}, {bare['hi_pts']:.1f}], n = {bare['n_items']} items, "
             f"{bare['classes']} classes. Effects in accuracy points, 90% wild-cluster (class) intervals.", "",
             "| Technique | Effect [90% CI] | n items |", "|---|---|---|"]
    for t in list(TECH) + list(EXP2_TECH.get(k, {})):
        x = r.get(t)
        if x:
            lines.append(f"| {t}: {x['desc']} | {fmt(x['effect_pts'], x['lo_pts'], x['hi_pts'])} | {x['n_items']} |")
    return "\n".join(lines) + "\n\n"


# ============================================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blind-defs", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--cap", type=float, default=TARGET_USD)
    ap.add_argument("--no-freeze", action="store_true")
    a = ap.parse_args(argv)
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if a.blind_defs:
        out = asyncio.run(_blind_defs_async(0.50))
        log(f"blind definitions written; ${out['_meta']['usd']:.5f}")
        return
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    bd = bundle()
    tasks = build_tasks(bd)
    m = manifest_of(bd, tasks)
    if a.dry:
        tot_new, usd = 0, 0.0
        rows = []
        seen = set()
        for k, rs in tasks.items():
            n_new, u = 0, 0.0
            per = Counter()
            for r in rs:
                if r[0] in seen:
                    continue
                seen.add(r[0])
                if cache.get(r[0]) is None:
                    n_new += 1
                    u += est_usd(r[1])
                    per[r[4]] += 1
            rows.append({"dataset": k, "requests": len(rs), "new": n_new, "est_usd": round(u, 4), "new_by_cond": dict(per)})
            tot_new += n_new
            usd += u
            log(f"[{k}] requests {len(rs):,}; new {n_new:,}; est ${u:.3f}; new by cond {dict(per)}")
        log(f"TOTAL new {tot_new:,}; estimate ${usd:.3f} (formula; Run 8 billed 0.54 to 1.0 x this)")
        m["dry"] = {"rows": rows, "total_new": tot_new, "est_usd": usd, "ledger_usd": cache.total_spend()}
        if a.no_freeze or any(k not in bd.ds for k in CLOSED):
            log("not frozen (test mode or closed items missing)")
            return
        write_manifest(m)
        log(f"manifest frozen: {MANIFEST.relative_to(ROOT).as_posix()}")
        return
    if a.live:
        probs = verify_manifest(m)
        if probs:
            raise SystemExit("REFUSED: manifest does not verify: " + "; ".join(probs))
        fz = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if fz["dry"]["est_usd"] > a.cap:
            raise SystemExit(f"REFUSED: estimate ${fz['dry']['est_usd']:.2f} > cap ${a.cap:.2f}")
        if not os.environ.get("JPL_SPEND_CEILING_USD"):
            raise SystemExit("REFUSED: set JPL_SPEND_CEILING_USD (ledger + $30)")
        REPORT.mkdir(parents=True, exist_ok=True)
        prog = REPORT / "progress.md"
        if not prog.exists():
            prog.write_text("# Run 9 progress (Jev 1.13, open vs closed)\n\nOne block per dataset as its responses come in.\n\n",
                            encoding="utf-8")

        def on_done(k):
            rows, _bl = dataset_rows(bd, tasks, cache, k)
            with open(prog, "a", encoding="utf-8") as f:
                f.write(progress_block(k, rows))
            log(f"[{k}] progress block appended")
        res = asyncio.run(send_all(bd, tasks, cache, a.cap, on_done))
        log(f"live done: ${res['usd']:.4f}; failures {res['failures']}")
        a.analyze = True
    if a.analyze:
        from .run9_analysis import analyse
        analyse(bd, tasks, cache)
    cache.close()


if __name__ == "__main__":
    sys.exit(main())
