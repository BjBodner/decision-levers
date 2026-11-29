"""Run 5: cross-model replication of the paper's core claims, with Jev 1.13 (cached) as the paired reference.

Pre-registration: reports/preregistration_run5.md (LOCAL, internal freeze). Models and bundles: model_registry.py.
Design: four primary tests per model (R1 phrasing equivalence, R2a retrieval gain, R2b wrong-label harm, R2c definitions
rescue), each model its own Holm family; tiers (minimal / standard / full) set n per cell; a model's tier comes from the
chosen bundle. Every request is built by a Run 3 or Run 1 builder on that run's namespace, so it is byte-identical to a
request Jev 1.13 answered: --dry checks this as Jev 1.13 cache coverage (>= 98% per cell, else --live refuses).

Datasets: MASSIVE (60 intents) and MetaTool (20 tools) from Run 3's items for R1, R2a, R2b and the MASSIVE half of R2c;
Banking77 (77 intents, Run 1 items) for R2a only; MetaTool T7 (Run 1 items, cryptic ids) for the MetaTool half of R2c.

    python -m jev_prompt_lab.stages.run5_crossmodel --dry [--bundle recommended] [--write-requests]   # no API call
    python -m jev_prompt_lab.stages.run5_crossmodel --mock --items 40 --out-dir D                     # free
    python -m jev_prompt_lab.stages.run5_crossmodel --live --models decider                            # PAID; needs the freeze
    python -m jev_prompt_lab.stages.run5_crossmodel --analyze                                          # cache only
    python -m jev_prompt_lab.stages.run5_crossmodel --export-requests F.jsonl --tier standard [--max-options N]
    python -m jev_prompt_lab.stages.run5_crossmodel --import-results kev F.jsonl --tier standard

The items are NOT fresh (Runs 1 and 3 sent them to Jev and unsealed their labels); they are new to every other model. --dry
reads labels: the wrong-label requests depend on the gold class (Run 3's dose rule), and planning uses Jev 1.13's effects.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import itertools
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .. import model_registry as MR
from ..backends.base import LogprobsUnavailable, ModelIdMismatch
from ..backends.checks import Fatal
from ..budget import BudgetError, BudgetGuard, estimate_tokens
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env
from ..datasets import gate as G
from ..datasets import run3 as D3
from ..screen import Arm, Technique, build_tasks, single
from ..types import Record, Request
from . import gate as GS
from . import run3 as R3

STAGE = "RUN5"
REF = MR.REFERENCE
R3_KEYS = ("massive", "metatool")
GATE_KEYS = ("b77full", "metatool_c", "metatool_t7")       # metatool_t7 = Gate MetaTool, readable names (full tier only)
GATE_SRC_KEY = {"b77full": "b77full", "metatool_c": "metatool_c", "metatool_t7": "metatool"}
R1_KEYS, R2A_KEYS, R2B_KEYS, R2C_KEYS = ("massive", "metatool"), ("massive", "metatool", "b77full"), ("massive", "metatool"), \
    ("massive", "metatool_c")
FAMILY_TESTS = ("R1", "R2a", "R2b", "R2c")
ALPHA = 0.05
# R1 bootstrap: True = Run 3's rule (paraphrases resampled as a random factor, as well as stimuli and classes). Planning
# (dry run 2026-11-09, Jev 1.13's 5-stimulus effect, alpha/4 / alpha/2): S=2 random 0.02 / 0.23; S=2 fixed 0.59 / 0.71;
# S=5 random 0.50 / 0.62; S=5 fixed 0.82 / 0.88. Author's choice (2026-11-09, option A): S=5 at the standard tier with the
# paraphrases FIXED as a stratum for the primary (stimuli and classes resampled); the paraphrase-resampled bootstrap (Run 3's
# rule) is reported as a secondary analysis.
R1_PARA_RANDOM = False
DEFS_SUP = 0.10                  # R2c: ids + definitions beat ids by MORE than 10 points (Run 3 H3a margin)
DEFS_NI = 0.02
B = 20000
B_SEC = 10000
REF_COVERAGE_MIN = 0.98
PILOT = 20                       # first requests of each model, sent alone: tokenizer ratio, pinning and failure check
WRONG_POOL = 300                 # Run 3's dose arms hold the first 300 items (x 2 paraphrases)
RESULTS = ROOT / "experiments" / "results"
SPEND_LOG = RESULTS / "run5_spend.jsonl"          # one line per model send: estimate, ledger spend, vendor-billed, balances
# OpenRouter account guard (the account holds $20 of credit): every OpenRouter model together may spend at most this much in
# Run 5, and a model starts (pilot and full send) only if the remaining credit >= its 1.5x cap + the margin.
OPENROUTER_CAP_USD = 8.0
OPENROUTER_MARGIN_USD = 2.0
# request pacing per provider (requests started per second): Perplexity allows 10 rps per organisation, shared by Decider and
# Flash (which run one after the other in the Perplexity worker). 429s are retried with backoff by backends.base.post.
RATE_LIMIT_RPS = {"perplexity": 8.0}
POST = ROOT / "registry_post" / "run5"
REQS_JSON = POST / "run5_requests.json"

# tier -> design. R1 margin: +-2 points (standard, full); the minimal tier is a +-3 go / no-go screen (1 stimulus per item).
TIER = {
    "minimal": {"r1_n": 600, "r1_S": 1, "r1_margin": 0.03, "ret": (600, 1), "wrong": ("feasible", 150, 1, (3,)),
                "defs": (100, 1), "low5": None, "defs_ni": None},
    "standard": {"r1_n": 600, "r1_S": 5, "r1_margin": 0.02, "ret": (600, 2), "wrong": ("feasible", None, 2, (1, 2, 3)),
                 "defs": (200, 2), "low5": (600, 1), "defs_ni": None},
    "full": {"r1_n": 600, "r1_S": 5, "r1_margin": 0.02, "ret": (600, 2), "wrong": ("all", WRONG_POOL, 2, (1, 2, 3)),
             "defs": (200, 2), "low5": (600, 2), "defs_ni": {"massive": (1200, 2), "metatool_c": (1000, 2)}},
}


# ============================================================================================ cells

@dataclass(frozen=True)
class Cell:
    id: str
    dataset: str
    lever: str          # phr | ret | wrong | defs | low5 | defs_ni
    src: str            # Run 3 / Run 1 arm reused, or "rot" (rotated phrasing) / "t7b" (T7 cross-namespace pair)
    n: int | None
    paras: int
    role: str = "primary"
    extra: tuple = ()
    items: str = "first"        # first | feasible | feasible_all


def make_cells(tier: str) -> tuple[Cell, ...]:
    t = TIER[tier]
    out = []
    for k in R1_KEYS:
        for lever in ("persona", "polite"):
            for slot in range(t["r1_S"]):
                out.append(Cell(f"R5_{k}_phr_{lever}_s{slot}", k, "phr", "rot", t["r1_n"], 1, extra=(lever, slot, t["r1_S"])))
    n, p = t["ret"]
    for k in R2A_KEYS:
        src = "GATE_b77full_gk20_dense_P100" if k == "b77full" else f"R3_{k}_dense100"
        out.append(Cell(f"R5_{k}_ret", k, "ret", src, n, p))
    rule, n, p, doses = t["wrong"]
    for k in R2B_KEYS:
        for d in doses:
            out.append(Cell(f"R5_{k}_wrong_k{d}", k, "wrong", f"R3_{k}_dose_k{d}", n, p, "primary" if d == 3 else "secondary",
                            (d,), "feasible" if rule == "feasible" else "first"))
    n, p = t["defs"]
    out.append(Cell("R5_massive_defs", "massive", "defs", "R3_massive_defs_ids", n, p))
    out.append(Cell("R5_metatool_c_defs", "metatool_c", "defs", "GATE_metatool_c_defs", n, p))
    if t["low5"]:
        n, p = t["low5"]
        for k in R1_KEYS:
            out.append(Cell(f"R5_{k}_low5", k, "low5", f"R3_{k}_dense5", n, p, "secondary"))
    if t["defs_ni"]:
        n, p = t["defs_ni"]["massive"]
        out.append(Cell("R5_massive_defs_ni", "massive", "defs_ni", "R3_massive_defs_ni", n, p, "secondary"))
        n, p = t["defs_ni"]["metatool_c"]
        out.append(Cell("R5_metatool_c_defs_ni", "metatool_c", "defs_ni", "t7b", n, p, "secondary"))
    return tuple(out)


CELLS = {t: make_cells(t) for t in MR.TIERS}


def stim_assignment(pos: int, lever: str, S: int) -> tuple[int, ...]:
    """Stimulus indices (0..4) shown to the item at position `pos`. S=5: all. S=2: the 10 unordered pairs in rotation
    (persona pair pos mod 10, politeness pair (pos + 5) mod 10), so every stimulus is used equally. S=1: pos mod 5
    (persona), (pos + 2) mod 5 (politeness)."""
    if S == 5:
        return (0, 1, 2, 3, 4)
    if S == 2:
        pairs = list(itertools.combinations(range(5), 2))
        return pairs[(pos + (5 if lever == "polite" else 0)) % 10]
    if S == 1:
        return ((pos + (2 if lever == "polite" else 0)) % 5,)
    raise ValueError(S)


# ============================================================================================ assembly

@dataclass
class B5:
    sets: dict
    ns: dict
    nsd: dict
    meta: dict
    para_of: dict
    pos: dict
    feasible: dict              # dataset -> ordered ids (first WRONG_POOL items) with 3 gold-labelled shown examples
    techs: dict                 # tier -> cell id -> Technique
    items_of: dict              # tier -> cell id -> item list


def assemble(mode: str, n_items: int | None = None, log=print) -> B5:
    from .r8_retrieval import default_embedder, make_ns
    unseal = mode != "mock"
    if unseal:
        st = R3.freeze_status()
        if not st["run3"][0] or not st["gate"][0]:
            raise SystemExit("REFUSED: a file frozen by Run 3 or the first Gate changed:\n  " + "\n  ".join((st["run3"][1] + st["gate"][1])[:20]))
        log("Run 3 and first-Gate frozen files unchanged (builders byte-identical)")
    frozen = R3.frozen_items()
    newp, defs_all, emb = R3._new_paraphrase(), R3._defs(), default_embedder()
    bd = B5({}, {}, {}, {}, {}, {}, {}, {}, {})
    for k in R3_KEYS:                                   # exactly stages/run3.assemble's construction, without the scan
        fz = frozen["datasets"][k]
        base = D3.build_gate_key(k, unseal=unseal, manifest_ok=unseal)
        r3 = D3.build(k, frozen_ids=fz["fresh_ids"], unseal=unseal, manifest_ok=unseal, sealed=base)
        if mode == "mock":
            r3.items = R3.pseudo_gold(r3.items, r3.dev["opts"])
        r3.items = r3.items[: (n_items or R3.N_USE)]
        dev3 = dict(r3.dev, instr=list(r3.dev["instr"])[:2] + [newp[k]])
        nt = make_ns(dev3, "tfidf")
        nt.items = list(r3.items)
        emb.embed([t for o in dev3["opts"] for t in dev3["pool"][o]] + [str(it.request.state) for it in r3.items])
        nd = make_ns(dev3, "dense", emb)
        nd.items = list(r3.items)
        bd.sets[k], bd.ns[k], bd.nsd[k] = r3, nt, nd
        bd.para_of[k] = {it.id: j % 3 for j, it in enumerate(r3.items)}
        bd.pos[k] = {it.id: j for j, it in enumerate(r3.items)}
        log(f"[{k}] Run 3 items: {len(r3.dev['opts'])} options, {len(r3.items)} items" + (" [PSEUDO labels]" if mode == "mock" else ""))
    for k in GATE_KEYS:                                 # exactly stages/gate.assemble's construction (Run 1)
        gs = G.build(GATE_SRC_KEY[k], unseal=unseal, manifest_ok=unseal)
        if mode == "mock":
            gs.items = R3.pseudo_gold(gs.items, gs.dev["opts"])
        if n_items:
            gs.items = gs.items[:n_items]
        bd.sets[k] = gs
        bd.ns[k] = GS.gate_ns(gs, "tfidf")
        if k == "b77full":
            emb.embed([t for o in gs.dev["opts"] for t in gs.dev["pool"][o]] + [it.request.state for it in gs.items])
            bd.nsd[k] = GS.gate_ns(gs, "dense", emb)
        log(f"[{k}] Run 1 items: {len(gs.dev['opts'])} options, {len(gs.items)} items" + (" [PSEUDO labels]" if mode == "mock" else ""))
    # feasibility of the wrong-label test (3 gold-labelled examples shown): from the k = 3 builder's own bookkeeping
    for k in R2B_KEYS:
        a = R3.ARM[f"R3_{k}_dose_k3"]
        meta = bd.meta.setdefault(a.id, {})
        t = R3.build_arm(a, bd.ns[k], bd.nsd[k], meta, bd.para_of[k], None)
        for it in bd.sets[k].items[:WRONG_POOL]:
            t.make({}, it, 0)
        g = meta.get("dose", {})
        bd.feasible[k] = [it.id for it in bd.sets[k].items[:WRONG_POOL] if g.get(it.id, {}).get("gold_shown") == 3]
        log(f"[{k}] wrong-label test: {len(bd.feasible[k])} of {min(WRONG_POOL, len(bd.sets[k].items))} items feasible (3 gold shown)")
    for tier, cells in CELLS.items():
        bd.techs[tier], bd.items_of[tier] = {}, {}
        for c in cells:
            bd.techs[tier][c.id] = build_cell(bd, c, defs_all)
            bd.items_of[tier][c.id] = cell_items(bd, c)
    return bd


def cell_items(bd: B5, c: Cell) -> list:
    its = bd.sets[c.dataset].items
    if c.items == "feasible":
        f = set(bd.feasible[c.dataset])
        its = [it for it in its[:WRONG_POOL] if it.id in f]
    return its[: c.n] if c.n else its


def rot_make(ns, para_of, pos, lever: str, slot: int, S: int):
    """Run 3's H1 builder (stages/run3.phr_arm: bare -> prefix + ' ' + instruction under the item's assigned paraphrase), with
    the stimulus chosen by stim_assignment(position)."""
    stims = list(R3._levers()[lever].items())

    def make(ctx, item, para):
        sid, text = stims[stim_assignment(pos[item.id], lever, S)[slot]]
        b = ns.base(item, para_of[item.id])
        return single(b), single(replace(b, instructions=f"{text} {b.instructions}"))
    return make


def t7b_make(bd: B5):
    """MetaTool T7b: control = names + definitions (Gate T7 readable arm's treatment) of the readable item with the same
    orig_idx, mapped to the cryptic ids; treatment = ids + definitions (Gate T7 cryptic arm's treatment)."""
    tr = GS.build_arm(GS.ARM["GATE_metatool_defs"], bd.ns["metatool_t7"])
    tc = GS.build_arm(GS.ARM["GATE_metatool_c_defs"], bd.ns["metatool_c"])
    ren = bd.ns["metatool_c"].d["rename"]                     # readable -> cryptic
    by_orig = {it.meta["orig_idx"]: it for it in bd.sets["metatool_t7"].items}

    def make(ctx, item, para):
        ir = by_orig[item.meta["orig_idx"]]
        rq = tr.make(ctx, ir, para)[1].reqs[0]
        ctl = Arm([rq], lambda ps: {ren[k]: v for k, v in ps[0].items()})
        return ctl, tc.make(ctx, item, para)[1]
    return make


def build_cell(bd: B5, c: Cell, defs_all: dict) -> Technique:
    k = c.dataset
    if c.src == "rot":
        lever, slot, S = c.extra
        make = rot_make(bd.ns[k], bd.para_of[k], bd.pos[k], lever, slot, S)
        return Technique(c.id, k, make, "rotated phrasing", paras=1, n=c.n or 10 ** 9)
    if c.src == "t7b":
        return Technique(c.id, k, t7b_make(bd), "T7b", paras=c.paras, n=c.n or 10 ** 9)
    if c.src.startswith("GATE_"):
        t = GS.build_arm(GS.ARM[c.src], bd.ns[k], bd.nsd.get(k))
    else:
        a = R3.ARM[c.src]
        t = R3.build_arm(a, bd.ns[k], bd.nsd[k], bd.meta.setdefault(a.id, {}), bd.para_of[k], defs_all.get(k))
    if c.paras > t.paras:
        raise SystemExit(f"{c.id}: source arm {c.src} has {t.paras} paraphrases, the cell asks for {c.paras}")
    return replace(t, id=c.id, n=c.n or 10 ** 9, paras=c.paras)


def eligible(entry: MR.ModelEntry, bd: B5, c: Cell) -> bool:
    return c.dataset in bd.sets and (entry.max_options is None or len(bd.ns[c.dataset].opts) <= entry.max_options)


def cell_tasks(bd: B5, tier: str, c: Cell):
    return build_tasks(bd.techs[tier][c.id], {}, bd.items_of[tier][c.id])


def tier_cells(entry, bd, tier):
    return [c for c in CELLS[tier] if eligible(entry, bd, c)]


# ============================================================================================ cost estimate

_JEV_TOK: dict = {}


def est_tokens(entry: MR.ModelEntry, req: Request, ro) -> int:
    """Planning tokens per NEW request: Jev 1.13's billed input tokens for the byte-identical request (exact for Jev 1.14;
    a stand-in for other vendors' unknown tokenizer and wrapper), floored at the wire JSON characters / 3.6 (decisions: the
    OpenAI Decisions body). chat_letter: the rendered prompt / 3.6 + 8. The 20-request pilot measures the real ratio."""
    if entry.est == "none":
        return 0
    if entry.est == "chat_letter":
        from ..backends.openai_logprob import prompt_chars
        return int(prompt_chars(req) / 3.6) + 8
    rk = cache_key("jev-1.13.0", req)
    if rk not in _JEV_TOK:
        rec = ro.get(rk) if ro is not None else None
        _JEV_TOK[rk] = rec.input_tokens if rec else int(estimate_tokens(req, "jev-1.13.0") * 1.84)
    jev = _JEV_TOK[rk]
    if entry.alias.startswith("jev-"):
        return jev
    if entry.est == "decisions":
        from ..backends.openai_decisions import body_chars
        return max(jev, int(body_chars(req) / 3.6))
    return max(jev, int(len(json.dumps(req.wire(entry.spec.model_id), ensure_ascii=False)) / 3.6))


def estimate(entry: MR.ModelEntry, tier: str, bd: B5, ro) -> dict:
    seen: set[str] = set()
    rows = []
    for c in tier_cells(entry, bd, tier):
        tasks, _ = cell_tasks(bd, tier, c)
        shared = cached = new = tok = ref_hit = 0
        for t in tasks:
            ref_hit += ro.get(cache_key("jev-1.13.0", t.request, t.rep)) is not None
            k = cache_key(entry.cache_id, t.request, t.rep)
            if k in seen:
                shared += 1
                continue
            seen.add(k)
            if ro.get(k) is not None:
                cached += 1
                continue
            new += 1
            tok += est_tokens(entry, t.request, ro)
        out_tok = new * entry.out_tokens_per_call
        rows.append({"model": entry.alias, "tier": tier, "cell": c.id, "dataset": c.dataset, "lever": c.lever, "role": c.role,
                     "items": len(bd.items_of[tier][c.id]), "requests": len(tasks), "shared": shared, "cached": cached,
                     "new": new, "in_tokens": tok, "out_tokens": out_tok, "usd": entry.cost(tok, out_tok),
                     "ref_coverage": ref_hit / max(len(tasks), 1)})
    usd = sum(r["usd"] for r in rows)
    return {"model": entry.alias, "tier": tier, "status": entry.status, "cells": rows, "requests": sum(r["requests"] for r in rows),
            "new": sum(r["new"] for r in rows), "cached": sum(r["cached"] for r in rows),
            "in_tokens": sum(r["in_tokens"] for r in rows), "out_tokens": sum(r["out_tokens"] for r in rows), "usd": usd,
            "cap_usd": MR.CAP_MULT * usd, "min_ref_coverage": min((r["ref_coverage"] for r in rows), default=1.0)}


def print_estimate_table(ests: list[dict], log=print) -> None:
    log(f"{'model':<16}{'status':<11}{'tier':<9}{'unique new req':>15}{'cached':>8}{'in tokens':>13}{'out tok':>9}{'est $':>9}"
        f"{'cap 1.5x':>10}{'Jev cov':>9}")
    for e in ests:
        log(f"{e['model']:<16}{e['status']:<11}{e['tier']:<9}{e['new']:>15,}{e['cached']:>8,}{e['in_tokens']:>13,}{e['out_tokens']:>9,}"
            f"{e['usd']:>9.4f}{e['cap_usd']:>10.4f}{e['min_ref_coverage']:>9.1%}")


def print_cells(e: dict, log=print) -> None:
    by = defaultdict(Counter)
    ds = defaultdict(set)
    for r in e["cells"]:
        b = by[r["lever"] + ("" if r["role"] == "primary" else " (sec)")]
        for f in ("requests", "new", "cached", "in_tokens"):
            b[f] += r[f]
        b["usd"] += r["usd"]
        ds[r["lever"] + ("" if r["role"] == "primary" else " (sec)")].add(r["dataset"])
    for lv, b in by.items():
        log(f"    {lv:<16} datasets {','.join(sorted(ds[lv])):<34} requests {b['requests']:>7,} new {b['new']:>7,} "
            f"tokens {b['in_tokens']:>11,} ${b['usd']:.4f}")


def request_digest(entry, tier, bd) -> dict:
    out = {}
    for c in tier_cells(entry, bd, tier):
        tasks, _ = cell_tasks(bd, tier, c)
        keys = sorted({cache_key(entry.cache_id, t.request, t.rep) for t in tasks})
        out[c.id] = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    return out


def grounding_check(bd: B5, tier: str, log=print) -> bool:
    """Every Perplexity body carries exactly {model, state, questions}: no `mode`, so web grounding is OFF."""
    from ..backends.checks import perplexity_body_ok
    from ..backends.perplexity import PerplexityBackend
    e = MR.get("decider")
    body_of = PerplexityBackend.body              # the exact body the frozen backend sends (needs no HTTP client)
    n = bad = 0
    for c in tier_cells(e, bd, tier):
        for t in cell_tasks(bd, tier, c)[0]:
            body = body_of(type("_B", (), {"spec": e.spec})(), t.request)
            n += 1
            bad += not perplexity_body_ok(body)
    log(f"Perplexity web grounding: {'OFF' if not bad else 'ON IN ' + str(bad)} -- {n:,} request bodies ({tier} tier) carry "
        "exactly {model, state, questions}, no 'mode' field; every live response is also checked for search_results")
    return bad == 0


# ============================================================================================ tables per model

def model_tabs(cache_id: str, bd: B5, tier: str, cache, entry=None) -> dict:
    """cell id -> item id -> {gold, hc, ht, pc, pt, tokc, tokt}; complete items only."""
    tabs = {}
    for c in CELLS[tier]:
        if entry is not None and not eligible(entry, bd, c):
            continue
        _t, rows = cell_tasks(bd, tier, c)
        ok = []
        for r in rows:
            rec = {}
            for side in ("c", "t"):
                arm = r[side]
                got = [cache.get(cache_key(cache_id, rq, arm.rep)) for rq in arm.reqs]
                if any(x is None for x in got):
                    break
                rec["p" + side] = arm.combine([x.probs for x in got])
                rec["tok" + side] = sum(x.input_tokens for x in got)
            else:
                ok.append({k: v for k, v in r.items() if k not in ("c", "t")} | rec)
        tabs[c.id] = R3.tables_from_rows(ok, c.paras)
    return tabs


def diff_values(bd, tab: dict, k: str, ids_filter=None, para=None):
    ids = [it.id for it in bd.sets[k].items if it.id in tab and (ids_filter is None or it.id in ids_filter)]
    f = (lambda r: float(np.mean(r["ht"]) - np.mean(r["hc"]))) if para is None else (lambda r: float(r["ht"][para] - r["hc"][para]))
    return np.array([f(tab[i]) for i in ids]), ids


def lever_values(bd, tabs, lever: str, k: str, para=None):
    if lever == "ret":
        return diff_values(bd, tabs.get(f"R5_{k}_ret", {}), k, para=para)
    if lever == "wrong":                                      # k = 3 vs 0 on feasible items (the R2b analysis set)
        return diff_values(bd, tabs.get(f"R5_{k}_wrong_k3", {}), k, set(bd.feasible.get(k, ())), para)
    if lever.startswith("wrong_k"):
        return diff_values(bd, tabs.get(f"R5_{k}_{lever}", {}), k, set(bd.feasible.get(k, ())), para)
    if lever in ("defs", "low5", "defs_ni"):
        return diff_values(bd, tabs.get(f"R5_{k}_{lever}", {}), k, para=para)
    raise ValueError(lever)


def pooled(bd, tabs, lever, keys, scheme="class", draws=B, para=None):
    return R3.pooled({k: (*lever_values(bd, tabs, lever, k, para), bd) for k in keys}, scheme, draws, f"R5/{lever}/{para}")


def rot_matrix(bd, tabs, k: str, lever: str, tier: str):
    """(Y [items x 5], M mask [items x 5], ids): hit(prefix_s) - hit(bare) for the stimuli assigned to each item."""
    cells = [c for c in CELLS[tier] if c.dataset == k and c.lever == "phr" and c.extra[0] == lever]
    if not cells:
        return np.zeros((0, 5)), np.zeros((0, 5)), []
    S = cells[0].extra[2]
    ids = [it.id for it in bd.sets[k].items if all(it.id in tabs.get(c.id, {}) for c in cells)]
    Y, M = np.zeros((len(ids), 5)), np.zeros((len(ids), 5))
    for r, i in enumerate(ids):
        st = stim_assignment(bd.pos[k][i], lever, S)
        for c in cells:
            s = st[c.extra[1]]
            rec = tabs[c.id][i]
            Y[r, s] = rec["ht"][0] - rec["hc"][0]
            M[r, s] = 1.0
    return Y, M, ids


def rot_pigeonhole(bd, tabs, lever, keys, tier, scheme="class", draws=B, para_random: bool = True) -> dict:
    """Run 3's pigeonhole bootstrap (stimuli shared across datasets; paraphrases and clusters within each dataset), for
    rotated stimuli: theta*_d = sum_i w_i sum_{s in S_i} W_s y_is / sum_i w_i sum_{s in S_i} W_s. With every stimulus shown to
    every item this is exactly stages/run3.pigeonhole."""
    rng = np.random.default_rng(R3._seed("R5H1", lever, scheme))
    Ws = rng.multinomial(5, [0.2] * 5, size=draws).astype(float)
    per, dr = {}, []
    for k in keys:
        Y, M, ids = rot_matrix(bd, tabs, k, lever, tier)
        if not ids:
            continue
        cl = R3.clusters_of(bd, k, ids, scheme)
        uc, ci = np.unique(np.asarray(cl), return_inverse=True)
        pi = np.array([bd.para_of[k][i] for i in ids])
        Wc = rng.multinomial(len(uc), [1 / len(uc)] * len(uc), size=draws).astype(float)
        Wp = rng.multinomial(3, [1 / 3] * 3, size=draws).astype(float)
        if not para_random:
            Wp = np.ones_like(Wp)
        MY = M * Y
        out = np.empty(draws)
        for s0 in range(0, draws, 2000):
            s1 = min(draws, s0 + 2000)
            wi = Wc[s0:s1][:, ci] * Wp[s0:s1][:, pi]
            num = (wi * (Ws[s0:s1] @ MY.T)).sum(1)
            den = (wi * (Ws[s0:s1] @ M.T)).sum(1)
            out[s0:s1] = num / np.maximum(den, 1e-12)
        dr.append(out)
        item_means = MY.sum(1) / np.maximum(M.sum(1), 1)
        per[k] = {"n": len(ids), "clusters": len(uc), "estimate": float(MY.sum() / M.sum()), "ci90": R3._ci(out), "draws": out,
                  "stim_est": [float(MY[:, s].sum() / max(M[:, s].sum(), 1)) for s in range(5)], "item_means": item_means, "ids": ids}
    main = np.mean(dr, axis=0) if dr else np.zeros(0)
    return {"estimate": float(np.mean([p["estimate"] for p in per.values()])) if per else float("nan"), "draws": main, "per": per,
            "n": sum(p["n"] for p in per.values()), "clusters": sum(p["clusters"] for p in per.values())}


DESC = {"R1": "persona AND politeness prefixes each equivalent to bare (TOST, IUT), stimuli rotated, one paraphrase per item",
        "R2a": "dense kNN-20 examples (100/class) beat bare; MASSIVE + MetaTool + Banking77",
        "R2b": "relabelling the 3 gold-labelled shown examples (k = 3 vs 0) hurts; feasible items; MASSIVE + MetaTool",
        "R2c": "cryptic ids + definitions beat ids alone by more than 10 points; MASSIVE + MetaTool T7"}


def _row(alias, tier, test, kind, margin, res, p, scheme, comps=None) -> dict:
    d = res["draws"]
    lo, hi = R3._ci(d) if len(d) else (float("nan"), float("nan"))
    return {"model": alias, "tier": tier, "test": test, "kind": kind, "margin": margin, "scheme": scheme,
            "estimate": res["estimate"], "ci90_lo": lo, "ci90_hi": hi, "p_raw": float(p), "n_items": res["n"],
            "n_clusters": res["clusters"], "per_dataset": {k: {"estimate": v["estimate"], "ci90": list(v["ci90"]), "n": v["n"]}
                                                           for k, v in res["per"].items()},
            "components": comps or {}, "desc": DESC.get(test, ""), "_draws": d}


def _p(kind, d, margin=0.0):
    return R3.p_value3(kind, d, margin) if len(d) else 1.0


def family_tests(alias, entry, bd, tabs, tier, scheme="class", draws=B, para_random: bool | None = None) -> list[dict]:
    kk = lambda keys: tuple(k for k in keys if entry is None or (k in bd.sets and eligible(entry, bd, Cell("", k, "", "", 0, 1))))
    margin = TIER[tier]["r1_margin"]
    pr = R1_PARA_RANDOM if para_random is None else para_random
    out, comps = [], {}
    for lever in ("persona", "polite"):
        r = rot_pigeonhole(bd, tabs, lever, kk(R1_KEYS), tier, scheme, draws, para_random=pr)
        comps[lever] = {"res": r, "p": _p("tost", r["draws"], margin)}
    worst = max(comps, key=lambda L: comps[L]["p"])
    out.append(_row(alias, tier, "R1", "tost", margin, comps[worst]["res"], comps[worst]["p"], scheme,
                    {L: {"estimate": v["res"]["estimate"], "ci90": list(R3._ci(v["res"]["draws"])) if len(v["res"]["draws"]) else [],
                         "p": v["p"], "n": v["res"]["n"], "per_dataset": {k: x["estimate"] for k, x in v["res"]["per"].items()},
                         "stim_est": {k: x["stim_est"] for k, x in v["res"]["per"].items()}} for L, v in comps.items()}))
    r = pooled(bd, tabs, "ret", kk(R2A_KEYS), scheme, draws)
    out.append(_row(alias, tier, "R2a", "sup", 0.0, r, _p("sup", r["draws"]), scheme))
    r = pooled(bd, tabs, "wrong", kk(R2B_KEYS), scheme, draws)
    out.append(_row(alias, tier, "R2b", "harm", 0.0, r, _p("harm", r["draws"]), scheme))
    r = pooled(bd, tabs, "defs", kk(R2C_KEYS), scheme, draws)
    out.append(_row(alias, tier, "R2c", "sup", DEFS_SUP, r, _p("sup", r["draws"], DEFS_SUP), scheme))
    return out


def decide(r: dict, rej: bool) -> str:
    m = r["margin"]
    if r["kind"] == "tost":
        if rej:
            return "equivalent"
        out = any(c.get("ci90") and (c["ci90"][0] >= m or c["ci90"][1] <= -m) for c in r["components"].values())
        return "not equivalent" if out else "inconclusive"
    if r["kind"] == "harm":
        return "confirmed (harm)" if rej else "not confirmed"
    return "confirmed" if rej else "not confirmed"


def opposite(r: dict) -> bool:
    """A confirmed effect against Jev's direction (90% interval wholly on the wrong side; R1: 'not equivalent')."""
    if r["kind"] == "tost":
        return r.get("decision") == "not equivalent"
    if r["kind"] == "harm":
        return r["ci90_lo"] > 0
    return r["ci90_hi"] < (r["margin"] if r["test"] == "R2c" else 0.0) and r["ci90_hi"] < 0


def qualifiers(r: dict) -> list[str]:
    if r["test"] == "R1":
        bad = sorted({k for c in r["components"].values() for k, e in c["per_dataset"].items() if abs(e) >= r["margin"]})
    elif r["kind"] == "harm":
        bad = [k for k, v in r["per_dataset"].items() if v["estimate"] >= 0]
    else:
        bad = [k for k, v in r["per_dataset"].items() if v["estimate"] <= r["margin"]]
    return ["not consistent across datasets (" + ", ".join(bad) + ")"] if bad else []


def interaction(bd, tabs_m, tabs_ref, lever, keys, tier, draws=B_SEC) -> dict:
    comps = {}
    for k in keys:
        if lever in ("persona", "polite"):
            Ym, Mm, im = rot_matrix(bd, tabs_m, k, lever, tier)
            Yr, Mr, ir = rot_matrix(bd, tabs_ref, k, lever, tier)
            vm = (Ym * Mm).sum(1) / np.maximum(Mm.sum(1), 1)
            vr = (Yr * Mr).sum(1) / np.maximum(Mr.sum(1), 1)
        else:
            vm, im = lever_values(bd, tabs_m, lever, k)
            vr, ir = lever_values(bd, tabs_ref, lever, k)
        dm, dr = dict(zip(im, vm)), dict(zip(ir, vr))
        ids = [i for i in im if i in dr]
        comps[k] = (np.array([dm[i] - dr[i] for i in ids]), ids, bd)
    res = R3.pooled(comps, "class", draws, f"R5/inter/{lever}")
    lo, hi = R3._ci(res["draws"]) if len(res["draws"]) else (float("nan"), float("nan"))
    return {"estimate": res["estimate"], "ci90_lo": lo, "ci90_hi": hi, "n": res["n"]}


def secondary_rows(alias, entry, bd, tabs, tabs_ref, tier) -> list[dict]:
    out = []
    ok = lambda keys: tuple(k for k in keys if k in bd.sets and eligible(entry, bd, Cell("", k, "", "", 0, 1)))
    if TIER[tier]["low5"]:
        r = pooled(bd, tabs, "low5", ok(R1_KEYS), draws=B_SEC)
        out.append(_row(alias, tier, "S_low5", "sup", 0.0, r, _p("sup", r["draws"]), "class"))
    if TIER[tier]["defs_ni"]:
        r = pooled(bd, tabs, "defs_ni", ok(R2C_KEYS), draws=B_SEC)
        out.append(_row(alias, tier, "S_defs_ni", "noninf", DEFS_NI, r, _p("noninf", r["draws"], DEFS_NI), "class"))
    doses = TIER[tier]["wrong"][3]
    for d in doses:
        if d != 3:
            r = pooled(bd, tabs, f"wrong_k{d}", ok(R2B_KEYS), draws=B_SEC)
            out.append(_row(alias, tier, f"S_wrong_k{d}", "harm", 0.0, r, _p("harm", r["draws"]), "class"))
    for lever, test, kind in (("ret", "R2a", "sup"), ("wrong", "R2b", "harm"), ("defs", "R2c", "sup")):
        paras = {"ret": TIER[tier]["ret"][1], "wrong": TIER[tier]["wrong"][2], "defs": TIER[tier]["defs"][1]}[lever]
        if paras > 1:
            for p in range(paras):
                keys = {"ret": R2A_KEYS, "wrong": R2B_KEYS, "defs": R2C_KEYS}[lever]
                r = pooled(bd, tabs, lever, ok(keys), draws=B_SEC, para=p)
                out.append(_row(alias, tier, f"{test}_para{p}", kind, DEFS_SUP if lever == "defs" else 0.0, r,
                                _p(kind, r["draws"], DEFS_SUP if lever == "defs" else 0.0), "class"))
    for r in family_tests(alias, entry, bd, tabs, tier, scheme="group", draws=B_SEC):
        r["test"] += "_groups"
        out.append(r)
    r1 = family_tests(alias, entry, bd, tabs, tier, draws=B_SEC, para_random=not R1_PARA_RANDOM)[0]
    r1["test"] = "R1_paraphrase_" + ("fixed" if R1_PARA_RANDOM else "random")
    out.append(r1)
    for lever, keys in (("persona", R1_KEYS), ("polite", R1_KEYS), ("ret", R2A_KEYS), ("wrong", R2B_KEYS), ("defs", R2C_KEYS)):
        it = interaction(bd, tabs, tabs_ref, lever, ok(keys), tier)
        out.append({"model": alias, "tier": tier, "test": f"X_{lever}", "kind": "interaction (model - Jev 1.13)",
                    "estimate": it["estimate"], "ci90_lo": it["ci90_lo"], "ci90_hi": it["ci90_hi"], "n_items": it["n"],
                    "scheme": "class"})
    return out


def descriptive_rows(alias, entry, bd, tabs, tabs_ref, cache) -> list[dict]:
    out = []
    for k in R2A_KEYS:
        tab, ref = tabs.get(f"R5_{k}_ret", {}), tabs_ref.get(f"R5_{k}_ret", {})
        if not tab:
            continue
        ids = [i for i in tab if i in ref]
        agree = [float(np.mean([max(a, key=a.get) == max(b, key=b.get) for a, b in zip(tab[i]["pc"], ref[i]["pc"])])) for i in ids]
        toks = [x for i in tab for x in tab[i]["tokc"] + tab[i]["tokt"]]
        rtoks = [x for i in ids for x in ref[i]["tokc"] + ref[i]["tokt"]]
        out.append({"model": alias, "dataset": k, "n": len(tab), "acc_bare": float(np.mean([np.mean(tab[i]["hc"]) for i in tab])),
                    "acc_knn100": float(np.mean([np.mean(tab[i]["ht"]) for i in tab])),
                    "bare_argmax_agreement_with_jev113": float(np.mean(agree)) if agree else float("nan"),
                    "billed_in_tokens_per_request": float(np.mean(toks)) if toks else float("nan"),
                    "billed_over_jev113": (float(np.mean(toks)) / float(np.mean(rtoks))) if toks and rtoks else float("nan")})
    try:
        rows = cache.db.execute("SELECT model_ret, COUNT(*) FROM responses WHERE model_req=? GROUP BY model_ret", (entry.cache_id,)).fetchall()
        out.append({"model": alias, "dataset": "-", "returned_model_ids": {str(a): int(b) for a, b in rows}})
    except Exception:  # noqa: BLE001
        pass
    return out


def completeness(entry, bd, tier, tabs) -> list[str]:
    probs = []
    for c in tier_cells(entry, bd, tier):
        n = len(bd.items_of[tier][c.id])
        if len(tabs.get(c.id, {})) < 0.98 * n:
            probs.append(f"{entry.alias} ({tier}) {c.id}: {len(tabs.get(c.id, {}))}/{n} complete items (< 98%)")
    return probs


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, default=float) if isinstance(v, (list, dict)) else v) for k, v in r.items() if not k.startswith("_")})


def transfer_threshold(n_models: int) -> int:
    """Cross-model rule: confirmed on at least ceil(2N/3) of the N non-Jev models of the frozen bundle (6 -> 4, 7 -> 5).
    N and the threshold are written into run5_requests.json by --write-requests and frozen with it; --analyze reads them."""
    return math.ceil(2 * n_models / 3) if n_models else 0


def transfer_summary(prim: list[dict], family_models: list[str], need: int | None = None) -> list[dict]:
    """Pre-registered cross-model rule, fixed before any Run 5 call: over the family models other than jev-1.14 (the version
    anchor), a claim TRANSFERS if its test is confirmed (R1: equivalent) on at least `need` models (recommended bundle: 5 of
    7) and no model shows a confirmed opposite effect; PARTIALLY if confirmed on at least one model but fewer than the
    threshold, or if any model is opposite; else DOES NOT. A model without results (dropped at its pilot) counts as not
    confirmed; N is not reduced."""
    vendors = [m for m in family_models if m != "jev-1.14"]
    N = len(vendors)
    need = transfer_threshold(N) if need is None else need
    out = []
    for t in FAMILY_TESTS:
        rs = [r for r in prim if r["test"] == t and r["model"] in vendors]
        conf = [r["model"] for r in rs if r["reject"]]
        opp = [r["model"] for r in rs if opposite(r)]
        same_sign = [r["model"] for r in rs if (r["estimate"] < 0 if r["kind"] == "harm" else abs(r["estimate"]) < r["margin"]
                                                if r["kind"] == "tost" else r["estimate"] > (r["margin"] if t == "R2c" else 0))]
        verdict = ("transfers" if N and len(conf) >= need and not opp else "partially transfers" if conf else "does not transfer")
        out.append({"test": t, "N_models": N, "threshold": need, "confirmed_on": conf, "opposite_on": opp,
                    "point_estimate_on_jev_side": same_sign, "verdict": verdict})
    return out


def analyse(bd, cache, plan: list[tuple[str, str]], family_models, out_dir: Path, suffix: str = "", log=print,
            transfer_min: int | None = None) -> dict:
    prim, sec, desc, probs = [], [], [], []
    tabs_ref = {t: model_tabs("jev-1.13.0", bd, t, cache) for t in {tier for _a, tier in plan}}
    for a, tier in plan:
        e = MR.get(a)
        tabs = model_tabs(e.cache_id, bd, tier, cache, e)
        probs += completeness(e, bd, tier, tabs)
        rows = family_tests(a, e, bd, tabs, tier)
        refs = family_tests(REF, e, bd, tabs_ref[tier], tier, draws=B_SEC)
        hm = GS.holm({r["test"]: r["p_raw"] for r in rows})                 # one Holm family PER MODEL (4 tests)
        for r, rr in zip(rows, refs):
            r["ref_jev113_estimate"], r["ref_jev113_ci90"] = rr["estimate"], [rr["ci90_lo"], rr["ci90_hi"]]
            r["in_family"] = a in family_models
            r["p_holm"], r["reject"] = hm[r["test"]]["p_holm"], bool(hm[r["test"]]["reject"])
            r["decision"] = decide(r, r["reject"]) if r["in_family"] else "exploratory (" + decide(r, r["reject"]) + ")"
            r["qualifiers"] = qualifiers(r)
        prim += rows
        sec += secondary_rows(a, e, bd, tabs, tabs_ref[tier], tier)
        desc += descriptive_rows(a, e, bd, tabs, tabs_ref[tier], cache)
        if SPEND_LOG.exists() and not suffix:          # per-model spend summary: our estimate vs ledger vs vendor-billed
            ls = [json.loads(x) for x in SPEND_LOG.read_text(encoding="utf-8").splitlines() if x.strip()]
            ls = [x for x in ls if x["model"] == a]
            if ls:
                rep = [x["vendor_reported_usd"] for x in ls if x.get("vendor_reported_usd") is not None]
                desc.append({"model": a, "dataset": "-", "spend_estimate_usd": ls[-1]["estimate_usd"], "spend_cap_usd": ls[-1]["cap_usd"],
                             "spend_ledger_usd": sum(x["ledger_usd"] for x in ls),
                             "spend_vendor_reported_usd": sum(rep) if rep else None,
                             "openrouter_balance_first_before": ls[0].get("openrouter_balance_before"),
                             "openrouter_balance_last_after": ls[-1].get("openrouter_balance_after")})
    fam = {f"{r['model']}:{r['test']}": r["p_raw"] for r in prim if r["in_family"]}
    hw = GS.holm(fam) if fam else {}
    for r in prim:                                                            # sensitivity: one Holm family over every model
        h = hw.get(f"{r['model']}:{r['test']}")
        r["p_holm_all_models"] = h["p_holm"] if h else float("nan")
        r["reject_all_models"] = bool(h["reject"]) if h else False
    summ = transfer_summary(prim, list(family_models), transfer_min)
    for p_ in probs:
        log("VALIDITY: " + p_)
    write_csv(out_dir / f"run5_primary{suffix}.csv", prim)
    write_csv(out_dir / f"run5_secondary{suffix}.csv", sec)
    write_csv(out_dir / f"run5_descriptive{suffix}.csv", desc)
    write_csv(out_dir / f"run5_transfer{suffix}.csv", summ)
    lines = ["| Model (tier) | Test | Estimate (points) | 90% CI (class clusters) | Jev 1.13, same items | p raw | p Holm (model) | Decision |",
             "|---|---|---|---|---|---|---|---|"]
    for r in prim:
        lines.append(f"| {r['model']} ({r['tier']}) | {r['test']} (n={r['n_items']}) | {100 * r['estimate']:+.2f} | [{100 * r['ci90_lo']:+.2f}, "
                     f"{100 * r['ci90_hi']:+.2f}] | {100 * r['ref_jev113_estimate']:+.2f} | {r['p_raw']:.2g} | {r['p_holm']:.2g} | "
                     f"{r['decision']}{'; ' + '; '.join(r['qualifiers']) if r['qualifiers'] else ''} |")
    lines += ["", "| Test | Models (N) | Threshold | Confirmed on | Opposite on | Verdict |", "|---|---|---|---|---|---|"]
    lines += [f"| {s['test']} | {s['N_models']} | {s['threshold']} | {', '.join(s['confirmed_on']) or '-'} | {', '.join(s['opposite_on']) or '-'} | "
              f"{s['verdict']} |" for s in summ]
    (out_dir / f"run5_primary{suffix}.md").write_text("# Run 5 primary results (pre-registered rule)\n\n" + "\n".join(lines) + "\n",
                                                      encoding="utf-8", newline="\n")
    for l in lines:
        log(l)
    from ..backends.openai_decisions import MISSING_OPTIONS
    (out_dir / f"run5_run_meta{suffix}.json").write_text(json.dumps(
        {"validity_problems": probs, "plan": plan, "family_models": list(family_models), "transfer": summ,
         "decisions_missing_options": dict(MISSING_OPTIONS)}, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    return {"primary": prim, "validity_problems": probs, "transfer": summ}


# ============================================================================================ planning (dry)

def _phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def planning(bd, ro, tiers, log=print) -> list[dict]:
    """Power per tier, ASSUMING a new model's item-level variability equals Jev 1.13's on the same items (no options limit).
    Planning effects (the Gate rule): R2a, R2b, R2c = 50% of Jev 1.13's estimate (R2c: distance = half - 10 points); R1 = Jev 1.13's
    lever estimates (distance = margin - |estimate|; IUT lower bound). alpha / 4 is the Bonferroni bound of the per-model Holm
    family; alpha / 2 applies when R2b and R2c reject (their power is ~1), as Holm then tests the other two at >= alpha / 2."""
    out = []
    # R1 planning effect: Jev 1.13's 5-stimulus lever estimates on the 600 items (the full-tier cells), not the noisier
    # estimate on one tier's rotated subset; the tier's own bootstrap SE is used.
    full_r1 = family_tests(REF, None, bd, model_tabs("jev-1.13.0", bd, "full", ro), "full", draws=1000)[0]["components"]
    for tier in tiers:
        tabs = model_tabs("jev-1.13.0", bd, tier, ro)
        for r in family_tests(REF, None, bd, tabs, tier, draws=4000):
            if r["test"] == "R1":
                for L, c in r["components"].items():
                    c["estimate_rotated"] = c["estimate"]
                    c["estimate"] = full_r1[L]["estimate"]
            se = float(np.std(r["_draws"])) if len(r["_draws"]) else float("nan")
            pw = {}
            for lab, a in (("a/4", ALPHA / 4), ("a/2", ALPHA / 2)):
                z = R3._z(a)
                if r["test"] == "R1":
                    ps = []
                    for c in r["components"].values():
                        se_l = (c["ci90"][1] - c["ci90"][0]) / (2 * 1.645) if c.get("ci90") else float("nan")
                        ps.append(_phi((r["margin"] - abs(c["estimate"])) / max(se_l, 1e-9) - z))
                    pw[lab] = max(0.0, sum(ps) - (len(ps) - 1))
                else:
                    dist = 0.5 * abs(r["estimate"]) - (DEFS_SUP if r["test"] == "R2c" else 0.0)
                    pw[lab] = _phi(dist / max(se, 1e-9) - z)
            eff = ("; ".join(f"{L} {100 * c['estimate']:+.2f}" for L, c in r["components"].items()) if r["test"] == "R1"
                   else f"{100 * r['estimate']:+.2f}")
            out.append({"tier": tier, "test": r["test"], "n_items": r["n_items"], "jev113": eff, "se_points": 100 * se,
                        "margin": r["margin"], "power_a4": pw["a/4"], "power_a2": pw["a/2"]})
    log("planning (Jev 1.13 on the same items; half its effect for R2; Jev's own estimate for R1):")
    log(f"{'tier':<10}{'test':<6}{'n':>6}{'SE':>7}{'margin':>8}{'power a/4':>11}{'a/2':>7}  Jev 1.13 estimate")
    for r in out:
        log(f"{r['tier']:<10}{r['test']:<6}{r['n_items']:>6}{r['se_points']:>7.2f}{100 * r['margin']:>8.1f}{r['power_a4']:>11.2f}"
            f"{r['power_a2']:>7.2f}  {r['jev113']}")
    return out


# ============================================================================================ sending

def now_iso() -> str:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def openrouter_aliases() -> list[str]:
    return [a for a, e in MR.REGISTRY.items() if e.provider == "openrouter"]


def openrouter_spent(cache) -> float:
    """Run 5 ledger spend of every OpenRouter model so far (the OpenRouter-wide cap counts against this)."""
    al = openrouter_aliases()
    q = f"SELECT COALESCE(SUM(usd),0) FROM spend WHERE stage IN (?, ?) AND alias IN ({','.join('?' * len(al))})"
    return float(cache.db.execute(q, (STAGE, "RUN5_PROBE", *al)).fetchone()[0])


def require_balance(entry, need_cap: float, when: str, log=print) -> float:
    """Free GET of the remaining OpenRouter credit; refuse unless it covers this model's remaining cap + the margin."""
    from ..backends.decision_vendors import openrouter_balance
    bal, how = openrouter_balance()
    need = max(need_cap, 0.0) + OPENROUTER_MARGIN_USD
    log(f"{entry.alias}: OpenRouter credit {when}: {'$%.4f' % bal if bal is not None else 'unknown'} ({how}); need >= ${need:.4f}")
    if bal is None or bal < need:
        raise SystemExit(f"{entry.alias}: REFUSED {when}: OpenRouter credit {bal} is unknown or below cap + ${OPENROUTER_MARGIN_USD:.0f} "
                         f"margin (${need:.4f})")
    return bal


async def send_model(entry: MR.ModelEntry, tier: str, bd: B5, cache, est: dict, mock: bool, log=print, seed: int = 0) -> dict:
    """One shuffled queue (cells interleaved in time). The first PILOT requests (stratified over cells) go alone: any failure,
    a model-id mismatch, grounding, or a billed / estimated token ratio that would push the model past its 1.5x cap stops the
    model before the rest are sent. The guard's ceiling for this model = min(env ceiling, ledger now + 1.5 x estimate)."""
    per_cell = []
    for c in tier_cells(entry, bd, tier):
        per_cell.append(cell_tasks(bd, tier, c)[0])
    tasks = [t for ts in per_cell for t in ts]
    pend: dict = {}
    for t in tasks:
        k = cache_key(entry.cache_id, t.request, t.rep)
        if k not in pend and cache.get(k) is None:
            pend[k] = t
    rng = random.Random(seed)
    items = list(pend.items())
    rng.shuffle(items)
    # stratified pilot: round-robin over cells
    by_cell = defaultdict(list)
    for k, t in items:
        by_cell[t.tag["tech"]].append((k, t))
    pilot = []
    while len(pilot) < min(PILOT, len(items)):
        for cid in sorted(by_cell):
            if by_cell[cid] and len(pilot) < PILOT:
                pilot.append(by_cell[cid].pop(0))
    pk = {k for k, _ in pilot}
    rest = [(k, t) for k, t in items if k not in pk]
    # Guards. Workers of other vendors spend IN PARALLEL on the same ledger, so this model's own caps count only its own spend
    # (tracked here), while the global JPL_SPEND_CEILING_USD and the $137 / $150 project limits use the shared ledger.
    cap = MR.CAP_MULT * est["usd"]
    own_cap = cap
    is_or = entry.provider == "openrouter" and not mock
    bal0 = None
    if is_or:                                         # OpenRouter models run one after another inside the OpenRouter worker
        spent_or = openrouter_spent(cache)
        room = OPENROUTER_CAP_USD - spent_or
        if cap > room:
            raise SystemExit(f"{entry.alias}: REFUSED: OpenRouter-wide cap ${OPENROUTER_CAP_USD:.2f}: Run 5 OpenRouter spend so far "
                             f"${spent_or:.4f} + this model's cap ${cap:.4f} would pass it")
        own_cap = min(cap, room)
        bal0 = require_balance(entry, cap, "before the pilot", log)
    shared = BudgetGuard(cache)                       # env ceiling (global), hard stop, freeze
    spent = [0.0]

    def check(extra: float = 0.0) -> None:
        if not mock:
            shared.check(STAGE, extra)
            if spent[0] + extra > own_cap:
                raise BudgetError(f"{entry.alias}: model cap: spent ${spent[0]:.4f} + ${extra:.4f} would pass ${own_cap:.4f}")

    check(est["usd"])
    be = entry.backend(mock=mock)
    sem = asyncio.Semaphore(64 if mock else entry.concurrency)
    rps = None if mock else RATE_LIMIT_RPS.get(entry.provider)
    gap = 1.0 / rps if rps else 0.0
    next_slot = [0.0]
    stop: dict = {"err": None}
    fails: Counter = Counter()
    sent = [0]
    billed, planned, no_usage = [0], [0], [0]
    reported, computed = [0.0], [0.0]
    failed: list = []

    async def pace():
        if gap:
            loop = asyncio.get_running_loop()
            t = max(loop.time(), next_slot[0])
            next_slot[0] = t + gap
            await asyncio.sleep(max(0.0, t - loop.time()))

    async def one(k, t):
        if stop["err"]:
            return
        async with sem:
            if stop["err"]:
                return
            try:
                check(0.0)
                await pace()
                rec: Record = await be.send(t.request)
            except (BudgetError, ModelIdMismatch, LogprobsUnavailable, Fatal) as e:
                stop["err"] = e
                return
            except Exception as e:  # noqa: BLE001  (counted; the item stays incomplete and may be re-sent)
                fails[f"{type(e).__name__}: {str(e)[:120]}"] += 1
                failed.append((k, t))
                return
            plan_tok = est_tokens(entry, t.request, None if mock else cache)
            tin = rec.input_tokens
            if tin <= 0 and entry.spec.price_in > 0:          # usage missing: book the planned count (never book $0)
                tin, no_usage[0] = plan_tok, no_usage[0] + 1
            usd = entry.cost(tin, rec.output_tokens)
            rep = getattr(be, "cost_of", {}).pop(id(rec), None)  # OpenRouter's own usage.cost, when reported
            if rep is not None:
                reported[0] += rep
                computed[0] += usd
                usd = max(usd, rep)
            cache.put(k, entry.alias, entry.cache_id, STAGE, t.tag, rec)
            cache.add_spend(rec.ts, entry.alias, STAGE, tin, rec.output_tokens, usd)
            spent[0] += usd
            sent[0] += 1
            billed[0] += tin
            planned[0] += plan_tok

    try:
        await asyncio.gather(*(one(k, t) for k, t in pilot))
        if pilot and (stop["err"] or fails):
            raise SystemExit(f"{entry.alias}: PILOT FAILED: {stop['err'] or dict(fails)}")
        ratio = billed[0] / max(planned[0], 1)
        pr = reported[0] / computed[0] if computed[0] > 0 else 1.0
        log(f"{entry.alias}: pilot of {len(pilot)} requests OK; billed / estimated input tokens = {ratio:.2f}"
            + (f"; vendor-reported / registry-priced cost = {pr:.2f}" if computed[0] > 0 else "")
            + (f"; {no_usage[0]} responses without usage (planned count booked)" if no_usage[0] else ""))
        if not mock and est["usd"] * max(ratio, 1.0) * max(pr, 1.0) > own_cap:
            raise SystemExit(f"{entry.alias}: STOPPED after the pilot: measured token ratio {ratio:.2f} x price ratio {pr:.2f} puts "
                             f"the estimate (${est['usd'] * ratio * pr:.3f}) above the 1.5x cap ${cap:.3f}; re-price and re-approve")
        if is_or:
            require_balance(entry, own_cap - spent[0], "before the full send", log)
        await asyncio.gather(*(one(k, t) for k, t in rest))
        again = [(k, t) for k, t in failed]                 # one re-send of failed requests (pre-registered, Section 11)
        failed.clear()
        if again and not stop["err"]:
            log(f"{entry.alias}: re-sending {len(again)} failed requests once")
            await asyncio.gather(*(one(k, t) for k, t in again))
    finally:
        await be.aclose()
        cache.flush()
        bal1 = None
        if is_or:
            from ..backends.decision_vendors import openrouter_balance
            try:
                bal1, how = openrouter_balance()
                log(f"{entry.alias}: OpenRouter credit after the model: {'$%.4f' % bal1 if bal1 is not None else 'unknown'} ({how})")
            except Exception as e:  # noqa: BLE001
                log(f"{entry.alias}: OpenRouter balance after the model: unavailable ({type(e).__name__})")
        if not mock:
            SPEND_LOG.parent.mkdir(parents=True, exist_ok=True)
            with SPEND_LOG.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"ts": now_iso(), "model": entry.alias, "tier": tier, "estimate_usd": round(est["usd"], 6),
                                    "cap_usd": round(own_cap, 6), "ledger_usd": round(spent[0], 6),
                                    "failures_after_resend": len(failed), "stopped": str(stop["err"]) if stop["err"] else None,
                                    "vendor_reported_usd": round(reported[0], 6) if computed[0] > 0 else None,
                                    "registry_priced_usd_for_reported_calls": round(computed[0], 6) if computed[0] > 0 else None,
                                    "sent": sent[0], "openrouter_balance_before": bal0, "openrouter_balance_after": bal1}) + "\n")
    for t in tasks:
        cache.observe(STAGE, entry.alias, cache_key(entry.cache_id, t.request, t.rep), t.tag)
    cache.flush()
    if stop["err"]:
        raise SystemExit(f"{entry.alias}: STOPPED: {type(stop['err']).__name__}: {stop['err']}")
    log(f"{entry.alias} ({tier}): sent {sent[0]} of {len(items)} new requests, ${spent[0]:.4f} (cap ${own_cap:.4f}); failures "
        f"{sum(fails.values())}, still failing after one re-send {len(failed)}" + (f" {dict(fails.most_common(3))}" if fails else ""))
    return {"sent": sent[0], "failures": dict(fails)}


# ============================================================================================ local clones

def rid(req: Request) -> str:
    return hashlib.sha256(json.dumps({"state": req.state, "q": req.question(), "assets": req.assets}, ensure_ascii=False).encode()).hexdigest()


def all_requests(bd, tier, max_options) -> dict:
    out: dict = {}
    for c in CELLS[tier]:
        if max_options is not None and len(bd.ns[c.dataset].opts) > max_options:
            continue
        for t in cell_tasks(bd, tier, c)[0]:
            out.setdefault(rid(t.request), (t.request, []))[1].append(t.tag)
    return out


def export_requests(path: Path, bd, tier, max_options) -> int:
    reqs = all_requests(bd, tier, max_options)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r_id, (rq, tags) in reqs.items():
            f.write(json.dumps({"rid": r_id, "state": rq.state, "qtype": rq.qtype, "instructions": rq.instructions,
                                "criteria": rq.criteria, "cells": sorted({t["tech"] for t in tags})}, ensure_ascii=False) + "\n")
    return len(reqs)


def import_results(alias: str, path: Path, bd, tier) -> tuple[int, int]:
    e = MR.get(alias)
    if e.status != "import":
        raise SystemExit(f"{alias} is not an import-only model")
    reqs = all_requests(bd, tier, None)
    cache = Cache(data_dir() / "cache.sqlite")
    ok = bad = 0
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            hit = reqs.get(d["rid"])
            if hit is None or set(d["probs"]) != set(hit[0].option_names()):
                bad += 1
                continue
            rq, tags = hit
            rec = Record(probs={k: float(v) for k, v in d["probs"].items()}, model_returned=d.get("model_returned", alias),
                         input_tokens=int(d.get("input_tokens", 0)), ts=float(d.get("ts", 0.0)))
            key = cache_key(e.cache_id, rq)
            cache.put(key, alias, e.cache_id, STAGE + "_import", tags[0], rec)
            for t in tags:
                cache.observe(STAGE + "_import", alias, key, t)
            ok += 1
    finally:
        cache.close()
    return ok, bad


# ============================================================================================ freeze

def _fm5():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest_run5 as FM5
    finally:
        sys.path.pop(0)
    return FM5


def write_requests(bd, bundle: str, plan, family_models, est_usd: dict | None = None) -> Path:
    import datetime as _dt
    data = {"schema": 2, "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "note": "Run 5 request digests per model and cell (sha256 of the sorted cache keys; label-free hashes). Written by "
                    "--dry --write-requests; --live refuses if a recomputed digest differs. DRAFT until the local freeze.",
            "bundle": bundle, "family_models": list(family_models), "family_tests": list(FAMILY_TESTS),
            "transfer_rule": {"n_models": len([m for m in family_models if m != "jev-1.14"]),
                              "min_confirmed": transfer_threshold(len([m for m in family_models if m != "jev-1.14"])),
                              "and": "no model shows a confirmed opposite effect"},
            "feasible_wrong_items": {k: v for k, v in bd.feasible.items()},
            "openrouter_cap_usd": OPENROUTER_CAP_USD, "openrouter_margin_usd": OPENROUTER_MARGIN_USD, "cap_mult": MR.CAP_MULT,
            "models": {a: {"tier": tier, "cache_id": MR.get(a).cache_id, "wire_model": MR.get(a).spec.model_id,
                           "pin": MR.get(a).pin, "provider": MR.get(a).provider,
                           "estimate_usd": round((est_usd or {}).get(a, float("nan")), 6),
                           "cells": request_digest(MR.get(a), tier, bd)} for a, tier in plan}}
    POST.mkdir(parents=True, exist_ok=True)
    REQS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return REQS_JSON


# ============================================================================================ main

def resolve_plan(a) -> tuple[list[tuple[str, str]], list[str]]:
    bundle = MR.BUNDLES[a.bundle]
    if a.models:
        plan = []
        for x in [y.strip() for y in a.models.split(",") if y.strip()]:
            MR.get(x)
            if x == REF:
                raise SystemExit("jev-1.13 is the cached reference, not a Run 5 model")
            tier = a.tier or bundle.get(x)
            if not tier:
                raise SystemExit(f"{x} is not in bundle {a.bundle!r}: pass --tier")
            plan.append((x, tier))
    else:
        plan = list(bundle.items())
    family = [m for m in bundle if MR.get(m).status in ("ready", "unverified")]
    return plan, family


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="no API call: coverage, cost per model and tier, grounding check, planning")
    g.add_argument("--live", action="store_true", help="PAID: verify the local Run 5 freeze and digests, pilot, send")
    g.add_argument("--analyze", action="store_true", help="score from the cache only (read-only)")
    g.add_argument("--mock", action="store_true", help="free: mock backends for every model AND the reference, pseudo labels")
    g.add_argument("--export-requests", metavar="JSONL")
    g.add_argument("--import-results", nargs=2, metavar=("ALIAS", "JSONL"))
    ap.add_argument("--bundle", choices=sorted(MR.BUNDLES), default=MR.DEFAULT_BUNDLE)
    ap.add_argument("--models", default="", help="comma list (default: every model of the bundle)")
    ap.add_argument("--tier", choices=MR.TIERS, default=None, help="tier for --models not in the bundle (and for export/import)")
    ap.add_argument("--all-tiers", action="store_true", help="with --dry: price every registered model at every tier")
    ap.add_argument("--max-options", type=int, default=None)
    ap.add_argument("--write-requests", action="store_true")
    ap.add_argument("--items", type=int, default=None, help="--mock only")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args(argv)
    if not (a.live or a.analyze or a.mock or a.export_requests or a.import_results):
        a.dry = True
    if a.items and not a.mock:
        ap.error("--items is only for --mock")
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    plan, family = resolve_plan(a)

    if a.mock:
        bd = assemble("mock", a.items)
        cache = Cache(data_dir() / "cache_mock.sqlite")
        try:
            sendable = [(x, t) for x, t in plan if MR.get(x).status != "import"]
            for tier in sorted({t for _x, t in sendable}):
                asyncio.run(send_model(MR.get(REF), tier, bd, cache, {"usd": 0.0}, mock=True))
            for x, tier in sendable:
                asyncio.run(send_model(MR.get(x), tier, bd, cache, {"usd": 0.0}, mock=True))
            analyse(bd, cache, sendable, family, out_dir, suffix="_mock")
        finally:
            cache.close()
        print("MOCK run: pseudo labels, mock responses, cache_mock.sqlite; the numbers mean nothing (code path check only)")
        return 0

    bd = assemble("analyze" if a.analyze else "live" if a.live else "dry")
    if a.export_requests:
        print(f"wrote {export_requests(Path(a.export_requests), bd, a.tier or 'standard', a.max_options)} unique requests")
        return 0
    if a.import_results:
        ok, bad = import_results(a.import_results[0], Path(a.import_results[1]), bd, a.tier or "standard")
        print(f"imported {ok} records for {a.import_results[0]}; {bad} lines did not match a Run 5 request")
        return 0
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    try:
        if a.analyze:
            fr = json.loads(REQS_JSON.read_text(encoding="utf-8")) if REQS_JSON.exists() else {}
            analyse(bd, ro, plan, fr.get("family_models", family), out_dir,
                    transfer_min=(fr.get("transfer_rule") or {}).get("min_confirmed"))
            return 0
        if a.dry:
            todo = ([(x, t) for x in MR.REGISTRY if x != REF and MR.get(x).status != "import" for t in MR.TIERS]
                    if a.all_tiers else [(x, t) for x, t in plan if MR.get(x).status != "import"])
            ests = [estimate(MR.get(x), t, bd, ro) for x, t in todo]
            print_estimate_table(ests)
            for e in ests:
                if (e["model"], e["tier"]) in plan:
                    print(f"  {e['model']} ({e['tier']}):")
                    print_cells(e)
            for bname, bmap in MR.BUNDLES.items():
                tot = sum(e["usd"] for e in ests if bmap.get(e["model"]) == e["tier"])
                have = all(any(e["model"] == m and e["tier"] == t for e in ests) for m, t in bmap.items())
                if have:
                    print(f"bundle {bname:<12} ${tot:.4f} estimated (cap 1.5x = ${MR.CAP_MULT * tot:.4f}; if tokens bill +40%: ${1.4 * tot:.4f})")
            ors = [e for e in ests if MR.get(e["model"]).provider == "openrouter" and (e["model"], e["tier"]) in plan]
            if ors:
                print(f"OpenRouter guard: {len(ors)} models, estimate ${sum(e['usd'] for e in ors):.4f}, 1.5x caps "
                      f"${sum(e['cap_usd'] for e in ors):.4f} <= OpenRouter-wide cap ${OPENROUTER_CAP_USD:.2f} "
                      f"({'OK' if sum(e['cap_usd'] for e in ors) <= OPENROUTER_CAP_USD else 'EXCEEDED'}). Live, before each model's "
                      f"pilot and before its full send, the remaining credit (free GET /api/v1/credits with a management key, "
                      f"else /api/v1/key) must be >= its remaining cap + ${OPENROUTER_MARGIN_USD:.0f}; balances before / after, "
                      f"the ledger spend and OpenRouter's billed usage.cost are written to {SPEND_LOG.relative_to(ROOT).as_posix()}")
                for e in ors:
                    print(f"    {e['model']:<15} estimate ${e['usd']:.4f}  cap ${e['cap_usd']:.4f}  credit required at start "
                          f">= ${e['cap_usd'] + OPENROUTER_MARGIN_USD:.4f}")
            nv = len([m for m in family if m != "jev-1.14"])
            print(f"cross-model rule for bundle {a.bundle!r}: transfers if confirmed on >= {transfer_threshold(nv)} of {nv} non-Jev "
                  f"models ({', '.join(m for m in family if m != 'jev-1.14')}) and none opposite")
            low = [f"{e['model']}/{e['tier']} {r['cell']} {r['ref_coverage']:.1%}" for e in ests for r in e["cells"]
                   if r["ref_coverage"] < REF_COVERAGE_MIN]
            print("Jev 1.13 reference coverage: " + ("OK (every cell >= 98%)" if not low else "LOW: " + "; ".join(low[:12])))
            for tier in sorted({t for _x, t in todo}):
                grounding_check(bd, tier)
            planning(bd, ro, sorted({t for _x, t in todo}, key=MR.TIERS.index))
            if a.write_requests:
                est_of = {e["model"]: e["usd"] for e in ests if (e["model"], e["tier"]) in plan}
                print(f"wrote {write_requests(bd, a.bundle, plan, family, est_of).relative_to(ROOT).as_posix()} (draft until the freeze)")
            if a.json_out:
                Path(a.json_out).write_text(json.dumps({f"{e['model']}/{e['tier']}": {k: e[k] for k in ("usd", "cap_usd", "new", "status")}
                                                        for e in ests}, indent=1), encoding="utf-8")
            ok, probs, man = _fm5().verify(None)
            print(f"Run 5 manifest: {'OK ' + man.get('_path', '') if ok else 'NOT VERIFIED (' + (probs[0] if probs else '?') + ')'}"
                  " -- --live refuses unless it verifies")
            return 0
        # ---- live
        ok, probs, _man = _fm5().verify(None)
        if not ok:
            raise SystemExit("REFUSED: the Run 5 freeze manifest does not verify:\n  " + "\n  ".join(probs[:20]))
        orx = [MR.get(x) for x, _t in plan if MR.get(x).provider == "openrouter"]
        if orx:                                         # free public catalogue: pins and prices unchanged since the freeze
            from ..backends.decision_vendors import check_pins, openrouter_catalogue
            bad = check_pins(orx, openrouter_catalogue())
            if bad:
                raise SystemExit("REFUSED: OpenRouter catalogue differs from the pins:\n  " + "\n  ".join(bad))
        fr = json.loads(REQS_JSON.read_text(encoding="utf-8"))
        ests = {}
        for x, tier in plan:
            e = MR.get(x)
            if not e.sendable:
                raise SystemExit(f"REFUSED: {x} has status {e.status!r} (no verified backend)")
            fz = fr["models"].get(x)
            if fz is None or fz["tier"] != tier or request_digest(e, tier, bd) != fz["cells"]:
                raise SystemExit(f"REFUSED: {x} ({tier}): not in the frozen request list, or its requests changed since the freeze")
            ests[x] = estimate(e, tier, bd, ro)
            if ests[x]["min_ref_coverage"] < REF_COVERAGE_MIN:
                raise SystemExit(f"REFUSED: {x}: Jev 1.13 reference coverage {ests[x]['min_ref_coverage']:.1%} < 98%")
    finally:
        ro.close()
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")          # SQLite WAL + retry on 'locked': safe for parallel worker processes
    failed_models = []
    try:
        for x, tier in plan:                              # models of ONE worker run one after another
            try:
                asyncio.run(send_model(MR.get(x), tier, bd, cache, ests[x], mock=False))
            except SystemExit as e:                       # one model failing does not stop the next one of this worker
                print(f"MODEL FAILED: {x}: {e}")
                failed_models.append(x)
        print(f"ledger ${cache.total_spend():.3f}" + (f"; failed models: {', '.join(failed_models)}" if failed_models else ""))
    finally:
        cache.close()
    return 1 if failed_models else 0


if __name__ == "__main__":
    sys.exit(main())
