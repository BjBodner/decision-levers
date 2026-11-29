"""Run 3: the third pre-registered confirmatory run, on FRESH items (never sent in any request) of four datasets. Jev 1.13,
plus an OPTIONAL secondary block on Jev 1.14.

Pre-registration: reports/preregistration_run3.md. Items: datasets/run3.py. Every request is built by an existing dev /
Gate builder (byte-identical for paraphrases 0 and 1), except the Run 3 additions named in the pre-registration (the third
instruction paraphrase of H1 and the dose relabelling of H2). The analysis follows the Gate rule (paired item accuracy,
paraphrase-averaged, cluster bootstrap, Holm over the family) with ONE change: the primary cluster unit is the GOLD CLASS,
resampled within each dataset (dataset-stratified class clustering); near-duplicate groups are the secondary unit.

    python -m jev_prompt_lab.stages.run3 --dry                   # sealed labels, cache read-only: fresh counts, checks, power, cost
    python -m jev_prompt_lab.stages.run3 --dry --write-items     # also write registry_post/run3/run3_items.json (label-free)
    python -m jev_prompt_lab.stages.run3 --mock --items 40       # free: mock backend, PSEUDO labels, cache_mock.sqlite
    python -m jev_prompt_lab.stages.run3 --live --block main --max-usd 4.0     # PAID (jev-1.13); refuses unless 3 manifests verify
    python -m jev_prompt_lab.stages.run3 --live --block v14 --max-usd 1.5      # PAID, OPTIONAL (jev-1.14 + its 1.13 counterparts)
    python -m jev_prompt_lab.stages.run3 --analyze --block main  # re-score from the cache only (no backend)

--live and --analyze refuse unless (1) the Run 3 manifest (registry_post/freeze/manifest_run3_*.json) verifies, (2) the
Gate 2 manifest verifies, (3) no frozen file of the first Gate changed, and (4, --live only) the fresh-item list recomputed
from the cache equals the frozen list.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..budget import cost_usd, estimate_tokens
from ..cache import cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import gate as G
from ..datasets import run3 as D3
from ..datasets.base import Item
from ..screen import Technique, build_tasks, single
from . import gate as GS

ALIAS = "jev-1.13"
ALIAS_V = "jev-1.14"
PARAS = 2                       # paraphrases 0 and 1 (the dev / Gate ones) for every arm except H1
P = 100                         # pool per class (dev pool)
P_LOW = 5                       # low-label regime (H4): the first 5 per class of the same pool
M = 20                          # neighbours retrieved
ALPHA = 0.05
EQ_MARGIN = 0.02                # H1: equivalence margin (2 points), as the Gate's T6
DEFS_NI = 0.02                  # H3b: ids+defs non-inferior to names+defs, margin 2 points (Gate T7b)
DEFS_SUP = 0.10                 # H3a: ids+defs beat ids by MORE than 10 points ("much better")
ENS_NI = 0.015                  # H5 (secondary): bare x vote x LR non-inferior to the kNN-20 prompt, margin 1.5 (Gate 2 G5)
EPS_ENS = 1e-3
B = 20000
B_SEC = 10000
BOOT_SEED = 20261110
LR_THREADS = 4
KEYS = D3.KEYS
RESULTS = ROOT / "experiments" / "results"
POST = ROOT / "registry_post" / "run3"
ITEMS_JSON = POST / "run3_items.json"
DEFS_JSON = POST / "run3_definitions.json"
STIM_JSON = POST / "run3_stimuli.json"
LEVERS_JSON = ROOT / "registry_post" / "datasets" / "phrasing_levers_r10.json"
FREEZE_DIR = ROOT / "registry_post" / "freeze"
# billed / estimated input tokens (stages/gate.CALIB, the Gate's conservative per-dataset ratios). MASSIVE has no cached
# request: it gets the LARGEST ratio measured on any dataset (CLINC150, 1.84). 1.14 bills exactly as 1.13: on 39,600 paired
# cached observations (same technique, item, paraphrase, arm) the billed-token ratio 1.14 / 1.13 was 1.000 (median 1.000,
# range 0.864-1.157), so V_SAFETY = 1.0.
CALIB = {"massive": 1.84, "ledgar": GS.CALIB["ledgar"], "metatool": GS.CALIB["metatool"], "cfpb3": GS.CALIB["cfpb"]}
V_SAFETY = 1.0

# Items per arm: the first n analysed fresh items of the dataset's fixed order (after the label filter for LEDGAR / CFPB).
N_H1, N_H2, N_H3, N_H3_IDS, N_H4, N_H5, N_H5_INTENT, N_V = 600, 300, 1200, 200, 600, 1000, 600, 400
N_USE = max(N_H1, N_H2, N_H3, N_H3_IDS, N_H4, N_H5, N_H5_INTENT, N_V)
DEFS_KEYS = ("massive", "ledgar", "cfpb3")        # H3: queries NOT generated from definitions (MetaTool excluded)
V_KEYS = ("cfpb3", "metatool")                    # optional 1.14 block


# ============================================================================================ the pre-registered plan

@dataclass(frozen=True)
class Arm3:
    id: str
    dataset: str
    builder: str            # phr | dose | defs_ni | defs_ids | dense5 | dense100 | v_dense100 | v_top3 | v_persona | v_shares
    n: int
    paras: int = PARAS
    alias: str = ALIAS
    block: str = "main"     # main (1.13 Run 3) | v14 (optional block: 1.14 arms and their 1.13 counterparts)
    desc: str = ""
    extra: tuple = ()


def _levers() -> dict[str, dict[str, str]]:
    d = json.loads(LEVERS_JSON.read_text(encoding="utf-8"))
    return {"persona": d["persona"], "polite": d["polite"]}


def _new_paraphrase() -> dict[str, str]:
    return json.loads(STIM_JSON.read_text(encoding="utf-8"))["new_paraphrase"]


def _defs() -> dict[str, dict[str, str]]:
    return {k: v for k, v in json.loads(DEFS_JSON.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def make_arms() -> tuple[Arm3, ...]:
    out = []
    lev = _levers()
    for k in KEYS:
        for lever, stims in lev.items():
            for sid, text in stims.items():
                out.append(Arm3(f"R3_{k}_phr_{lever}_{sid}", k, "phr", N_H1, 1, desc=f"bare -> {lever} {sid} (H1; one paraphrase "
                                "per item, position mod 3)", extra=(lever, sid, text)))
        for kk in (1, 2, 3):
            out.append(Arm3(f"R3_{k}_dose_k{kk}", k, "dose", N_H2, desc=f"clean TF-IDF kNN-20 -> {kk} of the gold-labelled shown "
                            "examples relabelled, random ranks (H2)", extra=(kk,)))
        if k in DEFS_KEYS:
            out.append(Arm3(f"R3_{k}_defs_ni", k, "defs_ni", N_H3, desc="names + definitions -> cryptic ids + the same definitions (H3b)"))
            out.append(Arm3(f"R3_{k}_defs_ids", k, "defs_ids", N_H3_IDS, desc="cryptic ids -> cryptic ids + definitions (H3a)"))
        out.append(Arm3(f"R3_{k}_dense5", k, "dense5", N_H4, desc="bare -> dense kNN-20 from 5/class (H4, secondary)"))
        out.append(Arm3(f"R3_{k}_dense100", k, "dense100", N_H5 if k in D3.TOPICAL else N_H5_INTENT,
                        desc="bare -> dense kNN-20 from 100/class (H5, secondary)"))
    for k in V_KEYS:
        out.append(Arm3(f"R3_V14_{k}_dense100", k, "dense100", N_V, alias=ALIAS_V, block="v14", desc="1.14: bare -> dense kNN-20"))
        for b, what in (("v_top3", "clean TF-IDF kNN-20 -> labels of the 3 nearest shown wrong (T4)"),
                        ("v_persona", "bare -> the Gate persona prefix (T6)"), ("v_shares", "bare -> true class shares stated (G2)")):
            out.append(Arm3(f"R3_V14_{k}_{b[2:]}", k, b, N_V, alias=ALIAS_V, block="v14", desc="1.14: " + what))
            out.append(Arm3(f"R3_V13_{k}_{b[2:]}", k, b, N_V, alias=ALIAS, block="v14", desc="1.13 counterpart: " + what))
    return tuple(out)


ARMS: tuple[Arm3, ...] = make_arms()
ARM = {a.id: a for a in ARMS}


def arm_of(key: str, builder: str, block: str = "main", alias: str = ALIAS) -> str:
    return next(a.id for a in ARMS if a.dataset == key and a.builder == builder and a.block == block and a.alias == alias)


@dataclass(frozen=True)
class Test3:
    id: str
    hyp: str
    kind: str               # tost | harm | sup | noninf | iut
    datasets: tuple
    margin: float = 0.0
    desc: str = ""


# The confirmatory family (Holm over these 3 only). H4 and H5 are pre-specified SECONDARY estimates (no decision): under the
# primary class clustering their power is below 0.8 at any affordable n (preregistration_run3.md, Section 4).
TESTS: tuple[Test3, ...] = (
    Test3("H1", "H1", "tost", KEYS, EQ_MARGIN, "persona AND politeness prefixes each equivalent to bare within +-2 points "
          "(IUT over the two levers), pooled over 4 datasets, stimuli and paraphrases as random factors"),
    Test3("H2", "H2", "harm", KEYS, 0.0, "accuracy falls linearly with the number of gold-labelled shown examples relabelled "
          "(k = 0..3; slope < 0), pooled over 4 datasets"),
    Test3("H3", "H3", "iut", DEFS_KEYS, 0.0, "ids + definitions beat ids by more than 10 points AND are non-inferior (-2) to names + "
          "definitions (IUT), pooled over MASSIVE, LEDGAR, CFPB"),
)
FAMILY = tuple(t.id for t in TESTS)
SECONDARY = (
    Test3("H4", "H4", "iut", KEYS, 0.0, "at 5/class the dense kNN-20 prompt beats bare AND the nearest centroid (IUT), pooled over 4"),
    Test3("H5", "H5", "noninf", D3.TOPICAL, ENS_NI, "bare x vote x tuned LR non-inferior (-1.5) to dense kNN-20 at 100/class, "
          "TOPICAL datasets (LEDGAR, CFPB) pooled"),
    Test3("H5i", "H5", "harm", D3.INTENT_TOOL, 0.0, "directional: on INTENT / TOOL datasets (MASSIVE, MetaTool) the ensemble "
          "trails the prompt (ensemble - prompt < 0)"),
)


# ============================================================================================ arms (request builders)

def phr_arm(ns, prefix: str, para_of: dict):
    """bare -> prefix + ' ' + instruction, under the item's ASSIGNED paraphrase (stages/r10_batch4.prefix_make, one paraphrase)."""
    def make(ctx, item, para):
        b = ns.base(item, para_of[item.id])
        return single(b), single(replace(b, instructions=f"{prefix} {b.instructions}"))
    return make


def dose_arm(ns, k: int, meta: dict):
    """H2. Display = the Gate T4 clean TF-IDF kNN-20 (r8_mechanism.shown_indices, P=100, m=20, <= 3 per label). G = shown ranks
    whose label is the item's gold class (|G| = g <= 3), in a seeded random order ('run3dose/<ns>/<item id>'). Dose k relabels
    the first min(k, g) of them with r8_mechanism.wrong_label(..., 'uniform') (never the gold class; the same wrong label for
    every k, so doses are nested). Control = the clean display (shared by k = 1, 2, 3). Under SEALED labels (--dry) G is every
    shown rank (cost proxy: every dose is a distinct request)."""
    from . import r8_mechanism as RM
    from .prodtransfer import _crit

    def make(ctx, item, para):
        b = ns.base(item, para)
        pool = ns.pool(RM.P100)
        shown = RM.shown_indices(ns, item, pool, RM.M)
        true = [pool[0][i] for i in shown]
        sealed = item.gold == G.SEALED
        gr = list(range(len(shown))) if sealed else [r for r in range(len(shown)) if true[r] == item.gold]
        perm = list(gr)
        random.Random(f"run3dose/{ns.name}/{item.id}").shuffle(perm)
        ranks = sorted(perm[: min(k, len(perm))])
        new = RM.corrupt_labels(ns, item, pool, shown, ranks, "uniform", RM.P100)
        meta[item.id] = {"S": len(shown), "gold_shown": None if sealed else len(gr), "k": k, "ranks": ranks,
                         "k_eff": len(ranks), "gold_left": None if sealed else len(gr) - len(ranks)}
        ctl = single(replace(b, criteria=_crit(b, RM.examples_dict(pool[1], shown, true))))
        trt = single(replace(b, criteria=_crit(b, RM.examples_dict(pool[1], shown, new))))
        return ctl, trt
    return make


def defs_arms(ns, defs: dict[str, str]):
    """(names + defs -> ids + defs, ids -> ids + defs): stages/r9_batch3.rename_variant (ids = r8_mechanism.class_ids,
    option_NN, a fixed random bijection per dataset; probabilities mapped back to the true class)."""
    from .r9_batch3 import rename_variant
    ni = lambda ctx, it, p: (rename_variant(ns, "names", defs, it, p), rename_variant(ns, "ids", defs, it, p))
    ids = lambda ctx, it, p: (rename_variant(ns, "ids", None, it, p), rename_variant(ns, "ids", defs, it, p))
    return ni, ids


def shares_of(key: str) -> dict[str, float]:
    """The true class shares stated by the V-block shares arm: CFPB = prod.PRIORS['cfpb'] (the Gate T5 / Gate 2 G2 sentence);
    MetaTool = prod.PRIORS['metatool'] (shares among the non-dev rows of its dev universe, set by prod_ext._prepare)."""
    from ..datasets import prod
    return dict(prod.PRIORS["cfpb" if key == "cfpb3" else "metatool"])


def build_arm(a: Arm3, ns_t, ns_d, meta: dict, para_of: dict, defs: dict | None) -> Technique:
    from . import r8_mechanism as RM
    from . import r8_retrieval as RR
    b = a.builder
    if b == "phr":
        make = phr_arm(ns_t, a.extra[2], para_of)
    elif b == "dose":
        make = dose_arm(ns_t, a.extra[0], meta.setdefault("dose", {}))
    elif b in ("defs_ni", "defs_ids"):
        ni, ids = defs_arms(ns_t, defs)
        make = ni if b == "defs_ni" else ids
    elif b == "dense5":
        make = RR.examples_arm(ns_d, lambda it, nd=ns_d: RR.retrieved_examples(nd, it, P_LOW, M))
    elif b in ("dense100", "v_dense100"):
        make = RR.examples_arm(ns_d, lambda it, nd=ns_d: RR.retrieved_examples(nd, it, P, M))       # == Gate gk_dense
    elif b == "v_top3":
        make = RM.corrupted_arm(ns_t, RM.pick_top(3), "uniform", P=RM.P100, m=RM.M, meta=meta.setdefault("corrupt", {}))
    elif b == "v_persona":
        from .round7 import phrasing_arms
        make = next(t.make for t in phrasing_arms(ns_t) if t.id.endswith("_persona"))
    elif b == "v_shares":
        sentence = RR.prior_sentence(shares_of(a.dataset))

        def make(ctx, item, para, ns=ns_t, s=sentence):
            bb = ns.base(item, para)
            return single(bb), single(replace(bb, instructions=RR.with_sentence(bb.instructions, s)))
    else:
        raise ValueError(f"unknown builder {b!r}")
    return Technique(a.id, a.dataset, make, a.desc, paras=a.paras, n=a.n)


# ============================================================================================ assembly

@dataclass
class Bundle:
    sets: dict = field(default_factory=dict)        # key -> Run3Set
    ns: dict = field(default_factory=dict)          # key -> TF-IDF NS (dev namespace + 3rd paraphrase, fresh items)
    nsd: dict = field(default_factory=dict)         # key -> dense NS
    techs: dict = field(default_factory=dict)       # arm id -> Technique
    meta: dict = field(default_factory=dict)        # arm id -> per-item meta
    para_of: dict = field(default_factory=dict)     # key -> item id -> assigned H1 paraphrase (position mod 3)
    scan: dict = field(default_factory=dict)
    local: dict = field(default_factory=dict)       # key -> local model outputs (lazy)
    gate_sealed: dict = field(default_factory=dict)
    fresh_all: dict = field(default_factory=dict)   # key -> every fresh id (before trimming to N_USE)


def frozen_items() -> dict:
    if not ITEMS_JSON.exists():
        raise SystemExit(f"{ITEMS_JSON.relative_to(ROOT).as_posix()} is missing: run --dry --write-items before freezing")
    return json.loads(ITEMS_JSON.read_text(encoding="utf-8"))


def pseudo_gold(items: list, opts: list[str]) -> list:
    """--mock only: a seeded random option as gold, so the analysis code runs without reading labels."""
    return [Item(it.id, it.request, random.Random(f"run3mock/{it.id}").choice(list(opts)), it.license, it.attribution, it.meta)
            for it in items]


def assemble(mode: str, n_items: int | None = None, blocks: tuple = ("main", "v14"), log=print) -> Bundle:
    """mode: 'dry' (sealed; fresh list recomputed from the cache), 'live' / 'analyze' (unsealed; frozen list), 'mock'
    (sealed; frozen list; pseudo labels)."""
    from .r8_retrieval import default_embedder, make_ns
    bd = Bundle()
    frozen = frozen_items() if mode in ("live", "analyze", "mock") else None
    if mode in ("dry", "live", "analyze"):
        bd.scan = D3.sent_scan(data_dir() / "cache.sqlite")
        log(f"never-sent scan: {bd.scan['n_obs_rows']:,} observation rows ({bd.scan['n_id_rows']:,} with an item id); "
            f"ledger ${bd.scan['ledger_usd']:.3f}; Run 3's own tags ignored: {sum(len(v) for v in bd.scan['own'].values())}")
    newp = _new_paraphrase()
    defs_all = _defs()
    emb = default_embedder()
    for k in KEYS:
        sealed = D3.build_gate_key(k, unseal=False)
        bd.gate_sealed[k] = sealed
        if mode == "dry":
            r3 = D3.build(k, scan=bd.scan, sealed=sealed)
        else:
            fz = frozen["datasets"][k]
            if mode in ("live", "analyze"):
                same_sealed = G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in sealed.items) == fz.get("sealed_candidates_digest")
                if same_sealed and D3.log_unchanged(k, bd.scan, fz):
                    same = True                     # R1 / R2 inputs unchanged since the freeze: the fresh list stands
                    log(f"[{k}] observation log unchanged for this dataset since the freeze (same sent-id digest, no new dev-side id)")
                else:
                    ids, res, inf = D3.select_fresh(k, sealed, bd.scan)
                    same = ids == fz["fresh_ids"] and inf["fresh_digest"] == fz["fresh_digest"] and res == fz.get("reserved_ids", [])
                if not same and mode == "live":
                    raise SystemExit(f"REFUSED: {k}: the fresh items recomputed from the cache differ from the frozen list "
                                     f"({len(ids)} vs {len(fz['fresh_ids'])}): a fresh item was sent after the freeze")
                if not same:
                    log(f"WARNING [{k}]: the fresh list recomputed now differs from the frozen list (frozen list used)")
            r3 = D3.build(k, frozen_ids=fz["fresh_ids"], unseal=(mode != "mock"), manifest_ok=(mode != "mock"), sealed=sealed)
            r3.info.update({kk: v for kk, v in fz.items() if kk not in ("fresh_ids", "reserved_ids")})
            r3.reserved_ids = list(fz.get("reserved_ids", []))
        if mode == "mock":
            r3.items = pseudo_gold(r3.items, r3.dev["opts"])
        r3.info["fresh_analysable"] = len(r3.items)
        bd.fresh_all[k] = [it.id for it in r3.items]
        r3.items = r3.items[: (n_items or N_USE)]           # no arm uses more than the first N_USE analysed fresh items
        bd.sets[k] = r3
        i = r3.info
        log(f"[{k}] ({D3.KIND[k]}, {len(r3.dev['opts'])} options) candidates {i.get('candidates_gate_rules', '?')}, sent (R1) "
            f"{i.get('sent_r1', '?')}, sent twins removed (R2) {i.get('removed_r2_sent_twins', '?')}, reserved {i.get('reserved', 0)}, "
            f"fresh {i.get('fresh_sealed')}" + (f", outside the option set {i['label_filtered']}" if i.get("label_filtered") else "")
            + f" -> {len(r3.items)} items" + (" [labels SEALED]" if mode == "dry" else " [PSEUDO labels]" if mode == "mock" else ""))
        dev3 = dict(r3.dev, instr=list(r3.dev["instr"])[:2] + [newp[k]])
        nt = make_ns(dev3, "tfidf")
        nt.items = list(r3.items)
        emb.embed([t for o in dev3["opts"] for t in dev3["pool"][o]] + [str(it.request.state) for it in r3.items])
        ndd = make_ns(dev3, "dense", emb)
        ndd.items = list(r3.items)
        bd.ns[k], bd.nsd[k] = nt, ndd
        bd.para_of[k] = {it.id: j % 3 for j, it in enumerate(r3.items)}
    for a in ARMS:
        if a.dataset in bd.sets and a.block in blocks:
            meta = bd.meta.setdefault(a.id, {})
            bd.techs[a.id] = build_arm(a, bd.ns[a.dataset], bd.nsd[a.dataset], meta, bd.para_of[a.dataset],
                                       defs_all.get("cfpb" if a.dataset == "cfpb3" else a.dataset))
    return bd


def write_items_json(bd: Bundle) -> Path:
    import datetime as _dt
    data = {"schema": 1, "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "note": "Run 3 fresh items (label-free): Gate-rule candidates minus every item id in the cache's observation log (Run 3's "
                    "own 'R3_' tags excluded) minus exact / TF-IDF cos >= 0.9 twins of every text that may have been sent "
                    "(datasets/run3.py); MetaTool: the last 1,000 fresh items are RESERVED and never used. Written by "
                    "stages/run3.py --dry --write-items before freezing.",
            "gate_seed": G.SEED, "cos": G.COS, "own_tech_prefix": D3.OWN_TECH_PREFIX,
            "sent_scan": {"n_obs_rows": bd.scan["n_obs_rows"], "n_id_rows": bd.scan["n_id_rows"],
                          "ledger_usd_at_scan": round(bd.scan["ledger_usd"], 6),
                          "logged_ids_by_prefix": {p: len(v) for p, v in sorted(bd.scan["by_prefix"].items())
                                                   if any(p in D3.GATE_PREFIX[k] + D3.DEV_PREFIX[k] for k in KEYS)}},
            "datasets": {k: {**{kk: v for kk, v in r3.info.items() if kk not in ("sealed", "items", "groups")},
                             "fresh_ids": list(bd.fresh_all[k]), "reserved_ids": list(r3.reserved_ids)}
                         for k, r3 in bd.sets.items()}}
    POST.mkdir(parents=True, exist_ok=True)
    ITEMS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return ITEMS_JSON


# ============================================================================================ label-free design checks (--dry)

def design_checks(bd: Bundle, log=print) -> dict:
    """H3 definitions complete, and no definition names ANOTHER option (stages/r9_batch3.def_mentions must be 0); the
    label-free LEDGAR in-scope share."""
    from .r9_batch3 import def_mentions
    out = {"defs": {}, "ledgar_scope": None}
    defs_all = _defs()
    for k in DEFS_KEYS:
        opts = list(bd.ns[k].opts)
        dd = defs_all["cfpb" if k == "cfpb3" else k]
        missing = [o for o in opts if o not in dd]
        extra = [o for o in dd if o not in set(opts)]
        hits = [o for o in opts if o in dd and any(o2.lower() in dd[o].lower() for o2 in opts if o2 != o)]
        out["defs"][k] = {"missing": missing, "unknown": extra, "mentions": def_mentions({o: dd[o] for o in opts if o in dd}, opts),
                          "mention_options": hits, "mean_words": float(np.mean([len(dd[o].split()) for o in opts if o in dd]))}
        log(f"  [{k}] definitions: {len(opts) - len(missing)}/{len(opts)} options, unknown {extra or 'none'}, names another option: "
            f"{out['defs'][k]['mentions']} {hits or ''}, mean {out['defs'][k]['mean_words']:.1f} words")
    # LEDGAR in-scope share (label-free fact): the Gate's E1 arm sent the FIRST 1,000 in-scope items of the fixed order, so
    # 1,000 / (1 + position of the last sent id) estimates the share of Gate LEDGAR items inside the 25 dev classes.
    sealed = bd.gate_sealed.get("ledgar")
    if sealed is not None:
        sent = D3.sent_gate_ids(bd.scan, "ledgar") if bd.scan else set()
        pos = [j for j, it in enumerate(sealed.items) if it.id in sent]
        if pos:
            out["ledgar_scope"] = {"sent": len(pos), "last_position": max(pos), "share_in_scope_est": len(pos) / (max(pos) + 1)}
            log(f"  [ledgar] in-scope share (label-free: {len(pos)} sent in-scope ids, last at position {max(pos)}): "
                f"~{out['ledgar_scope']['share_in_scope_est']:.1%}")
    ok = all(not v["missing"] and not v["unknown"] and v["mentions"] == 0 for v in out["defs"].values())
    out["ok"] = ok
    return out


# ============================================================================================ cost estimate

def estimate(bd: Bundle, cache, blocks: tuple = ("main", "v14")) -> dict:
    rows = []
    seen: set[str] = set()
    for aid, t in bd.techs.items():
        a = ARM[aid]
        if a.block not in blocks:
            continue
        spec = models()[a.alias]
        items = bd.sets[a.dataset].items
        tasks, _ = build_tasks(t, {}, items)
        uniq = {}
        for tk in tasks:
            uniq.setdefault(cache_key(spec.model_id, tk.request, tk.rep), tk)
        hit = new = shared = tok = 0
        usd = 0.0
        for key, tk in uniq.items():
            if key in seen:
                shared += 1
                continue
            seen.add(key)
            if cache.get(key) is not None:
                hit += 1
                continue
            n_tok = estimate_tokens(tk.request, spec.model_id)
            new += 1
            tok += n_tok
            usd += cost_usd(spec, n_tok)
        f = CALIB[a.dataset] * (V_SAFETY if a.alias == ALIAS_V else 1.0)
        rows.append({"arm": aid, "dataset": a.dataset, "builder": a.builder, "alias": a.alias, "block": a.block,
                     "n_items": min(t.n, len(items)), "requests": len(tasks), "unique": len(uniq), "shared_with_earlier": shared,
                     "cached": hit, "new": new, "est_tokens": tok, "est_usd_formula": usd, "calib": f,
                     "est_tokens_calibrated": int(tok * f), "est_usd": usd * f})
    tot = defaultdict(float)
    for r in rows:
        tot[(r["block"], r["alias"])] += r["est_usd"]
    return {"arms": rows, "by_block_alias": {f"{b}/{al}": v for (b, al), v in tot.items()},
            "total_usd": sum(r["est_usd"] for r in rows), "total_new": sum(r["new"] for r in rows),
            "total_cached": sum(r["cached"] for r in rows)}


HYP_OF = {"phr": "H1", "dose": "H2", "defs_ni": "H3", "defs_ids": "H3", "dense5": "H4", "dense100": "H5"}


def print_estimate(est: dict, log=print) -> None:
    log(f"{'arm':<34}{'alias':>9}{'items':>6}{'req':>7}{'shared':>7}{'cached':>7}{'new':>7}{'formula tok':>12}{'calib':>6}{'est $':>8}")
    for r in est["arms"]:
        log(f"{r['arm']:<34}{r['alias']:>9}{r['n_items']:>6}{r['requests']:>7}{r['shared_with_earlier']:>7}{r['cached']:>7}"
            f"{r['new']:>7}{r['est_tokens']:>12,}{r['calib']:>6.2f}{r['est_usd']:>8.4f}")
    by_h = defaultdict(float)
    by_ds = defaultdict(float)
    for r in est["arms"]:
        h = HYP_OF.get(r["builder"], "V") if r["block"] == "main" else f"V-block {r['alias']}"
        by_h[h] += r["est_usd"]
        by_ds[(r["block"], r["dataset"])] += r["est_usd"]
    log("by hypothesis: " + ", ".join(f"{h} ${v:.3f}" for h, v in sorted(by_h.items())))
    log("by block / dataset: " + ", ".join(f"{b}:{d} ${v:.3f}" for (b, d), v in sorted(by_ds.items())))
    log("by block / alias: " + ", ".join(f"{k} ${v:.3f}" for k, v in sorted(est["by_block_alias"].items())))
    log(f"TOTAL: {est['total_new']:,} new requests ({est['total_cached']} already cached); calibrated ${est['total_usd']:.3f} "
        "(no API call, cache read-only)")


# ============================================================================================ power (normal approximation)

# Planning parameters (preregistration_run3.md, Section 4). Effects and SDs in accuracy POINTS. tau = between-class SD of the
# class-level effect; G_EFF = 1 / sum of squared class shares (Run 1 Gate items; MASSIVE: train shares). Per-dataset SE under
# class clustering ~ sqrt(sd^2 / n + tau^2 / G_EFF).
G_EFF = {"massive": 33.0, "ledgar": 17.4, "metatool": 14.7, "cfpb3": 5.0}
# share of fresh items kept by the label filter (planning): LEDGAR = the label-free estimate printed by --dry (1,000 sent in-scope
# ids, the last at position 1,904 of the Gate order: 52.5%); CFPB = the Gate / Gate 2 in-scope shares (94.9% / 89.4%), 0.92.
SCOPE = {"massive": 1.0, "ledgar": 0.525, "metatool": 1.0, "cfpb3": 0.92}
PLAN = {
    "H1": {"effect": {"persona": -0.26, "polite": -0.55}, "sd_stim": 0.53, "sd_para": 0.5, "sd_item": 12.0, "tau": 1.6},
    "H2": {"effect": {"massive": -10.6, "ledgar": -5.75, "metatool": -10.6, "cfpb3": -5.75}, "sd": 15.0, "tau": 8.0, "feasible": 0.7},
    "H3a": {"effect": 30.0, "margin": 10.0, "sd": 40.0, "tau": 23.4},
    "H3b": {"effect": -0.92, "margin": 2.0, "sd": 16.0, "tau": 1.2},
    "H4_bare": {"effect": {"massive": 1.5, "ledgar": 0.35, "metatool": 2.0, "cfpb3": 2.1}, "sd": 25.0,
                "tau": {"massive": 7.0, "ledgar": 2.1, "metatool": 7.0, "cfpb3": 2.4}},
    "H4_cent": {"effect": {"massive": 2.25, "ledgar": 2.9, "metatool": 2.75, "cfpb3": 16.4}, "sd": 55.0,
                "tau": {"massive": 20.0, "ledgar": 15.0, "metatool": 20.0, "cfpb3": 25.8}},
    "H5": {"effect": {"ledgar": -0.3, "cfpb3": 1.0}, "margin": 1.5, "sd": 28.0, "tau": {"ledgar": 3.0, "cfpb3": 4.6}},
}


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _z(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _phi(mid) < 1 - p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def power_table(m: int = len(TESTS), avail: dict | None = None) -> list[dict]:
    """Normal-approximation power under dataset-stratified class clustering, at the Bonferroni level alpha/m (lower bound for
    Holm) and at alpha (Holm's last step), for the family and the secondary estimates. `avail`: fresh sealed items per
    dataset (from --dry); the analysed n of an arm is min(n, avail x SCOPE)."""
    zb, zh = _z(ALPHA / m), _z(ALPHA)
    out = []
    av = avail or {}

    def n_of(n, k):            # arms use the first n ANALYSED (label-filtered) items, as long as the dataset has them
        return min(n, av.get(k, 10 ** 9) * SCOPE[k])

    def row(test, desc, dist, se, n_note, mde_mult=None):
        pw_b, pw_h = _phi(dist / se - zb), _phi(dist / se - zh)
        out.append({"test": test, "what": desc, "distance_to_bound": dist, "se_pooled": se, "z": dist / se,
                    "power_bonf": pw_b, "power_holm_last": pw_h, "mde80_distance": (zb + _z(0.2)) * se, "n": n_note})

    p = PLAN["H1"]
    for lever, e in p["effect"].items():
        per = sum(p["sd_para"] ** 2 / 3 + p["sd_item"] ** 2 / N_H1 + p["tau"] ** 2 / G_EFF[k] for k in KEYS) / len(KEYS) ** 2
        se = math.sqrt(p["sd_stim"] ** 2 / 5 + per)
        row(f"H1 {lever}", f"TOST +-2 (lever estimate {e:+.2f})", 100 * EQ_MARGIN - abs(e), se, f"{N_H1}/dataset")
    p = PLAN["H2"]
    se = math.sqrt(sum(p["sd"] ** 2 / (n_of(N_H2, k) * p["feasible"]) + p["tau"] ** 2 / G_EFF[k] for k in KEYS)) / len(KEYS)
    row("H2", "harm: slope per relabelled gold example", -float(np.mean(list(p["effect"].values()))), se, f"{N_H2}/dataset x {p['feasible']} feasible")
    for t, n in (("H3a", N_H3_IDS), ("H3b", N_H3)):
        p = PLAN[t]
        se = math.sqrt(sum(p["sd"] ** 2 / n_of(n, k) + p["tau"] ** 2 / G_EFF[k] for k in DEFS_KEYS)) / len(DEFS_KEYS)
        dist = p["effect"] - p["margin"] if t == "H3a" else p["margin"] + p["effect"]
        row(t, "ids+defs - ids > +10" if t == "H3a" else "ids+defs - names+defs > -2", dist, se,
            ", ".join(f"{k} {int(n_of(n, k))}" for k in DEFS_KEYS))
    for t in ("H4_bare", "H4_cent"):
        p = PLAN[t]
        se = math.sqrt(sum(p["sd"] ** 2 / n_of(N_H4, k) + p["tau"][k] ** 2 / G_EFF[k] for k in KEYS)) / len(KEYS)
        row(t + " (secondary)", "prompt(5/class) - " + ("bare" if t.endswith("bare") else "centroid"),
            float(np.mean(list(p["effect"].values()))), se, f"{N_H4}/dataset")
    p = PLAN["H5"]
    se = math.sqrt(sum(p["sd"] ** 2 / n_of(N_H5, k) + p["tau"][k] ** 2 / G_EFF[k] for k in D3.TOPICAL)) / len(D3.TOPICAL)
    row("H5 (secondary)", "ensemble - prompt(100/class) > -1.5, topical", p["margin"] + float(np.mean(list(p["effect"].values()))),
        se, ", ".join(f"{k} {int(n_of(N_H5, k))}" for k in D3.TOPICAL))
    return out


def print_power(log=print, avail: dict | None = None) -> None:
    log(f"{'test':<22}{'distance':>9}{'SE':>7}{'z':>6}{'power (Bonf)':>13}{'(Holm last)':>12}{'80% MDE':>9}  n")
    for r in power_table(avail=avail):
        log(f"{r['test']:<22}{r['distance_to_bound']:>9.2f}{r['se_pooled']:>7.2f}{r['z']:>6.2f}{r['power_bonf']:>13.2f}"
            f"{r['power_holm_last']:>12.2f}{r['mde80_distance']:>9.2f}  {r['n']}  ({r['what']})")


# ============================================================================================ local models (CPU, no API)

def class_prior3(key: str) -> dict | None:
    """Deployment prior for prior correction: class shares among the non-dev train rows (stages/gate.class_prior's rule):
    prod.REST_PRIORS for LEDGAR / CFPB (as the Gate), prod.PRIORS for the prod_ext sets (prod_ext._prepare's 'rest' shares)."""
    from ..datasets import prod
    if key == "ledgar":
        return prod.REST_PRIORS.get("ledgar")
    if key == "cfpb3":
        return prod.REST_PRIORS.get("cfpb")
    return prod.PRIORS.get({"massive": "massive_en", "metatool": "metatool"}[key])


def _prior_correct(pr: np.ndarray, opts: list[str], labels: list[str], prior: dict | None) -> np.ndarray:
    if prior is None:
        return pr
    cnt = Counter(labels)
    share = np.array([cnt.get(o, 0) / max(len(labels), 1) for o in opts])
    w = np.array([prior.get(o, 0.0) for o in opts]) / np.maximum(share, 1e-9)
    q = pr * w[None, :]
    return q / np.maximum(q.sum(1, keepdims=True), 1e-300)


def tuned_lr(nd, key: str, P_: int, X_items: np.ndarray) -> tuple[np.ndarray, dict]:
    """stages/gate2.tuned_lr with the Run 3 prior: analysis_r9_baselines.lr_fit_predict on the first P_ per class, 4 threads."""
    from .gate2 import _r9
    R9 = _r9()
    opts = list(nd.opts)
    oi = {o: i for i, o in enumerate(opts)}
    labels, _t, mat = nd.pool(P_)
    X = np.asarray(mat, np.float32)
    y = np.array([oi[l] for l in labels])
    from threadpoolctl import threadpool_limits
    with threadpool_limits(LR_THREADS):
        pr, info = R9.lr_fit_predict(X, y, np.asarray(X_items, np.float32), len(opts))
    prior = class_prior3(key)
    return _prior_correct(pr, opts, labels, prior), {**info, "P": P_, "prior_corrected": prior is not None}


def centroid(nd, key: str, P_: int, X_items: np.ndarray) -> tuple[np.ndarray, dict]:
    """Round 12's dense nearest centroid (experiments/analysis_r12.D2.centroid_P): cosine to the class means of the first P_ per
    class (bge-small, unit vectors), softmax(cos / tau) with tau fitted by leave-one-out log loss on the pool, prior-corrected."""
    opts = list(nd.opts)
    oi = {o: i for i, o in enumerate(opts)}
    labels, _t, mat = nd.pool(P_)
    y = np.array([oi[l] for l in labels])
    X = np.asarray(mat, np.float64)
    K = len(opts)
    S = np.zeros((K, X.shape[1]))
    np.add.at(S, y, X)
    cnt = np.bincount(y, minlength=K).astype(float)
    loo = np.zeros((len(y), K))
    for c in range(K):
        cen = S[c][None, :] - np.where((y == c)[:, None], X, 0.0)
        nrm = np.linalg.norm(cen, axis=1, keepdims=True)
        loo[:, c] = (X * (cen / np.maximum(nrm, 1e-12))).sum(1)
    taus = np.geomspace(0.005, 1.0, 120)

    def nll(tau):
        z = loo / tau
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    tau = float(taus[np.argmin([nll(t) for t in taus])])
    cen = S / np.maximum(cnt[:, None], 1)
    cen = cen / np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-12)
    z = (np.asarray(X_items, np.float64) @ cen.T) / tau
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p = p / p.sum(1, keepdims=True)
    return _prior_correct(p, opts, labels, class_prior3(key)), {"tau": tau, "loo_acc": float((loo.argmax(1) == y).mean())}


def vote(nd, key: str, X_items: np.ndarray) -> np.ndarray:
    """The frozen Gate vote (stages/gate.vote_probs: dense top-10, similarity-weighted, eps 1e-3, prior / pool share)."""
    labels, _t, mat = nd.pool(P)
    cnt = Counter(labels)
    share = {o: cnt.get(o, 0) / max(len(labels), 1) for o in nd.opts}
    prior = class_prior3(key)
    sims = np.asarray(X_items, np.float64) @ np.asarray(mat, np.float64).T
    opts = list(nd.opts)
    return np.array([[GS.vote_probs(s, labels, opts, prior=prior, pool_share=share)[o] for o in opts] for s in sims])


def local_models(bd: Bundle, key: str) -> dict:
    if key in bd.local:
        return bd.local[key]
    nd = bd.nsd[key]
    items = bd.sets[key].items
    Xq = nd.embed([str(it.request.state) for it in items])
    lr100, i100 = tuned_lr(nd, key, P, Xq)
    lr5, i5 = tuned_lr(nd, key, P_LOW, Xq)
    cen5, ic = centroid(nd, key, P_LOW, Xq)
    v100 = vote(nd, key, Xq)
    bd.local[key] = {"opts": list(nd.opts), "idx": {it.id: j for j, it in enumerate(items)}, "lr100": lr100, "lr5": lr5,
                     "cen5": cen5, "vote100": v100, "info": {"lr100": i100, "lr5": i5, "cen5": ic}}
    return bd.local[key]


# ============================================================================================ analysis: tables and bootstrap

def _hit(p: dict, g: str) -> float:
    return GS._hit(p, g)


def tables_from_rows(rows: list[dict], paras: int) -> dict[str, dict]:
    by: dict[str, dict] = defaultdict(dict)
    gold = {}
    for r in rows:
        by[r["item"]][r["para"]] = r
        gold[r["item"]] = r["gold"]
    out = {}
    for it, d in by.items():
        if sorted(d) != list(range(paras)):
            continue
        rs = [d[p] for p in range(paras)]
        g = gold[it]
        out[it] = {"gold": g, "hc": [_hit(r["pc"], g) for r in rs], "ht": [_hit(r["pt"], g) for r in rs],
                   "pc": [r["pc"] for r in rs], "pt": [r["pt"] for r in rs],
                   "tokc": [r.get("tokc", 0) for r in rs], "tokt": [r.get("tokt", 0) for r in rs]}
    return out


def p_value3(kind: str, d: np.ndarray, margin: float = 0.0) -> float:
    Bn = len(d)
    if kind == "sup":           # H0: delta <= margin
        return (1 + int((d <= margin).sum())) / (Bn + 1)
    if kind == "noninf":        # H0: delta <= -margin
        return (1 + int((d <= -margin).sum())) / (Bn + 1)
    if kind == "harm":          # H0: delta >= 0
        return (1 + int((d >= 0).sum())) / (Bn + 1)
    if kind == "tost":
        return max((1 + int((d <= -margin).sum())) / (Bn + 1), (1 + int((d >= margin).sum())) / (Bn + 1))
    raise ValueError(kind)


def clusters_of(bd: Bundle, key: str, ids: list[str], scheme: str) -> list[str]:
    items = {it.id: it for it in bd.sets[key].items}
    if scheme == "class":
        return [f"{key}:class:{items[i].gold}" for i in ids]
    return [f"{key}:{items[i].meta['cluster']}" for i in ids]


def _seed(*parts) -> int:
    return BOOT_SEED + sum(ord(c) * (j + 1) for j, c in enumerate("/".join(map(str, parts)))) % 1000003


def _ci(d: np.ndarray, a: float = 0.05) -> tuple[float, float]:
    return (float(np.quantile(d, a)), float(np.quantile(d, 1 - a))) if len(d) else (float("nan"), float("nan"))


def pooled(comps: dict[str, tuple], scheme: str, draws: int, tag: str) -> dict:
    """comps: dataset -> (values [n], ids). Each dataset is cluster-bootstrapped within itself (class or near-dup group);
    a pooled draw is the mean of the datasets' draws (dataset-equal average, the Gate 2 G2 / G5 construction)."""
    per, dr = {}, []
    for k, (v, ids, bd) in comps.items():
        v = np.asarray(v, float)
        if not len(v):
            continue
        cl = clusters_of(bd, k, ids, scheme)
        d = GS.boot_means(v, cl, draws=draws, seed=_seed(tag, k, scheme))
        dr.append(d)
        per[k] = {"n": len(v), "clusters": len(set(cl)), "estimate": float(v.mean()), "ci90": _ci(d), "draws": d}
    main = np.mean(dr, axis=0) if dr else np.zeros(0)
    return {"estimate": float(np.mean([p["estimate"] for p in per.values()])) if per else float("nan"), "draws": main,
            "per": per, "n": sum(p["n"] for p in per.values()), "clusters": sum(p["clusters"] for p in per.values())}


# ---------------------------------------------------------------------------------------------- per-test item values

def h1_matrix(bd: Bundle, tabs: dict, key: str, lever: str) -> tuple[np.ndarray, list[str], list[int]]:
    """[items x 5 stimuli] of hit(prefix) - hit(bare) under the item's assigned paraphrase; complete items only."""
    arms = [a for a in ARMS if a.dataset == key and a.builder == "phr" and a.extra[0] == lever]
    ids = [it.id for it in bd.sets[key].items if all(it.id in tabs.get(a.id, {}) for a in arms)]
    Y = np.array([[tabs[a.id][i]["ht"][0] - tabs[a.id][i]["hc"][0] for a in arms] for i in ids]) if ids else np.zeros((0, len(arms)))
    return Y, ids, [bd.para_of[key][i] for i in ids]


def pigeonhole(bd: Bundle, tabs: dict, lever: str, scheme: str = "class", draws: int = B, keys=KEYS) -> dict:
    """H1: crossed random factors. Each draw resamples (with replacement) the 5 stimuli (one draw shared by every dataset:
    stimuli are crossed with datasets), the 3 paraphrases within each dataset, and the clusters (gold classes, or near-dup
    groups) within each dataset; an observation's weight is the product of its stimulus, paraphrase and cluster
    multiplicities (Owen 2007, the pigeonhole bootstrap). Statistic: dataset-equal average of the weighted means."""
    rng = np.random.default_rng(_seed("H1", lever, scheme))
    S = 5
    Ws = rng.multinomial(S, [1 / S] * S, size=draws).astype(float)          # draws x S (shared across datasets)
    per, dr = {}, []
    for k in keys:
        Y, ids, paras = h1_matrix(bd, tabs, k, lever)
        if not len(ids):
            continue
        cl = clusters_of(bd, k, ids, scheme)
        uc, ci = np.unique(np.asarray(cl), return_inverse=True)
        pi = np.asarray(paras)
        Wc = rng.multinomial(len(uc), [1 / len(uc)] * len(uc), size=draws).astype(float)
        Wp = rng.multinomial(3, [1 / 3] * 3, size=draws).astype(float)
        out = np.empty(draws)
        for s0 in range(0, draws, 2000):
            s1 = min(draws, s0 + 2000)
            wi = Wc[s0:s1][:, ci] * Wp[s0:s1][:, pi]                        # chunk x items
            num = (wi * (Ws[s0:s1] @ Y.T)).sum(1)                           # sum_i w_i sum_s W_s y_is
            den = wi.sum(1) * S
            out[s0:s1] = num / np.maximum(den, 1e-12)
        dr.append(out)
        per[k] = {"n": len(ids), "clusters": len(uc), "estimate": float(Y.mean()), "ci90": _ci(out),
                  "para_est": [float(Y[pi == q].mean()) if (pi == q).any() else float("nan") for q in range(3)],
                  "stim_est": [float(x) for x in Y.mean(0)], "draws": out}
    main = np.mean(dr, axis=0) if dr else np.zeros(0)
    return {"estimate": float(np.mean([p["estimate"] for p in per.values()])) if per else float("nan"), "draws": main, "per": per,
            "n": sum(p["n"] for p in per.values()), "clusters": sum(p["clusters"] for p in per.values())}


DOSE_W = np.array([-1.5, -0.5, 0.5, 1.5]) / 5.0      # OLS slope of accuracy on k = 0..3 (accuracy per relabelled gold example)


def h2_values(bd: Bundle, tabs: dict, key: str, para: int | None = None, feasible_only: bool = True) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(slope per item, ids, acc[items x 4] at k = 0..3). Feasible = 3 gold-labelled examples shown (every dose distinct)."""
    a1, a2, a3 = (next(a.id for a in ARMS if a.dataset == key and a.builder == "dose" and a.extra[0] == kk) for kk in (1, 2, 3))
    meta = bd.meta.get(a1, {}).get("dose", {})
    ids, acc = [], []
    for it in bd.sets[key].items:
        i = it.id
        if not all(i in tabs.get(a, {}) for a in (a1, a2, a3)):
            continue
        g = bd.meta[a3].get("dose", {}).get(i, {}).get("gold_shown")
        if feasible_only and g != 3:
            continue
        sel = (lambda v: float(np.mean(v))) if para is None else (lambda v: float(v[para]))
        acc.append([sel(tabs[a1][i]["hc"]), sel(tabs[a1][i]["ht"]), sel(tabs[a2][i]["ht"]), sel(tabs[a3][i]["ht"])])
        ids.append(i)
    A = np.asarray(acc, float) if acc else np.zeros((0, 4))
    return (A @ DOSE_W if len(A) else np.zeros(0)), ids, A


def diff_values(bd: Bundle, tabs: dict, aid: str, key: str, para: int | None = None) -> tuple[np.ndarray, list[str]]:
    """hit(treatment) - hit(control), paraphrase-averaged (or one paraphrase)."""
    tab = tabs.get(aid, {})
    ids = [it.id for it in bd.sets[key].items if it.id in tab]
    f = (lambda r: float(np.mean(r["ht"]) - np.mean(r["hc"]))) if para is None else (lambda r: float(r["ht"][para] - r["hc"][para]))
    return np.array([f(tab[i]) for i in ids]), ids


def local_values(bd: Bundle, tabs: dict, key: str, kind: str, para: int | None = None) -> tuple[np.ndarray, list[str]]:
    """H4 / H5 contrasts against local models (zero-token systems do not depend on the paraphrase)."""
    L = local_models(bd, key)
    oi = {o: j for j, o in enumerate(L["opts"])}
    if kind in ("vs_cent", "vs_lr5", "vs_bare5"):
        tab = tabs.get(arm_of(key, "dense5"), {})
    else:
        tab = tabs.get(arm_of(key, "dense100"), {})
    ids = [it.id for it in bd.sets[key].items if it.id in tab]
    vals = []
    ps = range(PARAS) if para is None else [para]
    for i in ids:
        r, j = tab[i], L["idx"][i]
        gi = oi[r["gold"]]
        if kind == "vs_bare5":
            v = [r["ht"][p] - r["hc"][p] for p in ps]
        elif kind == "vs_cent":
            v = [r["ht"][p] - float(np.argmax(L["cen5"][j]) == gi) for p in ps]
        elif kind == "vs_lr5":
            v = [r["ht"][p] - float(np.argmax(L["lr5"][j]) == gi) for p in ps]
        elif kind == "ens":
            v = []
            for p in ps:
                pc = np.array([r["pc"][p].get(o, 0.0) for o in L["opts"]])
                e = (pc + EPS_ENS) * (L["vote100"][j] + EPS_ENS) * (L["lr100"][j] + EPS_ENS)
                v.append(float(np.argmax(e) == gi) - r["ht"][p])
        else:
            raise ValueError(kind)
        vals.append(float(np.mean(v)))
    return np.array(vals), ids


# ---------------------------------------------------------------------------------------------- tests

def _row(test: str, hyp: str, kind: str, margin: float, res: dict, p: float, scheme: str, analysis: str, desc: str = "",
         comps: dict | None = None) -> dict:
    lo, hi = _ci(res["draws"])
    m_b = ALPHA / len(TESTS)
    lob, hib = _ci(res["draws"], m_b)
    return {"test": test, "hyp": hyp, "kind": kind, "margin": margin, "scheme": scheme, "analysis": analysis,
            "estimate": res["estimate"], "ci90_lo": lo, "ci90_hi": hi, "ci_bonf_lo": lob, "ci_bonf_hi": hib, "p_raw": float(p),
            "n_items": res["n"], "n_clusters": res["clusters"], "desc": desc,
            "per_dataset": {k: {kk: (vv if kk != "ci90" else list(vv)) for kk, vv in v.items() if kk != "draws"} for k, v in res["per"].items()},
            "components": comps or {}}


def test_h1(bd, tabs, scheme="class", draws=B, analysis="primary") -> dict:
    """IUT over the two levers: p = the larger lever TOST p; the row's estimate / CI are those of the lever with that p."""
    comps, res = {}, {}
    for lever in ("persona", "polite"):
        r = pigeonhole(bd, tabs, lever, scheme, draws)
        res[lever] = r
        comps[lever] = {"estimate": r["estimate"], "ci90": list(_ci(r["draws"])), "p": p_value3("tost", r["draws"], EQ_MARGIN),
                        "n": r["n"], "per_dataset": {k: {"estimate": v["estimate"], "ci90": list(v["ci90"]), "para_est": v["para_est"],
                                                         "stim_est": v["stim_est"], "n": v["n"]} for k, v in r["per"].items()}}
    worst = max(comps, key=lambda L: comps[L]["p"])
    return _row("H1", "H1", "tost", EQ_MARGIN, res[worst], comps[worst]["p"], scheme, analysis, TESTS[0].desc, comps)


def test_h2(bd, tabs, scheme="class", draws=B, analysis="primary", para=None) -> dict:
    comps = {k: (*h2_values(bd, tabs, k, para)[:2], bd) for k in KEYS}
    res = pooled(comps, scheme, draws, f"H2/{para}")
    return _row("H2", "H2", "harm", 0.0, res, p_value3("harm", res["draws"]), scheme, analysis, TESTS[1].desc)


def test_h3(bd, tabs, scheme="class", draws=B, analysis="primary", para=None) -> dict:
    ra = pooled({k: (*diff_values(bd, tabs, arm_of(k, "defs_ids"), k, para), bd) for k in DEFS_KEYS}, scheme, draws, f"H3a/{para}")
    rb = pooled({k: (*diff_values(bd, tabs, arm_of(k, "defs_ni"), k, para), bd) for k in DEFS_KEYS}, scheme, draws, f"H3b/{para}")
    pa, pb = p_value3("sup", ra["draws"], DEFS_SUP), p_value3("noninf", rb["draws"], DEFS_NI)
    comps = {"a: ids+defs - ids (> +10)": {"estimate": ra["estimate"], "ci90": list(_ci(ra["draws"])), "p": pa, "n": ra["n"],
                                           "per_dataset": {k: v["estimate"] for k, v in ra["per"].items()}},
             "b: ids+defs - names+defs (> -2)": {"estimate": rb["estimate"], "ci90": list(_ci(rb["draws"])), "p": pb, "n": rb["n"],
                                                 "per_dataset": {k: v["estimate"] for k, v in rb["per"].items()}}}
    return _row("H3", "H3", "iut", DEFS_NI, rb, max(pa, pb), scheme, analysis, TESTS[2].desc, comps)


def test_h4(bd, tabs, scheme="class", draws=B, analysis="secondary estimate (no decision)", para=None) -> dict:
    rs = {kind: pooled({k: (*local_values(bd, tabs, k, kind, para), bd) for k in KEYS}, scheme, draws, f"H4/{kind}/{para}")
          for kind in ("vs_bare5", "vs_cent", "vs_lr5")}
    ps = {kind: p_value3("sup", r["draws"]) for kind, r in rs.items()}
    comps = {kind: {"estimate": r["estimate"], "ci90": list(_ci(r["draws"])), "p": ps[kind], "n": r["n"],
                    "per_dataset": {k: {"estimate": v["estimate"], "ci90": list(v["ci90"])} for k, v in r["per"].items()}}
             for kind, r in rs.items()}
    return _row("H4", "H4", "iut", 0.0, rs["vs_cent"], max(ps["vs_bare5"], ps["vs_cent"]), scheme, analysis, SECONDARY[0].desc, comps)


def test_h5(bd, tabs, keys, kind, test_id, scheme="class", draws=B, analysis="secondary estimate (no decision)", para=None) -> dict:
    r = pooled({k: (*local_values(bd, tabs, k, "ens", para), bd) for k in keys}, scheme, draws, f"{test_id}/{para}")
    p = p_value3(kind, r["draws"], ENS_NI)
    t = next(t for t in SECONDARY if t.id == test_id)
    return _row(test_id, "H5", kind, ENS_NI if kind == "noninf" else 0.0, r, p, scheme, analysis, t.desc)


# ---------------------------------------------------------------------------------------------- decisions

def _bound(kind: str, margin: float) -> tuple[float, float]:
    return {"tost": (-margin, margin), "harm": (-np.inf, 0.0), "sup": (0.0, np.inf), "noninf": (-margin, np.inf)}[kind]


def qualifiers(row: dict) -> list[str]:
    """Wording qualifiers (not tests): dataset consistency for every pooled test; per-paraphrase consistency for H2 / H3;
    monotonicity for H2 (filled in by primary_table)."""
    q = []
    if row["test"] == "H1":
        for lever, c in row["components"].items():
            bad = [f"{lever} {k} {100 * v['estimate']:+.2f}" for k, v in c["per_dataset"].items() if not (-EQ_MARGIN < v["estimate"] < EQ_MARGIN)]
            if bad:
                q.append("not consistent across datasets: " + "; ".join(bad))
    elif row["test"] == "H2":
        bad = [f"{k} {100 * v['estimate']:+.2f}" for k, v in row["per_dataset"].items() if not v["estimate"] < 0]
        if bad:
            q.append("not consistent across datasets: " + "; ".join(bad))
    elif row["test"] == "H3":
        ca = row["components"]["a: ids+defs - ids (> +10)"]["per_dataset"]
        cb = row["components"]["b: ids+defs - names+defs (> -2)"]["per_dataset"]
        bad = [f"a {k} {100 * v:+.2f}" for k, v in ca.items() if not v > DEFS_SUP] + [f"b {k} {100 * v:+.2f}" for k, v in cb.items() if not v > -DEFS_NI]
        if bad:
            q.append("not consistent across datasets: " + "; ".join(bad))
    return q


def decide(row: dict, rej: bool) -> str:
    if row["kind"] == "tost":
        if rej:
            d = "equivalent"
        else:
            outside = [L for L, c in row["components"].items() if c["ci90"][0] >= EQ_MARGIN or c["ci90"][1] <= -EQ_MARGIN]
            d = ("not equivalent (" + ", ".join(outside) + ")") if outside else "inconclusive"
    else:
        d = "confirmed" if rej else "not confirmed"
    if rej:
        for q in row.get("qualifiers", []):
            d += f" ({q})"
    return d


def primary_table(bd, tabs) -> list[dict]:
    rows = [test_h1(bd, tabs), test_h2(bd, tabs), test_h3(bd, tabs)]
    # paraphrase consistency (H2, H3): each paraphrase alone on the claimed side (point estimates)
    for r, f in ((rows[1], test_h2), (rows[2], test_h3)):
        bad = []
        for p in range(PARAS):
            rp = f(bd, tabs, draws=200, analysis="para", para=p)
            if r["test"] == "H2" and not rp["estimate"] < 0:
                bad.append(f"paraphrase {p} {100 * rp['estimate']:+.2f}")
            if r["test"] == "H3":
                for nm, c in rp["components"].items():
                    bound = DEFS_SUP if nm.startswith("a") else -DEFS_NI
                    if not c["estimate"] > bound:
                        bad.append(f"{nm[:1]} paraphrase {p} {100 * c['estimate']:+.2f}")
        r["para_consistency"] = bad
    # H2 monotonicity: every adjacent pooled step estimate < 0
    steps = h2_steps(bd, tabs, draws=2000)
    rows[1]["steps"] = steps
    for r in rows:
        r["qualifiers"] = qualifiers(r)
        if r.get("para_consistency"):
            r["qualifiers"].append("not consistent across paraphrases: " + "; ".join(r["para_consistency"]))
    nonmono = [s["step"] for s in steps if s["step"] in ("0->1", "1->2", "2->3") and not s["estimate"] < 0]
    if nonmono:
        rows[1]["qualifiers"].append("not monotone at step(s) " + ", ".join(nonmono))
    hm = GS.holm({r["test"]: r["p_raw"] for r in rows}, ALPHA)
    for r in rows:
        r.update(hm[r["test"]])
        r["decision"] = decide(r, r["reject"])
    return rows


def h2_steps(bd, tabs, scheme="class", draws=B_SEC) -> list[dict]:
    """Adjacent dose steps (k -> k+1) and k=3 - k=0, pooled; feasible items."""
    out = []
    for nm, w in (("0->1", [-1, 1, 0, 0]), ("1->2", [0, -1, 1, 0]), ("2->3", [0, 0, -1, 1]), ("0->3", [-1, 0, 0, 1])):
        comps = {}
        for k in KEYS:
            _s, ids, A = h2_values(bd, tabs, k)
            comps[k] = ((A @ np.array(w, float)) if len(A) else np.zeros(0), ids, bd)
        r = pooled(comps, scheme, draws, f"H2step/{nm}")
        out.append({"step": nm, "estimate": r["estimate"], "ci90": list(_ci(r["draws"])), "p_harm": p_value3("harm", r["draws"]),
                    "per_dataset": {k: v["estimate"] for k, v in r["per"].items()}, "n": r["n"]})
    return out


def secondary_rows(bd, tabs, with_local: bool = True) -> list[dict]:
    out = []
    if with_local:
        out.append(test_h4(bd, tabs))
        out.append(test_h5(bd, tabs, D3.TOPICAL, "noninf", "H5"))
        out.append(test_h5(bd, tabs, D3.INTENT_TOOL, "harm", "H5i"))
    # every family test and secondary estimate under near-duplicate-group clusters
    out.append(test_h1(bd, tabs, "group", B_SEC, "near-dup group clusters"))
    out.append(test_h2(bd, tabs, "group", B_SEC, "near-dup group clusters"))
    out.append(test_h3(bd, tabs, "group", B_SEC, "near-dup group clusters"))
    if with_local:
        out.append(test_h4(bd, tabs, "group", B_SEC, "near-dup group clusters"))
        out.append(test_h5(bd, tabs, D3.TOPICAL, "noninf", "H5", "group", B_SEC, "near-dup group clusters"))
        out.append(test_h5(bd, tabs, D3.INTENT_TOOL, "harm", "H5i", "group", B_SEC, "near-dup group clusters"))
    for p in range(PARAS):
        out.append(test_h2(bd, tabs, draws=B_SEC, analysis=f"paraphrase {p} alone", para=p))
        out.append(test_h3(bd, tabs, draws=B_SEC, analysis=f"paraphrase {p} alone", para=p))
        if with_local:
            out.append(test_h4(bd, tabs, draws=B_SEC, analysis=f"paraphrase {p} alone", para=p))
            out.append(test_h5(bd, tabs, D3.TOPICAL, "noninf", "H5", draws=B_SEC, analysis=f"paraphrase {p} alone", para=p))
    return out


def descriptive_rows(bd, tabs) -> list[dict]:
    """Per-arm accuracies and cost; H2 dose diagnostics and the all-items effective-dose curve; H3 names+defs vs bare names
    (free on the items that also have the bare request); local-model accuracies; H1 stimulus and paraphrase means."""
    out = []
    for aid, tab in tabs.items():
        if not tab:
            continue
        a = ARM[aid]
        spec = models()[a.alias]
        hc = np.array([np.mean(v["hc"]) for v in tab.values()]); ht = np.array([np.mean(v["ht"]) for v in tab.values()])
        tc = np.mean([np.mean(v["tokc"]) for v in tab.values()]); tt = np.mean([np.mean(v["tokt"]) for v in tab.values()])
        out.append({"analysis": "arm", "arm": aid, "dataset": a.dataset, "alias": a.alias, "n": len(tab), "acc_c": float(hc.mean()),
                    "acc_t": float(ht.mean()), "d_acc": float((ht - hc).mean()), "tok_c": float(tc), "tok_t": float(tt),
                    "usd_per_1k_c": cost_usd(spec, tc) * 1000, "usd_per_1k_t": cost_usd(spec, tt) * 1000})
    for k in KEYS:
        a3 = next(a.id for a in ARMS if a.dataset == k and a.builder == "dose" and a.extra[0] == 3)
        meta = bd.meta.get(a3, {}).get("dose", {})
        gs = Counter(m.get("gold_shown") for m in meta.values())
        out.append({"analysis": "H2 feasibility", "dataset": k, "n": len(meta), "gold_shown_counts": json.dumps({str(x): v for x, v in sorted(gs.items(), key=str)}),
                    "share_feasible": gs.get(3, 0) / max(len(meta), 1)})
        _s, ids, A = h2_values(bd, tabs, k)
        if len(A):
            out.append({"analysis": "H2 accuracy by dose (feasible items)", "dataset": k, "n": len(ids),
                        **{f"acc_k{j}": float(A[:, j].mean()) for j in range(4)}})
        _s, ids_all, A_all = h2_values(bd, tabs, k, feasible_only=False)
        if len(A_all):
            g_of = {i: meta.get(i, {}).get("gold_shown") for i in ids_all}
            for g in (0, 1, 2, 3):
                sel = [j for j, i in enumerate(ids_all) if g_of[i] == g]
                if sel:
                    out.append({"analysis": "H2 accuracy by dose, all items, by gold shown (k > g repeats k = g)", "dataset": k,
                                "gold_shown": g, "n": len(sel), **{f"acc_k{j}": float(A_all[sel, j].mean()) for j in range(4)}})
        if k in DEFS_KEYS:
            ni, bare = tabs.get(arm_of(k, "defs_ni"), {}), tabs.get(arm_of(k, "dense5"), {})
            ids = [i for i in ni if i in bare]
            if ids:
                v = np.array([np.mean(ni[i]["hc"]) - np.mean(bare[i]["hc"]) for i in ids])
                out.append({"analysis": "H3 names + definitions minus bare names (exploratory)", "dataset": k, "n": len(ids),
                            "estimate": float(v.mean())})
    return out


def version_rows(bd, tabs) -> list[dict]:
    """Optional V block: each 1.14 arm (estimate, class and group 90% CIs) and the paired version difference (1.14 effect
    minus 1.13 effect on the same items) where the 1.13 counterpart exists. Secondary, no decision, no correction."""
    out = []
    for k in V_KEYS:
        for b in ("dense100", "top3", "persona", "shares"):
            a14 = f"R3_V14_{k}_{b}"
            a13 = f"R3_V13_{k}_{b}" if b != "dense100" else arm_of(k, "dense100")
            if a14 not in tabs or not tabs[a14]:
                continue
            for scheme in ("class", "group"):
                v14, ids14 = diff_values(bd, tabs, a14, k)
                d = GS.boot_means(v14, clusters_of(bd, k, ids14, scheme), draws=B_SEC, seed=_seed("V", a14, scheme))
                row = {"analysis": f"1.14 arm ({scheme} clusters)", "arm": a14, "dataset": k, "n": len(v14),
                       "estimate_1_14": float(v14.mean()), "ci90": list(_ci(d))}
                t13 = tabs.get(a13, {})
                ids = [i for i in ids14 if i in t13]
                if ids:
                    t14 = tabs[a14]
                    dv = np.array([(np.mean(t14[i]["ht"]) - np.mean(t14[i]["hc"])) - (np.mean(t13[i]["ht"]) - np.mean(t13[i]["hc"])) for i in ids])
                    e13 = np.array([np.mean(t13[i]["ht"]) - np.mean(t13[i]["hc"]) for i in ids])
                    dd = GS.boot_means(dv, clusters_of(bd, k, ids, scheme), draws=B_SEC, seed=_seed("Vd", a14, scheme))
                    row.update({"estimate_1_13_same_items": float(e13.mean()), "n_paired": len(ids),
                                "version_difference": float(dv.mean()), "version_difference_ci90": list(_ci(dd))})
                out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, default=float) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})


def completeness(bd, tabs, blocks) -> list[str]:
    probs = []
    for aid in bd.techs:
        a = ARM[aid]
        if a.block not in blocks:
            continue
        n = min(a.n, len(bd.sets[a.dataset].items))
        if len(tabs.get(aid, {})) < 0.98 * n:
            probs.append(f"{aid}: {len(tabs.get(aid, {}))}/{n} complete items (< 98%)")
    return probs


def analyse(bd: Bundle, rows: dict, out_dir: Path, blocks=("main",), suffix: str = "", log=print) -> dict:
    tabs = {aid: tables_from_rows(r, ARM[aid].paras) for aid, r in rows.items()}
    probs = completeness(bd, tabs, blocks)
    for p_ in probs:
        log("VALIDITY: " + p_)
    res: dict = {"validity_problems": probs}
    if "main" in blocks:
        prim = primary_table(bd, tabs)
        write_csv(out_dir / f"run3_primary{suffix}.csv", prim)
        write_csv(out_dir / f"run3_secondary{suffix}.csv", secondary_rows(bd, tabs))
        write_csv(out_dir / f"run3_descriptive{suffix}.csv", descriptive_rows(bd, tabs) + [
            {"analysis": "H2 steps (pooled, class clusters)", **s} for s in prim[1]["steps"]])
        items = []
        for k in KEYS:
            for lever in ("persona", "polite"):
                Y, ids, paras = h1_matrix(bd, tabs, k, lever)
                for i, y, pp in zip(ids, Y, paras):
                    items.append({"test": "H1", "component": lever, "dataset": k, "item": i, "paraphrase": pp, "value": float(np.mean(y)),
                                  "stimulus_values": [float(x) for x in y]})
            s, ids, A = h2_values(bd, tabs, k)
            for i, v, a in zip(ids, s, A):
                items.append({"test": "H2", "dataset": k, "item": i, "value": float(v), "acc_k": [float(x) for x in a]})
            if k in DEFS_KEYS:
                for comp, b in (("a", "defs_ids"), ("b", "defs_ni")):
                    v, ids = diff_values(bd, tabs, arm_of(k, b), k)
                    items += [{"test": "H3", "component": comp, "dataset": k, "item": i, "value": float(x)} for i, x in zip(ids, v)]
        cls = {it.id: (it.gold, it.meta.get("cluster")) for k in KEYS for it in bd.sets[k].items}
        for r in items:
            r["gold"], r["group"] = cls.get(r["item"], (None, None))
        write_csv(out_dir / f"run3_items{suffix}.csv", items)
        lines = ["| Test | Kind | Estimate (acc. points) | 90% CI (class clusters) | p raw | p Holm | Decision |", "|---|---|---|---|---|---|---|"]
        for r in prim:
            lines.append(f"| {r['test']} {r['desc']} (n={r['n_items']}, {r['n_clusters']} classes) | {r['kind']} | {100 * r['estimate']:+.2f} | "
                         f"[{100 * r['ci90_lo']:+.2f}, {100 * r['ci90_hi']:+.2f}] | {r['p_raw']:.2g} | {r['p_holm']:.2g} | {r['decision']} |")
        (out_dir / f"run3_primary{suffix}.md").write_text("# Run 3 primary results (pre-registered rule)\n\n" + "\n".join(lines) + "\n",
                                                          encoding="utf-8")
        for l in lines:
            log(l)
        res["primary"] = prim
    if "v14" in blocks:
        write_csv(out_dir / f"run3_v14{suffix}.csv", version_rows(bd, tabs))
    (out_dir / f"run3_run_meta_{'_'.join(blocks)}{suffix}.json").write_text(json.dumps(
        {"validity_problems": probs, "blocks": list(blocks), "datasets": {k: g.info for k, g in bd.sets.items()},
         "local_model_info": {k: v["info"] for k, v in bd.local.items()}}, indent=1, default=str) + "\n", encoding="utf-8")
    return res


# ============================================================================================ freeze checks and runs

def _fm():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest as FM
        import freeze_manifest_gate2 as FM2
        import freeze_manifest_run3 as FM3
    finally:
        sys.path.pop(0)
    return FM, FM2, FM3


def freeze_status(manifest3: str | None = None) -> dict:
    FM, FM2, FM3 = _fm()
    ok3, pr3, man3 = FM3.verify(manifest3 or None)
    ok2, pr2, _ = FM2.verify(None)
    ok1, pr1, _ = FM.verify(None)
    ok1 = ok1 or not [p for p in pr1 if not p.startswith("added: ")]
    return {"run3": (ok3, pr3, man3), "gate2": (ok2, pr2), "gate": (ok1, pr1)}


def rows_from_cache(bd: Bundle, cache, blocks) -> dict:
    out = {}
    for aid, t in bd.techs.items():
        a = ARM[aid]
        if a.block not in blocks:
            continue
        spec = models()[a.alias]
        _tasks, rows = build_tasks(t, {}, bd.sets[a.dataset].items)
        ok = []
        for r in rows:
            rec = {}
            for side in ("c", "t"):
                arm = r[side]
                got = [cache.get(cache_key(spec.model_id, rq, arm.rep)) for rq in arm.reqs]
                if any(x is None for x in got):
                    break
                rec["p" + side] = arm.combine([x.probs for x in got])
                rec["tok" + side] = sum(x.input_tokens for x in got)
            else:
                ok.append({k: v for k, v in r.items() if k not in ("c", "t")} | rec)
        out[aid] = ok
    return out


async def _run(bd: Bundle, cap: float, mock: bool, blocks, log=print) -> None:
    from ..backends import make_backend
    from ..budget import BudgetGuard
    from ..cache import Cache
    from ..runner import run_tasks
    from ..screen import STAGE
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    before = cache.total_spend()

    async def one(aid: str, t: Technique):
        a = ARM[aid]
        be = make_backend(models()[a.alias], mock=mock)
        tasks, _ = build_tasks(t, {}, bd.sets[a.dataset].items)
        try:
            return await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=24, cell_cap_usd=cap)
        finally:
            await be.aclose()

    try:
        sel = [(aid, t) for aid, t in bd.techs.items() if ARM[aid].block in blocks]
        res = await asyncio.gather(*(one(aid, t) for aid, t in sel), return_exceptions=True)
        for (aid, _t), r in zip(sel, res):
            if isinstance(r, Exception):
                log(f"{aid:<34} ERROR {type(r).__name__}: {str(r)[:300]}")
        cache.flush()
        log(f"spent in this run ${cache.total_spend() - before:.4f}; ledger ${cache.total_spend():.3f}" + (" (MOCK ledger)" if mock else ""))
    finally:
        cache.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="sealed labels, fresh list from the cache, checks, power, cost; no API call (default)")
    g.add_argument("--live", action="store_true", help="PAID: verify the three freezes and the fresh list, unseal, send, score")
    g.add_argument("--analyze", action="store_true", help="verify the freezes, unseal, score from the cache only (no backend)")
    g.add_argument("--mock", action="store_true", help="free smoke test: mock backend, pseudo labels, cache_mock.sqlite")
    ap.add_argument("--block", choices=("main", "v14", "all"), default="main", help="main = Run 3 on jev-1.13; v14 = the optional block")
    ap.add_argument("--write-items", action="store_true", help="with --dry: write registry_post/run3/run3_items.json")
    ap.add_argument("--items", type=int, default=None, help="--mock only: first N fresh items per dataset")
    ap.add_argument("--manifest", default="", help="Run 3 manifest (default: latest registry_post/freeze/manifest_run3_*.json)")
    ap.add_argument("--max-usd", type=float, default=4.0, help="--live refuses when the calibrated estimate of the block exceeds this")
    ap.add_argument("--cap", type=float, default=0.9, help="per-arm USD cap passed to the runner (formula estimate)")
    ap.add_argument("--out-dir", default="", help="results directory (default experiments/results)")
    a = ap.parse_args(argv)
    if not (a.live or a.analyze or a.mock):
        a.dry = True
    if a.items and not a.mock:
        ap.error("--items is only for --mock: the confirmatory run uses the pre-registered n")
    blocks = ("main", "v14") if a.block == "all" or a.dry or a.mock else (a.block,)
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    st = freeze_status(a.manifest or None)
    ok3, pr3, man3 = st["run3"]
    print(f"Run 3 manifest: {'OK ' + man3.get('_path', '') if ok3 else 'NOT VERIFIED (' + (pr3[0] if pr3 else '?') + ')'}")
    print(f"Gate 2 manifest: {'OK' if st['gate2'][0] else 'NOT VERIFIED (' + (st['gate2'][1][0] if st['gate2'][1] else '?') + ')'}")
    print(f"Gate manifest: {'frozen files unchanged' if st['gate'][0] else 'FROZEN GATE FILES CHANGED: ' + '; '.join(st['gate'][1][:5])}")
    if a.dry:
        bd = assemble("dry")
        if a.write_items:
            print(f"wrote {write_items_json(bd).relative_to(ROOT).as_posix()}")
        print("label-free design checks:")
        chk = design_checks(bd)
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        est = estimate(bd, cache, blocks)
        cache.close()
        print_estimate(est)
        print("power under dataset-stratified class clustering (planning values of preregistration_run3.md, Section 4):")
        print_power(avail={k: len(v) for k, v in bd.fresh_all.items()})
        print("H2 note: under sealed labels every dose is priced as a distinct request (upper bound: k > g repeats k = g live).")
        print(f"design checks {'OK' if chk['ok'] else 'FAILED'}; --live refuses unless the three manifests verify and the fresh list is unchanged")
        return 0 if chk["ok"] else 1
    if a.mock:
        bd = assemble("mock", a.items)
        asyncio.run(_run(bd, a.cap, mock=True, blocks=blocks))
        cache = GS.ROCache(data_dir() / "cache_mock.sqlite")
        rows = rows_from_cache(bd, cache, blocks)
        cache.close()
        analyse(bd, rows, out_dir, blocks=blocks, suffix="_mock")
        print("MOCK run: pseudo labels, mock responses; the numbers mean nothing (code path check only)")
        return 0
    problems = []
    if not ok3:
        problems.append("the Run 3 freeze manifest does not verify:\n  " + "\n  ".join(pr3[:30]))
    if not st["gate2"][0]:
        problems.append("the Gate 2 freeze manifest does not verify:\n  " + "\n  ".join(st["gate2"][1][:30]))
    if not st["gate"][0]:
        problems.append("a frozen Gate file changed or is missing:\n  " + "\n  ".join(st["gate"][1][:30]))
    if problems:
        raise SystemExit("REFUSED: " + "\nREFUSED: ".join(problems))
    if a.live:
        load_env()
    bd = assemble("live" if a.live else "analyze")
    # the V block's 1.13 dense100 counterpart is a main-block arm: read every arm the analysis of `blocks` needs
    read = ("main", "v14") if "v14" in blocks else blocks
    if a.analyze:
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        rows = rows_from_cache(bd, cache, read)
        cache.close()
        analyse(bd, rows, out_dir, blocks=blocks)
        return 0
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    est = estimate(bd, cache, blocks)
    cache.close()
    print_estimate(est)
    if est["total_usd"] > a.max_usd:
        raise SystemExit(f"REFUSED: estimate ${est['total_usd']:.2f} for block(s) {blocks} exceeds --max-usd {a.max_usd}")
    asyncio.run(_run(bd, a.cap, mock=False, blocks=blocks))
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    rows = rows_from_cache(bd, cache, read)
    cache.close()
    analyse(bd, rows, out_dir, blocks=blocks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
