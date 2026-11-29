"""Gate 2: a second, small pre-registered confirmatory batch on FRESH test items (never sent in any request). Jev 1.13.

Pre-registration: reports/preregistration_gate2.md. Items: datasets/gate2.py (Gate test items minus every item id in the
cache's observation log, minus near twins of sent items). Arms are built by the same dev / Gate request builders; the
analysis follows the Gate rule (paraphrase-averaged paired item accuracy, near-duplicate-group cluster bootstrap, Holm at
family-wise alpha 0.05 over the 6 tests of TESTS; SECONDARY_TESTS are estimation only).

    python -m jev_prompt_lab.stages.gate2 --dry                    # sealed labels, cache read-only: fresh counts + cost table
    python -m jev_prompt_lab.stages.gate2 --dry --write-items      # also write registry_post/gate2/gate2_items.json (label-free)
    python -m jev_prompt_lab.stages.gate2 --mock --items 30        # free: mock backend, PSEUDO labels, cache_mock.sqlite
    python -m jev_prompt_lab.stages.gate2 --live --max-usd 2.0     # PAID; refuses unless both freeze manifests verify
    python -m jev_prompt_lab.stages.gate2 --analyze                # re-score from the cache only (no backend)

--live and --analyze refuse unless (1) the Gate 2 manifest (registry_post/freeze/manifest_gate2_*.json, written by
scripts/freeze_manifest_gate2.py) verifies, (2) no frozen Gate file changed or went missing (scripts/freeze_manifest.py),
and (3, --live only) the fresh-item list recomputed from the cache equals the frozen list.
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
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from ..budget import cost_usd, estimate_tokens
from ..cache import cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import gate as G
from ..datasets import gate2 as G2D
from ..datasets.base import Item
from ..screen import Technique, build_tasks
from . import gate as GS

ALIAS = "jev-1.13"
PARAS = 2
P = 100                         # pool per class (the Gate pool)
P_LOW = 5                       # low-label regime (G4): the first 5 per class of the same pool
M = 20                          # neighbours retrieved
ALPHA = 0.05
NI_MARGIN = 0.015               # non-inferiority margin, accuracy (1.5 points): G1, G5
SHARE_MAX = 0.40                # G1 condition: share of items sent to Jev
EPS_ENS = 1e-3                  # G5 ensemble smoothing (as r10 a3 (d))
B = 20000
B_SEC = 10000                   # secondary analyses
BOOT_SEED = 20261109
PRICE = 0.042 / 1e6
LR_THREADS = 4                  # BLAS threads for every LR fit (round 10's setting; see tuned_lr)
KEYS = G2D.KEYS
RESULTS = ROOT / "experiments" / "results"
POST = ROOT / "registry_post" / "gate2"
ITEMS_JSON = POST / "gate2_items.json"
FREEZE_DIR = ROOT / "registry_post" / "freeze"
CALIB = GS.CALIB                # billed / estimated tokens per dataset (Gate calibration, conservative)

# G1 thresholds, FROZEN from the OLD (already unsealed) Gate dense-arm items: the tuned-LR cascade rule of
# experiments/analysis_r10_confirmatory.a5_cascade, at the smallest share sent to Jev whose accuracy is within 0.5 points of
# full kNN-20 on those items (r10_a5_cascade_summary.csv). repr-exact values recomputed from the r10 work files.
THRESH = {"tweetfin": 0.7122232094587436, "cfpb": 0.587897269978777, "toxicchat": 0.7778572629563872}
OLD_SHARE = {"tweetfin": 0.33, "cfpb": 0.215, "toxicchat": 0.08}       # share sent on the old items at THRESH
OLD_N = {"tweetfin": 1300, "cfpb": 1600, "toxicchat": 2600}
OLD_LR_T = {"tweetfin": 1.0673728867897658, "cfpb": 1.1392848794539177, "toxicchat": 1.0673728867897658}   # r10 tuned LR (C=100)
OLD_DENSE_TECH = {k: f"GATE_{k}_gk20_dense_P100" for k in KEYS}


# ============================================================================================ the pre-registered plan

@dataclass(frozen=True)
class Arm2:
    id: str
    dataset: str
    builder: str            # dense100 | dense5 | shares | top3 | match3
    desc: str


ARMS: tuple[Arm2, ...] = (
    Arm2("G2_tweetfin_dense100", "tweetfin", "dense100", "bare -> dense kNN-20 from 100/class (G1a, G5a)"),
    Arm2("G2_tweetfin_dense5", "tweetfin", "dense5", "bare -> dense kNN-20 from 5/class (G4a)"),
    Arm2("G2_tweetfin_shares", "tweetfin", "shares", "bare -> true class shares stated (G2a)"),
    Arm2("G2_tweetfin_top3", "tweetfin", "top3", "clean TF-IDF kNN-20 -> labels of shown ranks 0-2 wrong (G3)"),
    Arm2("G2_tweetfin_match3", "tweetfin", "match3", "clean TF-IDF kNN-20 -> 3 random shown ranks wrong, gold evidence "
                                                    "matched to the top-3 arm item by item (G3)"),
    Arm2("G2_cfpb_dense100", "cfpb", "dense100", "bare -> dense kNN-20 from 100/class (G1b, G5b)"),
    Arm2("G2_cfpb_dense5", "cfpb", "dense5", "bare -> dense kNN-20 from 5/class (G4b)"),
    Arm2("G2_cfpb_shares", "cfpb", "shares", "bare -> true class shares stated (G2b)"),
    Arm2("G2_toxicchat_dense100", "toxicchat", "dense100", "bare -> dense kNN-20 from 100/class (G1c)"),
)
ARM = {a.id: a for a in ARMS}


@dataclass(frozen=True)
class Test2:
    id: str
    hyp: str
    kind: str               # sup | noninf
    comps: tuple            # ((component kind, argument), ...); several components = intersection-union unless pooled
    margin: float = 0.0
    desc: str = ""
    pooled: bool = False    # True: dataset-equal average of the components, each bootstrapped within its own dataset


# The confirmatory family (Holm over these 6 only; coordinator review 2026-11-09).
TESTS: tuple[Test2, ...] = (
    Test2("G1c", "G1", "noninf", (("cascade", "toxicchat"),), NI_MARGIN, "cascade (tuned LR > t locally, else kNN-20) non-inferior to full kNN-20, ToxicChat"),
    Test2("G2", "G2", "sup", (("ctl", "G2_tweetfin_shares"), ("ctl", "G2_cfpb_shares")), 0.0,
          "true stated shares beat no shares, tweets + CFPB pooled (dataset-equal average)", pooled=True),
    Test2("G3", "G3", "sup", (("g3", "tweetfin"),), 0.0, "relabelling the 3 nearest shown examples hurts more than relabelling "
                                                       "3 random shown ranks with the same gold evidence displaced, tweets"),
    Test2("G4a", "G4", "sup", (("vs_lr5", "tweetfin"), ("vs_bare5", "tweetfin")), 0.0,
          "at 5 labels per class, dense kNN-20 beats the tuned prior-corrected dense LR AND bare Jev (IUT), tweets"),
    Test2("G4b", "G4", "sup", (("vs_lr5", "cfpb"), ("vs_bare5", "cfpb")), 0.0,
          "at 5 labels per class, dense kNN-20 beats the tuned LR AND bare Jev (IUT), CFPB"),
    Test2("G5", "G5", "noninf", (("ens", "tweetfin"), ("ens", "cfpb")), NI_MARGIN,
          "bare x vote x tuned LR non-inferior to the kNN-20 prompt, tweets + CFPB pooled (dataset-equal average)", pooled=True),
)
FAMILY = tuple(t.id for t in TESTS)

# Pre-specified SECONDARY estimation (no decision, outside the family): the per-dataset parts of G2 and G5, and the cascade
# on tweets and CFPB (power 0.01-0.27 at the fresh n). Reported with estimate, 90% interval and raw p only.
SECONDARY_TESTS: tuple[Test2, ...] = (
    Test2("G1a", "G1", "noninf", (("cascade", "tweetfin"),), NI_MARGIN, "cascade vs full kNN-20, tweets (estimation only)"),
    Test2("G1b", "G1", "noninf", (("cascade", "cfpb"),), NI_MARGIN, "cascade vs full kNN-20, CFPB (estimation only)"),
    Test2("G2_tweetfin", "G2", "sup", (("ctl", "G2_tweetfin_shares"),), 0.0, "true shares vs none, tweets (per-dataset part of G2)"),
    Test2("G2_cfpb", "G2", "sup", (("ctl", "G2_cfpb_shares"),), 0.0, "true shares vs none, CFPB (per-dataset part of G2)"),
    Test2("G5_tweetfin", "G5", "noninf", (("ens", "tweetfin"),), NI_MARGIN, "bare x vote x LR vs kNN-20, tweets (per-dataset part of G5)"),
    Test2("G5_cfpb", "G5", "noninf", (("ens", "cfpb"),), NI_MARGIN, "bare x vote x LR vs kNN-20, CFPB (per-dataset part of G5)"),
)
G1_SECONDARY_ROWS = ("G1a", "G1b")


def arm_of(key: str, builder: str) -> str:
    return next(a.id for a in ARMS if a.dataset == key and a.builder == builder)


# ============================================================================================ G3: the matched random-rank picker

def pick_matched(meta: dict, k: int = 3):
    """Random-rank relabel control matched on gold evidence (G3). For one item with S shown examples (TF-IDF top-20 of the
    100/class pool, <= 3 per label, rank order) and the T4 wrong-label rule w(r) = r8_mechanism.wrong_label(..., 'uniform'):

      signature(R) = (#{r in R: shown label(r) == gold},  #{r in R: shown label(r) != gold and w(r) == gold})
                   = (gold examples relabelled away,     non-gold examples relabelled INTO the gold class)

    The top-3 arm relabels R_top = {0, 1, 2}. The matched arm relabels a 3-subset R drawn uniformly (seeded by
    'gate2match/<dataset>/<item id>') among all 3-subsets of the S shown ranks with signature(R) == signature(R_top) and
    R != R_top. Both arms then remove the same number of gold-labelled examples, add the same number of gold labels and leave
    the same number of gold-labelled examples shown; only WHICH ranks are relabelled differs. An item with no such R (S < 3,
    or the top-3 subset is the only one with its signature) is INFEASIBLE: the matched arm then repeats the top-3 request
    (an identical request, no new cost) and the item is excluded from G3's primary analysis. Needs the gold label: under
    sealed labels (--dry) gold is '<sealed>', every subset has signature (0, 0), and the picker is a cost proxy only."""
    from . import r8_mechanism as RM

    def pick(ns, item, S):
        top = tuple(range(min(k, S)))
        if item.id in meta and meta[item.id].get("S") == S:
            return list(meta[item.id]["ranks"])
        pool = ns.pool(RM.P100)
        shown = RM.shown_indices(ns, item, pool, RM.M)
        if len(shown) != S:
            raise RuntimeError(f"G3 picker: shown set of {item.id} has {len(shown)} examples, corrupted_arm passed S={S}")
        true = [pool[0][i] for i in shown]
        g = item.gold
        wl = [RM.wrong_label(ns, item.id, shown[r], true[r], "uniform", RM.P100) for r in range(S)]

        def sig(R):
            return (sum(true[r] == g for r in R), sum(true[r] != g and wl[r] == g for r in R))

        target = sig(top)
        cands = [R for R in combinations(range(S), k) if R != top and sig(R) == target] if S >= k else []
        rec = {"S": S, "sig": list(target), "n_alternatives": len(cands), "gold_shown": sum(t == g for t in true),
               "feasible": bool(cands)}
        if cands:
            R = list(random.Random(f"gate2match/{ns.name}/{item.id}").choice(cands))
        else:
            R = list(top)
        rec["ranks"] = R
        meta[item.id] = rec
        return list(R)
    return pick


# ============================================================================================ namespaces and arms

@dataclass
class Bundle:
    sets: dict = field(default_factory=dict)        # key -> Gate2Set
    ns: dict = field(default_factory=dict)          # key -> TF-IDF NS (Gate namespace, fresh items)
    nsd: dict = field(default_factory=dict)         # key -> dense NS
    techs: dict = field(default_factory=dict)       # arm id -> Technique
    meta: dict = field(default_factory=dict)        # arm id -> per-item meta (corruption / matching)
    sent: dict = field(default_factory=dict)        # never-sent scan
    local: dict = field(default_factory=dict)       # key -> local model outputs (lazy)


def build_arm(spec: Arm2, ns_t, ns_d, n: int, meta: dict) -> Technique:
    from . import r8_mechanism as RM
    from . import r8_retrieval as RR
    b = spec.builder
    if b == "dense100":                              # == Gate gk_dense (stages/gate.build_arm), byte-identical requests
        make = GS.build_arm(GS.ArmSpec(spec.id, spec.dataset, "gk_dense", n, "primary", spec.desc), ns_t, ns_d).make
    elif b == "dense5":                              # == dev r8_retrieval.dense_entries gk20_dense_P5
        make = RR.examples_arm(ns_d, lambda it, nd=ns_d: RR.retrieved_examples(nd, it, P_LOW, M))
    elif b == "shares":                              # == r10 batch 4 b2 'true vs bare' (r8_retrieval.priors_entries true_all)
        ents = {e.tech.id: e for e in RR.priors_entries(ns_t.d)}
        make = ents[f"{ns_t.name}_prior_true_all"].tech.make
    elif b == "top3":                                # == Gate T4 (stages/gate.build_arm 'top3')
        make = RM.corrupted_arm(ns_t, RM.pick_top(3), "uniform", P=RM.P100, m=RM.M, meta=meta.setdefault("corrupt", {}))
    elif b == "match3":
        make = RM.corrupted_arm(ns_t, pick_matched(meta.setdefault("match", {})), "uniform", P=RM.P100, m=RM.M,
                                meta=meta.setdefault("corrupt", {}))
    else:
        raise ValueError(f"unknown builder {b!r}")
    return Technique(spec.id, spec.dataset, make, spec.desc, paras=PARAS, n=n)


def frozen_items() -> dict:
    if not ITEMS_JSON.exists():
        raise SystemExit(f"{ITEMS_JSON.relative_to(ROOT).as_posix()} is missing: run --dry --write-items before freezing")
    return json.loads(ITEMS_JSON.read_text(encoding="utf-8"))


def pseudo_gold(items: list, opts: list[str]) -> list:
    """--mock only: replace the (sealed) gold by a seeded random option, so the analysis code runs without reading labels."""
    return [Item(it.id, it.request, random.Random(f"gate2mock/{it.id}").choice(list(opts)), it.license, it.attribution, it.meta)
            for it in items]


def assemble(mode: str, n_items: int | None = None, log=print) -> Bundle:
    """mode: 'dry' (sealed, fresh list recomputed from the cache), 'live' / 'analyze' (unsealed, frozen list), 'mock'
    (sealed, frozen list, pseudo labels)."""
    from .r8_retrieval import default_embedder
    bd = Bundle()
    frozen = frozen_items() if mode in ("live", "analyze", "mock") else None
    if mode in ("dry", "live", "analyze"):
        bd.sent = G2D.sent_test_ids(data_dir() / "cache.sqlite")
        log(f"never-sent scan: {bd.sent['n_obs_rows']:,} observation rows, {bd.sent['n_test_rows']:,} with a test item id; sent ids "
            + ", ".join(f"{k} {len(v):,}" for k, v in sorted(bd.sent["by_key"].items()))
            + ("; Gate 2's own tags ignored: " + ", ".join(f"{k} {len(v):,}" for k, v in bd.sent["own"].items()) if bd.sent["own"] else ""))
    for k in KEYS:
        sealed = G.build(k, unseal=False)
        if mode == "dry":
            g2 = G2D.build(k, sent_ids=bd.sent["by_key"].get(k, set()), sealed=sealed)
        else:
            fz = frozen["datasets"][k]
            if mode == "live":
                ids, inf = G2D.select_fresh(sealed, bd.sent["by_key"].get(k, set()))
                if ids != fz["fresh_ids"] or inf["fresh_digest"] != fz["fresh_digest"]:
                    raise SystemExit(f"REFUSED: {k}: the fresh items recomputed from the cache differ from the frozen list "
                                     f"({len(ids)} vs {len(fz['fresh_ids'])}): a test item was sent after the freeze")
            elif mode == "analyze":
                ids, inf = G2D.select_fresh(sealed, bd.sent["by_key"].get(k, set()))
                if ids != fz["fresh_ids"]:
                    log(f"WARNING [{k}]: the fresh list recomputed now differs from the frozen list (frozen list used)")
            g2 = G2D.build(k, frozen_ids=fz["fresh_ids"], unseal=(mode != "mock"), manifest_ok=(mode != "mock"), sealed=sealed)
            g2.info.update({kk: v for kk, v in fz.items() if kk != "fresh_ids"})
        if mode == "mock":
            g2.items = pseudo_gold(g2.items, g2.gate.dev["opts"])
        if n_items:
            g2.items = g2.items[:n_items]
        bd.sets[k] = g2
        i = g2.info
        log(f"[{k}] Gate items (sealed) {i.get('gate_items_sealed', '?')}, sent {i.get('sent', '?')}, never-sent "
            f"{i.get('after_never_sent', '?')}, sent twins removed {i.get('removed_sent_twins', '?')}, fresh {i.get('fresh_sealed')}"
            + (f", outside the option set {i['label_filtered']}" if i.get("label_filtered") else "")
            + f" -> {len(g2.items)} items, {len({it.meta['cluster'] for it in g2.items})} near-dup groups"
            + (" [labels SEALED]" if mode == "dry" else " [PSEUDO labels]" if mode == "mock" else ""))
        gs = g2.gs
        bd.ns[k] = GS.gate_ns(gs, "tfidf")
        emb = default_embedder()
        emb.embed([t for o in gs.dev["opts"] for t in gs.dev["pool"][o]] + [str(it.request.state) for it in gs.items])
        bd.nsd[k] = GS.gate_ns(gs, "dense", emb)
    for a in ARMS:
        if a.dataset in bd.sets:
            meta = bd.meta.setdefault(a.id, {})
            bd.techs[a.id] = build_arm(a, bd.ns[a.dataset], bd.nsd[a.dataset], len(bd.sets[a.dataset].items), meta)
    return bd


def write_items_json(bd: Bundle) -> Path:
    import datetime as _dt
    data = {"schema": 1, "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "note": "Gate 2 fresh items (label-free): sealed Gate items minus every item id in the cache's observation log "
                    "(tags of Gate 2's own techniques excluded) minus exact / TF-IDF cos >= 0.9 twins of sent items; written by "
                    "stages/gate2.py --dry --write-items before freezing",
            "gate_seed": G.SEED, "cos": G.COS, "own_tech_prefix": G2D.OWN_TECH_PREFIX,
            "sent_scan": {"n_obs_rows": bd.sent["n_obs_rows"], "n_test_rows": bd.sent["n_test_rows"],
                          "sent_by_key": {k: len(v) for k, v in sorted(bd.sent["by_key"].items())},
                          "sent_digest_by_key": {k: G2D.sent_digest(v) for k, v in sorted(bd.sent["by_key"].items())}},
            "datasets": {k: {**{kk: v for kk, v in g2.info.items() if kk not in ("sealed", "items", "groups")},
                             "fresh_ids": [it.id for it in g2.items]} for k, g2 in bd.sets.items()}}
    POST.mkdir(parents=True, exist_ok=True)
    ITEMS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return ITEMS_JSON


# ============================================================================================ local models (CPU, no API)

def _r9():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import analysis_r9_baselines as R9
    finally:
        sys.path.pop(0)
    return R9


def tuned_lr(nd, gs, P_: int, texts: list[str]) -> tuple[np.ndarray, dict]:
    """Tuned dense LR exactly as r10 (analysis_r9_baselines.lr_fit_predict: C by stratified CV log-loss on the pool,
    temperature on out-of-fold logits) on the first P_ per class of the Gate pool, then prior-corrected
    p'(c) ~ p(c) x prior(c) / pool_share(c) with the Gate's deployment prior (stages/gate.class_prior)."""
    R9 = _r9()
    opts = list(nd.opts)
    oi = {o: i for i, o in enumerate(opts)}
    labels, _t, mat = nd.pool(P_)
    X = np.asarray(mat, np.float32)
    y = np.array([oi[l] for l in labels])
    Xq = np.asarray(nd.embed(texts), np.float32)
    # The lbfgs fit at C = 100 depends on the BLAS thread count (up to 0.1 in a probability between 1 and 4 threads):
    # pinned to LR_THREADS, the setting round 10 used (analysis_r10_confirmatory --threads 4), which reproduces r10 exactly.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(LR_THREADS):
        pr, info = R9.lr_fit_predict(X, y, Xq, len(opts))
    prior = GS.class_prior(gs)
    cnt = Counter(labels)
    share = np.array([cnt.get(o, 0) / max(len(labels), 1) for o in opts])
    if prior is not None:
        w = np.array([prior.get(o, 0.0) for o in opts]) / np.maximum(share, 1e-9)
        q = pr * w[None, :]
        pr = q / q.sum(1, keepdims=True)
    return pr, {**info, "P": P_, "prior_corrected": prior is not None}


def local_models(bd: Bundle, key: str) -> dict:
    """Per fresh item (Gate 2 order): tuned LR (P=100 and P=5, prior-corrected) and the frozen Gate vote. Label-free."""
    if key in bd.local:
        return bd.local[key]
    g2, nd = bd.sets[key], bd.nsd[key]
    gs = g2.gs
    texts = [str(it.request.state) for it in g2.items]
    lr100, i100 = tuned_lr(nd, gs, P, texts)
    lr5, i5 = tuned_lr(nd, gs, P_LOW, texts)
    vd = GS.votes_for(nd, gs, len(g2.items))
    opts = list(nd.opts)
    vote = np.array([[vd[it.id].get(o, 0.0) for o in opts] for it in g2.items])
    bd.local[key] = {"opts": opts, "idx": {it.id: j for j, it in enumerate(g2.items)}, "lr100": lr100, "lr5": lr5, "vote": vote,
                     "info100": i100, "info5": i5, "local": lr100.max(1) > THRESH[key]}
    return bd.local[key]


def reproduce_threshold(bd: Bundle, key: str, log=print) -> dict:
    """Label-free check that the local model is the r10 model: fit the P=100 tuned LR, score the OLD Gate dense-arm items
    (the ids the cache logged for GATE_<key>_gk20_dense_P100) and recompute the share sent at THRESH (r10: OLD_SHARE)."""
    old_ids = bd.sent["by_tech"].get(OLD_DENSE_TECH[key], set())
    base = bd.sets[key].gate                       # the sealed Gate set under --dry
    old = [it for it in base.items if it.id in old_ids]
    lr, info = tuned_lr(bd.nsd[key], bd.sets[key].gs, P, [str(it.request.state) for it in old])
    share_old = float(np.mean(lr.max(1) <= THRESH[key])) if old else float("nan")
    ok = len(old) == OLD_N[key] and abs(share_old - OLD_SHARE[key]) < 1e-9 and abs(info.get("T", 0) - OLD_LR_T[key]) < 1e-9
    loc = local_models(bd, key)
    share_new = float(1 - loc["local"].mean()) if len(loc["local"]) else float("nan")
    out = {"dataset": key, "old_items": len(old), "old_share_sent": share_old, "r10_share_sent": OLD_SHARE[key],
           "lr_C": info.get("C"), "lr_T": info.get("T"), "r10_T": OLD_LR_T[key], "reproduced": bool(ok), "threshold": THRESH[key],
           "fresh_items": len(loc["local"]), "fresh_share_sent": share_new}
    log(f"  [{key}] local model check: old items {len(old)} (r10 {OLD_N[key]}), share sent at t={THRESH[key]:.4f}: {share_old:.4f} "
        f"(r10 {OLD_SHARE[key]}), LR C={info.get('C')} T={info.get('T'):.6f} (r10 {OLD_LR_T[key]:.6f}) -> "
        f"{'REPRODUCED' if ok else 'NOT REPRODUCED'}; fresh items: share sent {share_new:.1%} (label-free; G1 needs <= {SHARE_MAX:.0%})")
    return out


# ============================================================================================ cost estimate (dry and live)

def estimate(bd: Bundle, cache) -> dict:
    spec = models()[ALIAS]
    seen: set[str] = set()
    rows = []
    for aid, t in bd.techs.items():
        items = bd.sets[ARM[aid].dataset].items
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
        f = CALIB.get(ARM[aid].dataset, 1.6)
        rows.append({"arm": aid, "dataset": ARM[aid].dataset, "n_items": min(t.n, len(items)), "requests": len(tasks),
                     "unique": len(uniq), "shared_with_earlier": shared, "cached": hit, "new": new, "est_tokens": tok,
                     "est_usd_formula": usd, "calib": f, "est_tokens_calibrated": int(tok * f), "est_usd": usd * f})
    return {"arms": rows, "total_usd": sum(r["est_usd"] for r in rows), "total_tokens": sum(r["est_tokens_calibrated"] for r in rows),
            "total_usd_formula": sum(r["est_usd_formula"] for r in rows), "total_new": sum(r["new"] for r in rows),
            "total_cached": sum(r["cached"] for r in rows)}


def print_estimate(est: dict, log=print) -> None:
    log(f"{'arm':<26}{'items':>6}{'requests':>9}{'unique':>8}{'shared':>7}{'cached':>7}{'new':>7}{'formula tok':>12}"
        f"{'formula $':>10}{'calib':>6}{'est $':>8}")
    for r in est["arms"]:
        log(f"{r['arm']:<26}{r['n_items']:>6}{r['requests']:>9}{r['unique']:>8}{r['shared_with_earlier']:>7}{r['cached']:>7}"
            f"{r['new']:>7}{r['est_tokens']:>12,}{r['est_usd_formula']:>10.3f}{r['calib']:>6.2f}{r['est_usd']:>8.3f}")
    by = defaultdict(float)
    for r in est["arms"]:
        by[r["dataset"]] += r["est_usd"]
    log("per dataset: " + ", ".join(f"{k} ${v:.3f}" for k, v in by.items()))
    log(f"TOTAL: {est['total_new']:,} new requests ({est['total_cached']} already cached); formula ${est['total_usd_formula']:.3f}; "
        f"calibrated {est['total_tokens']:,} input tokens = ${est['total_usd']:.3f} (no API call, cache read-only)")


# ============================================================================================ analysis

def _hit(p: dict, g: str) -> float:
    return GS._hit(p, g)


def tables_from_rows(rows: list[dict]) -> dict[str, dict]:
    """item -> per-paraphrase hits / probabilities / tokens (complete items only: every paraphrase present)."""
    by: dict[str, dict] = defaultdict(dict)
    gold = {}
    for r in rows:
        by[r["item"]][r["para"]] = r
        gold[r["item"]] = r["gold"]
    out = {}
    for it, d in by.items():
        if sorted(d) != list(range(PARAS)):
            continue
        rs = [d[p] for p in range(PARAS)]
        g = gold[it]
        out[it] = {"gold": g, "hc": [_hit(r["pc"], g) for r in rs], "ht": [_hit(r["pt"], g) for r in rs],
                   "pc": [r["pc"] for r in rs], "pt": [r["pt"] for r in rs],
                   "tokc": [r.get("tokc", 0) for r in rs], "tokt": [r.get("tokt", 0) for r in rs]}
    return out


def comp_values(comp: tuple, bd: Bundle, tabs: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(paraphrase-averaged values [n], per-paraphrase values [PARAS, n], item ids) for one component, complete items only,
    in Gate 2 item order. Positive = the claimed direction (treatment better)."""
    kind, arg = comp
    key = ARM[arg].dataset if kind == "ctl" else arg
    g2 = bd.sets[key]
    order = [it.id for it in g2.items]
    per: list[list[float]] = []
    ids: list[str] = []
    if kind == "ctl":
        tab = tabs[arg]
        for i in order:
            if i in tab:
                ids.append(i)
                per.append([tab[i]["ht"][p] - tab[i]["hc"][p] for p in range(PARAS)])
    elif kind in ("cascade", "ens"):
        tab = tabs[arm_of(key, "dense100")]
        L = local_models(bd, key)
        oi = {o: j for j, o in enumerate(L["opts"])}
        for i in order:
            if i not in tab:
                continue
            j = L["idx"][i]
            gi = oi[tab[i]["gold"]]
            if kind == "cascade":
                loc = float(np.argmax(L["lr100"][j]) == gi)
                vals = [((loc if L["local"][j] else tab[i]["ht"][p]) - tab[i]["ht"][p]) for p in range(PARAS)]
            else:
                vals = []
                for p in range(PARAS):
                    pc = np.array([tab[i]["pc"][p].get(o, 0.0) for o in L["opts"]])
                    e = (pc + EPS_ENS) * (L["vote"][j] + EPS_ENS) * (L["lr100"][j] + EPS_ENS)
                    vals.append(float(np.argmax(e) == gi) - tab[i]["ht"][p])
            ids.append(i)
            per.append(vals)
    elif kind == "g3":
        ta, tb = tabs[arm_of(key, "top3")], tabs[arm_of(key, "match3")]
        mm = bd.meta[arm_of(key, "match3")].get("match", {})
        for i in order:
            if i in ta and i in tb and mm.get(i, {}).get("feasible"):
                ids.append(i)
                per.append([tb[i]["ht"][p] - ta[i]["ht"][p] for p in range(PARAS)])
    elif kind in ("vs_lr5", "vs_bare5"):
        tab = tabs[arm_of(key, "dense5")]
        L = local_models(bd, key)
        oi = {o: j for j, o in enumerate(L["opts"])}
        for i in order:
            if i not in tab:
                continue
            ids.append(i)
            if kind == "vs_lr5":
                lh = float(np.argmax(L["lr5"][L["idx"][i]]) == oi[tab[i]["gold"]])
                per.append([tab[i]["ht"][p] - lh for p in range(PARAS)])
            else:
                per.append([tab[i]["ht"][p] - tab[i]["hc"][p] for p in range(PARAS)])
    else:
        raise ValueError(kind)
    P_ = np.asarray(per, float).T if per else np.zeros((PARAS, 0))
    return P_.mean(0), P_, ids


def clusters(bd: Bundle, key: str, ids: list[str], scheme: str = "group") -> list[str]:
    items = {it.id: it for it in bd.sets[key].items}
    if scheme == "class":
        return ["class:" + items[i].gold for i in ids]
    return [items[i].meta["cluster"] for i in ids]        # every Gate 2 dataset has < 50 options: near-duplicate group


def _key_of(comp: tuple) -> str:
    return ARM[comp[1]].dataset if comp[0] == "ctl" else comp[1]


def score_test(t: Test2, bd: Bundle, tabs: dict, scheme: str = "group", para: int | None = None, draws: int = B) -> dict:
    comps = []
    for j, c in enumerate(t.comps):
        avg, per, ids = comp_values(c, bd, tabs)
        v = avg if para is None else per[para]
        cl = clusters(bd, _key_of(c), ids, scheme)
        d = GS.boot_means(v, cl, draws=draws, seed=BOOT_SEED + 7919 * j + sum(map(ord, t.id)) + (0 if para is None else 101 * (para + 1)))
        comps.append({"comp": f"{c[0]}:{c[1]}", "n": len(v), "clusters": len(set(cl)), "est": float(v.mean()) if len(v) else float("nan"),
                      "draws": d, "p": GS.p_value(t.kind, d, t.margin),
                      "para_est": [float(per[p].mean()) if per.shape[1] else float("nan") for p in range(PARAS)]})
    if t.pooled:                         # dataset-equal average; each dataset resampled within itself (as Gate T2)
        main = np.mean([c["draws"] for c in comps], axis=0)
        est = float(np.mean([c["est"] for c in comps]))
        p = GS.p_value(t.kind, main, t.margin)
        para_pooled = [float(np.mean([c["para_est"][q] for c in comps])) for q in range(PARAS)]
    else:
        main = comps[0]["draws"] if len(comps) == 1 else None
        est = comps[0]["est"] if len(comps) == 1 else float("nan")
        p = max(c["p"] for c in comps)                               # IUT (one component: its own p)
        para_pooled = None
    a_b = ALPHA / len(TESTS)
    lo, hi = (np.quantile(main, [0.05, 0.95]) if main is not None else (float("nan"), float("nan")))
    lob, hib = (np.quantile(main, [a_b, 1 - a_b]) if main is not None else (float("nan"), float("nan")))
    return {"test": t.id, "hyp": t.hyp, "kind": t.kind, "margin": t.margin, "scheme": scheme, "pooled": t.pooled,
            "paraphrase": "average" if para is None else str(para), "estimate": est,
            "ci90_lo": float(lo), "ci90_hi": float(hi), "ci_bonf_lo": float(lob), "ci_bonf_hi": float(hib), "p_raw": float(p),
            "n_items": sum(c["n"] for c in comps) if t.pooled else comps[0]["n"],
            "n_clusters": sum(c["clusters"] for c in comps) if t.pooled else comps[0]["clusters"], "desc": t.desc,
            "para_estimates_pooled": para_pooled,
            "components": [{"comp": c["comp"], "n": c["n"], "clusters": c["clusters"], "estimate": c["est"],
                            "ci90": [float(x) for x in np.quantile(c["draws"], [0.05, 0.95])] if c["n"] else [float("nan")] * 2,
                            "p": float(c["p"]), "para_estimates": c["para_est"]} for c in comps]}


def share_sent(bd: Bundle, tabs: dict, key: str) -> float:
    L = local_models(bd, key)
    tab = tabs.get(arm_of(key, "dense100"), {})
    ids = [it.id for it in bd.sets[key].items if it.id in tab]
    return float(np.mean([not L["local"][L["idx"][i]] for i in ids])) if ids else float("nan")


def _bound(row: dict) -> float:
    return -row["margin"] if row["kind"] == "noninf" else 0.0


def para_consistent(row: dict) -> tuple[bool, str]:
    """Pre-registered paraphrase qualifier: the test's estimate under EACH paraphrase lies on the claimed side
    (superiority: > 0; non-inferiority: > -margin). Pooled tests: the pooled per-paraphrase estimate; IUT tests: every
    component's per-paraphrase estimate."""
    bad = []
    if row.get("pooled"):
        for p, e in enumerate(row["para_estimates_pooled"]):
            if not (e > _bound(row)):
                bad.append(f"pooled paraphrase {p}: {100 * e:+.2f}")
    else:
        for c in row["components"]:
            for p, e in enumerate(c["para_estimates"]):
                if not (e > _bound(row)):
                    bad.append(f"{c['comp']} paraphrase {p}: {100 * e:+.2f}")
    return (not bad), "; ".join(bad)


def dataset_consistent(row: dict) -> tuple[bool, str]:
    """Pooled tests only: each dataset's own point estimate lies on the claimed side (a wording qualifier, not a test)."""
    if not row.get("pooled"):
        return True, ""
    bad = [f"{c['comp']}: {100 * c['estimate']:+.2f}" for c in row["components"] if not (c["estimate"] > _bound(row))]
    return (not bad), "; ".join(bad)


def decide(row: dict, rej: bool, share: float | None = None) -> str:
    if row["kind"] == "sup":
        d = "confirmed" if rej else "not confirmed"
    else:
        d = "non-inferior" if rej else "not shown non-inferior"
    if row["hyp"] == "G1" and rej and not (share is not None and share <= SHARE_MAX):
        d = f"not confirmed (non-inferior, but {share:.1%} sent to Jev > {SHARE_MAX:.0%})"
    if rej and not d.startswith("not"):
        ok, why = para_consistent(row)
        if not ok:
            d += f" (not consistent across paraphrases: {why})"
        ok, why = dataset_consistent(row)
        if not ok:
            d += f" (not consistent across datasets: {why})"
    return d


def primary_table(bd: Bundle, tabs: dict) -> list[dict]:
    rows = [score_test(t, bd, tabs) for t in TESTS]
    hm = GS.holm({r["test"]: r["p_raw"] for r in rows}, ALPHA)
    for r in rows:
        r.update(hm[r["test"]])
        sh = share_sent(bd, tabs, r["components"][0]["comp"].split(":")[1]) if r["hyp"] == "G1" else None
        r["share_sent_to_jev"] = sh
        r["decision"] = decide(r, r["reject"], sh)
    return rows


def hyp_summary(rows: list[dict]) -> dict[str, str]:
    by = defaultdict(list)
    for r in rows:
        by[r["hyp"]].append(r["reject"] and not r["decision"].startswith("not"))
    return {h: ("confirmed" if all(v) else "partially confirmed" if any(v) else "not confirmed") for h, v in sorted(by.items())}


def secondary_rows(bd: Bundle, tabs: dict) -> list[dict]:
    """Pre-specified secondaries, no multiplicity correction and no decision: the SECONDARY_TESTS estimates (G1a, G1b and the
    per-dataset parts of G2 and G5); each paraphrase alone; gold-class clusters instead of near-duplicate groups (few
    clusters: 20 / 8 classes, read as a sensitivity check only)."""
    out = []
    for t in SECONDARY_TESTS:
        r = score_test(t, bd, tabs)
        if t.id in G1_SECONDARY_ROWS:
            r["share_sent_to_jev"] = share_sent(bd, tabs, t.comps[0][1])
        out.append({**r, "analysis": "secondary estimation (no decision)"})
    for t in TESTS + SECONDARY_TESTS:
        for p in range(PARAS):
            out.append({**score_test(t, bd, tabs, para=p, draws=B_SEC), "analysis": f"paraphrase {p} alone"})
        if all(_key_of(c) != "toxicchat" for c in t.comps):
            out.append({**score_test(t, bd, tabs, scheme="class", draws=B_SEC), "analysis": "gold-class cluster bootstrap"})
    return [{k: v for k, v in r.items() if k != "components"} | {"components": json.dumps(r["components"])} for r in out]


def descriptive_rows(bd: Bundle, tabs: dict) -> list[dict]:
    """Descriptive and exploratory numbers (no test): arm accuracies and tokens, local models, the cascade operating point,
    G3 matching diagnostics and the free replications of T1c / T4b on the fresh tweets."""
    out = []
    spec = models()[ALIAS]
    for aid, tab in tabs.items():
        if not tab:
            continue
        hc = np.array([np.mean(v["hc"]) for v in tab.values()]); ht = np.array([np.mean(v["ht"]) for v in tab.values()])
        tc = np.mean([np.mean(v["tokc"]) for v in tab.values()]); tt = np.mean([np.mean(v["tokt"]) for v in tab.values()])
        out.append({"analysis": "arm", "arm": aid, "dataset": ARM[aid].dataset, "n": len(tab), "acc_c": float(hc.mean()),
                    "acc_t": float(ht.mean()), "d_acc": float((ht - hc).mean()), "tok_c": float(tc), "tok_t": float(tt),
                    "usd_per_1k_c": cost_usd(spec, tc) * 1000, "usd_per_1k_t": cost_usd(spec, tt) * 1000})
    for key in bd.sets:
        tab = tabs.get(arm_of(key, "dense100"), {})
        if not tab:
            continue
        L = local_models(bd, key)
        oi = {o: j for j, o in enumerate(L["opts"])}
        ids = [it.id for it in bd.sets[key].items if it.id in tab]
        js = [L["idx"][i] for i in ids]
        g = np.array([oi[tab[i]["gold"]] for i in ids])
        loc = L["local"][js]
        lh = (np.argmax(L["lr100"][js], 1) == g).astype(float)
        jev = np.array([np.mean(tab[i]["ht"]) for i in ids])
        casc = np.where(loc, lh, jev)
        tok = float(np.mean([np.mean(tab[i]["tokt"]) for i in ids]))
        tokb = float(np.mean([np.mean(tab[i]["tokc"]) for i in ids]))
        out.append({"analysis": "cascade operating point (G1)", "dataset": key, "n": len(ids), "threshold": THRESH[key],
                    "share_sent_to_jev": float(1 - loc.mean()), "old_share_sent": OLD_SHARE[key], "acc_full_knn20": float(jev.mean()),
                    "acc_cascade": float(casc.mean()), "acc_bare": float(np.mean([np.mean(tab[i]["hc"]) for i in ids])),
                    "acc_lr100_all": float(lh.mean()), "acc_lr100_on_local": float(lh[loc].mean()) if loc.any() else float("nan"),
                    "acc_jev_on_local": float(jev[loc].mean()) if loc.any() else float("nan"),
                    "usd_per_1k_full": tok * PRICE * 1000, "usd_per_1k_cascade": float(1 - loc.mean()) * tok * PRICE * 1000,
                    "usd_per_1k_bare": tokb * PRICE * 1000, "lr_info": json.dumps(L["info100"], default=str)})
        out.append({"analysis": "local models", "dataset": key, "n": len(ids),
                    "acc_vote": float((np.argmax(L["vote"][js], 1) == g).mean()), "acc_lr100": float(lh.mean()),
                    "acc_lr5": float((np.argmax(L["lr5"][js], 1) == g).mean()), "lr5_info": json.dumps(L["info5"], default=str)})
    if "tweetfin" in bd.sets:
        top, mat = arm_of("tweetfin", "top3"), arm_of("tweetfin", "match3")
        mm = bd.meta.get(mat, {}).get("match", {})
        ta, tb = tabs.get(top, {}), tabs.get(mat, {})
        common = [i for i in ta if i in tb]
        feas = [i for i in common if mm.get(i, {}).get("feasible")]
        sig = Counter(tuple(mm[i]["sig"]) for i in common if i in mm)
        rk = [np.mean(mm[i]["ranks"]) for i in feas]
        out.append({"analysis": "G3 matching diagnostics", "dataset": "tweetfin", "n": len(common), "n_feasible": len(feas),
                    "share_feasible": len(feas) / max(len(common), 1), "signatures (gold relabelled, gold created)": json.dumps({str(k): v for k, v in sorted(sig.items())}),
                    "mean_rank_relabelled_top3": 1.0, "mean_rank_relabelled_matched": float(np.mean(rk)) if rk else float("nan"),
                    "share_matched_includes_rank0": float(np.mean([0 in mm[i]["ranks"] for i in feas])) if feas else float("nan")})
        for nm, ids in (("all common items", common), ("feasible items", feas)):
            if not ids:
                continue
            ht_top = np.array([np.mean(ta[i]["ht"]) for i in ids]); hc = np.array([np.mean(ta[i]["hc"]) for i in ids])
            ht_m = np.array([np.mean(tb[i]["ht"]) for i in ids])
            out.append({"analysis": f"G3 harms ({nm})", "dataset": "tweetfin", "n": len(ids), "acc_clean": float(hc.mean()),
                        "acc_top3": float(ht_top.mean()), "acc_matched": float(ht_m.mean()), "harm_top3": float((ht_top - hc).mean()),
                        "harm_matched": float((ht_m - hc).mean()), "T4b_replication_top3_minus_clean": float((ht_top - hc).mean())})
        sh = tabs.get(arm_of("tweetfin", "shares"), {})
        ids = [i for i in ta if i in sh]
        if ids:
            v = np.array([np.mean(ta[i]["hc"]) - np.mean(sh[i]["hc"]) for i in ids])
            out.append({"analysis": "T1c replication (clean TF-IDF kNN-20 minus bare)", "dataset": "tweetfin", "n": len(ids),
                        "estimate": float(v.mean())})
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
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def completeness(bd: Bundle, tabs: dict) -> list[str]:
    probs = []
    for aid in bd.techs:
        n = len(bd.sets[ARM[aid].dataset].items)
        if len(tabs.get(aid, {})) < 0.98 * n:
            probs.append(f"{aid}: {len(tabs.get(aid, {}))}/{n} complete items (< 98%)")
    return probs


def analyse(bd: Bundle, rows: dict, out_dir: Path, suffix: str = "", log=print) -> dict:
    tabs = {aid: tables_from_rows(r) for aid, r in rows.items()}
    probs = completeness(bd, tabs)
    for p_ in probs:
        log("VALIDITY: " + p_)
    prim = primary_table(bd, tabs)
    hs = hyp_summary(prim)
    write_csv(out_dir / f"gate2_primary{suffix}.csv", [{k: v for k, v in r.items() if k != "components"} | {"components": json.dumps(r["components"])}
                                                     for r in prim])
    write_csv(out_dir / f"gate2_secondary{suffix}.csv", secondary_rows(bd, tabs))
    write_csv(out_dir / f"gate2_descriptive{suffix}.csv", descriptive_rows(bd, tabs))
    items = []
    for t in TESTS + SECONDARY_TESTS:
        for c in t.comps:
            avg, per, ids = comp_values(c, bd, tabs)
            cl = clusters(bd, _key_of(c), ids)
            for i, v, v0, v1, g in zip(ids, avg, per[0], per[1], cl):
                items.append({"test": t.id, "component": f"{c[0]}:{c[1]}", "item": i, "cluster": g, "value": v, "value_p0": v0, "value_p1": v1})
    write_csv(out_dir / f"gate2_items{suffix}.csv", items)
    lines = ["| Test | H | Kind | Estimate (acc. points) | 90% CI | p raw | p Holm | Decision |", "|---|---|---|---|---|---|---|---|"]
    for r in prim:
        ci = (f"[{100 * r['ci90_lo']:+.1f}, {100 * r['ci90_hi']:+.1f}]" if not math.isnan(r["ci90_lo"]) else
              "; ".join(f"{c['comp']} {100 * c['estimate']:+.1f} [{100 * c['ci90'][0]:+.1f}, {100 * c['ci90'][1]:+.1f}]" for c in r["components"]))
        est = f"{100 * r['estimate']:+.1f}" if not math.isnan(r["estimate"]) else "IUT"
        if r.get("pooled"):
            ci += " (" + "; ".join(f"{c['comp']} {100 * c['estimate']:+.1f}" for c in r["components"]) + ")"
        lines.append(f"| {r['test']} {r['desc']} (n={r['n_items']}) | {r['hyp']} | {r['kind']} | {est} | {ci} | {r['p_raw']:.2g} | "
                     f"{r['p_holm']:.2g} | {r['decision']} |")
    lines.append("")
    lines += [f"* {h}: {s}" for h, s in hs.items()]
    (out_dir / f"gate2_primary{suffix}.md").write_text("# Gate 2 primary results (pre-registered rule)\n\n" + "\n".join(lines) + "\n",
                                                       encoding="utf-8")
    for l in lines:
        log(l)
    (out_dir / f"gate2_run_meta{suffix}.json").write_text(json.dumps(
        {"validity_problems": probs, "hypotheses": hs, "datasets": {k: g.info for k, g in bd.sets.items()},
         "thresholds": THRESH, "share_sent": {k: share_sent(bd, tabs, k) for k in bd.sets}}, indent=1, default=str) + "\n",
        encoding="utf-8")
    return {"primary": prim, "hypotheses": hs, "validity_problems": probs}


# ============================================================================================ freeze checks and runs

def _fm():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest as FM
        import freeze_manifest_gate2 as FM2
    finally:
        sys.path.pop(0)
    return FM, FM2


def freeze_status(manifest2: str | None = None) -> tuple[bool, list[str], bool, list[str], dict]:
    """(gate2 ok, gate2 problems, gate frozen files unchanged, gate problems, gate2 manifest)."""
    FM, FM2 = _fm()
    ok2, pr2, man2 = FM2.verify(manifest2 or None)
    ok1, pr1, _ = FM.verify(None)
    ok1 = ok1 or not [p for p in pr1 if not p.startswith("added: ")]
    return ok2, pr2, ok1, pr1, man2


def rows_from_cache(bd: Bundle, cache) -> dict:
    spec = models()[ALIAS]
    out = {}
    for aid, t in bd.techs.items():
        _tasks, rows = build_tasks(t, {}, bd.sets[ARM[aid].dataset].items)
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


async def _run(bd: Bundle, cap: float, mock: bool, log=print) -> None:
    from ..backends import make_backend
    from ..budget import BudgetGuard
    from ..cache import Cache
    from ..runner import run_tasks
    from ..screen import STAGE
    spec = models()[ALIAS]
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    before = cache.total_spend()

    async def one(aid: str, t: Technique):
        be = make_backend(spec, mock=mock)
        tasks, _ = build_tasks(t, {}, bd.sets[ARM[aid].dataset].items)
        try:
            return await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=24, cell_cap_usd=cap)
        finally:
            await be.aclose()

    try:
        res = await asyncio.gather(*(one(aid, t) for aid, t in bd.techs.items()), return_exceptions=True)
        for aid, r in zip(bd.techs, res):
            if isinstance(r, Exception):
                log(f"{aid:<26} ERROR {type(r).__name__}: {str(r)[:300]}")
        cache.flush()
        log(f"spent in this run ${cache.total_spend() - before:.4f}; ledger ${cache.total_spend():.3f}" + (" (MOCK ledger)" if mock else ""))
    finally:
        cache.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="sealed labels, fresh list from the cache, cost table; no API call (default)")
    g.add_argument("--live", action="store_true", help="PAID: verify both freezes and the fresh list, unseal, send, score")
    g.add_argument("--analyze", action="store_true", help="verify the freezes, unseal, score from the cache only (no backend)")
    g.add_argument("--mock", action="store_true", help="free smoke test: mock backend, pseudo labels, cache_mock.sqlite")
    ap.add_argument("--write-items", action="store_true", help="with --dry: write registry_post/gate2/gate2_items.json")
    ap.add_argument("--items", type=int, default=None, help="--mock only: first N fresh items per dataset")
    ap.add_argument("--manifest", default="", help="Gate 2 manifest (default: latest registry_post/freeze/manifest_gate2_*.json)")
    ap.add_argument("--max-usd", type=float, default=2.0, help="--live refuses when the calibrated estimate exceeds this")
    ap.add_argument("--cap", type=float, default=0.6, help="per-arm USD cap passed to the runner")
    ap.add_argument("--out-dir", default="", help="results directory (default experiments/results)")
    a = ap.parse_args(argv)
    if not (a.live or a.analyze or a.mock):
        a.dry = True
    if a.items and not a.mock:
        ap.error("--items is only for --mock: the confirmatory run uses every fresh item")
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    ok2, pr2, ok1, pr1, man2 = freeze_status(a.manifest or None)
    print(f"Gate 2 manifest: {'OK ' + man2.get('_path', '') if ok2 else 'NOT VERIFIED (' + (pr2[0] if pr2 else '?') + ')'}")
    print(f"Gate manifest: {'frozen files unchanged' if ok1 else 'FROZEN GATE FILES CHANGED: ' + '; '.join(pr1[:5])}")
    if a.dry:
        bd = assemble("dry")
        if a.write_items:
            print(f"wrote {write_items_json(bd).relative_to(ROOT).as_posix()}")
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        est = estimate(bd, cache)
        cache.close()
        print_estimate(est)
        print("label-free local-model checks (tuned dense LR, P=100, prior-corrected):")
        for k in KEYS:
            reproduce_threshold(bd, k)
        print("G3 note: under sealed labels the matched-rank arm is priced with a random 3-subset proxy (same structure).")
        print("--live will refuse unless both manifests verify and the fresh list is unchanged")
        return 0
    if a.mock:
        bd = assemble("mock", a.items)
        asyncio.run(_run(bd, a.cap, mock=True))
        cache = GS.ROCache(data_dir() / "cache_mock.sqlite")
        rows = rows_from_cache(bd, cache)
        cache.close()
        analyse(bd, rows, out_dir, suffix="_mock")
        print("MOCK run: pseudo labels, mock responses; the numbers mean nothing (code path check only)")
        return 0
    if not ok2:
        raise SystemExit("REFUSED: the Gate 2 freeze manifest does not verify:\n  " + "\n  ".join(pr2[:30]))
    if not ok1:
        raise SystemExit("REFUSED: a frozen Gate file changed or is missing:\n  " + "\n  ".join(pr1[:30]))
    if a.live:
        load_env()
    bd = assemble("live" if a.live else "analyze")
    if a.analyze:
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        rows = rows_from_cache(bd, cache)
        cache.close()
        analyse(bd, rows, out_dir)
        return 0
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    est = estimate(bd, cache)
    cache.close()
    print_estimate(est)
    if est["total_usd"] > a.max_usd:
        raise SystemExit(f"REFUSED: estimate ${est['total_usd']:.2f} exceeds --max-usd {a.max_usd}")
    asyncio.run(_run(bd, a.cap, mock=False))
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    rows = rows_from_cache(bd, cache)
    cache.close()
    analyse(bd, rows, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
