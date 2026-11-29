"""W6: the pre-registered confirmatory (Gate) run. Jev 1.13, confirmatory items only (datasets/gate.py).

Runs EXACTLY the arms of reports/preregistration.md, each built by the dev request builder (byte-for-byte), then scores the
15 primary tests with the pre-registered rule (paired item-level accuracy, cluster bootstrap, Holm across the family at
alpha 0.05) and writes experiments/results/gate_*.csv.

    python -m jev_prompt_lab.stages.gate --dry                     # sealed labels, mock estimator, cache read-only: cost table
    python -m jev_prompt_lab.stages.gate --dry --write-items       # also freeze the label-free item digests (before freezing)
    python -m jev_prompt_lab.stages.gate --live                    # PAID; refuses unless the freeze manifest verifies
    python -m jev_prompt_lab.stages.gate --analyze                 # re-score from the cache only (no backend), manifest checked

--live and --analyze refuse to start when scripts/freeze_manifest.py --verify fails, or when the label-free digest of any
dataset's confirmatory items differs from registry/freeze/gate_items.json.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..budget import cost_usd, estimate_tokens
from ..cache import cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import gate as G
from ..screen import Technique, build_tasks, single
from ..types import Record

ALIAS = "jev-1.13"
PARAS = 2
P = 100                         # pool size per class (CLINC: the dev pool holds 80 per class, so P=100 takes all 80)
M = 20                          # neighbours retrieved
VOTE_K = 10                     # fixed vote: dense, top-10, similarity-weighted, prior-corrected (chosen on dev, frozen)
ALPHA = 0.05
MARGIN = 0.02                   # equivalence / non-inferiority margin, accuracy (2 points)
LOGP_MARGIN = 0.03              # secondary equivalence margin in gold log-probability (clip 0.01)
BRIER_MARGIN = 0.013            # secondary equivalence margin in Brier (the null-SD translation of 0.03, rigor_results N93)
LOGP_CLIP = 0.01
CLASS_CLUSTER_MIN_OPTIONS = 50  # datasets with >= 50 options: bootstrap cluster = gold class; else near-duplicate group
B = 20000                       # bootstrap draws
BOOT_SEED = 20261108
RESULTS = ROOT / "experiments" / "results"
ITEMS_JSON = ROOT / "registry" / "freeze" / "gate_items.json"
# Billed / estimated input tokens on 240 cached DEV requests per arm type (2026-11-08, read-only cache): budget.estimate_tokens
# under-counts Jev's billing. The largest ratio per dataset is applied to every arm of that dataset (conservative).
CALIB = {"b77full": 1.64, "clinc": 1.84, "tweetfin": 1.48, "ledgar": 1.37, "toxicchat": 1.37, "cfpb": 1.41, "metatool": 1.36,
         "metatool_c": 1.39}


# ============================================================================================ the pre-registered plan

@dataclass(frozen=True)
class ArmSpec:
    id: str
    dataset: str
    builder: str            # gk_tfidf | gk_dense | top3 | priors | persona | caps | polite | fan8 | fan8_last | defs
    n: int                  # first n confirmatory items of the dataset's fixed order
    role: str               # primary | exploratory
    desc: str


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("GATE_b77full_gk20_tfidf_P100", "b77full", "gk_tfidf", 600, "primary", "bare -> TF-IDF kNN-20 from 100/class (H1, H4 control)"),
    ArmSpec("GATE_b77full_gk20_dense_P100", "b77full", "gk_dense", 3080, "primary", "bare -> dense kNN-20 from 100/class (H2)"),
    ArmSpec("GATE_b77full_top3", "b77full", "top3", 400, "primary", "clean TF-IDF kNN-20 -> labels of the 3 nearest shown wrong (H4)"),
    ArmSpec("GATE_clinc_gk20_tfidf_P80", "clinc", "gk_tfidf", 1400, "primary", "bare -> TF-IDF kNN-20 from 80/class (H1)"),
    ArmSpec("GATE_clinc_gk20_dense_P80", "clinc", "gk_dense", 4500, "primary", "bare -> dense kNN-20 from 80/class (H2)"),
    ArmSpec("GATE_tweetfin_gk20_tfidf_P100", "tweetfin", "gk_tfidf", 2700, "primary", "bare -> TF-IDF kNN-20 (H1, H4 control)"),
    ArmSpec("GATE_tweetfin_gk20_dense_P100", "tweetfin", "gk_dense", 1300, "primary", "bare -> dense kNN-20 (H3)"),
    ArmSpec("GATE_tweetfin_top3", "tweetfin", "top3", 600, "primary", "clean TF-IDF kNN-20 -> 3 nearest shown labels wrong (H4)"),
    ArmSpec("GATE_tweetfin_prior_true_vs_shuffled", "tweetfin", "priors", 1800, "primary", "shuffled shares -> true shares (H5)"),
    ArmSpec("GATE_tweetfin_persona", "tweetfin", "persona", 1500, "primary", "bare -> persona prefix (H6)"),
    ArmSpec("GATE_tweetfin_caps", "tweetfin", "caps", 1500, "primary", "bare -> ALL-CAPS emphasis prefix (H6)"),
    ArmSpec("GATE_tweetfin_polite", "tweetfin", "polite", 1500, "primary", "bare -> politeness prefix (H6)"),
    ArmSpec("GATE_tweetfin_fan_k8", "tweetfin", "fan8", 600, "primary", "alone -> with 7 unrelated questions, probe first (H8)"),
    ArmSpec("GATE_tweetfin_fan_k8_last", "tweetfin", "fan8_last", 600, "primary", "alone -> with 7 unrelated questions, probe last (H8)"),
    ArmSpec("GATE_cfpb_gk20_dense_P100", "cfpb", "gk_dense", 1600, "primary", "bare -> dense kNN-20 (H3)"),
    ArmSpec("GATE_cfpb_prior_true_vs_shuffled", "cfpb", "priors", 1400, "primary", "shuffled shares -> true shares (H5)"),
    ArmSpec("GATE_cfpb_persona", "cfpb", "persona", 1500, "primary", "bare -> persona prefix (H6)"),
    ArmSpec("GATE_cfpb_caps", "cfpb", "caps", 1500, "primary", "bare -> ALL-CAPS emphasis prefix (H6)"),
    ArmSpec("GATE_cfpb_polite", "cfpb", "polite", 1500, "primary", "bare -> politeness prefix (H6)"),
    ArmSpec("GATE_toxicchat_gk20_dense_P100", "toxicchat", "gk_dense", 2600, "primary", "bare -> dense kNN-20 (H3)"),
    ArmSpec("GATE_metatool_defs", "metatool", "defs", 1000, "primary", "readable names -> + definitions (H7)"),
    ArmSpec("GATE_metatool_c_defs", "metatool_c", "defs", 1000, "primary", "cryptic ids -> + definitions (H7)"),
    ArmSpec("GATE_ledgar_gk20_tfidf_P100", "ledgar", "gk_tfidf", 1000, "exploratory", "bare -> TF-IDF kNN-20 (E1)"),
)
ARM = {a.id: a for a in ARMS}


@dataclass(frozen=True)
class Comp:
    """One paired contrast: value per item = treatment minus reference, accuracy averaged over the paraphrases."""
    arm: str
    ref: str = "control"        # control (the arm's own control) | vote (the fixed dense vote) | arm:<id> (another arm's treatment)


@dataclass(frozen=True)
class TestSpec:
    id: str
    hyp: str
    kind: str                   # sup | harm | tost | noninf
    comps: tuple                # IUT over components (tost) or pooled with equal weights (pooled=True)
    pooled: bool = False
    margin: float = 0.0
    desc: str = ""


TESTS: tuple[TestSpec, ...] = (
    TestSpec("T1a", "H1", "sup", (Comp("GATE_b77full_gk20_tfidf_P100"),), desc="retrieval gain, Banking77 all 77"),
    TestSpec("T1b", "H1", "sup", (Comp("GATE_clinc_gk20_tfidf_P80"),), desc="retrieval gain, CLINC150"),
    TestSpec("T1c", "H1", "sup", (Comp("GATE_tweetfin_gk20_tfidf_P100"),), desc="retrieval gain, financial tweets"),
    TestSpec("T2", "H2", "tost", (Comp("GATE_b77full_gk20_dense_P100", "vote"), Comp("GATE_clinc_gk20_dense_P80", "vote")),
             pooled=True, margin=MARGIN, desc="dense prompt equivalent to the fixed dense vote, Banking77 + CLINC150 pooled"),
    TestSpec("T3a", "H3", "sup", (Comp("GATE_tweetfin_gk20_dense_P100", "vote"),), desc="dense prompt beats the vote, tweets"),
    TestSpec("T3b", "H3", "sup", (Comp("GATE_cfpb_gk20_dense_P100", "vote"),), desc="dense prompt beats the vote, CFPB"),
    TestSpec("T3c", "H3", "sup", (Comp("GATE_toxicchat_gk20_dense_P100", "vote"),), desc="dense prompt beats the vote, ToxicChat"),
    TestSpec("T4a", "H4", "harm", (Comp("GATE_b77full_top3"),), desc="3 wrong top-neighbour labels hurt, Banking77 all 77"),
    TestSpec("T4b", "H4", "harm", (Comp("GATE_tweetfin_top3"),), desc="3 wrong top-neighbour labels hurt, tweets"),
    TestSpec("T5a", "H5", "sup", (Comp("GATE_tweetfin_prior_true_vs_shuffled"),), desc="true beats shuffled class shares, tweets"),
    TestSpec("T5b", "H5", "sup", (Comp("GATE_cfpb_prior_true_vs_shuffled"),), desc="true beats shuffled class shares, CFPB"),
    TestSpec("T6", "H6", "tost", tuple(Comp(f"GATE_{d}_{k}") for d in ("tweetfin", "cfpb") for k in ("persona", "caps", "polite")),
             margin=MARGIN, desc="persona, caps, politeness each equivalent to bare (IUT over 6)"),
    TestSpec("T7a", "H7", "sup", (Comp("GATE_metatool_defs"),), desc="definitions help readable MetaTool names"),
    TestSpec("T7b", "H7", "noninf", (Comp("GATE_metatool_c_defs", "arm:GATE_metatool_defs"),), margin=MARGIN,
             desc="cryptic ids + definitions non-inferior to readable names + definitions"),
    TestSpec("T8", "H8", "tost", (Comp("GATE_tweetfin_fan_k8"), Comp("GATE_tweetfin_fan_k8_last")), margin=MARGIN,
             desc="7 unrelated companion questions leave the probe equivalent (IUT, probe first and last)"),
)
FAMILY = tuple(t.id for t in TESTS)


def datasets_needed(role: str | None = None) -> list[str]:
    out: list[str] = []
    for a in ARMS:
        if (role is None or a.role == role) and a.dataset not in out:
            out.append(a.dataset)
    return out


# ============================================================================================ namespaces and arms

def gate_ns(gs, retriever: str = "tfidf", embedder=None):
    """The DEV namespace (same pool, option order, paraphrases and, for TF-IDF, the same vectorizer fitted on pool + dev texts as
    in the dev runs), with the confirmatory items in place of the dev items. CLINC keeps its pool-only vectorizer."""
    from .r8_retrieval import make_ns
    ns = make_ns(gs.dev, retriever=retriever, embedder=embedder)
    ns.items = list(gs.items)
    return ns


def build_arm(spec: ArmSpec, ns_tf, ns_dense=None) -> Technique:
    """The dev request builder for one arm. Returns a Technique whose make() is the dev builder itself."""
    from . import r8_mechanism as RM
    from . import r8_retrieval as RR
    from .newdata import defs_arm
    from .prodtransfer import gk_arm
    from .round7 import phrasing_arms
    b = spec.builder
    if b == "gk_tfidf":
        make = gk_arm(ns_tf, M, P)
    elif b == "gk_dense":
        nd = ns_dense
        make = RR.examples_arm(nd, lambda it, nd=nd: RR.retrieved_examples(nd, it, P, M))
    elif b == "top3":
        make = RM.corrupted_arm(ns_tf, RM.pick_top(3), "uniform", P=RM.P100, m=RM.M)
    elif b == "priors":
        ents = RR.priors_entries(ns_tf.d)
        want = f"{ns_tf.name}_prior_true_all_vs_shuffled"
        make = next(e.tech.make for e in ents if e.tech.id == want)
    elif b in ("persona", "caps", "polite"):
        make = next(t.make for t in phrasing_arms(ns_tf) if t.id.endswith("_" + b))
    elif b in ("fan8", "fan8_last"):
        make = RM.fan_arm(ns_tf, 8, b == "fan8_last")
    elif b == "defs":
        make = defs_arm(ns_tf)
    else:
        raise ValueError(f"unknown builder {b!r}")
    return Technique(spec.id, spec.dataset, make, spec.desc, paras=PARAS, n=spec.n)


@dataclass
class Bundle:
    sets: dict = field(default_factory=dict)        # key -> GateSet
    ns: dict = field(default_factory=dict)          # key -> TF-IDF NS
    nsd: dict = field(default_factory=dict)         # key -> dense NS
    techs: dict = field(default_factory=dict)       # arm id -> Technique


def assemble(keys: list[str], unseal: bool = False, manifest_ok: bool = False, embedder=None, log=print) -> Bundle:
    bd = Bundle()
    for k in keys:
        gs = G.build(k, unseal=unseal, manifest_ok=manifest_ok)
        bd.sets[k] = gs
        log(f"[{k}] {gs.info['src']}: {gs.info['candidates']} candidates, {gs.info['removed_twins']} removed as pool / dev-item twins "
            f"({gs.info['removed_share']:.1%}), {gs.info['items']} items, {gs.info['groups']} near-dup groups"
            + (f", {gs.info['label_filtered']} outside the option set" if unseal and gs.info.get('label_filtered') else "")
            + (" [labels SEALED]" if gs.sealed else ""))
        bd.ns[k] = gate_ns(gs, "tfidf")
        if any(a.dataset == k and a.builder == "gk_dense" for a in ARMS):
            from .r8_retrieval import default_embedder
            emb = embedder or default_embedder()
            emb.embed([t for o in gs.dev["opts"] for t in gs.dev["pool"][o]] + [it.request.state for it in gs.items])  # one batch
            bd.nsd[k] = gate_ns(gs, "dense", emb)
    for a in ARMS:
        if a.dataset in bd.sets:
            bd.techs[a.id] = build_arm(a, bd.ns[a.dataset], bd.nsd.get(a.dataset))
    return bd


# ============================================================================================ fixed vote (offline, no API)

def class_prior(gs) -> dict[str, float] | None:
    """Deployment prior = class shares among the TRAIN rows that are not dev items (what the dev analysis used)."""
    from ..datasets import prod
    if gs.key == "clinc":
        return clinc_rest_prior(gs.dev["opts"])
    salt = {"b77full": "b77sNone", "tweetfin": "tweetfin", "cfpb": "cfpb", "toxicchat": "toxicchat", "ledgar": "ledgar"}.get(gs.key)
    return prod.REST_PRIORS.get(salt) if salt else None


def clinc_rest_prior(opts: list[str], seed: int = 0) -> dict[str, float]:
    import random
    from ..datasets import public
    ds = public._load("clinc/clinc_oos", "plus")["train"]
    names = ds.features["intent"].names
    lab = ds["intent"]
    ins = [i for i in range(len(lab)) if names[lab[i]] != "oos"]
    random.Random(f"clinc/dev/{seed}").shuffle(ins)
    cnt = defaultdict(int)
    for i in ins[public.CLINC_DEV_ZONE:]:
        cnt[names[lab[i]]] += 1
    tot = sum(cnt.values()) or 1
    return {o: cnt.get(o, 0) / tot for o in opts}


def vote_probs(sims: np.ndarray, labels: list[str], opts: list[str], k: int = VOTE_K, eps: float = 1e-3,
               prior: dict | None = None, pool_share: dict | None = None) -> dict[str, float]:
    """Similarity-weighted kNN vote over the top-k pool neighbours (weight max(cos, 0) + 1e-6/(rank+1), eps smoothing), then
    the prior correction p(c) * prior(c) / pool_share(c), renormalised. Same rule as experiments/analysis_r8b.vote_probs +
    prior_correct (the dev 'vote10d_pc')."""
    order = np.argsort(-sims, kind="stable")[:k]
    out = {o: eps for o in opts}
    for r, i in enumerate(order):
        out[labels[i]] = out.get(labels[i], eps) + max(float(sims[i]), 0.0) + 1e-6 / (r + 1)
    z = sum(out.values())
    p = {o: v / z for o, v in out.items()}
    if prior is not None and pool_share is not None:
        w = {o: prior.get(o, 0.0) / max(pool_share.get(o, 0.0), 1e-6) for o in opts}
        q = {o: p[o] * w[o] for o in opts}
        zq = sum(q.values())
        p = {o: (v / zq if zq > 0 else 1.0 / len(opts)) for o, v in q.items()}
    return p


def votes_for(nd, gs, n: int) -> dict[str, dict]:
    labels, _texts, mat = nd.pool(P)
    cnt = defaultdict(int)
    for l in labels:
        cnt[l] += 1
    share = {o: cnt.get(o, 0) / max(len(labels), 1) for o in nd.opts}
    prior = class_prior(gs)
    return {it.id: vote_probs(nd.query_sims(mat, it.request.state), labels, list(nd.opts), prior=prior, pool_share=share)
            for it in nd.items[:n]}


# ============================================================================================ cost estimate (dry)

class ROCache:
    """Read-only view of the response cache (SQLite URI mode=ro): never creates or writes anything."""

    def __init__(self, path: Path | str):
        self.db = None
        p = Path(path)
        if p.exists():
            try:
                self.db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=30)
                self.db.execute("SELECT 1 FROM responses LIMIT 1")
            except sqlite3.Error:
                self.db = None

    def get(self, key: str) -> Record | None:
        if self.db is None:
            return None
        row = self.db.execute("SELECT record FROM responses WHERE key=?", (key,)).fetchone()
        return Record.from_json(row[0]) if row else None

    def close(self) -> None:
        if self.db is not None:
            self.db.close()


def estimate(bd: Bundle, cache, arms: list[str] | None = None) -> dict:
    """Unique requests per arm (a request shared with an earlier arm is counted once, against the first), cache hits and
    the estimated cost of the new ones with the project's Jev token formula (budget.estimate_tokens)."""
    spec = models()[ALIAS]
    seen: set[str] = set()
    rows = []
    for aid in arms or [a.id for a in ARMS if a.id in bd.techs]:
        t = bd.techs[aid]
        items = bd.ns[ARM[aid].dataset].items
        tasks, _ = build_tasks(t, {}, items)
        uniq = {}
        for k in tasks:
            uniq.setdefault(cache_key(spec.model_id, k.request, k.rep), k)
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
        f = CALIB.get(ARM[aid].dataset, 1.0)
        rows.append({"arm": aid, "dataset": ARM[aid].dataset, "role": ARM[aid].role, "n_items": min(t.n, len(items)),
                     "n_planned": t.n, "requests": len(tasks), "unique": len(uniq), "shared_with_earlier": shared,
                     "cached": hit, "new": new, "est_tokens": tok, "est_usd_formula": usd, "calib": f,
                     "est_tokens_calibrated": int(tok * f), "est_usd": usd * f})
    return {"arms": rows, "total_usd": sum(r["est_usd"] for r in rows), "total_tokens": sum(r["est_tokens_calibrated"] for r in rows),
            "total_usd_formula": sum(r["est_usd_formula"] for r in rows), "total_new": sum(r["new"] for r in rows)}


def hyp_costs(est: dict) -> dict[str, float]:
    """Cost attributed to hypotheses: an arm's new requests are split equally over the hypotheses that use it."""
    use = defaultdict(set)
    for t in TESTS:
        for c in t.comps:
            use[c.arm].add(t.hyp)
            if c.ref.startswith("arm:"):
                use[c.ref[4:]].add(t.hyp)
    use["GATE_b77full_gk20_tfidf_P100"].add("H4")
    use["GATE_tweetfin_gk20_tfidf_P100"].add("H4")
    out: dict[str, float] = defaultdict(float)
    for r in est["arms"]:
        hs = sorted(use.get(r["arm"], {"E"})) if r["role"] == "primary" else ["E"]
        for h in hs:
            out[h] += r["est_usd"] / len(hs)
    return dict(out)


# ============================================================================================ analysis

def _hit(p: dict, g: str) -> float:
    return float(max(p, key=p.get) == g)


def _lp(p: dict, g: str) -> float:
    return math.log(max(p.get(g, 0.0), LOGP_CLIP))


def _brier(p: dict, g: str) -> float:
    return sum((v - (1.0 if k == g else 0.0)) ** 2 for k, v in p.items())


def item_table(rows: list[dict]) -> dict[str, dict]:
    """item -> paraphrase-averaged accuracy / clipped log-prob / Brier for control and treatment, plus averaged probabilities."""
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r)
    out = {}
    for it, rs in by.items():
        g = rs[0]["gold"]
        rec = {"gold": g, "n_para": len(rs)}
        for side, key in (("c", "pc"), ("t", "pt")):
            rec["acc_" + side] = float(np.mean([_hit(r[key], g) for r in rs]))
            rec["lp_" + side] = float(np.mean([_lp(r[key], g) for r in rs]))
            rec["br_" + side] = float(np.mean([_brier(r[key], g) for r in rs]))
            opts = list(rs[0][key])
            rec["p_" + side] = {o: float(np.mean([r[key].get(o, 0.0) for r in rs])) for o in opts}
        out[it] = rec
    return out


def cluster_of(gs, item, n_options: int) -> str:
    return ("class:" + item.gold) if n_options >= CLASS_CLUSTER_MIN_OPTIONS else item.meta["cluster"]


def boot_means(values: np.ndarray, clusters: list[str], draws: int = B, seed: int = BOOT_SEED, chunk: int = 1000) -> np.ndarray:
    """Cluster bootstrap of the mean: resample clusters with replacement, statistic = sum of resampled item values / number
    of resampled items."""
    v = np.asarray(values, float)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    S = np.bincount(inv, weights=v, minlength=len(uniq))
    N = np.bincount(inv, minlength=len(uniq)).astype(float)
    G_ = len(uniq)
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for s in range(0, draws, chunk):
        e = min(draws, s + chunk)
        idx = rng.integers(0, G_, size=(e - s, G_))
        W = np.zeros((e - s, G_))
        rows = np.repeat(np.arange(e - s), G_)
        np.add.at(W, (rows, idx.ravel()), 1.0)
        out[s:e] = (W @ S) / np.maximum(W @ N, 1e-12)
    return out


def p_value(kind: str, draws: np.ndarray, margin: float = 0.0) -> float:
    Bn = len(draws)
    if kind == "sup":
        return (1 + int((draws <= 0).sum())) / (Bn + 1)
    if kind == "harm":
        return (1 + int((draws >= 0).sum())) / (Bn + 1)
    if kind == "noninf":
        return (1 + int((draws <= -margin).sum())) / (Bn + 1)
    if kind == "tost":
        lo = (1 + int((draws <= -margin).sum())) / (Bn + 1)
        hi = (1 + int((draws >= margin).sum())) / (Bn + 1)
        return max(lo, hi)
    raise ValueError(kind)


def holm(pvals: dict[str, float], alpha: float = ALPHA) -> dict[str, dict]:
    """Holm step-down: adjusted p_(i) = max_{j<=i} min(1, (m-j+1) p_(j)); reject while p_(i) <= alpha/(m-i+1)."""
    m = len(pvals)
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    out, running, still = {}, 0.0, True
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * pvals[k])
        running = max(running, adj)
        still = still and pvals[k] <= alpha / (m - i)
        out[k] = {"p_holm": running, "reject": bool(still), "rank": i + 1, "threshold": alpha / (m - i)}
    return out


def comp_values(comp: Comp, tables: dict, votes: dict, bd: Bundle, metric: str = "acc") -> tuple[np.ndarray, list[str], list[str]]:
    """Per-item paired values for one contrast, with cluster ids and item ids (complete items only)."""
    a = ARM[comp.arm]
    gs, ns = bd.sets[a.dataset], bd.ns[a.dataset]
    tab = tables[comp.arm]
    vals, cls, ids = [], [], []
    items = {it.id: it for it in ns.items}
    if comp.ref.startswith("arm:"):
        ref = ARM[comp.ref[4:]]
        rtab = tables[comp.ref[4:]]
        by_orig = {items_ref.meta["orig_idx"]: items_ref.id for items_ref in bd.ns[ref.dataset].items}
    for iid, rec in tab.items():
        it = items[iid]
        if comp.ref == "control":
            v = rec[f"{metric}_t"] - rec[f"{metric}_c"]
        elif comp.ref == "vote":
            if metric != "acc":
                pv = votes[a.dataset][iid]
                v = rec[f"{metric}_t"] - (_lp(pv, rec["gold"]) if metric == "lp" else _brier(pv, rec["gold"]))
            else:
                v = rec["acc_t"] - _hit(votes[a.dataset][iid], rec["gold"])
        else:
            rid = by_orig.get(it.meta["orig_idx"])
            if rid is None or rid not in rtab:
                continue
            v = rec[f"{metric}_t"] - rtab[rid][f"{metric}_t"]
        if metric == "br":
            v = -v                                  # Brier GAIN: positive = treatment better, like accuracy and log-prob
        vals.append(v)
        cls.append(cluster_of(gs, it, len(ns.opts)))
        ids.append(iid)
    return np.asarray(vals, float), cls, ids


def score_test(t: TestSpec, tables: dict, votes: dict, bd: Bundle, metric: str = "acc", margin: float | None = None,
               seed: int = BOOT_SEED) -> dict:
    margin = t.margin if margin is None else margin
    comps = []
    for j, c in enumerate(t.comps):
        v, cl, _ = comp_values(c, tables, votes, bd, metric)
        d = boot_means(v, cl, seed=seed + 7919 * j + sum(map(ord, t.id)))
        comps.append({"arm": c.arm, "ref": c.ref, "n": len(v), "clusters": len(set(cl)), "est": float(v.mean()) if len(v) else float("nan"),
                      "draws": d})
    if t.pooled:
        est = float(np.mean([c["est"] for c in comps]))
        draws = np.mean([c["draws"] for c in comps], axis=0)
        p = p_value(t.kind, draws, margin)
        parts = [{"est": est, "draws": draws, "p": p}]
    else:
        parts = [{"est": c["est"], "draws": c["draws"], "p": p_value(t.kind, c["draws"], margin)} for c in comps]
        p = max(x["p"] for x in parts)                                     # IUT (a single component: its own p)
        est = comps[0]["est"] if len(comps) == 1 else float("nan")
    lo90, hi90 = (np.quantile(parts[0]["draws"], [0.05, 0.95]) if len(parts) == 1 else (float("nan"), float("nan")))
    lob, hib = (np.quantile(parts[0]["draws"], [ALPHA / len(TESTS), 1 - ALPHA / len(TESTS)]) if len(parts) == 1
                else (float("nan"), float("nan")))
    return {"test": t.id, "hyp": t.hyp, "kind": t.kind, "metric": metric, "margin": margin, "estimate": est,
            "ci90_lo": float(lo90), "ci90_hi": float(hi90), "ci_bonf_lo": float(lob), "ci_bonf_hi": float(hib), "p_raw": float(p),
            "n_items": sum(c["n"] for c in comps), "n_clusters": sum(c["clusters"] for c in comps),
            "components": [{"arm": c["arm"], "ref": c["ref"], "n": c["n"], "estimate": c["est"],
                            "ci90": [float(x) for x in np.quantile(c["draws"], [0.05, 0.95])],
                            "p": float(p_value(t.kind, c["draws"], margin))} for c in comps], "desc": t.desc}


def decide(row: dict, rej: bool) -> str:
    k, m = row["kind"], row["margin"]
    if k == "sup":
        return "confirmed" if rej else "not confirmed"
    if k == "harm":
        return "confirmed (harm)" if rej else "not confirmed"
    if k == "noninf":
        return "non-inferior" if rej else "not shown non-inferior"
    if rej:
        if row["test"] == "T2" and any(abs(c["estimate"]) >= m for c in row["components"]):
            return "not confirmed (a dataset's own estimate lies outside the margin)"
        return "equivalent"
    outside = any(c["ci90"][0] >= m or c["ci90"][1] <= -m for c in row["components"])
    return "not equivalent" if outside else "inconclusive"


def primary_table(tables: dict, votes: dict, bd: Bundle) -> list[dict]:
    rows = [score_test(t, tables, votes, bd) for t in TESTS]
    hm = holm({r["test"]: r["p_raw"] for r in rows})
    for r in rows:
        r.update(hm[r["test"]])
        r["decision"] = decide(r, r["reject"])
    return rows


def hyp_summary(rows: list[dict]) -> dict[str, str]:
    by = defaultdict(list)
    for r in rows:
        by[r["hyp"]].append(r["reject"] and not r["decision"].startswith("not confirmed"))
    return {h: ("confirmed" if all(v) else "partially confirmed" if any(v) else "not confirmed") for h, v in sorted(by.items())}


def secondary_rows(tables: dict, votes: dict, bd: Bundle) -> list[dict]:
    """Pre-registered secondary analyses (no multiplicity correction; reported with 90% cluster-bootstrap intervals)."""
    out = []
    for t in TESTS:
        eq = t.kind in ("tost", "noninf")
        out.append({**score_test(t, tables, votes, bd, metric="lp", margin=LOGP_MARGIN if eq else 0.0),
                    "analysis": "gold log-prob, clip 0.01 (margin 0.03 for equivalence / non-inferiority)"})
        out.append({**score_test(t, tables, votes, bd, metric="br", margin=BRIER_MARGIN if eq else 0.0),
                    "analysis": "Brier gain = control Brier minus treatment Brier (margin 0.013 for equivalence / non-inferiority)"})
    t2 = next(t for t in TESTS if t.id == "T2")
    for c in t2.comps:
        sub = TestSpec("T2_" + ARM[c.arm].dataset, "H2", "tost", (c,), margin=MARGIN, desc=f"per-dataset TOST, {ARM[c.arm].dataset}")
        out.append({**score_test(sub, tables, votes, bd), "analysis": "per-dataset equivalence (H2)"})
    return [{k: v for k, v in r.items() if k != "components"} | {"components": json.dumps(r["components"])} for r in out]


def macro_f1(pred: list[str], gold: list[str]) -> float:
    f = []
    for c in sorted(set(gold)):
        tp = sum(p == c and g == c for p, g in zip(pred, gold)); fp = sum(p == c and g != c for p, g in zip(pred, gold))
        fn = sum(p != c and g == c for p, g in zip(pred, gold))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else float("nan")


def arm_rows(tables: dict, votes: dict, bd: Bundle, costs: dict | None = None) -> list[dict]:
    out = []
    for aid, tab in tables.items():
        a = ARM[aid]
        gs, ns = bd.sets[a.dataset], bd.ns[a.dataset]
        items = {it.id: it for it in ns.items}
        ids = list(tab)
        cl = [cluster_of(gs, items[i], len(ns.opts)) for i in ids]
        r = {"arm": aid, "dataset": a.dataset, "role": a.role, "n": len(ids), "n_planned": a.n}
        for m in ("acc", "lp", "br"):
            c = np.array([tab[i][f"{m}_c"] for i in ids]); t = np.array([tab[i][f"{m}_t"] for i in ids])
            d = boot_means(t - c, cl, draws=4000, seed=BOOT_SEED + 1)
            r.update({f"{m}_c": float(c.mean()), f"{m}_t": float(t.mean()), f"d_{m}": float((t - c).mean()),
                      f"d_{m}_ci90_lo": float(np.quantile(d, 0.05)), f"d_{m}_ci90_hi": float(np.quantile(d, 0.95))})
        gold = [tab[i]["gold"] for i in ids]
        for side in ("c", "t"):
            pred = [max(tab[i]["p_" + side], key=tab[i]["p_" + side].get) for i in ids]
            r["macro_f1_" + side] = macro_f1(pred, gold)
            if len(ns.opts) == 2:
                pos = "toxic" if "toxic" in ns.opts else sorted(ns.opts)[0]
                y = [g == pos for g in gold]
                pp = [p == pos for p in pred]
                tp = sum(a_ and b_ for a_, b_ in zip(pp, y))
                r["recall_pos_" + side] = tp / max(sum(y), 1)
                r["precision_pos_" + side] = tp / max(sum(pp), 1)
        if a.dataset in votes and a.builder == "gk_dense":
            vh = [_hit(votes[a.dataset][i], tab[i]["gold"]) for i in ids]
            r["acc_vote"] = float(np.mean(vh))
            r["macro_f1_vote"] = macro_f1([max(votes[a.dataset][i], key=votes[a.dataset][i].get) for i in ids], gold)
        if costs:
            r.update(costs.get(aid, {}))
        out.append(r)
    return out


def exploratory_rows(tables: dict, votes: dict, bd: Bundle, embedder=None) -> list[dict]:
    """Exploratory, clearly outside the confirmatory family: E1 LEDGAR retrieval gain (reported in gate_arms.csv), E2 bare x vote
    ensemble against the prompt, E3 a shown-set vote under the same top-3 corruption, E4 dense logistic regression on the pool."""
    out = []
    for aid in ("GATE_b77full_gk20_dense_P100", "GATE_clinc_gk20_dense_P80", "GATE_tweetfin_gk20_dense_P100",
                "GATE_cfpb_gk20_dense_P100", "GATE_toxicchat_gk20_dense_P100"):
        if aid not in tables:
            continue
        a, tab = ARM[aid], tables[aid]
        ens_hit, pr_hit = [], []
        for i, rec in tab.items():
            pv, pb = votes[a.dataset][i], rec["p_c"]
            q = {o: (pb.get(o, 0.0) + 1e-3) * pv.get(o, 0.0) for o in pv}
            ens_hit.append(_hit(q, rec["gold"])); pr_hit.append(rec["acc_t"])
        out.append({"analysis": "E2 bare x vote ensemble", "arm": aid, "n": len(ens_hit), "acc_prompt": float(np.mean(pr_hit)),
                    "acc_bare_x_vote": float(np.mean(ens_hit)), "prompt_minus_ensemble": float(np.mean(pr_hit) - np.mean(ens_hit))})
    for aid in ("GATE_b77full_top3", "GATE_tweetfin_top3"):
        if aid not in tables:
            continue
        a = ARM[aid]
        ns = bd.ns[a.dataset]
        from .r8_mechanism import corrupt_labels, pick_top, shown_indices
        labels, texts, mat = ns.pool(P)
        dc, dt = [], []
        for it in ns.items[:a.n]:
            if it.id not in tables[aid]:
                continue
            shown = shown_indices(ns, it, ns.pool(P), M)
            true = [labels[i] for i in shown]
            new = corrupt_labels(ns, it, ns.pool(P), shown, pick_top(3)(ns, it, len(shown)), "uniform", P)
            sims = ns.query_sims(mat, it.request.state)
            for lab, acc in ((true, dc), (new, dt)):
                sc = defaultdict(float)
                for i, l in zip(shown, lab):
                    sc[l] += max(float(sims[i]), 0.0)
                acc.append(float(bool(sc) and max(sc, key=sc.get) == it.gold))
        out.append({"analysis": "E3 shown-set vote under top-3 corruption", "arm": aid, "n": len(dc),
                    "vote_acc_clean": float(np.mean(dc)), "vote_acc_corrupt": float(np.mean(dt)),
                    "vote_drop": float(np.mean(dt) - np.mean(dc)), "jev_drop": float(np.mean([r["acc_t"] - r["acc_c"] for r in tables[aid].values()]))})
    try:
        from .prodtransfer import lr_baseline
        for k, nd in bd.nsd.items():
            for r in lr_baseline(nd):
                if r["pool_per_class"] == P:
                    out.append({"analysis": "E4 dense logistic regression on the same pool", "dataset": k, **r})
    except Exception as e:  # noqa: BLE001
        out.append({"analysis": "E4 dense logistic regression", "error": f"{type(e).__name__}: {e}"})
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


def write_results(bd: Bundle, tables: dict, votes: dict, out_dir: Path = RESULTS, costs: dict | None = None, log=print) -> dict:
    prim = primary_table(tables, votes, bd)
    hs = hyp_summary(prim)
    write_csv(out_dir / "gate_primary.csv", [{k: v for k, v in r.items() if k != "components"} | {"components": json.dumps(r["components"])}
                                           for r in prim])
    write_csv(out_dir / "gate_secondary.csv", secondary_rows(tables, votes, bd))
    write_csv(out_dir / "gate_arms.csv", arm_rows(tables, votes, bd, costs))
    write_csv(out_dir / "gate_exploratory.csv", exploratory_rows(tables, votes, bd))
    items = []
    for aid, tab in tables.items():
        a = ARM[aid]
        its = {it.id: it for it in bd.ns[a.dataset].items}
        for iid, rec in tab.items():
            row = {"arm": aid, "dataset": a.dataset, "item": iid, "orig_idx": its[iid].meta["orig_idx"],
                   "cluster": cluster_of(bd.sets[a.dataset], its[iid], len(bd.ns[a.dataset].opts)), "gold": rec["gold"],
                   "n_para": rec["n_para"], "acc_c": rec["acc_c"], "acc_t": rec["acc_t"], "lp_c": rec["lp_c"], "lp_t": rec["lp_t"],
                   "br_c": rec["br_c"], "br_t": rec["br_t"], "pred_c": max(rec["p_c"], key=rec["p_c"].get),
                   "pred_t": max(rec["p_t"], key=rec["p_t"].get)}
            if a.dataset in votes and iid in votes[a.dataset]:
                pv = votes[a.dataset][iid]
                row["pred_vote"] = max(pv, key=pv.get)
            items.append(row)
    write_csv(out_dir / "gate_items.csv", items)
    lines = ["| Test | H | Kind | Estimate (acc. points) | 90% CI | p raw | p Holm | Decision |", "|---|---|---|---|---|---|---|---|"]
    for r in prim:
        ci = (f"[{100 * r['ci90_lo']:+.1f}, {100 * r['ci90_hi']:+.1f}]" if not math.isnan(r["ci90_lo"]) else
              "; ".join(f"{c['arm'].replace('GATE_', '')} [{100 * c['ci90'][0]:+.1f}, {100 * c['ci90'][1]:+.1f}]" for c in r["components"]))
        est = f"{100 * r['estimate']:+.1f}" if not math.isnan(r["estimate"]) else "IUT"
        lines.append(f"| {r['test']} {r['desc']} | {r['hyp']} | {r['kind']} | {est} | {ci} | {r['p_raw']:.2g} | {r['p_holm']:.2g} | {r['decision']} |")
    lines.append("")
    lines += [f"* {h}: {s}" for h, s in hs.items()]
    (out_dir / "gate_primary.md").write_text("# Gate primary results (pre-registered rule)\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    for l in lines:
        log(l)
    return {"primary": prim, "hypotheses": hs}


# ============================================================================================ freeze checks

def frozen_items_ok(bd: Bundle) -> list[str]:
    """Compare each dataset's label-free candidate digest with registry/freeze/gate_items.json."""
    if not ITEMS_JSON.exists():
        return [f"{ITEMS_JSON.relative_to(ROOT).as_posix()} is missing (run --dry --write-items before freezing)"]
    frozen = json.loads(ITEMS_JSON.read_text(encoding="utf-8"))["datasets"]
    probs = []
    for k, gs in bd.sets.items():
        f = frozen.get(k)
        if f is None:
            probs.append(f"{k}: not in the frozen item list")
        elif f["candidates_digest"] != gs.info["candidates_digest"]:
            probs.append(f"{k}: confirmatory candidates differ from the frozen digest")
    return probs


def require_frozen(manifest: str | None = None) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest as FM
    finally:
        sys.path.pop(0)
    ok, probs, man = FM.verify(manifest or None)
    if not ok:
        raise SystemExit("REFUSED: freeze manifest does not verify:\n  " + "\n  ".join(probs[:30]))
    return man


def write_items_json(bd: Bundle) -> Path:
    data = {"schema": 1, "note": "label-free digests of the confirmatory candidates (after pool-twin removal, before any "
                                 "label-defined filter); written with sealed labels by stages/gate.py --dry --write-items",
            "seed": G.SEED, "cos": G.COS, "datasets": {k: {kk: v for kk, v in gs.info.items() if kk != "label_filtered"}
                                                        for k, gs in bd.sets.items()}}
    ITEMS_JSON.parent.mkdir(parents=True, exist_ok=True)
    ITEMS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return ITEMS_JSON


# ============================================================================================ runs

def print_estimate(est: dict, log=print) -> None:
    log(f"{'arm':<40}{'items':>6}{'requests':>9}{'unique':>8}{'shared':>7}{'cached':>7}{'new':>7}{'formula tok':>12}"
        f"{'formula $':>10}{'calib':>6}{'est $':>8}")
    for r in est["arms"]:
        flag = "" if r["n_items"] == r["n_planned"] else f"  (planned {r['n_planned']})"
        log(f"{r['arm']:<40}{r['n_items']:>6}{r['requests']:>9}{r['unique']:>8}{r['shared_with_earlier']:>7}{r['cached']:>7}{r['new']:>7}"
            f"{r['est_tokens']:>12,}{r['est_usd_formula']:>10.3f}{r['calib']:>6.2f}{r['est_usd']:>8.3f}{flag}")
    by = defaultdict(float)
    for r in est["arms"]:
        by[r["dataset"]] += r["est_usd"]
    log("per dataset: " + ", ".join(f"{k} ${v:.3f}" for k, v in by.items()))
    log("per hypothesis (shared arms split equally): " + ", ".join(f"{k} ${v:.3f}" for k, v in sorted(hyp_costs(est).items())))
    log(f"TOTAL: {est['total_new']:,} new requests; formula ${est['total_usd_formula']:.3f}; calibrated to dev billing "
        f"{est['total_tokens']:,} input tokens = ${est['total_usd']:.3f} at ${models()[ALIAS].price_in}/M "
        f"(no API call, cache read-only)")


async def _run_live(bd: Bundle, cap: float, log=print) -> dict:
    from ..cache import Cache
    from ..screen import run_technique
    cache = Cache(data_dir() / "cache.sqlite")
    res = await asyncio.gather(*(run_technique(t, {}, bd.ns[ARM[aid].dataset].items, cache, alias=ALIAS, cap=cap)
                                 for aid, t in bd.techs.items()), return_exceptions=True)
    rows, costs = {}, {}
    for (aid, _t), r in zip(bd.techs.items(), res):
        if isinstance(r, Exception):
            log(f"{aid:<40} ERROR {type(r).__name__}: {str(r)[:200]}")
            continue
        rows[aid] = r[0]
        costs[aid] = {"cost_usd": round(r[1], 4), "tok_c": float(np.mean([x["tokc"] for x in r[0]])),
                      "tok_t": float(np.mean([x["tokt"] for x in r[0]]))}
    cache.flush()
    log(f"spent so far ${cache.total_spend():.3f}")
    cache.close()
    return {"rows": rows, "costs": costs}


def rows_from_cache(bd: Bundle, cache) -> dict:
    """Rebuild run_technique's rows from the cache only (no backend): every request must be a hit."""
    spec = models()[ALIAS]
    out, costs = {}, {}
    for aid, t in bd.techs.items():
        _tasks, rows = build_tasks(t, {}, bd.ns[ARM[aid].dataset].items)
        ok = []
        for r in rows:
            recs = {}
            for side in ("c", "t"):
                arm = r[side]
                got = [cache.get(cache_key(spec.model_id, rq, arm.rep)) for rq in arm.reqs]
                if any(x is None for x in got):
                    break
                recs["p" + side] = arm.combine([x.probs for x in got])
                recs["tok" + side] = sum(x.input_tokens for x in got)
            else:
                ok.append({**{k: v for k, v in r.items() if k not in ("c", "t")}, **recs})
        out[aid] = ok
        costs[aid] = {"rows_complete": len(ok), "rows_planned": len(rows)}
    return {"rows": out, "costs": costs}


def completeness(bd: Bundle, rows: dict) -> list[str]:
    """Pre-registered validity rule: every primary arm needs complete responses (both paraphrases, both sides) for >= 98% of
    its planned items."""
    probs = []
    for aid, t in bd.techs.items():
        n = min(t.n, len(bd.ns[ARM[aid].dataset].items))
        tab = item_table(rows.get(aid, []))
        full = sum(1 for v in tab.values() if v["n_para"] == PARAS)
        if ARM[aid].role == "primary" and full < 0.98 * n:
            probs.append(f"{aid}: {full}/{n} complete items (< 98%)")
    return probs


def analyse(bd: Bundle, rows: dict, costs: dict, out_dir: Path = RESULTS, log=print) -> dict:
    tables = {aid: {k: v for k, v in item_table(r).items() if v["n_para"] == PARAS} for aid, r in rows.items()}
    votes = {}
    for k, nd in bd.nsd.items():
        n = max(a.n for a in ARMS if a.dataset == k and a.builder == "gk_dense")
        votes[k] = votes_for(nd, bd.sets[k], n)
    probs = completeness(bd, rows)
    for p_ in probs:
        log("VALIDITY: " + p_)
    res = write_results(bd, tables, votes, out_dir, costs, log)
    res["validity_problems"] = probs
    (out_dir / "gate_run_meta.json").write_text(json.dumps({"validity_problems": probs, "hypotheses": res["hypotheses"],
                                                           "datasets": {k: gs.info for k, gs in bd.sets.items()}},
                                                          indent=1, default=str) + "\n", encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry", action="store_true", help="sealed labels; estimate cost with the project's token formula; no API call")
    ap.add_argument("--live", action="store_true", help="PAID: verify the freeze, unseal, send the uncached requests, score")
    ap.add_argument("--analyze", action="store_true", help="verify the freeze, unseal, score from the cache only (no backend)")
    ap.add_argument("--write-items", action="store_true", help="with --dry: write registry/freeze/gate_items.json (label-free)")
    ap.add_argument("--datasets", default="", help="--dry only: comma list of Gate datasets (default: all)")
    ap.add_argument("--manifest", default="", help="freeze manifest to verify (default: the latest registry/freeze/manifest_*.json)")
    ap.add_argument("--max-usd", type=float, default=8.0, help="--live refuses when the estimate exceeds this")
    ap.add_argument("--cap", type=float, default=1.5, help="per-arm USD cap passed to the runner")
    ap.add_argument("--out-dir", default="", help="results directory (default experiments/results)")
    a = ap.parse_args(argv)
    modes = sum(map(bool, (a.dry, a.live, a.analyze)))
    if modes > 1:
        ap.error("choose one of --dry, --live, --analyze")
    if modes == 0:
        a.dry = True
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    if a.dry:
        keys = [x.strip() for x in a.datasets.split(",") if x.strip()] or datasets_needed()
        if a.write_items and keys != datasets_needed():
            ap.error("--write-items needs every Gate dataset (omit --datasets)")
        bd = assemble(keys)
        if a.write_items:
            print(f"wrote {write_items_json(bd).relative_to(ROOT).as_posix()}")
        cache = ROCache(data_dir() / "cache.sqlite")
        est = estimate(bd, cache)
        cache.close()
        print_estimate(est)
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import freeze_manifest as FM
            ok, probs, man = FM.verify(a.manifest or None)
        finally:
            sys.path.pop(0)
        print(f"freeze manifest: {'OK ' + man.get('_path', '') if ok else 'NOT VERIFIED (' + (probs[0] if probs else '?') + ')'}"
              " -- --live will refuse unless it verifies")
        return 0
    if a.datasets:
        ap.error("--datasets is only for --dry: the confirmatory run is the whole pre-registered family")
    man = require_frozen(a.manifest or None)
    print(f"freeze manifest verified: {man['_path']} (aggregate {man['aggregate_sha256']})")
    if a.live:
        load_env()
    bd = assemble(datasets_needed(), unseal=True, manifest_ok=True)
    bad = frozen_items_ok(bd)
    if bad:
        raise SystemExit("REFUSED: confirmatory items differ from the frozen list:\n  " + "\n  ".join(bad))
    if a.analyze:
        cache = ROCache(data_dir() / "cache.sqlite")
        got = rows_from_cache(bd, cache)
        cache.close()
        analyse(bd, got["rows"], got["costs"], out_dir)
        return 0
    cache = ROCache(data_dir() / "cache.sqlite")
    est = estimate(bd, cache)
    cache.close()
    print_estimate(est)
    if est["total_usd"] > a.max_usd:
        raise SystemExit(f"REFUSED: estimate ${est['total_usd']:.2f} exceeds --max-usd {a.max_usd}")
    got = asyncio.run(_run_live(bd, a.cap))
    analyse(bd, got["rows"], got["costs"], out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
