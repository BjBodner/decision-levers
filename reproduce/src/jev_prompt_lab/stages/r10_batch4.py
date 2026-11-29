"""Round 10, paid batch 4: six small EXPLORATORY, POST-CONFIRMATORY experiments on the Gate test items (<= ~$2.5).

Every arm runs on the confirmatory (Gate) items of datasets/gate.py, with the Gate's namespaces (gate.gate_ns: dev pool,
option order, paraphrases, vectorizer), so every control that the Gate already sent is byte-identical and a cache hit.
Nothing here belongs to the pre-registered family; results go to experiments/results/r10_batch4_<sub>.csv. Labels are
unsealed only when no FROZEN file has changed or gone missing (scripts/freeze_manifest.py --verify; files merely added
outside the frozen set do not block), and --live refuses unless experiments/results/gate_primary.csv exists.

b1  R2-3 random-rank relabel control. T4 relabelled the 3 NEAREST shown neighbours (ranks 0-2 of the shown list);
    here 3 shown neighbours at RANDOM ranks get a wrong label, with T4's exact wrong-label rule. Banking77-all (400) and
    tweets (600), the T4 items. H: harm(random) < 0.5 x harm(top-3).
b2  R2-7 what stated shares add. tweets (1,800) and CFPB (1,400), the T5 items: true shares vs no shares, true vs
    uniform shares (+ uniform vs bare), with T5 (true vs shuffled) as the cached reference. Offline and free: the bare
    vector re-weighted by the same shares (p x share) and contextual calibration (p x share / mean bare vector).
b3  R2-2 definitions not taken from the source. (a) MetaTool (1,000): definitions paraphrased away from
    big_tool_des.json (registry_post/datasets/metatool_paraphrased_defs.json), readable names and cryptic ids
    (T7a / T7b analogues). (b) Banking77-all (1,000): cryptic ids + blind one-line definitions vs readable names +
    the same definitions (registry_post/datasets/b77full_blind_defs.json), non-inferiority at -2 points.
b4  R3-10 labels-only shortlist at scale. Options cut to the labels of the 5 nearest DENSE neighbours, no example text,
    vs dense kNN-20 (Gate H2 arms, cached) and vs bare; Banking77-all (2,975) and CLINC150 (4,443). A one-label
    shortlist sends nothing (p = 1, 0 tokens).
b5  R3-9 related multi-question packing. 200 CFPB items: product (the Gate question), main issue (top-20 issues of the
    DEV rows + 'Something else') and a binary 'says money was lost', packed in ONE request vs three separate calls;
    a second packed arm reverses the order. The backend parser reads only question "q" (backends/base.py), so packed
    requests go through MultiTypeSafe below, which parses every answer into keys '<question>::<option>'.
b6  R1-5 reduced, phrasing levers as a random factor. 5 personas and 5 politeness prefixes
    (registry_post/datasets/phrasing_levers_r10.json) x tweets and CFPB x 300 items x 2 paraphrases; analysis with
    stimulus as a random factor (two-way bootstrap over stimuli and item clusters, ANOVA variance component).
    H: each lever equivalent to bare within +-2 points.

    python -m jev_prompt_lab.stages.r10_batch4 all --dry                 # cost table, no API call, cache read-only
    python -m jev_prompt_lab.stages.r10_batch4 b1 --live --max-usd 0.15  # PAID
    python -m jev_prompt_lab.stages.r10_batch4 b5 --mock --items 5       # free smoke test (set JPL_DATA_DIR to scratch)
    python -m jev_prompt_lab.stages.r10_batch4 b1 --analyze              # re-score from the cache only (no backend)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..backends.base import BackendError, parse_decision_response, timed
from ..backends.mock import MockBackend
from ..backends.typesafe import URL as TS_URL, TypeSafeBackend
from ..budget import BudgetGuard, cost_usd, estimate_tokens
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..runner import Task, run_tasks
from ..screen import STAGE, Arm, Technique, _logp, build_tasks, rename_arm, seed_of, single, summarize
from ..transforms import permute_options
from ..types import Record, Request, now
from . import gate as GS
from .r8_mechanism import MultiRequest, qd

ALIAS = "jev-1.13"              # the Gate's model: every cached control is a jev-1.13.0 response (see notes)
RESULTS = ROOT / "experiments" / "results"
POST = ROOT / "registry_post" / "datasets"
MT_PARA = POST / "metatool_paraphrased_defs.json"
B77_DEFS = POST / "b77full_blind_defs.json"
LEVERS = POST / "phrasing_levers_r10.json"
COMP = ROOT / "registry" / "datasets" / "option_components.json"
SUBS = ("b1", "b2", "b3", "b4", "b5", "b6")
NEEDS = {"b1": ("b77full", "tweetfin"), "b2": ("tweetfin", "cfpb"), "b3": ("metatool", "metatool_c", "b77full"),
         "b4": ("b77full", "clinc"), "b5": ("cfpb",), "b6": ("tweetfin", "cfpb")}
# items per dataset: the Gate's own n where the task says "the T4 / T5 items"; None = every Gate item
DEFAULT_N = {"b1": {"b77full": 400, "tweetfin": 600}, "b2": {"tweetfin": 1800, "cfpb": 1400},
             "b3": {"metatool": 1000, "metatool_c": 1000, "b77full": 1000}, "b4": {"b77full": None, "clinc": None},
             "b5": {"cfpb": 200}, "b6": {"tweetfin": 300, "cfpb": 300}}
DEFAULT_MAX_USD = {"b1": 0.15, "b2": 0.30, "b3": 0.90, "b4": 0.35, "b5": 0.08, "b6": 0.55}
MARGIN = GS.MARGIN              # 2 accuracy points
B = 20000
B_SMALL = 4000


# ============================================================================================ data (Gate items)

_SETS: dict = {}
_NST: dict = {}
_NSD: dict = {}


def unseal_status(manifest: str | None = None) -> tuple[bool, list[str]]:
    """(ok, problems). ok when no FROZEN file changed or went missing; 'added:' problems (new files outside the frozen
    set) are reported but do not block, because this stage is post-confirmatory and reads labels only for analysis."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest as FM
        ok, probs, _man = FM.verify(manifest or None)
    finally:
        sys.path.pop(0)
    bad = [p for p in probs if not p.startswith("added: ")]
    return (ok or not bad), probs


def gate_set(key: str, unseal: bool):
    if key not in _SETS:
        gs = GS.G.build(key, unseal=unseal, manifest_ok=unseal)
        _SETS[key] = gs
        i = gs.info
        print(f"[{key}] {i['src']}: {i['items']} items ({i['removed_twins']} pool twins removed"
              + (f", {i['label_filtered']} outside the option set" if unseal and i.get("label_filtered") else "")
              + (", labels SEALED" if gs.sealed else "") + ")", flush=True)
    return _SETS[key]


def ns_tf(key: str, unseal: bool):
    if key not in _NST:
        _NST[key] = GS.gate_ns(gate_set(key, unseal), "tfidf")
    return _NST[key]


def ns_dense(key: str, unseal: bool):
    if key not in _NSD:
        from .r8_retrieval import default_embedder
        gs = gate_set(key, unseal)
        emb = default_embedder()
        emb.embed([t for o in gs.dev["opts"] for t in gs.dev["pool"][o]] + [it.request.state for it in gs.items])
        _NSD[key] = GS.gate_ns(gs, "dense", emb)
    return _NSD[key]


@dataclass
class E:
    key: str                    # Gate dataset key (b77full, clinc, tweetfin, cfpb, metatool, metatool_c)
    ns: object
    tech: Technique
    family: str
    ref: bool = False           # a cached Gate arm re-read as a reference (no new request expected)
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def tech(tid: str, key: str, make, desc: str, n: int, paras: int = 2) -> Technique:
    return Technique(tid, key, make, desc, paras=paras, n=n)


def n_for(sub: str, key: str, args, ns) -> int:
    n = args.items or DEFAULT_N[sub][key]
    return min(n, len(ns.items)) if n else len(ns.items)


def gate_ref(arm_id: str, ns_t, ns_d=None, n: int | None = None) -> Technique:
    """A Gate arm rebuilt by stages/gate.build_arm (byte-identical requests), optionally on fewer items."""
    t = GS.build_arm(GS.ARM[arm_id], ns_t, ns_d)
    if n is not None:
        t.n = n
    return t


# ============================================================================================ b1 random-rank relabel

T4_RULE = ("T4 (stages/gate.py build_arm 'top3' = r8_mechanism.corrupted_arm(ns, pick_top(3), 'uniform', P=100, m=20)): "
           "shown set = TF-IDF top-20 of the P=100/class pool, at most 3 per label (10 for binary), rank order; the labels "
           "of shown ranks 0, 1, 2 are replaced by wrong_label(ns, item, pool_idx, true, 'uniform') = a class != the "
           "neighbour's true label drawn uniformly by random.Random(f'r8wl/{ns.name}/{item.id}/{pool_idx}') (it can be "
           "the item's gold class); control = the same shown examples with clean labels (= Gate gk20 TF-IDF treatment).")


def b1_entries(args, unseal: bool) -> list[E]:
    from . import r8_mechanism as RM
    out = []
    for key in NEEDS["b1"]:
        ns = ns_tf(key, unseal)
        n = n_for("b1", key, args, ns)
        mt, mr = {}, {}
        top = RM.corrupted_arm(ns, RM.pick_top(3), "uniform", P=RM.P100, m=RM.M, meta=mt)          # == T4 (cached)
        rnd = RM.corrupted_arm(ns, RM.pick_random(3), "uniform", P=RM.P100, m=RM.M, meta=mr)       # new treatment
        out.append(E(key, ns, tech(f"R10_{key}_top3_T4", key, top, f"{key}: T4 re-read (clean -> top-3 relabelled)", n),
                     "top3", ref=True, meta=mt))
        out.append(E(key, ns, tech(f"R10_{key}_rand3", key, rnd, f"{key}: clean -> 3 RANDOM-rank shown labels wrong (T4 rule)", n),
                     "rand3", meta=mr))
    return out


def ratio_test(tables: dict, ents: list[E], key: str, metric: str = "acc") -> dict:
    """v_i = d_rand,i - 0.5 d_top,i on common items; H1: mean v > 0 (random harm less than half the top-3 harm).
    Gate cluster rule (gold class for >= 50 options, near-duplicate group otherwise), cluster bootstrap."""
    top = next(e for e in ents if e.key == key and e.family == "top3")
    rnd = next(e for e in ents if e.key == key and e.family == "rand3")
    tt, tr = tables[top.tech.id], tables[rnd.tech.id]
    gs = _SETS[key]
    items = {it.id: it for it in top.ns.items}
    ids = sorted(set(tt) & set(tr))
    dt = np.array([tt[i][f"{metric}_t"] - tt[i][f"{metric}_c"] for i in ids])
    dr = np.array([tr[i][f"{metric}_t"] - tr[i][f"{metric}_c"] for i in ids])
    cl = [GS.cluster_of(gs, items[i], len(top.ns.opts)) for i in ids]
    v = dr - 0.5 * dt
    bv = GS.boot_means(v, cl, draws=B, seed=GS.BOOT_SEED + 101)
    bt = GS.boot_means(dt, cl, draws=B, seed=GS.BOOT_SEED + 101)      # same seed + clusters -> same resamples
    br = GS.boot_means(dr, cl, draws=B, seed=GS.BOOT_SEED + 101)
    ratio = br / np.where(np.abs(bt) < 1e-12, np.nan, bt)
    return {"sub": "b1", "dataset": key, "metric": metric, "n": len(ids), "clusters": len(set(cl)),
            "d_top3": float(dt.mean()), "d_rand3": float(dr.mean()), "v_mean": float(v.mean()),
            "v_ci90_lo": float(np.quantile(bv, 0.05)), "v_ci90_hi": float(np.quantile(bv, 0.95)),
            "p_one_sided": (1 + int((bv <= 0).sum())) / (B + 1),
            "ratio_rand_over_top": float(dr.mean() / dt.mean()) if abs(dt.mean()) > 1e-12 else float("nan"),
            "ratio_ci90_lo": float(np.nanquantile(ratio, 0.05)), "ratio_ci90_hi": float(np.nanquantile(ratio, 0.95)),
            "hypothesis": "harm(random 3) < 0.5 x harm(top 3): v = d_rand - 0.5 d_top > 0",
            "supported": bool(np.quantile(bv, 0.05) > 0)}


# ============================================================================================ b2 stated shares

def b2_entries(args, unseal: bool) -> list[E]:
    from . import r8_retrieval as RR
    out = []
    for key in NEEDS["b2"]:
        ns = ns_tf(key, unseal)
        n = n_for("b2", key, args, ns)
        nm = ns.name
        ents = {e.tech.id: e for e in RR.priors_entries(ns.d)}
        mk = lambda tid: ents[f"{nm}_prior_{tid}"].tech.make
        salt = ns.d.get("salt") or RR.SALT_OF[nm]
        from ..datasets import prod
        shares = dict(prod.PRIORS[salt])
        p = {"shares": shares, "sentence_true": ents[f"{nm}_prior_true_all"].extra.get("sentence", ""),
             "sentence_uniform": ents[f"{nm}_prior_uniform"].extra.get("sentence", "")}
        out += [E(key, ns, tech(f"R10_{key}_T5_true_vs_shuffled", key, mk("true_all_vs_shuffled"), f"{key}: T5 re-read", n),
                  "t5", ref=True, params=p),
                E(key, ns, tech(f"R10_{key}_prior_true_vs_bare", key, mk("true_all"), f"{key}: bare -> true shares stated", n),
                  "true_vs_bare", params=p),
                E(key, ns, tech(f"R10_{key}_prior_uniform_vs_bare", key, mk("uniform"), f"{key}: bare -> uniform shares stated", n),
                  "uniform_vs_bare", params=p),
                E(key, ns, tech(f"R10_{key}_prior_true_vs_uniform", key, RR.paired(mk("uniform"), mk("true_all")),
                                f"{key}: uniform shares -> true shares", n), "true_vs_uniform", params=p)]
    return out


def _norm(p: dict) -> dict:
    z = sum(p.values())
    return {k: v / z for k, v in p.items()} if z > 0 else {k: 1.0 / len(p) for k in p}


def offline_calibration(rows: list[dict], shares: dict) -> dict[str, list[dict]]:
    """Offline re-weightings of the BARE vector (pc of the true_vs_bare arm), per paraphrase:
    mult: p(c) x share(c);   ccal: p(c) x share(c) / pbar(c), pbar = mean bare vector over the arm's items for that
    paraphrase (label-free, transductive: the contextual-calibration bias estimate without a content-free probe)."""
    by_para: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_para[r["para"]].append(r)
    out = {"mult": [], "ccal": []}
    for para, rs in by_para.items():
        opts = list(rs[0]["pc"])
        pbar = {o: max(float(np.mean([r["pc"].get(o, 0.0) for r in rs])), 1e-4) for o in opts}
        for r in rs:
            m = _norm({o: r["pc"].get(o, 0.0) * shares.get(o, 0.0) for o in opts})
            c = _norm({o: r["pc"].get(o, 0.0) * shares.get(o, 0.0) / pbar[o] for o in opts})
            out["mult"].append({**r, "pt": m})
            out["ccal"].append({**r, "pt": c})
    return out


def paired_rows_test(tag: str, key: str, tab_a: dict, tab_b: dict, side_a: str, side_b: str, metric: str = "acc",
                     margin: float | None = None, seed: int = 0) -> dict:
    """Mean of (b - a) per item (paraphrase-averaged), Gate cluster bootstrap 90% CI; optional equivalence margin."""
    gs = _SETS[key]
    ns = _NST[key]
    items = {it.id: it for it in ns.items}
    ids = sorted(set(tab_a) & set(tab_b))
    v = np.array([tab_b[i][f"{metric}_{side_b}"] - tab_a[i][f"{metric}_{side_a}"] for i in ids])
    if metric == "br":
        v = -v
    cl = [GS.cluster_of(gs, items[i], len(ns.opts)) for i in ids]
    d = GS.boot_means(v, cl, draws=B_SMALL, seed=GS.BOOT_SEED + seed)
    lo, hi = np.quantile(d, [0.05, 0.95])
    row = {"comparison": tag, "dataset": key, "metric": metric, "n": len(ids), "estimate": float(v.mean()),
           "ci90_lo": float(lo), "ci90_hi": float(hi), "p_sup": (1 + int((d <= 0).sum())) / (len(d) + 1)}
    if margin is not None:
        row.update({"margin": margin, "equivalent": bool(lo > -margin and hi < margin),
                    "noninferior": bool(lo > -margin)})
    return row


# ============================================================================================ b3 definitions

_STOP = set("a an the and or of to for in on at by with from as is are be it its this that these those you your their "
            "them they we our all any such more other into via than then also can will which who what where when how "
            "about out up so not no".split())


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ers", "er", "ies", "ied", "es", "ed", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_tokens(t: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", str(t).lower()) if w not in _STOP and len(w) > 2}


def overlap(orig: str, para: str) -> dict:
    a, b = content_tokens(orig), content_tokens(para)
    inter = a & b
    return {"jaccard": len(inter) / max(len(a | b), 1), "orig_recall": len(inter) / max(len(a), 1),
            "shared": sorted(inter)}


def load_mt_para() -> dict[str, str]:
    return json.load(open(MT_PARA, encoding="utf-8"))["definitions"]


def load_b77_defs(opts: list[str]) -> dict[str, str]:
    d = json.load(open(B77_DEFS, encoding="utf-8"))
    defs = d["definitions"]
    missing = [o for o in opts if o not in defs]
    extra = [o for o in defs if o not in set(opts)]
    if missing or extra:
        raise ValueError(f"b77full_blind_defs.json: missing {missing}, unknown {extra}")
    from .components import desc_string
    n88 = json.load(open(COMP, encoding="utf-8"))["b77_20"]
    bad = [o for o in d["source"]["n88_what"] if defs[o] != desc_string(n88[o], ("what",))]
    if bad:
        raise ValueError(f"b77full_blind_defs.json: n88 'what' copies differ from option_components.json for {bad}")
    return {o: defs[o] for o in opts}


def defs_make(ns, defs: dict[str, str]):
    """bare -> bare with criteria descriptions = defs (keys = the namespace's option names)."""
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(replace(b, criteria={o: defs.get(o) or d for o, d in b.criteria.items()}))
    return make


def ids_defs_arm(ns, defs: dict[str, str], item, para) -> Arm:
    """Cryptic ids (r8_mechanism.class_ids: option_NN, a fixed random bijection) with the readable name's definition;
    probabilities mapped back to the TRUE class."""
    from .r8_mechanism import class_ids
    b = ns.base(item, para)
    nm = class_ids(ns)
    return rename_arm(replace(b, criteria={nm[c]: defs[c] for c in b.criteria}), {v: k for k, v in nm.items()})


def b3_entries(args, unseal: bool) -> list[E]:
    out = []
    para = load_mt_para()
    # (a) MetaTool, readable names and cryptic ids
    nm_ = ns_tf("metatool", unseal)
    nc = ns_tf("metatool_c", unseal)
    ren = nc.d["rename"]                                           # readable -> tool_NN
    miss = [o for o in nm_.opts if o not in para]
    if miss:
        raise ValueError(f"metatool_paraphrased_defs.json lacks {miss}")
    para_c = {ren[t]: para[t] for t in para if t in ren}
    orig = nm_.d["definitions"]
    ov = {t: overlap(orig[t], para[t]) for t in nm_.opts}
    pinfo = {"overlap_jaccard_mean": float(np.mean([v["jaccard"] for v in ov.values()])),
             "overlap_orig_recall_mean": float(np.mean([v["orig_recall"] for v in ov.values()])), "_overlap": ov}
    n_r = n_for("b3", "metatool", args, nm_)
    n_c = n_for("b3", "metatool_c", args, nc)
    out += [E("metatool", nm_, gate_ref("GATE_metatool_defs", nm_, n=n_r), "mt_orig_vs_bare", ref=True, params=pinfo),
            E("metatool", nm_, tech("R10_metatool_para_vs_bare", "metatool", defs_make(nm_, para),
                                    "metatool: readable names -> + paraphrased definitions", n_r), "mt_para_vs_bare", params=pinfo),
            E("metatool", nm_, tech("R10_metatool_para_vs_orig", "metatool",
                                    lambda c, it, p: (defs_make(nm_, orig)(c, it, p)[1], defs_make(nm_, para)(c, it, p)[1]),
                                    "metatool: original definitions -> paraphrased definitions", n_r), "mt_para_vs_orig",
              params=pinfo),
            E("metatool_c", nc, gate_ref("GATE_metatool_c_defs", nc, n=n_c), "mtc_orig_vs_bare", ref=True),
            E("metatool_c", nc, tech("R10_metatool_c_para_vs_bare", "metatool_c", defs_make(nc, para_c),
                                     "metatool_c: cryptic ids -> + paraphrased definitions", n_c), "mtc_para_vs_bare")]
    # (b) Banking77-all: cryptic ids + defs vs names + defs
    nb = ns_tf("b77full", unseal)
    defs = load_b77_defs(list(nb.opts))
    from .r9_batch3 import def_mentions
    n_b = n_for("b3", "b77full", args, nb)
    names_defs = defs_make(nb, defs)
    binfo = {"defs_name_mentions": def_mentions(defs, list(nb.opts))}
    out += [E("b77full", nb, tech("R10_b77full_defs_vs_bare", "b77full", names_defs,
                                  "b77full: readable names -> + blind one-line definitions", n_b), "b77_defs_vs_bare", params=binfo),
            E("b77full", nb, tech("R10_b77full_idsdefs_vs_namesdefs", "b77full",
                                  lambda c, it, p: (names_defs(c, it, p)[1], ids_defs_arm(nb, defs, it, p)),
                                  "b77full: names + definitions -> cryptic ids + the same definitions", n_b),
              "b77_ids_vs_names", params=binfo)]
    return out


def cross_noninf(tables: dict, tid_c: str, tid_r: str, key_c: str, key_r: str, margin: float = MARGIN) -> dict:
    """T7b-style contrast: cryptic treatment minus readable treatment, items paired by orig_idx, non-inferiority."""
    gs = _SETS[key_c]
    ic = {it.id: it for it in _NST[key_c].items}
    by_orig = {it.meta["orig_idx"]: it.id for it in _NST[key_r].items}
    tc, tr = tables[tid_c], tables[tid_r]
    vals, cls = [], []
    for iid, rec in tc.items():
        rid = by_orig.get(ic[iid].meta["orig_idx"])
        if rid is None or rid not in tr:
            continue
        vals.append(rec["acc_t"] - tr[rid]["acc_t"])
        cls.append(GS.cluster_of(gs, ic[iid], len(_NST[key_c].opts)))
    v = np.asarray(vals)
    d = GS.boot_means(v, cls, draws=B, seed=GS.BOOT_SEED + 303)
    lo, hi = np.quantile(d, [0.05, 0.95])
    return {"comparison": f"{tid_c} minus {tid_r} (treatments, paired by orig_idx)", "dataset": key_c, "metric": "acc",
            "n": len(v), "estimate": float(v.mean()), "ci90_lo": float(lo), "ci90_hi": float(hi), "margin": margin,
            "p_noninf": (1 + int((d <= -margin).sum())) / (B + 1), "noninferior": bool(lo > -margin)}


# ============================================================================================ b4 labels-only shortlist

def b4_entries(args, unseal: bool, k: int = 5) -> list[E]:
    from .r9_batch3 import dense_shortlist, shortlist_arm_of
    out = []
    for key in NEEDS["b4"]:
        nt, nd = ns_tf(key, unseal), ns_dense(key, unseal)
        dense_id = next(a.id for a in GS.ARMS if a.dataset == key and a.builder == "gk_dense")
        n = n_for("b4", key, args, nt) if args.items else min(GS.ARM[dense_id].n, len(nt.items))
        memo: dict = {}

        def sl(item, nd=nd, memo=memo):
            if item.id not in memo:
                memo[item.id] = dense_shortlist(nd, item, GS.P, k)
            return memo[item.id]

        def short(ctx, item, para, nt=nt, sl=sl):
            return shortlist_arm_of(nt.opts, nt.base(item, para), sl(item))

        dense = gate_ref(dense_id, nt, nd, n=n)
        meta = {"shortlist": memo}
        out += [E(key, nt, dense, "dense_vs_bare", ref=True),
                E(key, nt, tech(f"R10_{key}_sl{k}_vs_bare", key, lambda c, it, p, short=short, nt=nt: (single(nt.base(it, p)), short(c, it, p)),
                                f"{key}: bare -> options cut to the dense-{k} neighbour labels", n), "sl_vs_bare", meta=meta),
                E(key, nt, tech(f"R10_{key}_sl{k}_vs_dense_gk20", key,
                                lambda c, it, p, short=short, dense=dense: (dense.make(c, it, p)[1], short(c, it, p)),
                                f"{key}: dense kNN-20 -> dense-{k} label shortlist", n), "sl_vs_dense", meta=meta)]
    return out


def shortlist_stats(e: E, rows: list[dict]) -> dict:
    sls = e.meta["shortlist"]
    gold = {r["item"]: r["gold"] for r in rows}
    v = [i for i in gold if i in sls]
    calls_t = [len(r["t"].reqs) for r in rows]
    spec = models()[ALIAS]
    tok_t = float(np.mean([r["tokt"] for r in rows])) if rows else float("nan")
    tok_c = float(np.mean([r["tokc"] for r in rows])) if rows else float("nan")
    return {"sl_labels_mean": float(np.mean([len(sls[i]) for i in v])) if v else float("nan"),
            "sl_gold_recall": float(np.mean([gold[i] in sls[i] for i in v])) if v else float("nan"),
            "sl_single_share": float(np.mean([len(sls[i]) == 1 for i in v])) if v else float("nan"),
            "calls_per_decision_t": float(np.mean(calls_t)) if calls_t else float("nan"),
            "tok_per_decision_c": tok_c, "tok_per_decision_t": tok_t,
            "usd_per_1k_c": cost_usd(spec, tok_c) * 1000, "usd_per_1k_t": cost_usd(spec, tok_t) * 1000}


# ============================================================================================ b5 related packing

ISSUE_K = 20                    # top-20 DEV issues cover 76.8% of Gate-window narratives (top-10: 59.6%)
ISSUE_OTHER = "Something else"
ISSUE_INSTR = "What is the main issue the consumer complains about?"
MONEY_INSTR = "Does the consumer say they lost money, for example through an unauthorised charge, a fee or funds they could not get back?"
ISSUE_JSON = "r10_cfpb_issues.json"


@dataclass(frozen=True)
class PackedRequest(MultiRequest):
    """A MultiRequest whose EVERY answer is read (MultiTypeSafe / MultiMock); same wire format as MultiRequest."""


def cfpb_issue_index(end: int = GS.G.CFPB_GATE_END, dev_end: int = GS.G.CFPB_DEV_SCAN) -> dict:
    """One streaming pass over CFPB rows 0..end-1: issue per row that has a narrative (rows >= dev_end, keyed by stream
    row index = Gate orig_idx), and issue counts among DEV rows (< dev_end) of the 8 dev products. Cached on disk."""
    p = data_dir() / "ext" / ISSUE_JSON
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    from datasets import load_dataset
    from ..datasets import prod
    dev = prod.cfpb(n_test=400)
    keep = set(dev["opts"])
    ds = load_dataset("Mouwiya/cfpb-consumer-complaints", split="train", streaming=True).select_columns(
        ["consumer_complaint_narrative", "product", "issue"])
    cnt: Counter = Counter()
    win: dict[str, str] = {}
    for i, r in enumerate(ds):
        if i >= end:
            break
        t = r["consumer_complaint_narrative"]
        if not t or str(t) == "None":
            continue
        iss = str(r.get("issue") or "")
        if i < dev_end:
            if str(r.get("product")) in keep and iss and iss != "None":
                cnt[iss] += 1
        else:
            win[str(i)] = iss
    out = {"dev_issue_counts": dict(cnt.most_common()), "window_issue": win, "dev_end": dev_end, "end": end}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out) + "\n", encoding="utf-8")
    return out


def issue_options(idx: dict, k: int = ISSUE_K) -> list[str]:
    return [i for i, _ in sorted(idx["dev_issue_counts"].items(), key=lambda kv: (-kv[1], kv[0]))[:k]] + [ISSUE_OTHER]


def b5_questions(item, iss_opts: list[str]) -> tuple[dict, dict]:
    crit = {o: None for o in iss_opts}
    r = permute_options(Request(state=item.request.state, qtype="choice", instructions=ISSUE_INSTR, criteria=crit),
                        seed_of(f"r10issue/{item.id}"))
    return qd("choice", ISSUE_INSTR, r.criteria), qd("noul", MONEY_INSTR)


def solo(item, q: dict) -> Request:
    return Request(state=item.request.state, qtype=q["type"], instructions=q["instructions"], criteria=q.get("criteria"))


def _ns_probs(name: str, p: dict) -> dict:
    return {f"{name}::{k}": v for k, v in p.items()}


def pack_make(ns, iss_opts: list[str], reverse: bool = False):
    """control = three separate calls (product = the cached bare Gate request, issue alone, money alone);
    treatment = one PackedRequest with the three questions (q = product first, or money, issue, q when reverse)."""
    def make(ctx, item, para):
        b = ns.base(item, para)
        qi, qm = b5_questions(item, iss_opts)
        sep = Arm([b, solo(item, qi), solo(item, qm)],
                  lambda ps: {**_ns_probs("q", ps[0]), **_ns_probs("issue", ps[1]), **_ns_probs("money", ps[2])})
        comps = [("money", qm), ("issue", qi)] if reverse else [("issue", qi), ("money", qm)]
        f = dict(state=b.state, qtype=b.qtype, instructions=b.instructions, criteria=b.criteria, assets=b.assets)
        pk = Arm([PackedRequest(**f, companions=tuple(comps), probe_last=reverse)], lambda ps: dict(ps[0]))
        return sep, pk
    return make


def b5_entries(args, unseal: bool) -> list[E]:
    ns = ns_tf("cfpb", unseal)
    n = n_for("b5", "cfpb", args, ns)
    idx = cfpb_issue_index()
    opts = issue_options(idx)
    gold_issue = {}
    for it in ns.items[:n]:
        g = idx["window_issue"].get(str(it.meta["orig_idx"]), "")
        gold_issue[it.id] = g if g in set(opts) else ISSUE_OTHER
    meta = {"issue_opts": opts, "gold_issue": gold_issue,
            "issue_cover": float(np.mean([g != ISSUE_OTHER for g in gold_issue.values()])) if gold_issue else float("nan")}
    return [E("cfpb", ns, tech("R10_cfpb_pack3", "cfpb", pack_make(ns, opts), "cfpb: 3 separate calls -> 1 packed request "
                               "(product, issue, money)", n), "pack", meta=meta),
            E("cfpb", ns, tech("R10_cfpb_pack3_rev", "cfpb", pack_make(ns, opts, True), "cfpb: 3 separate calls -> 1 packed "
                               "request (money, issue, product)", n), "pack_rev", meta=meta)]


def _sub(p: dict, name: str) -> dict:
    pre = name + "::"
    return {k[len(pre):]: v for k, v in p.items() if k.startswith(pre)}


def _tv(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def b5_summary(e: E, rows: list[dict]) -> list[dict]:
    gi = e.meta["gold_issue"]
    out = []
    gs = _SETS["cfpb"]
    items = {it.id: it for it in e.ns.items}
    for qn in ("q", "issue", "money"):
        per: dict[str, list] = defaultdict(list)
        for r in rows:
            ps, pp = _sub(r["pc"], qn), _sub(r["pt"], qn)
            if not ps or not pp:
                continue
            g = r["gold"] if qn == "q" else gi.get(r["item"]) if qn == "issue" else None
            per[r["item"]].append({"tv": _tv(ps, pp), "agree": float(max(ps, key=ps.get) == max(pp, key=pp.get)),
                                   "acc_c": float(max(ps, key=ps.get) == g) if g else float("nan"),
                                   "acc_t": float(max(pp, key=pp.get) == g) if g else float("nan"),
                                   "lp_c": _logp(ps, g) if g else float("nan"), "lp_t": _logp(pp, g) if g else float("nan"),
                                   "ptrue_c": ps.get("true", float("nan")), "ptrue_t": pp.get("true", float("nan"))})
        ids = sorted(per)
        it_mean = {i: {k: float(np.mean([x[k] for x in per[i]])) for k in per[i][0]} for i in ids}
        row = {"sub": "b5", "tech": e.tech.id, "question": {"q": "product", "issue": "issue", "money": "money_lost"}[qn],
               "n": len(ids), "tv_mean": float(np.mean([v["tv"] for v in it_mean.values()])) if ids else float("nan"),
               "argmax_agree": float(np.mean([v["agree"] for v in it_mean.values()])) if ids else float("nan")}
        if qn in ("q", "issue") and ids:
            d = np.array([it_mean[i]["acc_t"] - it_mean[i]["acc_c"] for i in ids])
            cl = [items[i].meta["cluster"] for i in ids]
            bd = GS.boot_means(d, cl, draws=B_SMALL, seed=GS.BOOT_SEED + 505)
            row.update({"acc_sep": float(np.mean([it_mean[i]["acc_c"] for i in ids])),
                        "acc_packed": float(np.mean([it_mean[i]["acc_t"] for i in ids])), "d_acc": float(d.mean()),
                        "d_acc_ci90_lo": float(np.quantile(bd, 0.05)), "d_acc_ci90_hi": float(np.quantile(bd, 0.95)),
                        "d_logp": float(np.mean([it_mean[i]["lp_t"] - it_mean[i]["lp_c"] for i in ids]))})
            if qn == "issue":
                row["issue_gold_in_options"] = e.meta["issue_cover"]
        if qn == "money" and ids:
            row.update({"ptrue_sep": float(np.mean([it_mean[i]["ptrue_c"] for i in ids])),
                        "ptrue_packed": float(np.mean([it_mean[i]["ptrue_t"] for i in ids]))})
        out.append(row)
    tc = float(np.mean([r["tokc"] for r in rows])) if rows else float("nan")
    tt = float(np.mean([r["tokt"] for r in rows])) if rows else float("nan")
    out.append({"sub": "b5", "tech": e.tech.id, "question": "tokens", "n": len(rows), "tok_separate_3calls": tc,
                "tok_packed": tt, "token_saving": 1 - tt / tc if tc else float("nan")})
    return out


class MultiTypeSafe(TypeSafeBackend):
    """TypeSafe backend that reads EVERY answer of a PackedRequest (keys '<question>::<option>'); other requests are
    parsed exactly as before. A response missing any packed question raises, so nothing incomplete is cached."""

    async def send(self, req: Request) -> Record:
        if not isinstance(req, PackedRequest):
            return await super().send(req)
        t0 = timed()
        wire = req.wire(self.spec.model_id)
        r = await self.post(TS_URL, self.headers(req), wire)
        if r.status_code != 200:
            raise BackendError(f"TypeSafe HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        ans = data.get("answers", {})
        missing = [q for q in wire["questions"] if q not in ans]
        if missing:
            raise BackendError(f"packed response lacks answers {missing}")
        probs: dict = {}
        for name in wire["questions"]:
            sub = parse_decision_response(req, {"answers": {"q": ans[name]}, "model": data.get("model", "")}, 0.0)
            probs.update(_ns_probs(name, sub.probs))
        u = data.get("usage", {})
        rec = Record(probs=probs, model_returned=data.get("model", ""), input_tokens=int(u.get("input_tokens", 0)),
                     output_tokens=int(u.get("output_tokens", 0)), latency_s=timed() - t0, ts=now())
        self.check_model(rec.model_returned)
        return rec


class MultiMock(MockBackend):
    async def send(self, req: Request) -> Record:
        if not isinstance(req, PackedRequest):
            return await super().send(req)
        wire = req.wire(self.spec.model_id)
        probs, tok = {}, 0
        for name, q in wire["questions"].items():
            sub = await super().send(Request(state=req.state, qtype=q["type"], instructions=q.get("instructions"),
                                             criteria=q.get("criteria")))
            probs.update(_ns_probs(name, sub.probs))
            tok += sub.input_tokens
        return Record(probs=probs, model_returned=self.spec.model_id, input_tokens=tok, ts=now())


# ============================================================================================ b6 phrasing levers

def load_levers() -> dict[str, dict[str, str]]:
    d = json.load(open(LEVERS, encoding="utf-8"))
    return {"persona": d["persona"], "polite": d["polite"]}


def prefix_make(ns, prefix: str):
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(replace(b, instructions=f"{prefix} {b.instructions}"))
    return make


def b6_entries(args, unseal: bool) -> list[E]:
    from .round7 import phrasing_arms
    lev = load_levers()
    out = []
    for key in NEEDS["b6"]:
        ns = ns_tf(key, unseal)
        n = n_for("b6", key, args, ns)
        gate = {t.id.rsplit("_", 1)[1]: t for t in phrasing_arms(ns)}
        for lever, stims in lev.items():
            for sid, text in stims.items():
                out.append(E(key, ns, tech(f"R10_{key}_{lever}_{sid}", key, prefix_make(ns, text), f"{key}: bare -> {lever} {sid}", n),
                             lever, params={"lever": lever, "stimulus": sid, "prefix": text}))
            g = gate[lever]
            out.append(E(key, ns, tech(f"R10_{key}_{lever}_GATE", key, g.make, f"{key}: Gate {lever} string re-read", n),
                         lever, ref=True, params={"lever": lever, "stimulus": "GATE"}))
    return out


def two_way(D: np.ndarray, clusters: list[str], draws: int = B_SMALL, seed: int = 0, stim_idx=None) -> np.ndarray:
    """Bootstrap of the grand mean of D (stimuli x items): stimuli resampled with replacement AND item clusters
    resampled with replacement (crossed random factors). stim_idx: pre-drawn (draws x S) stimulus indices (shared
    across datasets for a pooled estimate)."""
    S, I = D.shape
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    G_ = len(uniq)
    if stim_idx is None:
        stim_idx = rng.integers(0, S, size=(draws, S))
    C = np.zeros((draws, S))
    np.add.at(C, (np.repeat(np.arange(draws), S), stim_idx.ravel()), 1.0)
    cidx = rng.integers(0, G_, size=(draws, G_))
    Wc = np.zeros((draws, G_))
    np.add.at(Wc, (np.repeat(np.arange(draws), G_), cidx.ravel()), 1.0)
    W = Wc[:, inv]                                                    # draws x I item weights
    return ((C @ D) * W).sum(axis=1) / (S * np.maximum(W.sum(axis=1), 1e-12))


def var_components(D: np.ndarray) -> dict:
    """Two-way ANOVA without replication (stimulus x item): sigma^2_stimulus = (MS_stim - MS_res) / I."""
    S, I = D.shape
    gm = D.mean()
    ms = D.mean(axis=1)
    mi = D.mean(axis=0)
    res = D - ms[:, None] - mi[None, :] + gm
    ms_stim = I * ((ms - gm) ** 2).sum() / max(S - 1, 1)
    ms_res = (res ** 2).sum() / max((S - 1) * (I - 1), 1)
    s2 = max((ms_stim - ms_res) / I, 0.0)
    return {"stim_means": [float(x) for x in ms], "sd_stimulus": math.sqrt(s2), "ms_stim": float(ms_stim), "ms_res": float(ms_res)}


def b6_analysis(ents: list[E], tables: dict, include_gate: bool = False, metric: str = "acc") -> list[dict]:
    out = []
    rng = np.random.default_rng(GS.BOOT_SEED + 606)
    for lever in ("persona", "polite"):
        per_ds = {}
        for key in NEEDS["b6"]:
            es = [e for e in ents if e.key == key and e.params.get("lever") == lever and (include_gate or not e.ref)]
            es = [e for e in es if e.tech.id in tables]
            if not es:
                continue
            ids = sorted(set.intersection(*[set(tables[e.tech.id]) for e in es]))
            D = np.array([[tables[e.tech.id][i][f"{metric}_t"] - tables[e.tech.id][i][f"{metric}_c"] for i in ids] for e in es])
            items = {it.id: it for it in es[0].ns.items}
            cl = [GS.cluster_of(_SETS[key], items[i], len(es[0].ns.opts)) for i in ids]
            per_ds[key] = (D, cl, [e.params["stimulus"] for e in es])
        if not per_ds:
            continue
        S = next(iter(per_ds.values()))[0].shape[0]
        shared = rng.integers(0, S, size=(B_SMALL, S))
        draws = {}
        for j, (key, (D, cl, stims)) in enumerate(per_ds.items()):
            d = two_way(D, cl, seed=GS.BOOT_SEED + 607 + j, stim_idx=shared)
            draws[key] = d
            lo, hi = np.quantile(d, [0.05, 0.95])
            vc = var_components(D)
            out.append({"sub": "b6", "lever": lever, "dataset": key, "metric": metric, "stimuli": json.dumps(stims),
                        "n_items": D.shape[1], "estimate": float(D.mean()), "ci90_lo": float(lo), "ci90_hi": float(hi),
                        "margin": MARGIN if metric == "acc" else GS.LOGP_MARGIN,
                        "equivalent": bool(lo > -(MARGIN if metric == "acc" else GS.LOGP_MARGIN) and hi < (MARGIN if metric == "acc" else GS.LOGP_MARGIN)),
                        "sd_stimulus": vc["sd_stimulus"], "stim_means": json.dumps([round(x, 4) for x in vc["stim_means"]]),
                        "include_gate_stimulus": include_gate, "analysis": "two-way bootstrap (stimuli x item clusters)"})
        if len(draws) == 2:
            d = np.mean(list(draws.values()), axis=0)
            est = float(np.mean([v[0].mean() for v in per_ds.values()]))
            lo, hi = np.quantile(d, [0.05, 0.95])
            m = MARGIN if metric == "acc" else GS.LOGP_MARGIN
            out.append({"sub": "b6", "lever": lever, "dataset": "pooled", "metric": metric, "estimate": est,
                        "ci90_lo": float(lo), "ci90_hi": float(hi), "margin": m, "equivalent": bool(lo > -m and hi < m),
                        "include_gate_stimulus": include_gate,
                        "analysis": "mean of the two dataset estimates; the same stimulus draw in both datasets"})
    return out


# ============================================================================================ pricing (dry)

BUILD = {"b1": b1_entries, "b2": b2_entries, "b3": b3_entries, "b4": b4_entries, "b5": b5_entries, "b6": b6_entries}


def price(ents: list[E], cache, spec, seen: set, log=print) -> dict:
    """Per arm: requests, unique, cache hits, NEW (misses) and the estimate. A miss shared with an earlier arm (or an
    earlier subcommand, via `seen`) is counted once, against the first. est_usd = project token formula x the Gate's
    per-dataset billed/estimated calibration (stages/gate.CALIB)."""
    hit: dict[str, bool] = {}
    rows = []
    for e in ents:
        tasks, _ = build_tasks(e.tech, {}, e.ns.items)
        uniq: dict[str, Task] = {}
        for t in tasks:
            uniq.setdefault(cache_key(spec.model_id, t.request, t.rep), t)
        c = nw = sh = tok = 0
        usd = 0.0
        for k, t in uniq.items():
            if k not in hit:
                hit[k] = cache.get(k) is not None
            if hit[k]:
                c += 1
            elif k in seen:
                sh += 1
            else:
                nw += 1
                n_tok = estimate_tokens(t.request, spec.model_id)
                tok += n_tok
                usd += cost_usd(spec, n_tok)
            seen.add(k)
        f = GS.CALIB.get(e.key, 1.6)
        rows.append({"arm": e.tech.id, "dataset": e.key, "ref": e.ref, "items": min(e.tech.n, len(e.ns.items)),
                     "requests": len(tasks), "unique": len(uniq), "cached": c, "new": nw, "shared_new": sh,
                     "tokens": tok, "usd_formula": usd, "calib": f, "usd": usd * f})
    log(f"{'arm':<44}{'items':>6}{'requests':>9}{'unique':>8}{'cached':>8}{'new':>7}{'formula $':>10}{'calib':>6}{'est $':>8}")
    for r in rows:
        flag = "  REF: expected all cached" if r["ref"] and r["new"] else ""
        log(f"{r['arm']:<44}{r['items']:>6}{r['requests']:>9}{r['unique']:>8}{r['cached']:>8}{r['new']:>7}"
            f"{r['usd_formula']:>10.4f}{r['calib']:>6.2f}{r['usd']:>8.4f}"
            + (f"  (+{r['shared_new']} new shared with an earlier arm)" if r["shared_new"] else "") + flag)
    tot = {k: sum(r[k] for r in rows) for k in ("requests", "unique", "cached", "new", "tokens", "usd_formula", "usd")}
    tot["arms"] = len(rows)
    log(f"TOTAL: {tot['arms']} arms, {tot['requests']} requests, {tot['cached']} unique cache hits, {tot['new']} NEW unique "
        f"requests ({tot['tokens'] / 1e6:.2f}M formula tokens); formula ${tot['usd_formula']:.3f}, calibrated ${tot['usd']:.3f}")
    return {"arms": rows, "total": tot}


def diagnostics(sub: str, ents: list[E]) -> None:
    """Free, offline facts printed with the dry table."""
    if sub == "b1":
        for e in ents:
            if e.family == "rand3" and e.meta:
                m = list(e.meta.values())
                print(f"  {e.key}: rand3 relabels ranks {Counter(r for x in m for r in x['ranks']).most_common(6)} ...; "
                      f"shown S mean {np.mean([x['S'] for x in m]):.1f}; a relabel hits the gold class (wrong label == gold) "
                      f"on {np.mean([x['gold_in_wrong'] for x in m]):.1%} of items; rank 0 relabelled on "
                      f"{np.mean([0 in x['ranks'] for x in m]):.1%}")
        print("  T4 rule: " + T4_RULE)
    if sub == "b3":
        e = next(x for x in ents if x.family == "mt_para_vs_bare")
        ov = e.params["_overlap"]
        print(f"  MetaTool paraphrase overlap with big_tool_des.json (content tokens, light stem): mean Jaccard "
              f"{e.params['overlap_jaccard_mean']:.3f}, mean share of original tokens reused {e.params['overlap_orig_recall_mean']:.3f}")
        for t, v in ov.items():
            if v["shared"]:
                print(f"    {t:<20} jaccard {v['jaccard']:.2f} shared {v['shared']}")
        b = next(x for x in ents if x.family == "b77_defs_vs_bare")
        print(f"  b77full blind definitions: 77/77 present; {b.params['defs_name_mentions']} name another intent verbatim")
    if sub == "b4":
        for e in ents:
            if e.family == "sl_vs_bare":
                sls = e.meta["shortlist"]
                its = [it for it in e.ns.items[:e.tech.n] if it.id in sls]
                lens = [len(sls[it.id]) for it in its]
                gold = [it.gold in sls[it.id] for it in its] if its and its[0].gold != GS.G.SEALED else []
                print(f"  {e.key}: dense-5 shortlist mean {np.mean(lens):.2f} labels, one-label (no call) "
                      f"{np.mean([l == 1 for l in lens]):.1%}" + (f", gold recall {np.mean(gold):.1%}" if gold else ""))
    if sub == "b5":
        e = ents[0]
        print(f"  issue options (top {ISSUE_K} DEV issues + '{ISSUE_OTHER}'): {e.meta['issue_opts']}")
        print(f"  gold issue inside the top {ISSUE_K}: {e.meta['issue_cover']:.1%} of the {len(e.meta['gold_issue'])} items")
    if sub == "b6":
        lev = load_levers()
        print(f"  stimuli: {', '.join(f'{k}: {len(v)}' for k, v in lev.items())}; prefix lengths (words) "
              + ", ".join(f"{s}={len(t.split())}" for v in lev.values() for s, t in v.items()))


# ============================================================================================ running and analysis

async def run_tech(e: E, cache, spec, mock: bool, cap: float, multi: bool = False):
    """screen.run_technique with a chosen backend (MultiTypeSafe / MultiMock for b5)."""
    be = (MultiMock(spec) if mock else MultiTypeSafe(spec)) if multi else make_backend(spec, mock=mock)
    tasks, rows = build_tasks(e.tech, {}, e.ns.items)
    before = cache.total_spend()
    try:
        await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=24, cell_cap_usd=cap)
    finally:
        await be.aclose()
    for r in rows:
        for side in ("c", "t"):
            arm = r[side]
            recs = [cache.get(cache_key(spec.model_id, rq, arm.rep)) for rq in arm.reqs]
            r["p" + side] = arm.combine([x.probs for x in recs])
            r["tok" + side] = sum(x.input_tokens for x in recs)
    return rows, cache.total_spend() - before


def rows_from_cache(e: E, cache, spec) -> list[dict]:
    _tasks, rows = build_tasks(e.tech, {}, e.ns.items)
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
            ok.append({**r, **rec})
    return ok


def complete_table(rows: list[dict], paras: int = 2) -> dict:
    return {k: v for k, v in GS.item_table(rows).items() if v["n_para"] == paras}


def arm_summary(e: E, rows: list[dict], cost: float) -> dict:
    s = summarize(e.tech, rows, None)
    from .prodtransfer import extras
    s.update(extras(rows))
    tab = complete_table(rows, e.tech.paras)
    s.update({"sub": "", "family": e.family, "ref": e.ref, "dataset": e.key, "n_complete": len(tab), "cost_usd": round(cost, 4),
              "acc_c_avgvec": float(np.mean([v["acc_c"] for v in tab.values()])) if tab else float("nan"),
              "acc_t_avgvec": float(np.mean([v["acc_t"] for v in tab.values()])) if tab else float("nan"),
              "hypothesis": e.tech.hypothesis})
    s.update({k: v for k, v in e.params.items() if not k.startswith("_") and not isinstance(v, (dict, list))})
    return s


SUMMARY_FIELDS = ["sub", "tech", "family", "ref", "dataset", "n", "n_complete", "acc_c", "acc_t", "d_acc", "acc_c_avgvec",
                  "acc_t_avgvec", "macro_f1_c", "macro_f1_t", "brier_c", "brier_t", "d_logp", "ci90_lo", "ci90_hi", "flip",
                  "tok_c", "tok_t", "cost_usd", "lever", "stimulus", "overlap_jaccard_mean", "overlap_orig_recall_mean",
                  "defs_name_mentions", "sl_labels_mean", "sl_gold_recall", "sl_single_share", "calls_per_decision_t",
                  "tok_per_decision_c", "tok_per_decision_t", "usd_per_1k_c", "usd_per_1k_t", "copy_rate_c", "copy_rate_t",
                  "copy_excess", "frac_nbr_gold", "hypothesis"]


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(fields or [])
    if fields is None:
        for r in rows:
            keys += [k for k in r if k not in keys]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def analyse(sub: str, ents: list[E], results: dict, out_dir: Path, suffix: str) -> None:
    rows_by = {tid: r[0] for tid, r in results.items()}
    tables = {tid: complete_table(r, 2) for tid, r in rows_by.items()}
    summ, tests = [], []
    for e in ents:
        if e.tech.id not in results or sub == "b5":
            continue
        s = arm_summary(e, rows_by[e.tech.id], results[e.tech.id][1])
        s["sub"] = sub
        if sub == "b1":
            from .r8_mechanism import copy_metrics
            s.update(copy_metrics(rows_by[e.tech.id], e.meta))
        if sub == "b4" and e.family.startswith("sl"):
            s.update(shortlist_stats(e, rows_by[e.tech.id]))
        summ.append(s)
        print(f"{e.tech.id:<44} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} dlogp {s['d_logp']:+.3f} "
              f"[{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] tok {s['tok_c']:.0f}->{s['tok_t']:.0f}", flush=True)
    if sub == "b1":
        for key in NEEDS["b1"]:
            for m in ("acc", "lp"):
                try:
                    tests.append(ratio_test(tables, ents, key, m))
                except (StopIteration, KeyError, ValueError) as ex:
                    print(f"  b1 {key} {m}: skipped ({type(ex).__name__}: {ex})")
    if sub == "b2":
        for key in NEEDS["b2"]:
            es = {e.family: e for e in ents if e.key == key}
            tvb = es["true_vs_bare"]
            if tvb.tech.id not in rows_by:
                continue
            for fam in ("true_vs_bare", "uniform_vs_bare", "true_vs_uniform", "t5"):
                if es[fam].tech.id in tables:
                    for m in ("acc", "lp"):
                        tests.append(paired_rows_test(f"{es[fam].tech.id}: treatment - control", key, tables[es[fam].tech.id],
                                                      tables[es[fam].tech.id], "c", "t", m, seed=11))
            off = offline_calibration(rows_by[tvb.tech.id], tvb.params["shares"])
            t_true = tables[tvb.tech.id]
            for name, rs in off.items():
                tab = complete_table(rs, 2)
                for m in ("acc", "lp"):
                    tests.append(paired_rows_test(f"offline {name} (bare x shares{' / mean bare' if name == 'ccal' else ''}) - bare",
                                                  key, tab, tab, "c", "t", m, seed=12))
                    tests.append(paired_rows_test(f"true shares in the prompt - offline {name}", key, tab, t_true, "t", "t", m, seed=13))
    if sub == "b3":
        for e in ents:
            if e.tech.id in tables:
                tests.append(paired_rows_test(f"{e.tech.id}: treatment - control", e.key, tables[e.tech.id], tables[e.tech.id],
                                              "c", "t", "acc", margin=MARGIN, seed=21))
        if {"R10_metatool_c_para_vs_bare", "R10_metatool_para_vs_bare"} <= set(tables):
            tests.append(cross_noninf(tables, "R10_metatool_c_para_vs_bare", "R10_metatool_para_vs_bare", "metatool_c", "metatool"))
        if {"GATE_metatool_c_defs", "GATE_metatool_defs"} <= set(tables):
            tests.append(cross_noninf(tables, "GATE_metatool_c_defs", "GATE_metatool_defs", "metatool_c", "metatool"))
        if "R10_b77full_idsdefs_vs_namesdefs" in tables:
            r = paired_rows_test("b77full: ids + defs - names + defs (non-inferiority at -2)", "b77full",
                                 tables["R10_b77full_idsdefs_vs_namesdefs"], tables["R10_b77full_idsdefs_vs_namesdefs"],
                                 "c", "t", "acc", margin=MARGIN, seed=22)
            tests.append(r)
    if sub == "b4":
        for e in ents:
            if e.tech.id in tables:
                for m in ("acc", "lp"):
                    tests.append(paired_rows_test(f"{e.tech.id}: treatment - control", e.key, tables[e.tech.id],
                                                  tables[e.tech.id], "c", "t", m, margin=MARGIN if m == "acc" else None, seed=41))
    if sub == "b5":
        for e in ents:
            if e.tech.id in rows_by:
                tests += b5_summary(e, rows_by[e.tech.id])
    if sub == "b6":
        for inc in (False, True):
            for m in ("acc", "lp"):
                tests += b6_analysis(ents, tables, inc, m)
    for t in tests:
        print("  " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in t.items()
                                if k not in ("stim_means", "stimuli")), flush=True)
    if summ:
        write_csv(out_dir / f"r10_batch4_{sub}_arms{suffix}.csv", summ, SUMMARY_FIELDS)
    write_csv(out_dir / f"r10_batch4_{sub}_tests{suffix}.csv", tests)
    items = []
    for e in ents:
        if e.tech.id in tables:
            for iid, rec in tables[e.tech.id].items():
                items.append({"sub": sub, "arm": e.tech.id, "dataset": e.key, "item": iid, "gold": rec["gold"],
                              "acc_c": rec["acc_c"], "acc_t": rec["acc_t"], "lp_c": rec["lp_c"], "lp_t": rec["lp_t"]})
    if items and sub != "b5":
        write_csv(out_dir / f"r10_batch4_{sub}_items{suffix}.csv", items)
    print(f"wrote {out_dir}/r10_batch4_{sub}_*{suffix}.csv", flush=True)


# ============================================================================================ main

def build(sub: str, args, unseal: bool) -> list[E]:
    ents = BUILD[sub](args, unseal)
    for e in ents:
        e.tech.paras = args.paras
    return ents


async def live(sub: str, ents: list[E], args, spec) -> dict:
    cache = Cache(data_dir() / ("cache_mock.sqlite" if args.mock else "cache.sqlite"))
    try:
        res = await asyncio.gather(*(run_tech(e, cache, spec, args.mock, args.cap, multi=(sub == "b5")) for e in ents),
                                   return_exceptions=True)
        out = {}
        for e, r in zip(ents, res):
            if isinstance(r, Exception):
                print(f"{e.tech.id:<44} ERROR {type(r).__name__}: {str(r)[:200]}", flush=True)
                continue
            out[e.tech.id] = r
        cache.flush()
        print(f"spent so far ${cache.total_spend():.3f}" + (" (MOCK ledger)" if args.mock else ""), flush=True)
    finally:
        cache.close()
    return out


def run_sub(sub: str, args, seen: set, unseal: bool) -> dict:
    spec = models()[args.alias]
    print(f"==== {sub} ({args.alias}) ====", flush=True)
    ents = build(sub, args, unseal)
    ro = GS.ROCache(data_dir() / ("cache_mock.sqlite" if args.mock else "cache.sqlite"))
    rep = price(ents, ro, spec, seen)
    diagnostics(sub, ents)
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS
    suffix = "_mock" if args.mock else ""
    if args.analyze:
        got = {e.tech.id: (rows_from_cache(e, ro, spec), 0.0) for e in ents}
        ro.close()
        analyse(sub, ents, {k: v for k, v in got.items() if v[0]}, out_dir, suffix)
        return rep
    ro.close()
    if not (args.live or args.mock):
        return rep
    max_usd = args.max_usd if args.max_usd is not None else DEFAULT_MAX_USD[sub]
    if args.live:
        if not (RESULTS / "gate_primary.csv").exists():
            raise SystemExit("REFUSED: experiments/results/gate_primary.csv is missing; batch 4 is post-confirmatory only")
        if rep["total"]["usd"] > max_usd:
            raise SystemExit(f"REFUSED: estimate ${rep['total']['usd']:.3f} exceeds --max-usd {max_usd}")
        load_env()
    got = asyncio.run(live(sub, ents, args, spec))
    analyse(sub, ents, got, out_dir, suffix)
    return rep


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=SUBS + ("all",), help="experiment (all = dry pricing of every experiment)")
    ap.add_argument("--items", type=int, default=None, help="items per dataset (default: the Gate's n, see DEFAULT_N)")
    ap.add_argument("--paras", type=int, default=2)
    ap.add_argument("--alias", default=ALIAS, choices=("jev-1.13", "jev-1.14"),
                    help="model alias (default jev-1.13 = the Gate's model; jev-1.14 has no cached Gate response)")
    ap.add_argument("--cap", type=float, default=1.0, help="per-arm USD cap passed to the runner")
    ap.add_argument("--max-usd", type=float, default=None, help=f"--live refuses above this estimate (defaults {DEFAULT_MAX_USD})")
    ap.add_argument("--manifest", default="", help="freeze manifest to check before unsealing (default: latest)")
    ap.add_argument("--out-dir", default="")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="price only: real cache read-only, no API call (default)")
    g.add_argument("--live", action="store_true", help="SPENDS MONEY: send the uncached requests")
    g.add_argument("--mock", action="store_true", help="free smoke test into cache_mock.sqlite (use a scratch JPL_DATA_DIR)")
    g.add_argument("--analyze", action="store_true", help="score from the cache only (read-only, no backend)")
    return ap


def main(argv=None) -> None:
    a = make_parser().parse_args(argv)
    if a.sub == "all" and (a.live or a.mock or a.analyze):
        raise SystemExit("--live/--mock/--analyze need one experiment (b1..b6)")
    ok, probs = unseal_status(a.manifest or None)
    if probs:
        print("freeze manifest: " + ("frozen files unchanged; " if ok else "FROZEN FILES CHANGED; ") + "; ".join(probs[:5]))
    else:
        print("freeze manifest: verified")
    if not ok and (a.live or a.analyze):
        raise SystemExit("REFUSED: a frozen Gate file changed or is missing; labels stay sealed")
    if not ok:
        print("WARNING: labels SEALED for this dry run (item counts of cfpb / clinc include out-of-set rows)")
    subs = list(SUBS) if a.sub == "all" else [a.sub]
    seen: set = set()
    tot = {s: run_sub(s, a, seen, unseal=ok)["total"] for s in subs}
    if len(subs) > 1:
        print(f"\nDRY COST TABLE ({a.alias}; new = unique cache misses, a miss shared with an earlier subcommand counted once)")
        print(f"{'sub':<5}{'arms':>6}{'requests':>10}{'cache hits':>12}{'misses':>8}{'formula $':>11}{'est $':>9}")
        for s, t in tot.items():
            print(f"{s:<5}{t['arms']:>6}{t['requests']:>10}{t['cached']:>12}{t['new']:>8}{t['usd_formula']:>11.3f}{t['usd']:>9.3f}")
        print(f"{'ALL':<5}{sum(t['arms'] for t in tot.values()):>6}{sum(t['requests'] for t in tot.values()):>10}"
              f"{sum(t['cached'] for t in tot.values()):>12}{sum(t['new'] for t in tot.values()):>8}"
              f"{sum(t['usd_formula'] for t in tot.values()):>11.3f}{sum(t['usd'] for t in tot.values()):>9.3f}")


if __name__ == "__main__":
    main()
