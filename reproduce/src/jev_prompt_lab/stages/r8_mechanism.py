"""Round 8 mechanism experiments: do retrieved examples teach, copy, or just recognise? (Jev 1.13, dev split)

Five experiments on the global-kNN retrieval arm of prodtransfer (`gk_arm`: top-20 neighbours from a labelled pool of
P=100 per class, at most 3 shown per label, 10 for binary tasks). Every experiment is a set of control/treatment `Technique`
pairs for the S1 engine, so the controls are the SAME requests as the cached prodtransfer arms (bare, clean gk20_P100,
resend) and cost nothing on a second run.

N101  Examples vs option names (audit D, idea D3).  Scored against the TRUE class through `rename_arm`-style maps.
        abs_gk_vs_abs_bare     neutral ids (option_NN), examples shown under the ids vs the same ids WITHOUT examples
        abs_gk_vs_names_gk     original names + examples (control) vs neutral ids + examples
        abs_bare_vs_names_bare original names vs neutral ids (what the names alone carry)
        flip_gk_vs_flip_bare   names permuted among classes (derangement), examples under the flipped names, vs no examples
        flip_gk_vs_names_gk    original names + examples (control) vs flipped names + examples
        flip_gk_vs_abs_gk      neutral ids + examples (control) vs flipped names + examples: do names still interfere?
      Reported: accuracy, d_logp, and `name_follow` (prediction = the class whose displayed name equals the item's gold).
N102  Rank-targeted neighbour corruption (A4).  Control = clean gk20 retrieval; treatment = the same shown examples with
      the label of the top-1 / top-3 / a random-rank (1 or 3) neighbour changed to another class, SHOWN examples only.
      Reported: accuracy and log-prob drop, copying rate (prediction == the corrupted label) vs the majority of the rest.
N110  Controlled shown-label noise (audit B, code_audit 4).  The share of wrong labels among the SHOWN neighbours is set
      to exactly 0/10/20/40% (count = round(frac * S), S = shown examples), with uniform or confusable-class (nearest
      class centroid) wrong labels, nested across levels (same neighbours, same wrong label), one procedure per curve.
N103  Pool cleaning (C2).  Pool with 30% wrong labels (P=20/class); every pool item is scored with its own label hidden
      (bare request, or leave-one-out retrieval with --flag-mode loo); items whose argmax disagrees with the given label
      with p > tau are dropped; retrieval is rebuilt. Reports flag precision/recall/AUROC and the recovered accuracy.
      N103b audits the real Banking77 pool: flagged items with high confidence, written to a CSV for hand inspection.
N104  Multi-question isolation (B1).  One request with k = 1, 2, 4, 8 unrelated questions (and k items packed into one
      state) vs separate requests: total variation of the probed question's vector, example leakage, billed tokens.
      Only the question named "q" is parsed by the backend, so the probed question is "q" and the companions' answers
      are discarded (see mechanism_stage_notes.md).

    python -m jev_prompt_lab.stages.r8_mechanism --exp n101,n102,n110,n103,n103b,n104 --dry
    python -m jev_prompt_lab.stages.r8_mechanism --exp n102 --live            # paid; run only after a --dry check
    python -m jev_prompt_lab.stages.r8_mechanism --exp n104 --mock            # free smoke test (use JPL_DATA_DIR scratch)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..budget import BudgetGuard
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import prod
from ..runner import Task, plan, run_tasks
from ..screen import Technique, _logp, build_tasks, rename_arm, run_technique, seed_of, single, summarize
from ..transforms import permute_options
from ..types import Request
from .prodtransfer import NS, _crit, extras, gk_arm
from .s0_smoke import req_hash

ALIAS = "jev-1.13"
STAGE = "S1"                      # same stage label as screen.run_technique, so budget rules are identical
OUT_DIR = ROOT / "experiments" / "results"
M = 20                            # neighbours retrieved
P100 = 100                        # pool size per class for N101/N102/N110
ALL_DS = ["b77_20", "tweetfin", "cfpb", "ledgar", "toxicchat"]
DEFAULT_DS = {"n101": ALL_DS, "n102": ALL_DS, "n110": ALL_DS, "n103": ALL_DS, "n104": ["tweetfin", "cfpb"]}
EXPS = ("n101", "n102", "n110", "n103", "n103b", "n104")

NOISE_KINDS = ("uniform", "confusable")


# ============================================================================================ dataset loading

_NS_CACHE: dict = {}


def load_ns(name: str, items: int = 400) -> NS:
    key = (name, items)
    if key not in _NS_CACHE:
        if name in prod.BUILDERS:
            d = prod.BUILDERS[name](n_test=items)
        elif hasattr(prod, name):                       # e.g. toxicchat (not in BUILDERS in every checkout)
            d = getattr(prod, name)(n_test=items)
        else:
            raise ValueError(f"unknown dataset {name!r}")
        _NS_CACHE[key] = NS(d)
        print(f"loaded {d['name']}: {len(d['opts'])} options, {len(d['items'])} items ({d['note']})", flush=True)
    return _NS_CACHE[key]


# ============================================================================================ retrieval primitives

def cap_per_label(ns) -> int:
    """Same rule as prodtransfer.gk_arm: at most 3 shown per label (10 for binary tasks)."""
    return 10 if len(ns.opts) == 2 else 3


def _qvec(ns, query):
    text = query if isinstance(query, str) else query.request.state
    memo = ns.__dict__.setdefault("_r8_q", {})
    if text not in memo:
        memo[text] = ns.tf.transform([text])
    return memo[text]


def shown_indices(ns, query, pool, m: int = M, fill: bool = False, exclude: int | None = None) -> list[int]:
    """Pool indices of the examples SHOWN for `query`, in retrieval-rank order (rank 0 = nearest).

    Replicates prodtransfer.gk_arm: top-m by TF-IDF cosine, then at most `cap_per_label` per label, in rank order.
    fill=True walks further down the ranking until m examples are shown (so S == m whenever the pool allows it).
    exclude drops one pool index (leave-one-out scoring of a pool item).
    """
    text = query if isinstance(query, str) else query.request.state
    memo = ns.__dict__.setdefault("_r8_shown", {})
    mk = (id(pool), text, m, fill, exclude)
    if mk in memo:                                   # the pool is kept alive by the memo entry, so id() cannot be recycled
        return list(memo[mk][1])
    out = _shown_indices(ns, query, pool, m, fill, exclude)
    memo[mk] = (pool, tuple(out))
    return out


def _shown_indices(ns, query, pool, m, fill, exclude):
    labels, _texts, mat = pool
    sims = (mat @ _qvec(ns, query).T).toarray().ravel()
    if exclude is not None:
        sims = sims.copy()
        sims[exclude] = -np.inf
    order = np.argsort(-sims)
    cap = cap_per_label(ns)
    cnt: Counter = Counter()
    out: list[int] = []
    for i in (order if fill else order[:m]):
        i = int(i)
        if exclude is not None and i == exclude:
            continue
        if cnt[labels[i]] < cap:
            cnt[labels[i]] += 1
            out.append(i)
            if fill and len(out) >= m:
                break
    return out


def examples_dict(texts, idx, labels) -> dict[str, list[str]]:
    """label -> example texts (rank order within each label); `labels[j]` is the label shown for pool item idx[j]."""
    ex: dict[str, list[str]] = {}
    for i, lab in zip(idx, labels):
        ex.setdefault(lab, []).append(texts[i])
    return ex


def subset_pool(pool, keep):
    labels, texts, mat = pool
    keep = list(keep)
    return [labels[i] for i in keep], [texts[i] for i in keep], mat[keep]


def half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


# ============================================================================================ label corruption

def _nearest_other_class(ns, P: int) -> list[str]:
    """For every pool item (clean pool of P/class): the class whose TF-IDF centroid is nearest to the item, excluding
    the item's own class. This is the 'confusable' wrong label."""
    memo = ns.__dict__.setdefault("_r8_near", {})
    if P not in memo:
        labels, _texts, mat = ns.pool(P)
        present = set(labels)
        classes = [o for o in ns.opts if o in present]
        cidx = {c: k for k, c in enumerate(classes)}
        C = np.zeros((len(classes), mat.shape[1]))
        for k, c in enumerate(classes):
            v = np.asarray(mat[[i for i, l in enumerate(labels) if l == c]].mean(axis=0)).ravel()
            nrm = np.linalg.norm(v)
            C[k] = v / nrm if nrm > 0 else v
        S = np.asarray(mat @ C.T)
        for i, l in enumerate(labels):
            S[i, cidx[l]] = -np.inf
        memo[P] = [classes[int(j)] for j in S.argmax(axis=1)]
    return memo[P]


def wrong_label(ns, item_id: str, idx: int, true: str, kind: str = "uniform", P: int = P100) -> str:
    """A label != `true` for pool item `idx` shown to dev item `item_id`. Deterministic, independent of the noise level
    and of the paraphrase, so corruption sets are nested across levels and identical for both paraphrases."""
    assert kind in NOISE_KINDS
    if kind == "confusable":
        near = _nearest_other_class(ns, P)[idx]
        if near != true:
            return near
    rng = random.Random(f"r8wl/{ns.name}/{item_id}/{idx}")
    return rng.choice([o for o in ns.opts if o != true])


def rank_perm(ns, item_id: str, S: int) -> list[int]:
    perm = list(range(S))
    random.Random(f"r8perm/{ns.name}/{item_id}").shuffle(perm)
    return perm


def pick_top(k: int):
    return lambda ns, item, S: list(range(min(k, S)))


def pick_random(k: int):
    return lambda ns, item, S: sorted(rank_perm(ns, item.id, S)[:min(k, S)])


def pick_frac(frac: float):
    """Exactly round(frac * S) of the S shown neighbours, random ranks (nested across fractions)."""
    return lambda ns, item, S: sorted(rank_perm(ns, item.id, S)[:half_up(frac * S)])


def corrupt_labels(ns, item, pool, shown, ranks, kind: str, P: int = P100) -> list[str]:
    """Labels of the shown examples after changing the label of those at `ranks` (0-based ranks among the shown)."""
    new = [pool[0][i] for i in shown]
    for r in ranks:
        new[r] = wrong_label(ns, item.id, shown[r], new[r], kind, P)
    return new


def _norm(t: str) -> str:
    return " ".join(str(t).lower().split())


def corruption_meta(item, true: list[str], new: list[str], ranks: list[int], top1_dup: bool = False, top1_sim: float = float("nan")) -> dict:
    S = len(true)
    cs = set(ranks)
    rest = [true[r] for r in range(S) if r not in cs]
    return {"S": S, "n_wrong": len(cs), "ranks": sorted(cs), "wrong_labels": [new[r] for r in sorted(cs)],
            "true_labels": [true[r] for r in sorted(cs)], "rest_majority": Counter(rest).most_common(1)[0][0] if rest else None,
            "gold_in_wrong": any(new[r] == item.gold for r in cs), "nbr_gold": any(true[r] == item.gold for r in cs),
            "realised": len(cs) / S if S else 0.0, "top1_dup": bool(top1_dup), "top1_sim": top1_sim}


def corrupted_arm(ns, pick, kind: str = "uniform", P: int = P100, m: int = M, fill: bool = False, meta: dict | None = None):
    """(control, treatment) = (clean shown examples, the same shown examples with some labels changed)."""
    meta = meta if meta is not None else {}

    def make(ctx, item, para):
        b = ns.base(item, para)
        pool = ns.pool(P)
        shown = shown_indices(ns, item, pool, m, fill)
        true = [pool[0][i] for i in shown]
        ranks = pick(ns, item, len(shown))
        new = corrupt_labels(ns, item, pool, shown, ranks, kind, P)
        ctl = single(replace(b, criteria=_crit(b, examples_dict(pool[1], shown, true))))
        trt = single(replace(b, criteria=_crit(b, examples_dict(pool[1], shown, new))))
        top1_dup = bool(shown) and _norm(pool[1][shown[0]]) == _norm(item.request.state)     # verbatim dev/pool duplicate (code_audit 1)
        top1_sim = float((pool[2][shown[0]] @ _qvec(ns, item).T).toarray()[0, 0]) if shown else float("nan")
        meta[item.id] = corruption_meta(item, true, new, ranks, top1_dup, top1_sim)
        return ctl, trt
    return make


# ============================================================================================ analysis helpers

def _am(p: dict) -> str:
    return max(p, key=p.get)


def tv_distance(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def mean_tv(rows) -> float:
    return float(np.mean([tv_distance(r["pc"], r["pt"]) for r in rows])) if rows else float("nan")


def auroc(score, positive) -> float:
    from scipy.stats import rankdata
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _mean(v) -> float:
    v = list(v)
    return float(np.mean(v)) if v else float("nan")


def copy_metrics(rows, meta: dict) -> dict:
    """Does the prediction follow the corrupted neighbour(s)? rows = (item, paraphrase) records of a corruption arm."""
    a: dict[str, list] = defaultdict(list)
    moved = []
    for r in rows:
        m = meta.get(r["item"])
        if not m or not m["wrong_labels"]:
            continue
        wl = set(m["wrong_labels"])
        ac, at = _am(r["pc"]), _am(r["pt"])
        a["copy_c"].append(ac in wl)
        a["copy_t"].append(at in wl)
        a["harm_t"].append(at in wl and at != r["gold"])
        a["pwl_c"].append(sum(r["pc"].get(l, 0.0) for l in wl))
        a["pwl_t"].append(sum(r["pt"].get(l, 0.0) for l in wl))
        if ac != at:
            moved.append(at in wl)
        if m["rest_majority"] is not None:
            a["maj_c"].append(ac == m["rest_majority"])
            a["maj_t"].append(at == m["rest_majority"])
    out = {"copy_rate_c": _mean(a["copy_c"]), "copy_rate_t": _mean(a["copy_t"]), "copy_harm_t": _mean(a["harm_t"]),
           "p_wrong_c": _mean(a["pwl_c"]), "p_wrong_t": _mean(a["pwl_t"]),
           "maj_rate_c": _mean(a["maj_c"]), "maj_rate_t": _mean(a["maj_t"]),
           "moved_to_wrong_share": _mean(moved), "n_rows_corrupt": len(a["copy_t"])}
    out["copy_excess"] = out["copy_rate_t"] - out["copy_rate_c"]
    out["d_p_wrong"] = out["p_wrong_t"] - out["p_wrong_c"]
    out["frac_nbr_gold"] = _mean([bool(meta[r["item"]]["nbr_gold"]) for r in rows if r["item"] in meta and meta[r["item"]]["wrong_labels"]])
    return out


def shown_stats(meta: dict) -> dict:
    v = list(meta.values())
    if not v:
        return {}
    rr = [m["realised"] for m in v]
    return {"shown_wrong_mean": float(np.mean(rr)), "shown_wrong_min": float(np.min(rr)), "shown_wrong_max": float(np.max(rr)),
            "shown_S_mean": float(np.mean([m["S"] for m in v])), "shown_wrong_n_mean": float(np.mean([m["n_wrong"] for m in v])),
            "items_exact": float(np.mean([m["S"] > 0 and m["n_wrong"] == half_up(m["realised"] * m["S"]) for m in v]))}


# ============================================================================================ technique container

@dataclass
class RTech(Technique):
    ns: object = None
    exp: str = ""
    kind: str = "pair"                 # pair | aa | ref
    meta: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)


def aa_tech(ns, exp: str, items: int, paras: int) -> RTech:
    n = ns.name
    return RTech(f"R8M_AA_{n}", n, lambda ctx, it, p, ns=ns: (single(ns.base(it, p)), single(ns.base(it, p), rep=1)),
                 f"{n}: A/A floor", paras=paras, n=items, ns=ns, exp=exp, kind="aa")


def ref_tech(ns, exp: str, items: int, paras: int, P: int = P100) -> RTech:
    """bare -> clean gk20: the cached prodtransfer arm; gives acc_bare and acc_clean as reference points."""
    n = ns.name
    return RTech(f"R8M_REF_{n}_gk20_P{P}", n, gk_arm(ns, M, P), f"{n}: bare vs clean gk20 P={P} (reference)",
                 paras=paras, n=items, ns=ns, exp=exp, kind="ref", params={"comparison": f"bare_vs_gk20_P{P}"})


# ============================================================================================ N101 names vs examples

def class_ids(ns) -> dict[str, str]:
    """class -> neutral id option_NN. A fixed random bijection per dataset."""
    memo = ns.__dict__.setdefault("_r8_maps", {})
    if "abs" not in memo:
        n = len(ns.opts)
        w = max(2, len(str(n)))
        order = list(range(n))
        random.Random(f"r8ids/{ns.name}").shuffle(order)
        memo["abs"] = {o: f"option_{order[i] + 1:0{w}d}" for i, o in enumerate(ns.opts)}
    return memo["abs"]


def derange(seq: list, seed_key: str) -> list:
    """A permutation of seq with no fixed point (rejection sampling, seeded)."""
    if len(seq) < 2:
        return list(seq)
    rng = random.Random(seed_key)
    for _ in range(10000):
        p = list(seq)
        rng.shuffle(p)
        if all(a != b for a, b in zip(seq, p)):
            return p
    return list(seq[1:]) + list(seq[:1])


def flip_names(ns) -> dict[str, str]:
    """class -> displayed name: the NAMES are permuted among classes by a derangement, so every class is shown under
    another class's name. Examples of class c are shown under flip[c]."""
    memo = ns.__dict__.setdefault("_r8_maps", {})
    if "flip" not in memo:
        memo["flip"] = dict(zip(ns.opts, derange(list(ns.opts), f"r8flip/{ns.name}")))
    return memo["flip"]


def name_map(ns, scheme: str) -> dict[str, str]:
    if scheme == "names":
        return {o: o for o in ns.opts}
    return class_ids(ns) if scheme == "abs" else flip_names(ns)


def variant_arm(ns, scheme: str, with_ex: bool, item, para: int, P: int = P100, m: int = M):
    """One arm: option names (names|abs|flip) x examples (yes|no). Probabilities come back keyed by TRUE class."""
    b = ns.base(item, para)
    if with_ex:
        pool = ns.pool(P)
        shown = shown_indices(ns, item, pool, m)
        crit = _crit(b, examples_dict(pool[1], shown, [pool[0][i] for i in shown]))
    else:
        crit = dict(b.criteria)
    if scheme == "names":
        return single(replace(b, criteria=crit))
    nm = name_map(ns, scheme)
    r = replace(b, criteria={nm[c]: d for c, d in crit.items()})
    return rename_arm(r, {v: k for k, v in nm.items()})


N101_PAIRS = [
    # key, control (scheme, examples), treatment (scheme, examples), what it tests
    ("abs_gk_vs_abs_bare", ("abs", False), ("abs", True), "neutral ids: do 20 retrieved examples teach the id->class mapping?"),
    ("abs_gk_vs_names_gk", ("names", True), ("abs", True), "how much of names+examples is lost when the names are hidden?"),
    ("abs_bare_vs_names_bare", ("names", False), ("abs", False), "what the real names alone are worth (zero-shot)"),
    ("flip_gk_vs_flip_bare", ("flip", False), ("flip", True), "flipped names: examples vs no examples"),
    ("flip_gk_vs_names_gk", ("names", True), ("flip", True), "flipped vs true names, both with examples"),
    ("flip_gk_vs_abs_gk", ("abs", True), ("flip", True), "flipped names vs neutral ids, both with examples: do names interfere?"),
]


def n101_techs(ns, items: int, paras: int) -> list[RTech]:
    out = [aa_tech(ns, "n101", items, paras)]
    for key, (sc, we), (st, wt), why in N101_PAIRS:
        out.append(RTech(f"R8M_{ns.name}_N101_{key}", ns.name,
                         lambda ctx, it, p, ns=ns, c=(sc, we), t=(st, wt): (variant_arm(ns, c[0], c[1], it, p),
                                                                              variant_arm(ns, t[0], t[1], it, p)),
                         f"{ns.name}: {why}", paras=paras, n=items, ns=ns, exp="n101",
                         params={"comparison": key, "scheme_c": f"{sc}{'+ex' if we else ''}", "scheme_t": f"{st}{'+ex' if wt else ''}"}))
    return out


def n101_extra(t: RTech, rows, ctx=None) -> dict:
    ns = t.ns
    inv = {v: k for k, v in flip_names(ns).items()}          # displayed name -> class
    out = {"chance": 1.0 / len(ns.opts)}
    for tag, key in (("c", "pc"), ("t", "pt")):
        scheme = t.params["scheme_" + tag]
        if scheme.startswith("flip"):
            # name-following = the class whose displayed (flipped) name equals the gold class name
            out["name_follow_" + tag] = _mean([_am(r[key]) == inv[r["gold"]] for r in rows])
        else:
            out["name_follow_" + tag] = float("nan")
    return out


# ============================================================================================ N102 / N110 techniques

def n102_techs(ns, items: int, paras: int, kind: str = "uniform", fill: bool = False) -> list[RTech]:
    out = [aa_tech(ns, "n102", items, paras)]
    specs = [("top1", "top", 1, pick_top(1)), ("top3", "top", 3, pick_top(3)),
             ("rand1", "rand", 1, pick_random(1)), ("rand3", "rand", 3, pick_random(3))]
    for key, mode, k, pick in specs:
        meta: dict = {}
        out.append(RTech(f"R8M_{ns.name}_N102_{key}_{kind}", ns.name, corrupted_arm(ns, pick, kind, fill=fill, meta=meta),
                         f"{ns.name}: label of the {key} neighbour(s) shown wrong ({kind}); control = clean gk20",
                         paras=paras, n=items, ns=ns, exp="n102", meta=meta,
                         params={"comparison": key, "rank_mode": mode, "k_wrong": k, "noise": kind}))
    return out


def n110_techs(ns, items: int, paras: int, fill: bool = False, fracs=(0.10, 0.20, 0.40), kinds=NOISE_KINDS) -> list[RTech]:
    out = [aa_tech(ns, "n110", items, paras), ref_tech(ns, "n110", items, paras)]
    for kind in kinds:
        for fr in fracs:
            meta: dict = {}
            out.append(RTech(f"R8M_{ns.name}_N110_{kind}_{int(round(fr * 100)):02d}", ns.name,
                             corrupted_arm(ns, pick_frac(fr), kind, fill=fill, meta=meta),
                             f"{ns.name}: {fr:.0%} of the SHOWN labels wrong ({kind}); control = clean gk20",
                             paras=paras, n=items, ns=ns, exp="n110", meta=meta,
                             params={"comparison": f"{kind}_{int(round(fr * 100))}", "noise": kind, "shown_wrong_target": fr}))
    return out


def n102_extra(t: RTech, rows, ctx=None) -> dict:
    """Copying metrics, plus the same effect restricted to items whose top-1 neighbour is NOT a verbatim duplicate of the
    item (the dev/pool duplicates of code_audit 1 make top-1 corruption a corruption of the answer itself)."""
    out = copy_metrics(rows, t.meta)
    dup = {i for i, m in t.meta.items() if m.get("top1_dup")}
    out["n_top1_dup_items"] = len(dup)
    out["top1_sim_mean"] = _mean([m["top1_sim"] for m in t.meta.values()])
    nd = [r for r in rows if r["item"] not in dup]
    if dup and nd:
        cm = copy_metrics(nd, t.meta)
        out["copy_excess_nodup"] = cm["copy_excess"]
        out["d_acc_nodup"] = _mean([_am(r["pt"]) == r["gold"] for r in nd]) - _mean([_am(r["pc"]) == r["gold"] for r in nd])
        out["d_logp_nodup"] = _mean([_logp(r["pt"], r["gold"]) - _logp(r["pc"], r["gold"]) for r in nd])
    return out


def n110_extra(t: RTech, rows, ctx=None) -> dict:
    return shown_stats(t.meta)


# ============================================================================================ N103 pool cleaning

def pool_requests(ns, pool, mode: str = "bare", m: int = M, tag: str = "poolscore") -> list[Request]:
    """One request per pool item: its text as the state, the task instruction and the option list, label HIDDEN.
    mode 'loo' additionally shows leave-one-out retrieval examples (from the pool's own, possibly wrong, labels)."""
    labels, texts, _mat = pool
    out = []
    for i, t in enumerate(texts):
        r = Request(state=t, qtype="choice", instructions=ns.instr[0], criteria={o: None for o in ns.opts})
        r = permute_options(r, seed_of(f"{ns.name}/{tag}/{i}"))
        if mode == "loo":
            sh = shown_indices(ns, t, pool, m, exclude=i)
            r = replace(r, criteria=_crit(r, examples_dict(texts, sh, [labels[j] for j in sh])))
        out.append(r)
    return out


def flag_items(probs: list[dict], given: list[str], tau: float) -> list[int]:
    """Indices flagged: the argmax differs from the given label and carries probability > tau."""
    out = []
    for i, (p, g) in enumerate(zip(probs, given)):
        a = _am(p)
        if a != g and p[a] > tau:
            out.append(i)
    return out


def flag_stats(probs: list[dict], given: list[str], clean: list[str], taus=(0.5, 0.7, 0.9)) -> list[dict]:
    """Precision/recall of flagging against the KNOWN corruption (given != clean), plus a threshold-free AUROC."""
    bad = np.array([g != c for g, c in zip(given, clean)])
    score = [1.0 - p.get(g, 0.0) for p, g in zip(probs, given)]
    au = auroc(score, bad)
    argmax_ok = float(np.mean([_am(p) == g for p, g, b in zip(probs, given, bad) if not b])) if (~bad).any() else float("nan")
    rows = []
    for tau in taus:
        fl = np.zeros(len(given), bool)
        fl[flag_items(probs, given, tau)] = True
        tp = int((fl & bad).sum())
        rows.append({"tau": tau, "n_pool": len(given), "n_corrupted": int(bad.sum()), "n_flagged": int(fl.sum()), "tp": tp,
                     "precision": tp / fl.sum() if fl.sum() else float("nan"), "recall": tp / bad.sum() if bad.any() else float("nan"),
                     "clean_dropped_share": float((fl & ~bad).sum() / max((~bad).sum(), 1)),
                     "noise_after": float((bad & ~fl).sum() / max((~fl).sum(), 1)), "auroc": au,
                     "model_agrees_on_clean": argmax_ok})
    return rows


def pool_pair_arm(ns, pool_c, pool_t, m: int = M):
    """(control, treatment) = retrieval from two different pools (same procedure, different labelled pool)."""
    def make(ctx, item, para):
        b = ns.base(item, para)
        arms = []
        for pool in (pool_c, pool_t):
            sh = shown_indices(ns, item, pool, m)
            arms.append(single(replace(b, criteria=_crit(b, examples_dict(pool[1], sh, [pool[0][i] for i in sh])))))
        return arms[0], arms[1]
    return make


def n103_techs(ns, items: int, paras: int, flagged: set | None, P: int = 20, wrong: float = 0.30, seed: int = 1) -> list[RTech]:
    """flagged=None -> dry-run proxy: the truly corrupted items are dropped (cost estimate only)."""
    clean, noisy = ns.pool(P), ns.pool(P, wrong, seed)
    N = len(noisy[0])
    corrupted = {i for i in range(N) if noisy[0][i] != clean[0][i]}
    drop = set(flagged) if flagged is not None else corrupted
    cleaned = subset_pool(noisy, [i for i in range(N) if i not in drop])
    oracle = subset_pool(noisy, [i for i in range(N) if i not in corrupted])
    n = ns.name
    mk = lambda key, pc, pt, why: RTech(f"R8M_{n}_N103_{key}", n, pool_pair_arm(ns, pc, pt), f"{n}: {why}", paras=paras, n=items,
                                       ns=ns, exp="n103", params={"comparison": key})
    return [aa_tech(ns, "n103", items, paras), ref_tech(ns, "n103", items, paras, P),
            mk("clean_vs_noisy30", clean, noisy, "30% wrong pool labels (control = clean pool, P=20)"),
            mk("clean_vs_cleaned", clean, cleaned, "noisy pool after dropping flagged items (control = clean pool)"),
            mk("noisy_vs_cleaned", noisy, cleaned, "recovery: cleaned pool vs the noisy pool it came from"),
            mk("clean_vs_oracle", clean, oracle, "noisy pool with the truly wrong items dropped (perfect detector)")]


def n103_pool_scoring_requests(ns, mode: str, P: int = 20, wrong: float = 0.30, seed: int = 1) -> list[Request]:
    return pool_requests(ns, ns.pool(P, wrong, seed), mode)


def b77_audit_dataset(pool_max: int = 200) -> dict:
    return prod.b77_subset(None, n_test=400, pool_max=pool_max)


def b77_audit_requests(d: dict) -> tuple[list[tuple[str, str]], list[Request]]:
    rows, reqs = [], []
    for o in d["opts"]:
        for j, t in enumerate(d["pool"][o]):
            r = Request(state=t, qtype="choice", instructions=d["instr"][0], criteria={x: None for x in d["opts"]})
            reqs.append(permute_options(r, seed_of(f"b77audit/{o}/{j}")))
            rows.append((o, t))
    return rows, reqs


def audit_table(rows: list[tuple[str, str]], probs: list[dict], tau: float = 0.9, top: int = 300) -> tuple[list[dict], dict]:
    """Pool items whose argmax != the given label with p(argmax) > tau, most confident first (for hand inspection)."""
    flagged = []
    for k, ((g, t), p) in enumerate(zip(rows, probs)):
        a = _am(p)
        if a != g and p[a] > tau:
            order = sorted(p, key=p.get, reverse=True)
            flagged.append({"pool_index": k, "given_label": g, "model_label": a, "p_model": p[a], "p_given": p.get(g, 0.0),
                            "rank_of_given": order.index(g) + 1 if g in order else None, "text": t})
    flagged.sort(key=lambda r: (-r["p_model"], r["p_given"]))
    summary = {"n_pool": len(rows), "tau": tau, "n_flagged": len(flagged), "flag_rate": len(flagged) / max(len(rows), 1),
               "argmax_agrees": float(np.mean([_am(p) == g for (g, _), p in zip(rows, probs)])) if rows else float("nan")}
    return flagged[:top], summary


# ============================================================================================ N104 multi-question isolation

def qd(qtype: str, instructions: str, criteria=None) -> dict:
    d: dict = {"type": qtype, "instructions": instructions}
    if criteria is not None:
        d["criteria"] = criteria
    return d


# Domain-agnostic questions about any short text: unrelated to the topic labels of the probed Choice.
GENERIC_QS = [
    ("c1", qd("noul", "Does the text contain a question?")),
    ("c2", qd("noul", "Is the text written in a formal tone?")),
    ("c3", qd("score", "How urgent is the text?", ["not urgent", "somewhat urgent", "very urgent"])),
    ("c4", qd("noul", "Does the text mention a specific number or amount?")),
    ("c5", qd("choice", "What is the sentiment of the text?", {"positive": None, "neutral": None, "negative": None})),
    ("c6", qd("noul", "Is the text longer than two sentences?")),
    ("c7", qd("score", "How emotional is the language of the text?", ["not at all", "somewhat", "very"])),
]


@dataclass(frozen=True)
class MultiRequest(Request):
    """A request whose wire body holds several questions. The probed question is the inherited (state, qtype,
    instructions, criteria) and is named "q", the only name parse_decision_response reads; `companions` are extra
    (name, question-dict) pairs whose answers are discarded by the backend but are billed and seen by the model.
    probe_last=True puts "q" after the companions (position effect)."""
    companions: tuple = ()
    probe_last: bool = False

    def wire(self, model_id: str) -> dict:
        qs = [("q", self.question())]
        comp = [(n, q) for n, q in self.companions]
        qs = comp + qs if self.probe_last else qs + comp
        body: dict = {"model": model_id, "state": self.state, "questions": dict(qs)}
        if self.assets:
            body["assets"] = self.assets
        return body


def as_multi(b: Request, companions=(), probe_last: bool = False, **over) -> MultiRequest:
    f = dict(state=b.state, qtype=b.qtype, instructions=b.instructions, criteria=b.criteria, assets=b.assets)
    f.update(over)
    return MultiRequest(**f, companions=tuple(companions), probe_last=probe_last)


def companion_solo_requests(b: Request, k: int) -> list[Request]:
    """The k-1 generic companions of a fan-out request, each as its own single-question request on the same state."""
    return [Request(state=b.state, qtype=q["type"], instructions=q["instructions"], criteria=q.get("criteria"))
            for _n, q in GENERIC_QS[:max(k - 1, 0)]]


def fan_arm(ns, k: int, probe_last: bool = False):
    """control = the probed Choice alone (cached bare request); treatment = same Choice + k-1 unrelated questions."""
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(as_multi(b, GENERIC_QS[:k - 1], probe_last))
    return make


def leak_arm(ns, reverse: bool = False, P: int = P100):
    """Leak test. Forward: probe "q" = bare Choice, companion "ex" = the same Choice WITH gk20 examples; compare "q" with
    the bare Choice asked alone (control). If "q" improves, the examples leaked across questions.
    Reverse: probe "q" = Choice WITH examples, companion = bare Choice; control = the examples request alone."""
    def make(ctx, item, para):
        b = ns.base(item, para)
        pool = ns.pool(P)
        sh = shown_indices(ns, item, pool, M)
        withx = replace(b, criteria=_crit(b, examples_dict(pool[1], sh, [pool[0][i] for i in sh])))
        if not reverse:
            return single(b), single(as_multi(b, [("ex", withx.question())]))
        return single(withx), single(as_multi(withx, [("bare", b.question())]))
    return make


def overlap_arm(ns):
    """Companion Noul that names one of the probe's own options ("Is this text about <random option>?")."""
    def make(ctx, item, para):
        b = ns.base(item, para)
        opt = random.Random(f"r8ov/{ns.name}/{item.id}").choice(list(ns.opts))
        return single(b), single(as_multi(b, [("ov", qd("noul", f"Is this text about {opt}?"))]))
    return make


def pack_arm(ns, k: int, group_meta: dict):
    """k items in ONE state (item_1..item_k), one Choice per item; probe = item_1's question. Control = item_1 alone.
    k=1 is a formatting-only control (state wrapped in a dict, instruction says 'Consider only item_1')."""
    pos = {it.id: j for j, it in enumerate(ns.items)}

    def make(ctx, item, para):
        j = pos[item.id]
        group = [ns.items[(j + o) % len(ns.items)] for o in range(k)]
        b = ns.base(item, para)
        state = {f"item_{o + 1}": g.request.state for o, g in enumerate(group)}
        comps = []
        for o in range(1, k):
            gb = ns.base(group[o], para)
            comps.append((f"q{o + 1}", qd("choice", f"{gb.instructions} Consider only item_{o + 1}.", gb.criteria)))
        probe = as_multi(b, comps, state=state, instructions=f"{b.instructions} Consider only item_1.")
        group_meta[(item.id, para)] = [g.id for g in group]
        return single(b), single(probe)
    return make


def n104_techs(ns, items: int, paras: int) -> list[RTech]:
    out = [aa_tech(ns, "n104", items, paras)]
    n = ns.name

    def add(key, make, why, mode, k, meta=None):
        out.append(RTech(f"R8M_{n}_N104_{key}", n, make, f"{n}: {why}", paras=paras, n=items, ns=ns, exp="n104",
                         meta=meta if meta is not None else {}, params={"comparison": key, "mode": mode, "k": k}))
    for k in (2, 4, 8):
        add(f"fan_k{k}", fan_arm(ns, k), f"{k - 1} unrelated questions share the request (probe first)", "fan", k)
    add("fan_k8_last", fan_arm(ns, 8, True), "7 unrelated questions BEFORE the probe", "fan", 8)
    add("leak_fwd", leak_arm(ns), "companion Choice carries gk20 examples; does the bare probe improve?", "leak", 2)
    add("leak_rev", leak_arm(ns, True), "probe carries gk20 examples; companion is the bare Choice", "leak", 2)
    add("overlap_k2", overlap_arm(ns), "companion Noul names one of the probe's options", "overlap", 2)
    for k in (1, 2, 4, 8):
        gm: dict = {}
        add(f"pack_k{k}", pack_arm(ns, k, gm), f"{k} item(s) in one state, one Choice each (probe = item_1)", "pack", k, gm)
    return out


def sep_requests(ns, sep_items: int) -> list[Request]:
    """Solo companion requests on a subset (item 0..sep_items-1, paraphrase 0): measure what k separate calls would bill."""
    out = []
    for it in ns.items[:sep_items]:
        out += companion_solo_requests(ns.base(it, 0), 8)
    return out


def n104_extra(t: RTech, rows, ctx=None) -> dict:
    """TV distance of the probed vector (shared vs alone), billed tokens per question (shared vs separate)."""
    tvs = np.array([tv_distance(r["pc"], r["pt"]) for r in rows])
    k = t.params["k"]
    out = {"tv_mean": float(tvs.mean()), "tv_p90": float(np.quantile(tvs, 0.9)), "tv_max": float(tvs.max()),
           "shared_tok_per_q": float(np.mean([r["tokt"] for r in rows])) / k, "sep_tok_per_q": float("nan"),
           "token_saving": float("nan")}
    if t.params["mode"] == "pack":
        by = {(r["item"], r["para"]): r["tokc"] for r in rows}
        vals = [sum(by.get((g, p), float("nan")) for g in ids) / k for (i, p), ids in t.meta.items()]
        out["sep_tok_per_q"] = _mean(vals)
    elif t.params["mode"] == "fan" and ctx and ctx.get("cache") is not None:
        cache, spec, n_sep = ctx["cache"], ctx["spec"], ctx.get("sep_items", 40)
        vals = []
        for it in t.ns.items[:n_sep]:
            b = t.ns.base(it, 0)
            recs = [cache.get(cache_key(spec.model_id, q)) for q in [b] + companion_solo_requests(b, k)]
            if all(x is not None for x in recs):
                vals.append(sum(x.input_tokens for x in recs) / k)
        out["sep_tok_per_q"] = _mean(vals)
        sub = [r["tokt"] for r in rows if r["para"] == 0 and r["item"] in {i.id for i in t.ns.items[:n_sep]}]
        out["shared_tok_per_q"] = _mean(sub) / k if sub else out["shared_tok_per_q"]
    if out["sep_tok_per_q"] == out["sep_tok_per_q"] and out["sep_tok_per_q"] > 0:
        out["token_saving"] = 1.0 - out["shared_tok_per_q"] / out["sep_tok_per_q"]
    return out


# ============================================================================================ planning (dry run)

def exp_datasets(args, exp: str) -> list[str]:
    return [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else DEFAULT_DS.get(exp, ALL_DS)


def build_plan(args, exps: list[str]) -> dict[str, dict]:
    """exp -> {'techs': [...], 'extra': [Request, ...]}. For n103 the flagged set is not known before scoring, so the
    dry plan uses the truly corrupted items as a stand-in (same request count; the texts of the cleaned pool differ)."""
    plans: dict[str, dict] = {}
    for exp in exps:
        techs: list[RTech] = []
        extra: list[Request] = []
        if exp == "n103b":
            d = b77_audit_dataset(args.audit_pool)
            _rows, extra = b77_audit_requests(d)
            plans[exp] = {"techs": [], "extra": extra, "dataset": {"b77full": len(extra)}}
            continue
        for nm in exp_datasets(args, exp):
            ns = load_ns(nm, args.items)
            if exp == "n101":
                techs += n101_techs(ns, args.items, args.paras)
            elif exp == "n102":
                techs += n102_techs(ns, args.items, args.paras, args.noise)
            elif exp == "n110":
                techs += n110_techs(ns, args.items, args.paras, args.select == "fill")
            elif exp == "n103":
                techs += n103_techs(ns, args.items, args.paras, None)
                extra += n103_pool_scoring_requests(ns, args.flag_mode)
            elif exp == "n104":
                techs += n104_techs(ns, args.items, args.paras)
                extra += sep_requests(ns, args.sep_items)
        plans[exp] = {"techs": techs, "extra": extra}
    return plans


def plan_cost(tasks: list[Task], be, cache, seen: dict | None = None) -> dict:
    """Cache hits / new requests / estimated USD for a task list (no network). Identical requests count once. `seen`
    accumulates request keys across experiments so the incremental cost of a later experiment excludes shared requests."""
    spec = be.spec
    seen = seen if seen is not None else {}
    mine: dict = {}
    for t in tasks:
        mine.setdefault(cache_key(spec.model_id, t.request, t.rep), t)
    fresh = {k: t for k, t in mine.items() if k not in seen}
    seen.update(fresh)
    pending, rep = plan(list(mine.values()), be, cache)
    _p, rep_inc = plan(list(fresh.values()), be, cache)
    return {"requests": len(tasks), "unique": len(mine), "cached": rep.cached, "new": len(pending), "est_usd": rep.est_usd,
            "est_tokens": rep.est_tokens, "est_usd_incremental": rep_inc.est_usd}


def dry_report(plans: dict[str, dict], cache, spec) -> dict:
    be = make_backend(spec, mock=True)
    seen: dict = {}
    summary: dict = {}
    total_inc = 0.0
    for exp, pl in plans.items():
        tasks: list[Task] = []
        per_ds: dict[str, list[Task]] = defaultdict(list)
        for t in pl["techs"]:
            tk, _ = build_tasks(t, {}, t.ns.items)
            tasks += tk
            per_ds[t.dataset] += tk
        tasks += [Task(r, {"tech": f"R8M_{exp}_extra"}) for r in pl["extra"]]
        c = plan_cost(tasks, be, cache, seen)
        summary[exp] = c
        total_inc += c["est_usd_incremental"]
        print(f"[{exp}] requests {c['requests']}  unique {c['unique']}  cached {c['cached']}  new {c['new']}  "
              f"est ${c['est_usd']:.3f} ({c['est_tokens'] / 1e6:.2f}M tokens)  incremental after earlier exps ${c['est_usd_incremental']:.3f}",
              flush=True)
        for ds, tk in per_ds.items():
            d = plan_cost(tk, be, cache, {})
            print(f"      {ds:<10} unique {d['unique']:>6}  new {d['new']:>6}  est ${d['est_usd']:.3f}", flush=True)
        if exp in ("n103", "n104", "n103b"):
            e = plan_cost([Task(r) for r in pl["extra"]], be, cache, {})
            print(f"      stand-alone requests (pool scoring / separate-call baselines): unique {e['unique']}  new {e['new']}  "
                  f"est ${e['est_usd']:.3f}", flush=True)
    print(f"TOTAL est ${sum(s['est_usd'] for s in summary.values()):.3f} (sum of experiments), "
          f"${total_inc:.3f} after de-duplicating requests shared between experiments", flush=True)
    return summary


# ============================================================================================ live / mock execution

BASE_FIELDS = ["exp", "tech", "dataset", "n_options", "n", "comparison", "acc_c", "acc_t", "d_acc", "macro_f1_c", "macro_f1_t",
               "prec_c", "prec_t", "rec_c", "rec_t", "f1pos_c", "f1pos_t", "ap_c", "ap_t", "brier_c", "brier_t",
               "sel_acc80_c", "sel_acc80_t", "conf_mean_c", "conf_mean_t", "d_logp", "ci90_lo", "ci90_hi", "flip", "aa_flip",
               "para_signs", "tok_c", "tok_t", "tok_ratio", "promote", "harm", "promote_floor", "harm_floor", "cost_usd", "hypothesis"]
EXTRA_FIELDS = {
    "n101": ["scheme_c", "scheme_t", "name_follow_c", "name_follow_t", "chance", "aa_tv", "tv"],
    "n102": ["rank_mode", "k_wrong", "noise", "copy_rate_c", "copy_rate_t", "copy_excess", "copy_harm_t", "p_wrong_c", "p_wrong_t",
             "d_p_wrong", "maj_rate_c", "maj_rate_t", "moved_to_wrong_share", "frac_nbr_gold", "n_rows_corrupt", "harm_ratio_vs_rand",
             "n_top1_dup_items", "top1_sim_mean", "copy_excess_nodup", "d_acc_nodup", "d_logp_nodup"],
    "n110": ["noise", "shown_wrong_target", "shown_wrong_mean", "shown_wrong_min", "shown_wrong_max", "shown_wrong_n_mean",
             "shown_S_mean", "items_exact", "acc_bare", "acc_clean"],
    "n103": ["aa_tv"],
    "n104": ["mode", "k", "tv_mean", "tv_p90", "tv_max", "aa_tv", "shared_tok_per_q", "sep_tok_per_q", "token_saving"],
}


async def execute(techs: list[RTech], cache, cap: float, mock: bool = False, concurrency: int = 24):
    res = await asyncio.gather(*(run_technique(t, {}, t.ns.items, cache, alias=ALIAS, mock=mock, cap=cap, concurrency=concurrency)
                                 for t in techs), return_exceptions=True)
    return list(zip(techs, res))


def summarise_results(results, exp: str, extra_fn=None, ctx=None) -> list[dict]:
    aa, aa_tv = {}, {}
    for t, r in results:
        if not isinstance(r, Exception) and t.kind == "aa":
            aa[t.dataset] = summarize(t, r[0], None)["flip"]
            aa_tv[t.dataset] = mean_tv(r[0])
    out = []
    for t, r in results:
        if isinstance(r, Exception):
            print(f"{t.id:<44} ERROR {type(r).__name__}: {str(r)[:160]}", flush=True)
            continue
        if t.kind == "aa":
            continue
        rows, cost, _ = r
        s = summarize(t, rows, aa.get(t.dataset))
        s.update(extras(rows))
        s.update(t.params)
        s.update({"exp": exp, "n_options": len(t.ns.opts), "cost_usd": round(cost, 4), "hypothesis": t.hypothesis,
                  "tok_ratio": s["tok_t"] / max(s["tok_c"], 1), "aa_tv": aa_tv.get(t.dataset), "tv": mean_tv(rows)})
        if extra_fn:
            s.update(extra_fn(t, rows, ctx))
        s["_kind"], s["_ns"] = t.kind, t.ns.name
        out.append(s)
        flag = "PROMOTE+floor" if s["promote_floor"] else ("HARM+floor" if s["harm_floor"] else "-")
        print(f"{t.id:<44} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} dlogp {s['d_logp']:+.3f} [{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] "
              f"tok {s['tok_c']:.0f}->{s['tok_t']:.0f} {flag}", flush=True)
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in rows:
            s = dict(s)
            if "para_signs" in s:
                s["para_signs"] = json.dumps(s["para_signs"])
            w.writerow(s)


def _fields(exp: str) -> list[str]:
    return BASE_FIELDS + EXTRA_FIELDS.get(exp, [])


def post_n102(rows: list[dict]) -> None:
    """harm_ratio_vs_rand = d_logp(top-k) / d_logp(random-k) per dataset: >3 means the nearest neighbours carry the damage."""
    by = {(r["_ns"], r["comparison"]): r for r in rows}
    for r in rows:
        r["harm_ratio_vs_rand"] = float("nan")
        if r["rank_mode"] == "top":
            o = by.get((r["_ns"], f"rand{r['k_wrong']}"))
            if o and o["d_logp"] < -1e-9:
                r["harm_ratio_vs_rand"] = r["d_logp"] / o["d_logp"]


def post_n110(rows: list[dict]) -> None:
    ref = {r["_ns"]: r for r in rows if r["_kind"] == "ref"}
    for r in rows:
        o = ref.get(r["_ns"])
        r["acc_bare"] = o["acc_c"] if o else float("nan")
        r["acc_clean"] = o["acc_t"] if o else float("nan")


async def run_n103(args, cache, mock: bool, out_dir: Path, suffix: str):
    spec = models()[ALIAS]
    flag_rows, rec_rows, all_rows = [], [], []
    for nm in exp_datasets(args, "n103"):
        ns = load_ns(nm, args.items)
        P = 20
        clean, noisy = ns.pool(P), ns.pool(P, 0.30, 1)
        reqs = n103_pool_scoring_requests(ns, args.flag_mode)
        recs = await run_requests(reqs, f"R8M_{nm}_N103_score", cache, args.cap, mock)
        probs = [r.probs for r in recs]
        for fr in flag_stats(probs, noisy[0], clean[0]):
            flag_rows.append({"dataset": nm, "flag_mode": args.flag_mode, **fr})
        flagged = set(flag_items(probs, noisy[0], args.tau))
        print(f"{nm}: flagged {len(flagged)} of {len(probs)} pool items at tau={args.tau}", flush=True)
        techs = n103_techs(ns, args.items, args.paras, flagged)
        res = await execute(techs, cache, args.cap, mock)
        rows = summarise_results(res, "n103")
        all_rows += rows
        d = {r["comparison"]: r for r in rows}
        if {"clean_vs_noisy30", "clean_vs_cleaned", "clean_vs_oracle"} <= set(d):
            a, b, c = d["clean_vs_noisy30"], d["clean_vs_cleaned"], d["clean_vs_oracle"]
            den = a["acc_c"] - a["acc_t"]
            denl = a["d_logp"]
            rec_rows.append({"dataset": nm, "tau": args.tau, "flag_mode": args.flag_mode, "n_flagged": len(flagged),
                             "acc_bare": d.get("bare_vs_gk20_P20", {}).get("acc_c", float("nan")),
                             "acc_clean": a["acc_c"], "acc_noisy30": a["acc_t"], "acc_cleaned": b["acc_t"], "acc_oracle": c["acc_t"],
                             "recovered_share_acc": (b["acc_t"] - a["acc_t"]) / den if den > 0.005 else float("nan"),
                             "oracle_share_acc": (c["acc_t"] - a["acc_t"]) / den if den > 0.005 else float("nan"),
                             "dlogp_noisy30": a["d_logp"], "dlogp_cleaned": b["d_logp"], "dlogp_oracle": c["d_logp"],
                             "recovered_share_logp": 1.0 - b["d_logp"] / denl if denl < -0.005 else float("nan")})
    write_csv(out_dir / f"r8_n103_flags{suffix}.csv", flag_rows,
              ["dataset", "flag_mode", "tau", "n_pool", "n_corrupted", "n_flagged", "tp", "precision", "recall", "clean_dropped_share",
               "noise_after", "auroc", "model_agrees_on_clean"])
    write_csv(out_dir / f"r8_n103_recovery{suffix}.csv", rec_rows,
              ["dataset", "tau", "flag_mode", "n_flagged", "acc_bare", "acc_clean", "acc_noisy30", "acc_cleaned", "acc_oracle",
               "recovered_share_acc", "oracle_share_acc", "dlogp_noisy30", "dlogp_cleaned", "dlogp_oracle", "recovered_share_logp"])
    write_csv(out_dir / f"r8_n103{suffix}.csv", all_rows, _fields("n103"))
    for r in flag_rows:
        print(f"  flags {r['dataset']:<9} tau {r['tau']}: flagged {r['n_flagged']:>4} prec {r['precision']:.2f} rec {r['recall']:.2f} auroc {r['auroc']:.3f}")
    return all_rows


async def run_requests(reqs: list[Request], tech_id: str, cache, cap: float, mock: bool = False, gold=None):
    """Send stand-alone requests through the same cache/budget path as the techniques; returns the Records in order."""
    spec = models()[ALIAS]
    be = make_backend(spec, mock=mock)
    tasks = [Task(r, {"tech": tech_id, "arm": "s", "k": 0, "item_id": f"{tech_id}/{i}", "para": 0,
                      "gold": gold[i] if gold else "", "rep": 0, "req": req_hash(r)}) for i, r in enumerate(reqs)]
    try:
        await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=24, cell_cap_usd=cap)
    finally:
        await be.aclose()
    return [cache.get(cache_key(spec.model_id, r)) for r in reqs]


async def run_n103b(args, cache, mock: bool, out_dir: Path, suffix: str):
    d = b77_audit_dataset(args.audit_pool)
    rows, reqs = b77_audit_requests(d)
    recs = await run_requests(reqs, "R8M_B77_audit", cache, args.cap, mock)
    probs = [r.probs for r in recs]
    flagged, summ = audit_table(rows, probs, args.audit_tau, args.audit_top)
    write_csv(out_dir / f"r8_n103b_b77_audit{suffix}.csv", flagged,
              ["pool_index", "given_label", "model_label", "p_model", "p_given", "rank_of_given", "text"])
    sums = [audit_table(rows, probs, t, 0)[1] for t in (0.5, 0.7, 0.9, 0.99)]
    write_csv(out_dir / f"r8_n103b_summary{suffix}.csv", sums, ["n_pool", "tau", "n_flagged", "flag_rate", "argmax_agrees"])
    print(f"B77 audit: {summ['n_flagged']} of {summ['n_pool']} pool items flagged at tau={args.audit_tau} "
          f"(argmax agrees with the given label on {summ['argmax_agrees']:.1%})", flush=True)
    return flagged


async def run_n104(args, cache, mock: bool, out_dir: Path, suffix: str):
    spec = models()[ALIAS]
    techs, extra = [], []
    for nm in exp_datasets(args, "n104"):
        ns = load_ns(nm, args.items)
        techs += n104_techs(ns, args.items, args.paras)
        extra += sep_requests(ns, args.sep_items)
    await run_requests(extra, "R8M_N104_sep", cache, args.cap, mock)
    res = await execute(techs, cache, args.cap, mock)
    ctx = {"cache": cache, "spec": spec, "sep_items": args.sep_items}
    rows = summarise_results(res, "n104", n104_extra, ctx)
    write_csv(out_dir / f"r8_n104{suffix}.csv", rows, _fields("n104"))
    return rows


async def run_simple(exp: str, args, cache, mock: bool, out_dir: Path, suffix: str):
    techs = []
    for nm in exp_datasets(args, exp):
        ns = load_ns(nm, args.items)
        techs += {"n101": lambda: n101_techs(ns, args.items, args.paras),
                  "n102": lambda: n102_techs(ns, args.items, args.paras, args.noise),
                  "n110": lambda: n110_techs(ns, args.items, args.paras, args.select == "fill")}[exp]()
    res = await execute(techs, cache, args.cap, mock)
    extra = {"n101": n101_extra, "n102": n102_extra, "n110": n110_extra}[exp]
    rows = summarise_results(res, exp, extra)
    {"n102": post_n102, "n110": post_n110}.get(exp, lambda r: None)(rows)
    write_csv(out_dir / f"r8_{exp}{suffix}.csv", rows, _fields(exp))
    return rows


async def main_async(args):
    load_env()
    exps = [e.strip() for e in args.exp.split(",") if e.strip()]
    bad = [e for e in exps if e not in EXPS]
    if bad:
        raise SystemExit(f"unknown experiment(s) {bad}; choose from {EXPS}")
    spec = models()[ALIAS]
    mock = args.mock
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    plans = build_plan(args, exps)
    if args.dry:
        dry_report(plans, cache, spec)
        return None
    # --live / --mock: show the plan first and refuse to start when the estimate exceeds --max-total
    summary = dry_report(plans, cache, spec)
    est = sum(s["est_usd"] for s in summary.values())
    if not mock and est > args.max_total:
        raise SystemExit(f"estimated ${est:.2f} exceeds --max-total ${args.max_total:.2f}; raise it deliberately to continue")
    suffix = "_mock" if mock else ""
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    for exp in exps:
        print(f"==== {exp} ====", flush=True)
        if exp in ("n101", "n102", "n110"):
            await run_simple(exp, args, cache, mock, out_dir, suffix)
        elif exp == "n103":
            await run_n103(args, cache, mock, out_dir, suffix)
        elif exp == "n103b":
            await run_n103b(args, cache, mock, out_dir, suffix)
        elif exp == "n104":
            await run_n104(args, cache, mock, out_dir, suffix)
    cache.flush()
    print(f"spent so far ${cache.total_spend():.3f}")
    return None


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", default="n101,n102,n110,n103,n104", help=f"comma list from {EXPS}")
    ap.add_argument("--datasets", default="", help="override the per-experiment default dataset list")
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--paras", type=int, default=2)
    ap.add_argument("--noise", default="uniform", choices=NOISE_KINDS, help="N102 wrong-label type")
    ap.add_argument("--select", default="gk", choices=("gk", "fill"),
                    help="N110 shown set: gk = prodtransfer gk_arm (S<=20 after the per-label cap); fill = walk down the "
                         "ranking until 20 are shown, so the rate is exactly 10/20/40%%")
    ap.add_argument("--flag-mode", default="bare", choices=("bare", "loo"), help="N103: score pool items bare or with leave-one-out retrieval")
    ap.add_argument("--tau", type=float, default=0.7, help="N103 flag threshold used to rebuild the pool")
    ap.add_argument("--sep-items", type=int, default=40, help="N104: items for which the separate-call baseline is measured")
    ap.add_argument("--audit-pool", type=int, default=200, help="N103b: pool items per class scored")
    ap.add_argument("--audit-tau", type=float, default=0.9)
    ap.add_argument("--audit-top", type=int, default=300)
    ap.add_argument("--cap", type=float, default=1.0, help="per-cell USD cap passed to the runner")
    ap.add_argument("--max-total", type=float, default=3.0, help="--live refuses to start if the estimate exceeds this")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--dry", action="store_true", help="plan only: cache hits, new requests, estimated cost (no calls)")
    ap.add_argument("--live", action="store_true", help="PAID: send the uncached requests to the real backend")
    ap.add_argument("--mock", action="store_true", help="free smoke test with the mock backend and cache_mock.sqlite")
    return ap


def main() -> None:
    a = make_parser().parse_args()
    if not (a.dry or a.live or a.mock):
        a.dry = True
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
