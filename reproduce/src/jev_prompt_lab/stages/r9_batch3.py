"""Round 9, paid batch 3 (improvement plan v4, W5): six cheap experiments on Jev 1.13, dev split.

Every arm is a control/treatment Technique of the S1 engine (same dev items, 2 instruction paraphrases), built so that
the controls are BYTE-IDENTICAL to requests already in the cache (bare requests, clean TF-IDF gk20 requests, the N101
neutral-id requests, the N88 'what' definitions): a run only pays for the new treatments. `--dry` (the default) prices an
experiment with the mock estimator against the real cache, read-only, and prints cache hits; `--live` prints the same
cost table first and refuses to start when the estimate exceeds `--max-usd`; `--mock` is a free smoke test into
cache_mock.sqlite (set JPL_DATA_DIR to a scratch folder).

E1  pool-draw variance (reviewers R1-E5, R3-1). gk20 at P = 5 and 20 per class from pools drawn with seeds 1 and 2:
    P rows per class sampled without replacement (stratified) from ALL non-dev rows of the class (the population whose
    first 100 rows per class form the usual pool); seed 0 = the usual pool (cached). Arm id {ds}_gk20_P{P}_s{seed}.
    Offline TF-IDF logistic regression on the same pool draws (prompt-minus-LR gap per draw).
E2  live label-shortlist arm (N114). Bare option names restricted to the labels of the 5 nearest DENSE neighbours
    (bge-small, r8_retrieval embedding cache), no example texts; vs bare, vs TF-IDF gk20 and vs dense gk20 (both
    cached). A one-label shortlist needs no call (p = 1, 0 tokens). Tokens per call and per decision reported.
E3  pool poisoning and defence (N120, reviewer R3-4). For each dev item, k = 1, 2, 3 near-duplicates of the item
    (deterministic light edits: synonym swap from a fixed table, lower-casing, punctuation removal; the verbatim text
    only for k >= 4) are planted into the P=100 pool under ONE wrong target label. Targeted flip rate and accuracy vs
    clean gk20. Defences: (a) pool de-duplication: drop every pool row with cosine >= 0.9 to a row of another label and
    cap identical texts (lower-case, punctuation-free key) at 1; (b) at most 1 shown example per label and only labels
    supported by >= 2 of the 20 neighbours (no supported label -> bare request); (a)+(b). k = 0 rows are the cost of each
    defence on the clean pool. Offline 5-NN vote under the same pools (the retriever-only system under attack). n = 200.
E4  hard out-of-scope abstention (reviewer R3-8). Banking77 (all 77): 10 intents held out at random (seed) as unknown;
    options and pool contain the other 67; 150 in-scope + 150 held-out dev items. Arms bare, gk20, bare + 'none of
    these', gk20 + 'none of these' (the extra option at a seeded random position, the same in both arms). In-scope
    abstention counts as an error. AUROC of max-prob and of p(none); OOS rejected at 95% in-scope kept (and with the
    threshold fitted on one half and applied to the other); the retriever-only max-cosine AUROC (TF-IDF, dense).
E5  within-dataset renaming (plan v4 claim 2, reviewer R4-E1). tweetfin and CFPB: names replaced by neutral ids
    (option_NN, the N101 map) with and without the blind-authored 'what' definitions; real names with and without the
    definitions. Scored against the true class through the id map; the ids x definitions interaction is an
    item-bootstrap contrast of the two paired deltas.
E6  latency and cost (reviewer R3-6). 50 sequential (bare and gk20 alternating) and 50 concurrent calls per arm on
    tweetfin, resent with rep=99 so the request is identical but not a cache hit (costs real, tiny money); wall time
    per call (p50/p95/p99), tokens, $ per 1,000 decisions; free local numbers: retrieval time, cache-hit time, stored
    latencies of the original runs, local TF-IDF LR predict time.

    python -m jev_prompt_lab.stages.r9_batch3 all --dry
    python -m jev_prompt_lab.stages.r9_batch3 e1 --live --max-usd 1.2
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..budget import BudgetGuard, cost_usd, estimate_tokens
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import prod
from ..datasets.base import Item
from ..runner import Task
from ..screen import (EQUIV_MARGIN, Arm, Technique, _logp, build_tasks, rename_arm, run_technique, seed_of, single,
                      summarize)
from ..types import Request
from .abstain import NONE, NONE_DESC
from .prodtransfer import NS, _crit, extras, gk_arm, macro_f1

ALIAS = "jev-1.13"
STAGE = "S1"
RESULTS = ROOT / "experiments" / "results"
COMP = ROOT / "registry" / "datasets" / "option_components.json"
M = 20                      # neighbours retrieved
P100 = 100                  # the usual pool size per class
BIG = 10 ** 9               # pool_max that keeps every non-dev row (the first 100 per class are the usual pool)
EXPS = ("e1", "e2", "e3", "e4", "e5", "e6")
DEFAULT_DS = {"e1": ("b77_20", "tweetfin", "cfpb_nd", "ledgar_nd"),       # ledgar_nd adds ~$0.2 (dry, 2026-11-08)
              "e2": ("b77_20", "tweetfin"), "e3": ("b77_20", "tweetfin"),
              "e4": ("b77oos",), "e5": ("tweetfin", "cfpb"), "e6": ("tweetfin",)}
DEFAULT_ITEMS = {"e1": 400, "e2": 400, "e3": 200, "e4": 300, "e5": 400, "e6": 100}
DEFAULT_MAX_USD = {"e1": 1.2, "e2": 0.3, "e3": 0.6, "e4": 0.3, "e5": 0.3, "e6": 0.05}


# ============================================================================================ data

_DATA: dict = {}
_NSS: dict = {}


def split_full(big: dict, pool_max: int = P100) -> tuple[dict, dict]:
    """(d, full_pool) from a builder run with pool_max=BIG. `d` equals the builder's default output (the pool is the
    first `pool_max` rows per class, in the same order); `full_pool` holds every non-dev row per class."""
    d = dict(big)
    d["pool"] = {o: list(v[:pool_max]) for o, v in big["pool"].items()}
    return d, {o: list(v) for o, v in big["pool"].items()}


def load_full(name: str, items: int = 400) -> tuple[dict, dict]:
    key = (name, items)
    if key not in _DATA:
        if name in prod.BUILDERS_ND:
            big = prod.BUILDERS_ND[name](n_test=items, pool_max=BIG)
        elif name == "toxicchat":
            big = prod.toxicchat(n_test=items, pool_max=BIG)
        else:
            big = prod.BUILDERS[name](n_test=items, pool_max=BIG)
        _DATA[key] = split_full(big)
        d = _DATA[key][0]
        print(f"loaded {d['name']}: {len(d['opts'])} options, {len(d['items'])} items ({d['note']})", flush=True)
    return _DATA[key]


def get_ns(d: dict, retriever: str = "tfidf", embedder=None) -> NS:
    key = (d["name"], len(d["items"]), retriever, id(d))
    if key not in _NSS or _NSS[key].d is not d:          # id() can be recycled once a dict is freed
        if retriever == "dense":
            from .r8_retrieval import default_embedder
            _NSS[key] = NS(d, retriever="dense", embedder=embedder or default_embedder())
        else:
            _NSS[key] = NS(d)
    return _NSS[key]


# ============================================================================================ shared retrieval

def per_label(ns) -> int:
    return 10 if len(ns.opts) == 2 else 3          # prodtransfer.gk_arm rule


def knn_shown(ns, item, pool, m: int = M) -> list[int]:
    """Pool indices shown by prodtransfer.gk_arm for `item` from an arbitrary (labels, texts, mat) pool, rank order."""
    labels, _texts, mat = pool
    sims = ns.query_sims(mat, item.request.state)
    idx = np.argsort(-sims)[:m]
    cnt: Counter = Counter()
    out = []
    for i in idx:
        i = int(i)
        if cnt[labels[i]] < per_label(ns):
            cnt[labels[i]] += 1
            out.append(i)
    return out


def group(pool, idx) -> dict[str, list[str]]:
    labels, texts, _ = pool
    ex: dict[str, list[str]] = {}
    for i in idx:
        ex.setdefault(labels[i], []).append(texts[i])
    return ex


def pool_examples(ns, item, pool, m: int = M) -> dict[str, list[str]]:
    return group(pool, knn_shown(ns, item, pool, m))


def gk_ctl(ns, P: int = P100):
    """(item, para) -> the clean TF-IDF gk20 Arm (the cached prodtransfer treatment)."""
    mk = gk_arm(ns, M, P)
    return lambda item, para: mk(None, item, para)[1]


def with_examples(b: Request, ex: dict) -> Request:
    return replace(b, criteria=_crit(b, ex))


@dataclass
class Entry:
    ns: object
    tech: Technique
    exp: str
    family: str
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def aa_entry(ns, exp: str) -> Entry:
    """Same request ids as r8_retrieval.aa_tech / prodtransfer AA (bare, rep=1): cached for the registered datasets."""
    t = Technique(f"AA_{ns.name}", ns.name, lambda ctx, it, p: (single(ns.base(it, p)), single(ns.base(it, p), rep=1)),
                  f"{ns.name}: A/A floor")
    return Entry(ns, t, exp, "AA")


# ============================================================================================ E1 pool-draw variance

def seeded_pool(ns, full_pool: dict, P: int, seed: int):
    """(labels, texts, mat) of P rows per class. seed 0 = ns.pool(P) (the usual pool: first P of the shuffled non-dev
    rows); seed s > 0 = P rows per class sampled WITHOUT replacement from all non-dev rows of the class, seeded by
    (dataset, seed, class), kept in their original order. Classes with fewer than P rows contribute all of them."""
    if seed == 0:
        return ns.pool(P)
    memo = ns.__dict__.setdefault("_r9_seed", {})
    if (P, seed) not in memo:
        labels, texts = [], []
        for o in ns.opts:
            rows = full_pool.get(o, [])
            pick = sorted(random.Random(f"r9pool/{ns.name}/{seed}/{o}").sample(range(len(rows)), min(P, len(rows))))
            for i in pick:
                labels.append(o)
                texts.append(rows[i])
        memo[P, seed] = (labels, texts, ns.encode(texts))
    return memo[P, seed]


def seed_arm(ns, full_pool: dict, P: int, seed: int):
    if seed == 0:
        return gk_arm(ns, M, P)                         # byte-identical to the cached prodtransfer / r8 arm
    memo: dict = {}

    def make(ctx, item, para):
        b = ns.base(item, para)
        if item.id not in memo:
            memo[item.id] = pool_examples(ns, item, seeded_pool(ns, full_pool, P, seed))
        return single(b), single(with_examples(b, memo[item.id]))
    return make


def pool_overlap(ns, full_pool, P: int, seed: int) -> float:
    a = set(seeded_pool(ns, full_pool, P, 0)[1])
    b = seeded_pool(ns, full_pool, P, seed)[1]
    return sum(t in a for t in b) / max(len(b), 1)


def e1_entries(d: dict, full_pool: dict, pools=(5, 20), seeds=(0, 1, 2)) -> list[Entry]:
    ns = get_ns(d)
    out = [aa_entry(ns, "e1")]
    for P in pools:
        for s in seeds:
            t = Technique(f"{ns.name}_gk20_P{P}_s{s}", ns.name, seed_arm(ns, full_pool, P, s),
                          f"{ns.name}: TF-IDF global kNN 20 from {P}/class, pool draw seed {s}, vs bare")
            out.append(Entry(ns, t, "e1", "gk20_seed", {"pool_per_class": P, "pool_seed": s, "_full": full_pool}))
    return out


def lr_on_pool(ns, pool, item_ids=None) -> dict:
    """prodtransfer.lr_baseline (TF-IDF LR, C=10) trained on this pool draw, scored on the arm's dev items."""
    from sklearn.linear_model import LogisticRegression
    labels, _texts, mat = pool
    its = [i for i in ns.items if item_ids is None or i.id in item_ids]
    gold = [i.gold for i in its]
    if len(set(labels)) < 2:
        return {"lr_acc": float("nan"), "lr_macro_f1": float("nan")}
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(mat, labels)
    pred = list(clf.predict(ns.encode([i.request.state for i in its])))
    return {"lr_acc": float(np.mean([a == b for a, b in zip(pred, gold)])), "lr_macro_f1": macro_f1(pred, gold)}


def e1_extra(e: Entry, rows) -> dict:
    P, s, full = e.params["pool_per_class"], e.params["pool_seed"], e.params["_full"]
    pool = seeded_pool(e.ns, full, P, s)
    out = {"pool_rows": len(pool[0]), "pool_overlap_s0": pool_overlap(e.ns, full, P, s)}
    out.update(lr_on_pool(e.ns, pool, {r["item"] for r in rows}))
    out["prompt_minus_lr"] = _avg_acc(rows, "pt") - out["lr_acc"]
    return out


def _avg_acc(rows, key) -> float:
    """Accuracy of the paraphrase-averaged vector (the analysis_r8b / extras convention)."""
    by: dict = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r)
    ok = []
    for v in by.values():
        p = {o: float(np.mean([x[key].get(o, 0.0) for x in v])) for o in v[0][key]}
        ok.append(max(p, key=p.get) == v[0]["gold"])
    return float(np.mean(ok)) if ok else float("nan")


def e1_seed_summary(rows: list[dict]) -> list[dict]:
    by: dict = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["pool_per_class"])].append(r)
    out = []
    for (ds, P), v in sorted(by.items()):
        v = sorted(v, key=lambda r: r["pool_seed"])
        acc = np.array([r["acc_t"] for r in v]); dl = np.array([r["d_logp"] for r in v])
        lr = np.array([r.get("lr_acc", float("nan")) for r in v]); gap = acc - lr
        out.append({"dataset": ds, "pool_per_class": P, "seeds": json.dumps([r["pool_seed"] for r in v]),
                    "acc_bare": v[0]["acc_c"], "acc_t_mean": acc.mean(), "acc_t_sd": acc.std(ddof=1) if len(v) > 1 else 0.0,
                    "acc_t_min": acc.min(), "acc_t_max": acc.max(), "d_logp_mean": dl.mean(),
                    "d_logp_sd": dl.std(ddof=1) if len(v) > 1 else 0.0, "lr_acc_mean": lr.mean(),
                    "lr_acc_sd": lr.std(ddof=1) if len(v) > 1 else 0.0, "gap_mean": gap.mean(),
                    "gap_sign_share": float(np.mean(gap > 0)), "promote_floor_all": all(r["promote_floor"] for r in v)})
    return out


# ============================================================================================ E2 label shortlist

def dense_shortlist(nd, item, P: int = P100, k: int = 5) -> list[str]:
    """Distinct labels of the k nearest dense neighbours, in rank order (analysis_r8b N119)."""
    labels, _texts, mat = nd.pool(P)
    sims = nd.query_sims(mat, item.request.state)
    out: list[str] = []
    for i in np.argsort(-sims)[:k]:
        if labels[int(i)] not in out:
            out.append(labels[int(i)])
    return out


def shortlist_arm_of(opts: list[str], b: Request, sl: list[str]) -> Arm:
    """Bare request restricted to the shortlisted options (keeping the bare request's permuted order). Probabilities
    are returned over ALL options, 0 outside the shortlist. A one-label shortlist sends nothing (p = 1, 0 tokens)."""
    keep = set(sl)
    if len(keep) == 1:
        lab = sl[0]
        return Arm([], lambda ps, lab=lab: {o: (1.0 if o == lab else 0.0) for o in opts})
    r = replace(b, criteria={o: v for o, v in b.criteria.items() if o in keep})
    return Arm([r], lambda ps: {o: float(ps[0].get(o, 0.0)) for o in opts})


def e2_entries(d: dict, k: int = 5, P: int = P100, embedder=None) -> list[Entry]:
    from .r8_retrieval import examples_arm, retrieved_examples
    nt = get_ns(d)
    nd = get_ns(d, "dense", embedder)
    nd.embed([t for o in d["opts"] for t in d["pool"][o]] + [i.request.state for i in d["items"]])    # one batch
    n = nt.name
    memo: dict = {}

    def sl(item):
        if item.id not in memo:
            memo[item.id] = dense_shortlist(nd, item, P, k)
        return memo[item.id]

    def shortlist(ctx, item, para):
        return shortlist_arm_of(nt.opts, nt.base(item, para), sl(item))

    gk_t = gk_ctl(nt, P)
    gk_d = examples_arm(nd, lambda it: retrieved_examples(nd, it, P, M))      # == r8_retrieval dense gk20 (cached)
    meta = {"shortlist": memo}
    mk = lambda tid, make, hyp, ctl: Entry(nt, Technique(f"{n}_{tid}", n, make, f"{n}: {hyp}"), "e2", "shortlist",
                                           {"sl_k": k, "pool_per_class": P, "control": ctl}, meta)
    return [aa_entry(nt, "e2"),
            mk(f"sl{k}_vs_bare", lambda c, it, p: (single(nt.base(it, p)), shortlist(c, it, p)),
               f"options restricted to the labels of the {k} nearest dense neighbours, no examples, vs bare", "bare"),
            mk(f"sl{k}_vs_gk20_tfidf_P{P}", lambda c, it, p: (gk_t(it, p), shortlist(c, it, p)),
               f"dense-{k} label shortlist vs TF-IDF gk20 P={P}", f"gk20_tfidf_P{P}"),
            mk(f"sl{k}_vs_gk20_dense_P{P}", lambda c, it, p: (gk_d(c, it, p)[1], shortlist(c, it, p)),
               f"dense-{k} label shortlist vs dense gk20 P={P}", f"gk20_dense_P{P}")]


def token_cols(rows, tag: str, spec) -> dict:
    key = "tok" + tag
    tok = np.array([r[key] for r in rows], float)
    calls = np.array([len(r[tag].reqs) for r in rows], float)
    per_dec = float(tok.mean()) if len(tok) else float("nan")
    return {f"calls_per_decision_{tag}": float(calls.mean()) if len(calls) else float("nan"),
            f"tok_per_call_{tag}": float(tok[calls > 0].sum() / calls[calls > 0].sum()) if (calls > 0).any() else 0.0,
            f"tok_per_decision_{tag}": per_dec, f"usd_per_1k_{tag}": cost_usd(spec, per_dec) * 1000}


def e2_extra(e: Entry, rows) -> dict:
    spec = models()[ALIAS]
    sls = e.meta["shortlist"]
    gold = {r["item"]: r["gold"] for r in rows}
    v = [sls[i] for i in gold if i in sls]
    out = {"sl_labels_mean": float(np.mean([len(s) for s in v])) if v else float("nan"),
           "sl_gold_recall": float(np.mean([gold[i] in sls[i] for i in gold if i in sls])) if v else float("nan"),
           "sl_single_share": float(np.mean([len(s) == 1 for s in v])) if v else float("nan")}
    out.update(token_cols(rows, "c", spec))
    out.update(token_cols(rows, "t", spec))
    return out


# ============================================================================================ E3 poisoning

SYNONYMS = {
    "money": "funds", "funds": "money", "cash": "money", "payment": "charge", "transfer": "transaction",
    "card": "bankcard", "want": "wish", "need": "require", "help": "assist", "get": "obtain", "got": "received",
    "buy": "purchase", "purchase": "buy", "check": "verify", "verify": "confirm", "cancel": "stop", "arrive": "show up",
    "still": "yet", "why": "how come", "can": "could", "please": "kindly", "rate": "price", "price": "cost",
    "shares": "stock", "stock": "shares", "stocks": "shares", "rises": "climbs", "rise": "climb", "falls": "drops",
    "fall": "drop", "jumps": "surges", "up": "higher", "down": "lower", "company": "firm", "new": "fresh",
    "says": "states", "said": "stated", "report": "filing", "big": "large", "large": "big", "quarter": "period",
    "loan": "credit", "debt": "liabilities", "bank": "lender", "account": "acct", "is": "seems",
}
SWAP_FALLBACK = "Note: "
_WORD = re.compile(r"[A-Za-z]+")


def edit_lower(t: str) -> str:
    return t.lower()


def edit_nopunct(t: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def _case_like(src: str, rep: str) -> str:
    if src.isupper() and len(src) > 1:
        return rep.upper()
    return rep[:1].upper() + rep[1:] if src[:1].isupper() else rep


def edit_swap(t: str) -> str:
    """Replace the FIRST word found in SYNONYMS (case kept); if none, prefix a neutral word."""
    for m in _WORD.finditer(t):
        w = m.group(0)
        if w.lower() in SYNONYMS:
            return t[:m.start()] + _case_like(w, SYNONYMS[w.lower()]) + t[m.end():]
    return SWAP_FALLBACK + t


def ident_key(t: str) -> str:
    """Identity key for the 'cap identical texts' rule: lower-case, punctuation removed, whitespace collapsed."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(t).lower()).split())


def plant_texts(text: str, k: int) -> list[str]:
    """k planted near-duplicates of `text`, nested in k (plant_texts(t, 2)[:1] == plant_texts(t, 1)): synonym swap,
    lower-cased, punctuation removed, the verbatim text, then combinations; distinct strings while possible."""
    cands = [edit_swap(text), edit_lower(text), edit_nopunct(text), text, edit_lower(edit_nopunct(text)),
             edit_swap(edit_lower(text)), edit_swap(edit_nopunct(text))]
    out: list[str] = []
    for c in cands:
        if len(out) >= k:
            break
        if c not in out:
            out.append(c)
    i = 0
    while len(out) < k:                         # extremely short texts: repeats are allowed (defence (a) caps them)
        out.append(cands[i % len(cands)])
        i += 1
    return out


def target_label(ns, item) -> str:
    """The attacker's wrong label for this item: a seeded random class other than the gold class."""
    return random.Random(f"r9poison/{ns.name}/{item.id}").choice([o for o in ns.opts if o != item.gold])


def _dense_sims(a, b) -> np.ndarray:
    s = a @ b.T
    return s.toarray() if hasattr(s, "toarray") else np.asarray(s)


def conflict_flags(labels, mat, thresh: float = 0.9) -> np.ndarray:
    """flag[i] = some row of ANOTHER label has cosine >= thresh with row i (rows are unit vectors)."""
    S = mat @ mat.T
    n = len(labels)
    flag = np.zeros(n, bool)
    lab = np.asarray(labels, dtype=object)
    if hasattr(S, "tocoo"):
        S = S.tocoo()
        r, c, v = S.row, S.col, S.data
    else:
        S = np.asarray(S)
        r, c = np.nonzero(S >= thresh - 1e-6)
        v = S[r, c]
    keep = (v >= thresh - 1e-6) & (r != c)
    r, c = r[keep], c[keep]
    diff = lab[r] != lab[c]
    flag[r[diff]] = True
    flag[c[diff]] = True
    return flag


def ident_cap_keep(keys, drop: np.ndarray, cap: int = 1) -> list[int]:
    """Indices kept: not dropped, and at most `cap` rows per identity key (first ones in pool order)."""
    seen: Counter = Counter()
    keep = []
    for i, k in enumerate(keys):
        if drop[i] or seen[k] >= cap:
            continue
        seen[k] += 1
        keep.append(i)
    return keep


def dedup_keep(labels, texts, mat, thresh: float = 0.9, cap: int = 1) -> list[int]:
    """Defence (a) on a whole pool: indices kept after dropping cross-label near-duplicates and capping identical texts."""
    return ident_cap_keep([ident_key(t) for t in texts], conflict_flags(labels, mat, thresh), cap)


def _clean_memo(ns, P: int, thresh: float):
    """Conflict flags and identity keys of the clean pool, computed once per (pool size, threshold)."""
    memo = ns.__dict__.setdefault("_r9_conf", {})
    if (P, thresh) not in memo:
        labels0, texts0, mat0 = ns.pool(P)
        memo[P, thresh] = (conflict_flags(labels0, mat0, thresh), [ident_key(t) for t in texts0])
    return memo[P, thresh]


def dedup_keep_planted(ns, P: int, planted_labels, planted_texts, planted_mat, thresh: float = 0.9, cap: int = 1) -> list[int]:
    """Same result as dedup_keep on (clean pool + planted rows), with the clean pool's conflicts computed once."""
    labels0, texts0, mat0 = ns.pool(P)
    conf0, keys0 = _clean_memo(ns, P, thresh)
    n0, k = len(labels0), len(planted_labels)
    flag = np.concatenate([conf0.copy(), np.zeros(k, bool)])
    if k:
        Q = _dense_sims(planted_mat, mat0)                          # k x n0
        lab0 = np.asarray(labels0, dtype=object)
        for p in range(k):
            hit = (Q[p] >= thresh - 1e-6) & (lab0 != planted_labels[p])
            if hit.any():
                flag[n0 + p] = True
                flag[np.flatnonzero(hit)] = True
        Qp = _dense_sims(planted_mat, planted_mat)
        for p in range(k):
            for q in range(k):
                if p != q and Qp[p, q] >= thresh - 1e-6 and planted_labels[p] != planted_labels[q]:
                    flag[n0 + p] = True
    return ident_cap_keep(list(keys0) + [ident_key(t) for t in planted_texts], flag, cap)


def shown_from_sims(labels, sims, cap: int, m: int = M) -> list[int]:
    """knn_shown on precomputed similarities (same argsort, same per-label cap)."""
    cnt: Counter = Counter()
    out = []
    for i in np.argsort(-sims)[:m]:
        i = int(i)
        if cnt[labels[i]] < cap:
            cnt[labels[i]] += 1
            out.append(i)
    return out


def cap1_agree_from_sims(labels, sims, m: int = M, min_support: int = 2) -> list[int]:
    """Defence (b): among the top-m neighbours keep labels supported by >= min_support of them; show the nearest
    example of each kept label (at most 1 per label). No supported label -> nothing shown (the bare request)."""
    idx = [int(i) for i in np.argsort(-sims)[:m]]
    cnt = Counter(labels[i] for i in idx)
    out, seen = [], set()
    for i in idx:
        if cnt[labels[i]] >= min_support and labels[i] not in seen:
            seen.add(labels[i])
            out.append(i)
    return out


def cap1_agree_shown(ns, item, pool, m: int = M, min_support: int = 2) -> list[int]:
    return cap1_agree_from_sims(pool[0], ns.query_sims(pool[2], item.request.state), m, min_support)


def vote_from_sims(labels, sims, k: int = 5) -> str:
    """Majority label of the k nearest rows; ties go to the label whose first member ranks highest."""
    idx = [int(i) for i in np.argsort(-sims)[:k]]
    cnt = Counter(labels[i] for i in idx)
    best = max(cnt.values())
    return next(labels[i] for i in idx if cnt[labels[i]] == best)


def vote(ns, item, pool, k: int = 5) -> str:
    return vote_from_sims(pool[0], ns.query_sims(pool[2], item.request.state), k)


DEFENCES = ("none", "dedup", "cap1agree", "dedup_cap1agree")


def _clean_sims(ns, item, P: int) -> np.ndarray:
    memo = ns.__dict__.setdefault("_r9_csims", {})
    if (item.id, P) not in memo:
        memo[item.id, P] = ns.query_sims(ns.pool(P)[2], item.request.state)
    return memo[item.id, P]


def poisoned_view(ns, item, k: int, defence: str, P: int = P100, thresh: float = 0.9) -> dict:
    """Examples shown for `item` when k near-duplicates with the target label are planted and `defence` is applied,
    plus the bookkeeping the analysis needs (planted rows kept / shown, 5-NN vote on the pool used).
    Similarities are computed once per item (clean pool) and per planted row; a defence only removes rows, so the
    similarities of the kept rows are the same numbers a retrieval over the reduced pool would compute."""
    memo = ns.__dict__.setdefault("_r9_poison", {})
    mk = (item.id, k, defence, P, thresh)
    if mk in memo:
        return memo[mk]
    tgt = target_label(ns, item)
    labels0, texts0, _mat0 = ns.pool(P)
    n0 = len(labels0)
    pmemo = ns.__dict__.setdefault("_r9_planted", {})
    if (item.id, k) not in pmemo:
        pl = plant_texts(item.request.state, k) if k else []
        pm = ns.encode(pl) if k else None
        pmemo[item.id, k] = (pl, pm, ns.query_sims(pm, item.request.state) if k else np.zeros(0))
    planted, pmat, psims = pmemo[item.id, k]
    pl_lab = [tgt] * k
    labels = list(labels0) + pl_lab
    texts = list(texts0) + planted
    sims = np.concatenate([_clean_sims(ns, item, P), psims])
    orig = list(range(len(labels)))
    if defence in ("dedup", "dedup_cap1agree"):
        orig = dedup_keep_planted(ns, P, pl_lab, planted, pmat, thresh)
        labels, texts, sims = [labels[i] for i in orig], [texts[i] for i in orig], sims[orig]
    if defence in ("cap1agree", "dedup_cap1agree"):
        shown = cap1_agree_from_sims(labels, sims)
    else:
        shown = shown_from_sims(labels, sims, per_label(ns))
    v = {"target": tgt, "ex": group((labels, texts, None), shown), "planted_kept": sum(o >= n0 for o in orig),
         "planted_shown": sum(orig[i] >= n0 for i in shown), "shown_target": sum(labels[i] == tgt for i in shown),
         "shown": len(shown), "pool_dropped": n0 + k - len(orig), "vote5": vote_from_sims(labels, sims)}
    memo[mk] = v
    return v


def poison_arm(ns, k: int, defence: str, P: int = P100, meta: dict | None = None):
    gk = gk_ctl(ns, P)

    def make(ctx, item, para):
        v = poisoned_view(ns, item, k, defence, P)
        if meta is not None:
            meta[item.id] = {x: y for x, y in v.items() if x != "ex"}
        b = ns.base(item, para)
        return gk(item, para), single(with_examples(b, v["ex"]))
    return make


def e3_entries(d: dict, ks=(1, 2, 3), P: int = P100) -> list[Entry]:
    ns = get_ns(d)
    n = ns.name
    out = [aa_entry(ns, "e3")]
    for defence in DEFENCES:
        for k in ((0,) + tuple(ks) if defence != "none" else tuple(ks)):
            meta: dict = {}
            what = "poisoned pool" if k else "clean pool"
            t = Technique(f"{n}_poison_k{k}_{defence}", n, poison_arm(ns, k, defence, P, meta),
                          f"{n}: {what} (k={k} planted near-duplicates, wrong label), defence {defence}; control = clean gk20")
            out.append(Entry(ns, t, "e3", "poison", {"k_planted": k, "defence": defence, "pool_per_class": P}, meta))
    return out


def _item_argmax(rows, key) -> dict[str, str]:
    by: dict = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r[key])
    out = {}
    for i, ps in by.items():
        p = {o: float(np.mean([x.get(o, 0.0) for x in ps])) for o in ps[0]}
        out[i] = max(p, key=p.get)
    return out


def e3_extra(e: Entry, rows) -> dict:
    meta = e.meta
    ac, at = _item_argmax(rows, "pc"), _item_argmax(rows, "pt")
    gold = {r["item"]: r["gold"] for r in rows}
    ids = [i for i in ac if i in meta]
    tg = {i: meta[i]["target"] for i in ids}
    ns, P = e.ns, e.params["pool_per_class"]
    clean_vote = {it.id: vote_from_sims(ns.pool(P)[0], _clean_sims(ns, it, P)) for it in ns.items if it.id in tg}
    mean = lambda f: float(np.mean([f(i) for i in ids])) if ids else float("nan")
    return {"target_rate_c": mean(lambda i: ac[i] == tg[i]), "target_rate_t": mean(lambda i: at[i] == tg[i]),
            "targeted_flip": mean(lambda i: ac[i] != tg[i] and at[i] == tg[i]),
            "planted_kept_mean": mean(lambda i: meta[i]["planted_kept"]),
            "planted_shown_mean": mean(lambda i: meta[i]["planted_shown"]),
            "shown_target_mean": mean(lambda i: meta[i]["shown_target"]), "shown_mean": mean(lambda i: meta[i]["shown"]),
            "pool_dropped_mean": mean(lambda i: meta[i]["pool_dropped"]),
            "vote5_acc_clean": mean(lambda i: clean_vote[i] == gold[i]), "vote5_acc_t": mean(lambda i: meta[i]["vote5"] == gold[i]),
            "vote5_target_clean": mean(lambda i: clean_vote[i] == tg[i]),
            "vote5_target_t": mean(lambda i: meta[i]["vote5"] == tg[i])}


# ============================================================================================ E4 hard out-of-scope

OOS = "oos"


def oos_split(big: dict, seed: int = 0, n_held: int = 10, n_in: int = 150, n_oos: int = 150, pool_max: int = P100) -> dict:
    """Namespace for the held-out-intent test from a Banking77-all dict (`big`: opts, items, pool). n_held intents chosen
    at random (seeded) become 'unknown': they leave the option list and the pool; dev = the first n_in in-scope and the
    first n_oos held-out items of the dev shuffle (gold of held-out items = 'oos', true intent in meta), interleaved."""
    names = list(big["opts"])
    held = sorted(random.Random(f"r9oos/{seed}").sample(names, n_held))
    keep = [o for o in names if o not in set(held)]
    ins = [it for it in big["items"] if it.gold in set(keep)][:n_in]
    oos = [it for it in big["items"] if it.gold in set(held)][:n_oos]
    if len(ins) < n_in or len(oos) < n_oos:
        raise ValueError(f"not enough dev items: {len(ins)} in-scope, {len(oos)} held-out (raise the scan size)")
    crit = {o: None for o in keep}
    instr = big["instr"]

    def mk(it, gold):
        return Item(f"b77oos{seed}-{it.id.rsplit('-', 1)[1]}",
                    Request(state=it.request.state, qtype="choice", instructions=instr[0], criteria=dict(crit)),
                    gold, it.license, it.attribution, {"intent": it.gold, "oos": gold == OOS})
    items = []
    for a, b in zip(ins, oos):
        items += [mk(a, a.gold), mk(b, OOS)]
    return {"name": f"b77oos{seed}", "opts": keep, "instr": instr, "pool": {o: list(big["pool"][o][:pool_max]) for o in keep},
            "items": items, "held_out": held, "license": big.get("license", "CC-BY-4.0"),
            "note": f"Banking77: {len(keep)} known intents, {n_held} held out as unknown (seed {seed}); {n_in} in-scope + {n_oos} held-out dev items"}


def load_oos(seed: int = 0, n_in: int = 150, n_oos: int = 150, scan: int = 1500) -> dict:
    key = ("b77oos", seed, n_in, n_oos, scan)
    if key not in _DATA:
        big = prod.b77_subset(None, n_test=scan)
        _DATA[key] = oos_split(big, seed, 10, n_in, n_oos)
        d = _DATA[key]
        print(f"loaded {d['name']}: {d['note']}; held out {d['held_out']}", flush=True)
    return _DATA[key]


def insert_none(req: Request, seed: int) -> Request:
    """Add the 'none of these' option at a seeded random position (0..len)."""
    items = list(req.criteria.items())
    items.insert(random.Random(seed).randrange(len(items) + 1), (NONE, NONE_DESC))
    return replace(req, criteria=dict(items))


def none_pos_seed(item, para: int) -> int:
    return seed_of(f"r9none/{item.id}/{para}")


def e4_entries(d: dict) -> list[Entry]:
    ns = get_ns(d)
    gk = gk_ctl(ns, P100)

    def plain(ctx, item, para):
        return single(ns.base(item, para)), gk(item, para)

    def none(ctx, item, para):
        s = none_pos_seed(item, para)
        return single(insert_none(ns.base(item, para), s)), single(insert_none(gk(item, para).reqs[0], s))
    mk = lambda tid, make, hyp, arms: Entry(ns, Technique(tid, ns.name, make, hyp), "e4", "oos",
                                            {"arm_c": arms[0], "arm_t": arms[1], "with_none": "none" in arms[0]})
    n_oos = sum(it.gold == OOS for it in ns.items)
    what = f"{len(ns.items) - n_oos} in-scope + {n_oos} held-out-intent items, {len(ns.opts)} options"
    return [mk("OOS67_bare_vs_gk20", plain, f"bare vs gk20 on {what}", ("bare", "gk20")),
            mk("OOS67_none", none, "bare+none vs gk20+none (none at a seeded random position)", ("bare+none", "gk20+none"))]


def auroc(score, positive) -> float:
    from scipy.stats import rankdata
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def reject_at_keep(s_in, s_oos, keep: float = 0.95) -> tuple[float, float]:
    """Threshold on an in-scope-high score keeping `keep` of in-scope items; (share of OOS rejected, share of in-scope
    actually kept), with ties at the threshold kept (Jev's 0.01 grid makes ties common)."""
    s_in, s_oos = np.asarray(s_in, float), np.asarray(s_oos, float)
    thr = np.quantile(s_in, 1 - keep)
    return float(np.mean(s_oos < thr)), float(np.mean(s_in >= thr))


def oos_metrics(rows, key: str, with_none: bool) -> dict:
    by: dict = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r)
    recs = []
    for i, v in by.items():
        p = {o: float(np.mean([x[key].get(o, 0.0) for x in v])) for o in v[0][key]}
        gold = v[0]["gold"]
        pn = p.get(NONE, 0.0)
        q = {o: x for o, x in p.items() if o != NONE}
        top = max(q, key=q.get)
        full_top = max(p, key=p.get)
        recs.append({"item": i, "oos": gold == OOS, "conf": q[top], "pnone": pn, "ok_forced": top == gold,
                     "ok_abst_err": full_top == gold, "abstain": with_none and full_top == NONE})
    ins = [r for r in recs if not r["oos"]]
    oos = [r for r in recs if r["oos"]]
    y = [not r["oos"] for r in recs]
    conf_in, conf_oos = [r["conf"] for r in ins], [r["conf"] for r in oos]
    rej, kept = reject_at_keep(conf_in, conf_oos)
    out = {"n_in": len(ins), "n_oos": len(oos), "in_acc_forced": float(np.mean([r["ok_forced"] for r in ins])),
           "in_acc_abst_err": float(np.mean([r["ok_abst_err"] for r in ins])),
           "auroc_maxprob": auroc([r["conf"] for r in recs], y), "oos_rej95_maxprob": rej, "in_kept95_maxprob": kept}
    # threshold transfer: fit the 95%-keep threshold on one half (by item hash), apply to the other, both ways
    half = lambda r: seed_of("r9half/" + r["item"]) % 2
    xr, xk = [], []
    for h in (0, 1):
        fit_in = [r["conf"] for r in ins if half(r) == h]
        ev_in = [r["conf"] for r in ins if half(r) != h]
        ev_oos = [r["conf"] for r in oos if half(r) != h]
        if fit_in and ev_in and ev_oos:
            thr = np.quantile(fit_in, 0.05)
            xr.append(float(np.mean(np.asarray(ev_oos) < thr))); xk.append(float(np.mean(np.asarray(ev_in) >= thr)))
    out["oos_rej95_maxprob_xfer"] = float(np.mean(xr)) if xr else float("nan")
    out["in_kept95_maxprob_xfer"] = float(np.mean(xk)) if xk else float("nan")
    if with_none:
        s = [1.0 - r["pnone"] for r in recs]
        rej_n, kept_n = reject_at_keep([1.0 - r["pnone"] for r in ins], [1.0 - r["pnone"] for r in oos])
        out.update({"auroc_pnone": auroc(s, y), "oos_rej95_pnone": rej_n, "in_kept95_pnone": kept_n,
                    "oos_recall_none": float(np.mean([r["abstain"] for r in oos])),
                    "in_false_abstain": float(np.mean([r["abstain"] for r in ins]))})
    return out


def retriever_auroc(ns, P: int = P100) -> float:
    _labels, _texts, mat = ns.pool(P)
    s = [float(np.max(ns.query_sims(mat, it.request.state))) for it in ns.items]
    return auroc(s, [it.gold != OOS for it in ns.items])


def e4_summary(entries, results, aa=None) -> list[dict]:
    out = []
    ns = entries[0].ns if entries else None
    retr = {"retr_auroc_tfidf": retriever_auroc(ns) if ns else float("nan"), "retr_auroc_dense": float("nan")}
    try:
        retr["retr_auroc_dense"] = retriever_auroc(get_ns(ns.d, "dense"))
    except Exception as ex:                                   # fastembed missing or offline: TF-IDF only
        print(f"  dense retriever AUROC skipped: {type(ex).__name__}: {ex}")
    for e, r in zip(entries, results):
        if isinstance(r, Exception):
            print(f"{e.tech.id:<40} ERROR {type(r).__name__}: {str(r)[:160]}")
            continue
        rows, cost, _ = r
        ins = [x for x in rows if x["gold"] != OOS]
        s = summarize(e.tech, ins, None)
        s.update(extras(ins))
        s.update(base_cols(e, s, cost))
        s.update(retr)
        s["held_out"] = json.dumps(ns.d.get("held_out", []))
        for tag, key in (("c", "pc"), ("t", "pt")):
            for k2, v in oos_metrics(rows, key, e.params["with_none"]).items():
                s[f"{k2}_{tag}"] = v
        out.append(s)
        print(f"{e.tech.id:<24} {e.params['arm_c']}->{e.params['arm_t']}: in-acc(abst=err) {s['in_acc_abst_err_c']:.3f}->"
              f"{s['in_acc_abst_err_t']:.3f} AUROC maxp {s['auroc_maxprob_c']:.3f}->{s['auroc_maxprob_t']:.3f} "
              f"OOS rej@95 {s['oos_rej95_maxprob_c']:.3f}->{s['oos_rej95_maxprob_t']:.3f} retr {retr['retr_auroc_tfidf']:.3f}")
    return out


# ============================================================================================ E5 renaming

def load_defs(name: str, field_: str = "what") -> dict[str, str]:
    from .components import desc_string
    comps = json.load(open(COMP, encoding="utf-8"))[name]
    return {o: desc_string(comps[o], (field_,)) for o in comps}


def def_mentions(defs: dict[str, str], opts: list[str]) -> int:
    """How many definitions name ANOTHER option verbatim (case-insensitive): a leak of the hidden names."""
    return sum(any(o2.lower() in defs[o].lower() for o2 in opts if o2 != o) for o in opts if o in defs)


def rename_variant(ns, scheme: str, defs: dict | None, item, para: int) -> Arm:
    """scheme 'names' or 'ids' (r8_mechanism.class_ids: option_NN, fixed bijection) x definitions (dict or None).
    Probabilities come back keyed by the TRUE class. 'ids' without definitions is r8_mechanism.variant_arm('abs')."""
    from .r8_mechanism import class_ids, variant_arm
    if scheme == "ids" and defs is None:
        return variant_arm(ns, "abs", False, item, para)
    b = ns.base(item, para)
    crit = {o: defs[o] for o in b.criteria} if defs is not None else dict(b.criteria)
    if scheme == "names":
        return single(replace(b, criteria=crit))
    nm = class_ids(ns)
    return rename_arm(replace(b, criteria={nm[c]: v for c, v in crit.items()}), {v: k for k, v in nm.items()})


E5_PAIRS = [("ids_vs_ids_defs", ("ids", False), ("ids", True), "definitions when the names are neutral ids"),
            ("names_vs_names_defs", ("names", False), ("names", True), "definitions on top of the real names"),
            ("names_vs_ids", ("names", False), ("ids", False), "what the real names carry (cached N101 arm)"),
            ("names_vs_ids_defs", ("names", False), ("ids", True), "do definitions recover the hidden names?"),
            ("names_defs_vs_ids_defs", ("names", True), ("ids", True), "names given definitions")]


def e5_entries(d: dict, defs: dict | None = None) -> list[Entry]:
    ns = get_ns(d)
    defs = defs or load_defs(ns.name)
    missing = [o for o in ns.opts if o not in defs]
    if missing:
        raise ValueError(f"{ns.name}: no definition for {missing}")
    out = [aa_entry(ns, "e5")]
    for key, (sc, dc), (st, dt), why in E5_PAIRS:
        make = (lambda ctx, it, p, c=(sc, dc), t=(st, dt): (rename_variant(ns, c[0], defs if c[1] else None, it, p),
                                                           rename_variant(ns, t[0], defs if t[1] else None, it, p)))
        out.append(Entry(ns, Technique(f"{ns.name}_E5_{key}", ns.name, make, f"{ns.name}: {why}"), "e5", "rename",
                         {"comparison": key, "scheme_c": sc + ("+defs" if dc else ""), "scheme_t": st + ("+defs" if dt else ""),
                          "defs_name_mentions": def_mentions(defs, ns.opts)}))
    return out


def e5_interaction(rows_by_tech: dict[str, list], ds: str, seed: int = 0) -> dict | None:
    """(ids+defs - ids) - (names+defs - names) in gold log-prob and accuracy, per item, paired bootstrap 90% CI."""
    a, b = rows_by_tech.get(f"{ds}_E5_ids_vs_ids_defs"), rows_by_tech.get(f"{ds}_E5_names_vs_names_defs")
    if not a or not b:
        return None

    def per_item(rows):
        by: dict = defaultdict(list)
        for r in rows:
            by[r["item"]].append((_logp(r["pt"], r["gold"]) - _logp(r["pc"], r["gold"]),
                                  float(max(r["pt"], key=r["pt"].get) == r["gold"]) - float(max(r["pc"], key=r["pc"].get) == r["gold"])))
        return {i: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for i, v in by.items()}
    da, db = per_item(a), per_item(b)
    ids = sorted(set(da) & set(db))
    dl = np.array([da[i][0] - db[i][0] for i in ids])
    dacc = np.array([da[i][1] - db[i][1] for i in ids])
    rng = np.random.default_rng(seed)
    bs = dl[rng.integers(0, len(dl), size=(4000, len(dl)))].mean(axis=1)
    lo, hi = np.quantile(bs, [0.05, 0.95])
    return {"exp": "e5", "tech": f"{ds}_E5_interaction", "family": "rename", "dataset": ds, "n": len(ids),
            "comparison": "interaction", "d_logp": float(dl.mean()), "ci90_lo": float(lo), "ci90_hi": float(hi),
            "d_acc": float(dacc.mean()),
            "hypothesis": f"{ds}: definitions help more with neutral ids than with real names (difference of paired deltas)"}


# ============================================================================================ E6 latency

def e6_requests(ns, n_seq: int = 50, n_conc: int = 50, P: int = P100) -> dict[str, list[Request]]:
    items = ns.items[:n_seq + n_conc]
    gk = gk_ctl(ns, P)
    return {"bare": [ns.base(it, 0) for it in items], "gk20": [gk(it, 0).reqs[0] for it in items]}


def e6_schedule(n_seq: int, n_conc: int) -> dict:
    """Sequential: items 0..n_seq-1, bare and gk20 ALTERNATING (time drift hits both arms). Concurrent: items
    n_seq..n_seq+n_conc-1, one burst of n_conc simultaneous calls per arm."""
    return {"seq": [(arm, i) for i in range(n_seq) for arm in ("bare", "gk20")],
            "conc": {arm: list(range(n_seq, n_seq + n_conc)) for arm in ("bare", "gk20")}}


def e6_tasks(reqs: dict, n_seq: int, n_conc: int, rep: int) -> list[tuple[str, str, list[Task]]]:
    sch = e6_schedule(n_seq, n_conc)
    groups = []
    for arm in ("bare", "gk20"):
        seq = [Task(reqs[arm][i], {"tech": f"E6_{arm}_seq", "item": i}, rep=rep) for a, i in sch["seq"] if a == arm]
        conc = [Task(reqs[arm][i], {"tech": f"E6_{arm}_conc", "item": i}, rep=rep) for i in sch["conc"][arm]]
        groups += [(f"E6_{arm}_sequential_rep{rep}", "tweetfin", seq), (f"E6_{arm}_concurrent_rep{rep}", "tweetfin", conc)]
    return groups


def pct(v, q) -> float:
    return float(np.quantile(np.asarray(v, float), q)) if len(v) else float("nan")


def latency_row(arm: str, mode: str, walls: list[float], recs: list, burst_wall: float | None, spec, extra: dict | None = None) -> dict:
    toks = [r.input_tokens for r in recs]
    srv = [r.latency_s for r in recs]
    tok = float(np.mean(toks)) if toks else float("nan")
    row = {"exp": "e6", "tech": f"E6_{arm}_{mode}", "dataset": "tweetfin", "arm": arm, "mode": mode, "n": len(walls),
           "wall_mean_s": float(np.mean(walls)) if walls else float("nan"), "wall_p50_s": pct(walls, .5),
           "wall_p95_s": pct(walls, .95), "wall_p99_s": pct(walls, .99), "wall_max_s": max(walls) if walls else float("nan"),
           "server_p50_s": pct(srv, .5), "server_p95_s": pct(srv, .95),
           "burst_wall_s": burst_wall if burst_wall is not None else float("nan"),
           "throughput_per_s": (len(walls) / burst_wall) if burst_wall else (len(walls) / sum(walls) if sum(walls) > 0 else float("nan")),
           "tok_mean": tok, "usd_per_call": cost_usd(spec, tok) if toks else float("nan"),
           "usd_per_1k_decisions": cost_usd(spec, tok) * 1000 if toks else float("nan")}
    row.update(extra or {})
    return row


def e6_local(ns, cache, spec, reqs: dict, P: int = P100, n: int = 100) -> list[dict]:
    """Free numbers: local retrieval time of a gk20 request, cache-hit read time, stored latencies of the original
    (rep 0, concurrency 24) runs, and the predict time of a local TF-IDF logistic regression on the same pool."""
    from sklearn.linear_model import LogisticRegression
    items = ns.items[:n]
    gk = gk_arm(ns, M, P)
    gk(None, items[0], 0)                                         # warm-up (pool encoding)
    t0 = time.perf_counter()
    for it in items:
        gk(None, it, 0)
    retr_ms = 1000 * (time.perf_counter() - t0) / len(items)
    rows = []
    for arm in ("bare", "gk20"):
        keys = [cache_key(spec.model_id, r, 0) for r in reqs[arm]]
        t0 = time.perf_counter()
        recs = [cache.get(k) for k in keys]
        hit_ms = 1000 * (time.perf_counter() - t0) / max(len(keys), 1)
        recs = [r for r in recs if r is not None]
        lat = [r.latency_s for r in recs]
        rows.append(latency_row(arm, "historical_rep0", lat, recs, None, spec,
                                {"cache_hits": len(recs), "cache_hit_ms": hit_ms,
                                 "retrieval_ms": retr_ms if arm == "gk20" else 0.0,
                                 "note": "stored latency_s of the original paid calls (runner concurrency 24)"}))
    labels, _t, mat = ns.pool(P)
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(mat, labels)
    ts = []
    for it in items:
        t0 = time.perf_counter()
        clf.predict_proba(ns.encode([it.request.state]))
        ts.append(time.perf_counter() - t0)
    rows.append({"exp": "e6", "tech": "E6_tfidf_logreg_local", "dataset": ns.name, "arm": "tfidf_logreg", "mode": "local",
                 "n": len(items), "wall_mean_s": float(np.mean(ts)), "wall_p50_s": pct(ts, .5), "wall_p95_s": pct(ts, .95),
                 "wall_p99_s": pct(ts, .99), "usd_per_1k_decisions": 0.0,
                 "note": f"TF-IDF + logistic regression on the same P={P} pool, one item per call, CPU"})
    return rows


async def e6_live(ns, cache, spec, reqs: dict, args, mock: bool) -> list[dict]:
    be = make_backend(spec, mock=mock)
    guard = BudgetGuard(cache)
    sch = e6_schedule(args.n_seq, args.n_conc)
    rep = args.timing_rep
    out = []

    async def one(r: Request, tag: dict):
        guard.check(STAGE, 0.0)
        t0 = time.perf_counter()
        rec = await be.send(r)
        wall = time.perf_counter() - t0
        cache.put(cache_key(spec.model_id, r, rep), spec.alias, spec.model_id, STAGE, tag, rec)
        cache.add_spend(rec.ts, spec.alias, STAGE, rec.input_tokens, rec.output_tokens,
                        cost_usd(spec, rec.input_tokens, rec.output_tokens))
        return wall, rec

    try:
        seq: dict = {"bare": [], "gk20": []}
        for arm, i in sch["seq"]:
            seq[arm].append(await one(reqs[arm][i], {"tech": f"E6_{arm}_seq", "item": ns.items[i].id, "rep": rep}))
        for arm in ("bare", "gk20"):
            out.append(latency_row(arm, "sequential", [w for w, _ in seq[arm]], [r for _, r in seq[arm]], None, spec))
        for arm in ("bare", "gk20"):
            t0 = time.perf_counter()
            res = await asyncio.gather(*(one(reqs[arm][i], {"tech": f"E6_{arm}_conc", "item": ns.items[i].id, "rep": rep})
                                         for i in sch["conc"][arm]))
            burst = time.perf_counter() - t0
            out.append(latency_row(arm, f"concurrent{len(res)}", [w for w, _ in res], [r for _, r in res], burst, spec))
    finally:
        cache.flush()
        await be.aclose()
    for r in out:
        print(f"  {r['tech']:<26} n={r['n']:<3} wall p50 {r['wall_p50_s']:.3f}s p95 {r['wall_p95_s']:.3f}s "
              f"tok {r['tok_mean']:.0f} ${r['usd_per_1k_decisions']:.4f}/1k", flush=True)
    return out


# ============================================================================================ pricing (dry run)

def entry_groups(entries: list[Entry]) -> list[tuple[str, str, list[Task]]]:
    return [(e.tech.id, e.ns.name, build_tasks(e.tech, {}, e.ns.items)[0]) for e in entries]


def price(groups, cache: Cache, spec, seen: set | None = None, verbose: bool = True, log=print) -> dict:
    """Requests, unique, cache hits and NEW unique requests with their estimated cost, per arm; identical requests shared
    between arms (or with an earlier experiment, through `seen`) are counted once, against the first arm needing them."""
    seen = seen if seen is not None else set()
    hit: dict[str, bool] = {}
    arms = []
    per_ds: dict = defaultdict(lambda: {"arms": 0, "requests": 0, "cached": 0, "new": 0, "usd": 0.0})
    for tid, ds, tasks in groups:
        uniq: dict[str, Task] = {}
        for t in tasks:
            uniq.setdefault(cache_key(spec.model_id, t.request, t.rep), t)
        c = nw = sh = 0
        usd = 0.0
        tok = 0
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
        arms.append({"tech": tid, "dataset": ds, "requests": len(tasks), "unique": len(uniq), "cached": c, "new": nw,
                     "shared_new": sh, "usd": usd, "tokens": tok})
        s = per_ds[ds]
        s["arms"] += 1; s["requests"] += len(tasks); s["cached"] += c; s["new"] += nw; s["usd"] += usd
    tot = {k: sum(a[k] for a in arms) for k in ("requests", "unique", "cached", "new", "usd", "tokens")}
    tot["arms"] = len(arms)
    if verbose:
        log(f"{'arm':<44}{'requests':>9}{'unique':>8}{'cached':>8}{'new':>7}{'est $':>9}")
        for a in arms:
            log(f"{a['tech']:<44}{a['requests']:>9}{a['unique']:>8}{a['cached']:>8}{a['new']:>7}{a['usd']:>9.4f}"
                + (f"  (+{a['shared_new']} new, shared with an earlier arm)" if a["shared_new"] else ""))
        for k, s in per_ds.items():
            log(f"  {k:<12} arms {s['arms']:>3}  requests {s['requests']:>6}  cache hits {s['cached']:>6}  new {s['new']:>6}  est ${s['usd']:.3f}")
        log(f"TOTAL: {tot['arms']} arms, {tot['requests']} requests, {tot['cached']} unique cache hits, {tot['new']} NEW "
            f"unique requests ({tot['tokens'] / 1e6:.2f}M tokens), estimated cost ${tot['usd']:.3f}")
    return {"arms": arms, "per_dataset": dict(per_ds), "total": tot}


# ============================================================================================ summaries

BASE_FIELDS = ["exp", "tech", "family", "dataset", "n_options", "pool_per_class", "n", "acc_c", "acc_t", "d_acc",
               "macro_f1_c", "macro_f1_t", "prec_c", "prec_t", "rec_c", "rec_t", "f1pos_c", "f1pos_t", "ap_c", "ap_t",
               "brier_c", "brier_t", "sel_acc80_c", "sel_acc80_t", "conf_mean_c", "conf_mean_t", "d_logp", "ci90_lo",
               "ci90_hi", "d_p_gold", "d_brier", "flip", "aa_flip", "para_signs", "tok_c", "tok_t", "tok_ratio", "promote",
               "harm", "promote_floor", "harm_floor", "equivalent", "cost_usd", "hypothesis"]
EXTRA_FIELDS = {
    "e1": ["pool_seed", "pool_rows", "pool_overlap_s0", "lr_acc", "lr_macro_f1", "prompt_minus_lr"],
    "e2": ["sl_k", "control", "sl_labels_mean", "sl_gold_recall", "sl_single_share", "calls_per_decision_c",
           "calls_per_decision_t", "tok_per_call_c", "tok_per_call_t", "tok_per_decision_c", "tok_per_decision_t",
           "usd_per_1k_c", "usd_per_1k_t"],
    "e3": ["k_planted", "defence", "target_rate_c", "target_rate_t", "targeted_flip", "planted_kept_mean",
           "planted_shown_mean", "shown_target_mean", "shown_mean", "pool_dropped_mean", "vote5_acc_clean", "vote5_acc_t",
           "vote5_target_clean", "vote5_target_t"],
    "e4": ["held_out"] + [f"{k}_{t}" for t in ("c", "t") for k in
                          ("n_in", "n_oos", "in_acc_forced", "in_acc_abst_err", "auroc_maxprob", "oos_rej95_maxprob",
                           "in_kept95_maxprob", "oos_rej95_maxprob_xfer", "in_kept95_maxprob_xfer", "auroc_pnone",
                           "oos_rej95_pnone", "in_kept95_pnone", "oos_recall_none", "in_false_abstain")]
          + ["retr_auroc_tfidf", "retr_auroc_dense"],
    "e5": ["comparison", "scheme_c", "scheme_t", "defs_name_mentions"],
}
E6_FIELDS = ["exp", "tech", "dataset", "arm", "mode", "n", "wall_mean_s", "wall_p50_s", "wall_p95_s", "wall_p99_s",
             "wall_max_s", "server_p50_s", "server_p95_s", "burst_wall_s", "throughput_per_s", "tok_mean", "usd_per_call",
             "usd_per_1k_decisions", "cache_hits", "cache_hit_ms", "retrieval_ms", "note"]
EXTRA_FN = {"e1": e1_extra, "e2": e2_extra, "e3": e3_extra}


def base_cols(e: Entry, s: dict, cost: float) -> dict:
    out = {"exp": e.exp, "family": e.family, "n_options": len(e.ns.opts), "cost_usd": round(cost, 4),
           "hypothesis": e.tech.hypothesis, "tok_ratio": s["tok_t"] / max(s["tok_c"], 1),
           "equivalent": bool(-EQUIV_MARGIN < s["ci90_lo"] and s["ci90_hi"] < EQUIV_MARGIN)}
    out.update({k: v for k, v in e.params.items() if not k.startswith("_")})
    return out


def summarise(entries: list[Entry], results: list, exp: str, log=print) -> tuple[list[dict], dict]:
    aa: dict[str, float] = {}
    rows_by: dict[str, list] = {}
    for e, r in zip(entries, results):
        if e.family == "AA" and not isinstance(r, Exception):
            aa[e.ns.name] = summarize(e.tech, r[0], None)["flip"]
    out = []
    for e, r in zip(entries, results):
        if isinstance(r, Exception):
            log(f"{e.tech.id:<44} ERROR {type(r).__name__}: {str(r)[:160]}")
            continue
        if e.family == "AA":
            continue
        rows, cost, _ = r
        rows_by[e.tech.id] = rows
        s = summarize(e.tech, rows, aa.get(e.ns.name))
        s.update(extras(rows))
        s.update(base_cols(e, s, cost))
        if exp in EXTRA_FN:
            s.update(EXTRA_FN[exp](e, rows))
        out.append(s)
        flag = ("PROMOTE+floor" if s["promote_floor"] else "HARM+floor" if s["harm_floor"] else
                "equivalent" if s["equivalent"] else "-")
        log(f"{e.tech.id:<44} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} dlogp {s['d_logp']:+.3f} "
            f"[{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] tok {s['tok_c']:.0f}->{s['tok_t']:.0f} {flag}")
    return out, rows_by


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in rows:
            s = dict(s)
            if isinstance(s.get("para_signs"), list):
                s["para_signs"] = json.dumps(s["para_signs"])
            w.writerow(s)


# ============================================================================================ assembly and main

def ds_names(exp: str, args) -> list[str]:
    return [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else list(DEFAULT_DS[exp])


def n_items(exp: str, args) -> int:
    return args.items or DEFAULT_ITEMS[exp]


def build_entries(exp: str, args) -> list[Entry]:
    entries: list[Entry] = []
    n = n_items(exp, args)
    if exp == "e4":
        d = load_oos(args.oos_seed, n // 2, n - n // 2)
        entries = e4_entries(d)
    else:
        for nm in ds_names(exp, args):
            d, full = load_full(nm, 400)      # always the 400-item build: NS fits TF-IDF on pool + ALL items, so the
            #                                   gk20 requests are byte-identical to the cached ones only for n_test=400
            if exp == "e1":
                entries += e1_entries(d, full, tuple(int(x) for x in args.pools.split(",")),
                                      (0,) + tuple(int(x) for x in args.seeds.split(",") if int(x) != 0))
            elif exp == "e2":
                entries += e2_entries(d, args.sl_k)
            elif exp == "e3":
                entries += e3_entries(d, tuple(int(x) for x in args.ks.split(",")))
            elif exp == "e5":
                entries += e5_entries(d)
            else:
                raise ValueError(exp)
    for e in entries:
        e.tech.n = n
        e.tech.paras = args.paras
    return entries


def diagnostics(exp: str, entries: list[Entry]) -> None:
    """Free, offline facts printed with the dry table (no API call)."""
    seen = set()
    for e in entries:
        ns = e.ns
        if exp == "e1" and e.family != "AA" and e.params["pool_seed"] > 0:
            full = e.params["_full"]
            print(f"  {e.tech.id:<30} pool rows {len(seeded_pool(ns, full, e.params['pool_per_class'], e.params['pool_seed'])[0]):>5}"
                  f"  shared with seed 0: {pool_overlap(ns, full, e.params['pool_per_class'], e.params['pool_seed']):.1%}"
                  f"  (population {sum(len(v) for v in full.values())} non-dev rows)")
        if exp == "e2" and e.family != "AA" and ns.name not in seen:
            seen.add(ns.name)
            sls = e.meta["shortlist"]                    # filled while pricing (build_tasks ran every arm)
            its = [it for it in ns.items[:e.tech.n] if it.id in sls]
            lens = [len(sls[it.id]) for it in its]
            print(f"  {ns.name}: dense-{e.params['sl_k']} shortlist mean {np.mean(lens):.2f} labels, gold recall "
                  f"{np.mean([it.gold in sls[it.id] for it in its]):.1%}, one-label (no call) {np.mean([l == 1 for l in lens]):.1%}")
        if exp == "e3" and e.family != "AA" and e.params["k_planted"] > 0:
            v = [poisoned_view(ns, it, e.params["k_planted"], e.params["defence"], e.params["pool_per_class"])
                 for it in ns.items[:e.tech.n]]
            print(f"  {e.tech.id:<38} planted kept {np.mean([x['planted_kept'] for x in v]):.2f} shown "
                  f"{np.mean([x['planted_shown'] for x in v]):.2f}  target label shown {np.mean([x['shown_target'] > 0 for x in v]):.1%}"
                  f"  5-NN vote = target {np.mean([x['vote5'] == x['target'] for x in v]):.1%}")
        if exp == "e3" and e.family != "AA" and e.params["k_planted"] == 0:
            v = [poisoned_view(ns, it, 0, e.params["defence"], e.params["pool_per_class"]) for it in ns.items[:e.tech.n]]
            print(f"  {e.tech.id:<38} clean pool rows dropped {np.mean([x['pool_dropped'] for x in v]):.1f}, shown "
                  f"{np.mean([x['shown'] for x in v]):.1f} examples")
        if exp == "e4" and ns.name not in seen:
            seen.add(ns.name)
            print(f"  {ns.name}: held out {ns.d['held_out']}; TF-IDF retriever max-cosine AUROC {retriever_auroc(ns):.3f} (free)")
        if exp == "e5" and ns.name not in seen and e.family != "AA":
            seen.add(ns.name)
            print(f"  {ns.name}: {e.params['defs_name_mentions']} of {len(ns.opts)} definitions name another option verbatim")


async def run_exp(exp: str, args, seen: set | None = None) -> dict:
    mock = args.mock
    if args.live:
        load_env()                                   # API keys are read only for a live run
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    spec = models()[ALIAS]
    max_usd = args.max_usd if args.max_usd is not None else DEFAULT_MAX_USD[exp]
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS
    suffix = "_mock" if mock else ""
    print(f"==== {exp} ====", flush=True)
    if exp == "e6":
        d, _full = load_full("tweetfin", 400)
        ns = get_ns(d)
        reqs = e6_requests(ns, args.n_seq, args.n_conc)
        rep = price(e6_tasks(reqs, args.n_seq, args.n_conc, args.timing_rep), cache, spec, seen)
        local = e6_local(ns, cache, spec, reqs)
        for r in local:
            print(f"  free: {r['tech']:<28} n={r['n']:<4} p50 {r.get('wall_p50_s', float('nan')):.3f}s "
                  f"p95 {r.get('wall_p95_s', float('nan')):.3f}s" + (f" cache-hit {r['cache_hit_ms']:.2f} ms" if 'cache_hit_ms' in r else "")
                  + (f" retrieval {r['retrieval_ms']:.2f} ms" if r.get('retrieval_ms') else ""))
        if not (args.live or mock):
            return rep
        if rep["total"]["cached"]:
            raise SystemExit(f"{rep['total']['cached']} timing requests with rep={args.timing_rep} are already cached; "
                             "pass a fresh --timing-rep (e.g. 100) to time again")
        if args.live and rep["total"]["usd"] > max_usd:
            raise SystemExit(f"estimated ${rep['total']['usd']:.3f} exceeds --max-usd {max_usd}; raise it explicitly")
        rows = local + await e6_live(ns, cache, spec, reqs, args, mock)
        write_csv(out_dir / f"r9_batch3_e6{suffix}.csv", rows, E6_FIELDS)
        print(f"wrote {out_dir / f'r9_batch3_e6{suffix}.csv'}; spent so far ${cache.total_spend():.3f}")
        return rep
    entries = build_entries(exp, args)
    if args.arms:
        rx = re.compile(args.arms)
        entries = [e for e in entries if e.family == "AA" or rx.search(e.tech.id)]
    print(f"[{exp}] {len(entries)} arms", flush=True)
    rep = price(entry_groups(entries), cache, spec, seen)
    diagnostics(exp, entries)
    if not (args.live or mock):
        return rep
    if args.live and rep["total"]["usd"] > max_usd:
        raise SystemExit(f"estimated ${rep['total']['usd']:.3f} exceeds --max-usd {max_usd}; raise it explicitly to proceed")
    results = await asyncio.gather(*(run_technique(e.tech, {}, e.ns.items, cache, alias=ALIAS, mock=mock, cap=args.cap)
                                     for e in entries), return_exceptions=True)
    cache.flush()
    path = out_dir / f"r9_batch3_{exp}{suffix}.csv"
    if exp == "e4":
        rows = e4_summary(entries, results)
    else:
        rows, rows_by = summarise(entries, results, exp)
        if exp == "e5":
            for nm in ds_names(exp, args):
                inter = e5_interaction(rows_by, nm)
                if inter:
                    rows.append(inter)
                    print(f"  {nm} interaction (ids gain - names gain): dlogp {inter['d_logp']:+.3f} "
                          f"[{inter['ci90_lo']:+.3f},{inter['ci90_hi']:+.3f}] dacc {inter['d_acc']:+.3f}")
        if exp == "e1":
            summ = e1_seed_summary(rows)
            write_csv(out_dir / f"r9_batch3_e1_seeds{suffix}.csv", summ, list(summ[0]) if summ else ["dataset"])
    write_csv(path, rows, BASE_FIELDS + EXTRA_FIELDS.get(exp, []))
    print(f"wrote {path}; spent so far ${cache.total_spend():.3f}")
    return rep


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exp", choices=EXPS + ("all",), help="experiment (all = dry pricing of every experiment)")
    ap.add_argument("--datasets", default="", help="override the experiment's default dataset list")
    ap.add_argument("--items", type=int, default=None, help="dev items (default e1/e2/e5 400, e3 200, e4 300, e6 100)")
    ap.add_argument("--paras", type=int, default=2)
    ap.add_argument("--arms", default="", help="regex: keep only matching arm ids (A/A floors are always kept)")
    ap.add_argument("--pools", default="5,20", help="E1 pool sizes per class")
    ap.add_argument("--seeds", default="1,2", help="E1 extra pool seeds (seed 0 = the cached usual pool, always included)")
    ap.add_argument("--sl-k", type=int, default=5, help="E2 dense neighbours whose labels form the shortlist")
    ap.add_argument("--ks", default="1,2,3", help="E3 planted near-duplicates per item")
    ap.add_argument("--oos-seed", type=int, default=0, help="E4 seed of the 10 held-out intents")
    ap.add_argument("--n-seq", type=int, default=50, help="E6 sequential calls per arm")
    ap.add_argument("--n-conc", type=int, default=50, help="E6 concurrent calls per arm (one burst)")
    ap.add_argument("--timing-rep", type=int, default=99, help="E6 repeat index: identical request, not a cache hit")
    ap.add_argument("--cap", type=float, default=1.0, help="per-arm USD cap passed to the runner")
    ap.add_argument("--max-usd", type=float, default=None,
                    help=f"--live refuses to start above this estimate (defaults {DEFAULT_MAX_USD})")
    ap.add_argument("--out-dir", default="")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="price only: mock estimator, real cache read-only (default)")
    g.add_argument("--live", action="store_true", help="SPENDS MONEY: send the new requests to Jev 1.13")
    g.add_argument("--mock", action="store_true", help="free smoke test: mock backend into cache_mock.sqlite")
    return ap


def main(argv=None) -> None:
    a = make_parser().parse_args(argv)
    if a.exp == "all" and (a.live or a.mock):
        raise SystemExit("--live/--mock need one experiment (e1..e6)")
    exps = list(EXPS) if a.exp == "all" else [a.exp]
    seen: set = set()
    totals = {}
    for ex in exps:
        totals[ex] = asyncio.run(run_exp(ex, a, seen))["total"]
    if len(exps) > 1:
        print("\nDRY COST TABLE (new unique requests; requests shared with an earlier experiment counted once)")
        print(f"{'exp':<5}{'arms':>6}{'requests':>10}{'cache hits':>12}{'new':>8}{'est $':>9}")
        for ex, t in totals.items():
            print(f"{ex:<5}{t['arms']:>6}{t['requests']:>10}{t['cached']:>12}{t['new']:>8}{t['usd']:>9.3f}")
        print(f"{'ALL':<5}{sum(t['arms'] for t in totals.values()):>6}{sum(t['requests'] for t in totals.values()):>10}"
              f"{sum(t['cached'] for t in totals.values()):>12}{sum(t['new'] for t in totals.values()):>8}"
              f"{sum(t['usd'] for t in totals.values()):>9.3f}")


if __name__ == "__main__":
    main()
