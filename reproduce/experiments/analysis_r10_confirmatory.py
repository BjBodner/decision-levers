"""Round 10: EXPLORATORY, post-hoc re-analyses of the confirmatory (Gate) run.  FREE: cache reads only, NO API CALL, EVER.

Everything here is computed after the confirmatory run, on the confirmatory test items (except R1-8, which uses dev items), and
is EXPLORATORY: none of it changes a pre-registered decision; it shows how robust the decisions are and adds baselines.

    python experiments/analysis_r10_confirmatory.py extract    # verify freeze, unseal, read Jev rows from the cache (read-only)
    python experiments/analysis_r10_confirmatory.py lr         # dense LR baselines on the 100/class pools (local CPU)
    python experiments/analysis_r10_confirmatory.py poison     # R1-8: votes under the planted twins of r9_batch3 E3 (dev items)
    python experiments/analysis_r10_confirmatory.py analyze    # analyses 1-6 and 8, CSVs + fig25

Reads: registry/freeze (verify only), the response cache through stages.gate.ROCache (SQLite mode=ro; a miss is skipped, never
fetched), the embedding cache (bge-small; local compute on a miss), the HF datasets the Gate builders read.
Writes: experiments/results/r10_*.csv, experiments/results/fig25_cascade.png, and a work dir (R10_WORK, default
~/.jev-prompt-lab/r10_work) for the extracted rows.  No frozen file is touched (stages/gate.py is imported, not edited).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

RES = ROOT / "experiments" / "results"
WORK = Path(os.environ.get("R10_WORK", Path.home() / ".jev-prompt-lab" / "r10_work"))
PKL = WORK / "r10_gate_extract.pkl"
LR_PKL = WORK / "r10_lr.pkl"
PRICE = 0.042 / 1e6
P = 100
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
KEYS = ["b77full", "clinc", "tweetfin", "cfpb", "toxicchat", "metatool", "metatool_c"]
DENSE = {"b77full": "GATE_b77full_gk20_dense_P100", "clinc": "GATE_clinc_gk20_dense_P80", "tweetfin": "GATE_tweetfin_gk20_dense_P100",
         "cfpb": "GATE_cfpb_gk20_dense_P100", "toxicchat": "GATE_toxicchat_gk20_dense_P100"}
TFIDF = {"b77full": "GATE_b77full_gk20_tfidf_P100", "clinc": "GATE_clinc_gk20_tfidf_P80", "tweetfin": "GATE_tweetfin_gk20_tfidf_P100"}
LABEL = {"b77full": "Banking77 (77)", "clinc": "CLINC150", "tweetfin": "Tweets (20)", "cfpb": "CFPB (8)", "toxicchat": "ToxicChat (2)",
         "metatool": "MetaTool", "metatool_c": "MetaTool cryptic"}
TAG = "EXPLORATORY (post hoc, round 10)"


# ================================================================================================ small helpers

def write_csv(name: str, rows: list[dict]) -> Path:
    path = RES / name
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", path.relative_to(ROOT), len(rows), "rows")
    return path


def wpkl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    tmp.replace(path)


def rpkl(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def limit_threads(n: int = 4):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except Exception:  # noqa: BLE001
        pass


def boot_cols(V, clusters, B: int = 20000, seed: int = 0, chunk: int = 500) -> np.ndarray:
    """Cluster (pairs) bootstrap of column means: clusters resampled with replacement, statistic = sum of resampled item values
    over the number of resampled items (the pre-registered statistic). Same draws for every column. Returns (B, m)."""
    V = np.asarray(V, float)
    if V.ndim == 1:
        V = V[:, None]
    uniq, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    G = len(uniq)
    S = np.zeros((G, V.shape[1]))
    np.add.at(S, inv, V)
    N = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty((B, V.shape[1]))
    pr = np.full(G, 1.0 / G)
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        W = rng.multinomial(G, pr, size=e - s).astype(float)
        out[s:e] = (W @ S) / np.maximum(W @ N, 1e-12)[:, None]
    return out


def boot_weights(clusters, B: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(inverse index, W[B, G]) for statistics that are not means (AUROC, AP): item weight = count of its cluster."""
    uniq, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    G = len(uniq)
    rng = np.random.default_rng(seed)
    return inv, rng.multinomial(G, np.full(G, 1.0 / G), size=B).astype(float)


def q90(d) -> tuple[float, float]:
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    if not len(d):
        return float("nan"), float("nan")
    lo, hi = np.quantile(d, [0.05, 0.95])
    return float(lo), float(hi)


def pts(x) -> float:
    return float("nan") if x is None or not np.isfinite(x) else round(100 * float(x), 2)


def tost_p(draws: np.ndarray, m: float = 0.02) -> float:
    Bn = len(draws)
    return max((1 + int((draws <= -m).sum())) / (Bn + 1), (1 + int((draws >= m).sum())) / (Bn + 1))


def holm(p: dict[str, float], alpha: float = 0.05) -> dict[str, tuple[float, bool]]:
    m = len(p)
    order = sorted(p, key=lambda k: (p[k], k))
    out, run, still = {}, 0.0, True
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        still = still and p[k] <= alpha / (m - i)
        out[k] = (run, bool(still))
    return out


# ================================================================================================ extract (cache reads only)

def cmd_extract(a):
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.stages import gate as GT
    t0 = time.time()
    man = GT.require_frozen()                                     # read-only hash check of the freeze manifest
    print(f"freeze manifest verified: {man['_path']}")
    bd = GT.assemble(KEYS, unseal=True, manifest_ok=True)        # labels unsealed AFTER the run, as --analyze does
    bad = GT.frozen_items_ok(bd)
    if bad:
        raise SystemExit("confirmatory items differ from the frozen list: " + "; ".join(bad))
    cache = GT.ROCache(data_dir() / "cache.sqlite")               # SQLite mode=ro: cannot write, cannot fetch
    got = GT.rows_from_cache(bd, cache)
    cache.close()
    out = {"datasets": {}, "arms": {}, "costs": got["costs"], "manifest": man["_path"]}
    for k in KEYS:
        gs, ns = bd.sets[k], bd.ns[k]
        nd = bd.nsd.get(k)
        opts = list(ns.opts)
        texts = [str(it.request.state) for it in ns.items]
        labels, ptexts, pmat = ns.pool(P)
        cnt = Counter(labels)
        rec = {"opts": opts, "n_options": len(opts),
               "items": [{"id": it.id, "text": t, "gold": it.gold, "cluster": it.meta["cluster"], "orig_idx": it.meta["orig_idx"]}
                         for it, t in zip(ns.items, texts)],
               "pool_labels": list(labels), "pool_texts": list(ptexts),
               "dev_item_texts": [str(i.request.state) for i in gs.dev.get("items", [])],
               "prior": GT.class_prior(gs), "pool_share": {o: cnt.get(o, 0) / max(len(labels), 1) for o in opts},
               "tf_pool": pmat.tocsr(), "tf_items": ns.tf.transform(texts).tocsr(),
               "definitions": gs.dev.get("definitions"), "info": gs.info}
        if nd is not None:
            rec["emb_pool"] = np.asarray(nd.pool(P)[2], np.float32)
            rec["emb_items"] = np.asarray(nd.embed(texts), np.float32)
        out["datasets"][k] = rec
        print(f"[{k}] {len(texts)} items, pool {len(labels)}, dense={'yes' if nd is not None else 'no'}", flush=True)
    for aid, rows in got["rows"].items():
        ds = GT.ARM[aid].dataset
        opts = out["datasets"][ds]["opts"]
        hc = [float(max(r["pc"], key=r["pc"].get) == r["gold"]) for r in rows]   # the gate's own argmax (dict order)
        ht = [float(max(r["pt"], key=r["pt"].get) == r["gold"]) for r in rows]
        out["arms"][aid] = {"dataset": ds, "item": [r["item"] for r in rows], "para": [r["para"] for r in rows],
                            "gold": [r["gold"] for r in rows],
                            "pc": np.array([[r["pc"].get(o, 0.0) for o in opts] for r in rows], np.float32),
                            "pt": np.array([[r["pt"].get(o, 0.0) for o in opts] for r in rows], np.float32),
                            "hit_c": np.array(hc), "hit_t": np.array(ht),
                            "tokc": np.array([r["tokc"] for r in rows], float), "tokt": np.array([r["tokt"] for r in rows], float)}
        print(f"  {aid}: {len(rows)} rows from cache ({got['costs'][aid]})", flush=True)
    wpkl(PKL, out)
    print(f"wrote {PKL} in {time.time() - t0:.0f}s")


# ================================================================================================ derived data

class DS:
    """One confirmatory dataset with its pools, retrieval neighbours, vote and per-arm item tables."""

    def __init__(self, key: str, rec: dict, arms: dict):
        self.key, self.r = key, rec
        self.opts = rec["opts"]
        self.K = len(self.opts)
        self.oi = {o: i for i, o in enumerate(self.opts)}
        self.items = rec["items"]
        self.idx = {it["id"]: j for j, it in enumerate(self.items)}
        self.gold = np.array([self.oi[it["gold"]] for it in self.items])
        self.y_pool = np.array([self.oi[l] for l in rec["pool_labels"]])
        pr = rec.get("prior")
        self.prior = np.array([pr.get(o, 0.0) for o in self.opts]) if pr else None
        self.share = np.array([rec["pool_share"][o] for o in self.opts])
        self.arms = {aid: v for aid, v in arms.items() if v["dataset"] == key}
        self._nn = {}

    def cluster(self, j: int) -> str:
        it = self.items[j]
        return ("class:" + it["gold"]) if self.K >= 50 else it["cluster"]

    def clusters(self, js) -> list[str]:
        return [self.cluster(j) for j in js]

    def class_clusters(self, js) -> list[str]:
        return ["class:" + self.items[j]["gold"] for j in js]

    def nn(self, retr: str, m: int = 20):
        """Top-m pool neighbours (indices, cosines) of every item, stable order (ties: lower pool index, as gate.vote_probs)."""
        if retr in self._nn:
            return self._nn[retr]
        if retr == "dense":
            Q, X = self.r["emb_items"], self.r["emb_pool"]
            mul = lambda s, e: Q[s:e] @ X.T
        else:
            Q, X = self.r["tf_items"], self.r["tf_pool"].T.tocsc()
            mul = lambda s, e: (Q[s:e] @ X).toarray()
        n = Q.shape[0]
        I = np.zeros((n, m), np.int64)
        S = np.zeros((n, m), np.float64)
        mx = np.zeros(n)
        for s in range(0, n, 400):
            e = min(n, s + 400)
            sim = np.asarray(mul(s, e), np.float64)
            o = np.argsort(-sim, axis=1, kind="stable")[:, :m]
            I[s:e] = o
            S[s:e] = np.take_along_axis(sim, o, 1)
            mx[s:e] = sim.max(1)
        self._nn[retr] = (I, S, mx)
        return self._nn[retr]

    def vote(self, retr: str = "dense", k: int = 10, prior: bool = True, eps: float = 1e-3) -> np.ndarray:
        """The frozen vote rule (gate.vote_probs) on the chosen retriever: top-k, weight max(cos,0)+1e-6/(rank+1), eps, prior x."""
        I, S, _ = self.nn(retr)
        n = I.shape[0]
        out = np.full((n, self.K), eps)
        rows = np.arange(n)
        for r in range(k):
            np.add.at(out, (rows, self.y_pool[I[:, r]]), np.maximum(S[:, r], 0.0) + 1e-6 / (r + 1))
        p = out / out.sum(1, keepdims=True)
        if prior and self.prior is not None:
            w = self.prior / np.maximum(self.share, 1e-6)
            q = p * w[None, :]
            z = q.sum(1, keepdims=True)
            p = np.where(z > 0, q / np.where(z > 0, z, 1), 1.0 / self.K)
        return p

    def table(self, aid: str) -> dict:
        """Per item (complete items: both paraphrases): item index, per-paraphrase hits and probs, paraphrase means."""
        A = self.arms[aid]
        by = defaultdict(dict)
        for r, (iid, para) in enumerate(zip(A["item"], A["para"])):
            by[iid][para] = r
        ids = [i for i, d in by.items() if len(d) == 2]
        ids.sort(key=lambda i: self.idx[i])
        js = np.array([self.idx[i] for i in ids])
        r0 = np.array([by[i][0] for i in ids]); r1 = np.array([by[i][1] for i in ids])
        t = {"ids": ids, "j": js, "r0": r0, "r1": r1}
        for side in ("c", "t"):
            h = A["hit_" + side]
            t["h%s0" % side], t["h%s1" % side] = h[r0], h[r1]
            t["acc_" + side] = (h[r0] + h[r1]) / 2
            p = A["p" + side]
            t["p%s0" % side], t["p%s1" % side] = p[r0].astype(float), p[r1].astype(float)
            t["p_" + side] = (p[r0].astype(float) + p[r1].astype(float)) / 2
            t["tok" + side] = (A["tok" + side][r0] + A["tok" + side][r1]) / 2
        return t


def hit(p: np.ndarray, gold: np.ndarray) -> np.ndarray:
    return (np.argmax(p, 1) == gold).astype(float)


def load_all() -> dict[str, DS]:
    ex = rpkl(PKL)
    return {k: DS(k, ex["datasets"][k], ex["arms"]) for k in KEYS}


# ================================================================================================ LR baselines (local CPU)

def cmd_lr(a):
    limit_threads(a.threads)
    import analysis_r9_baselines as R9
    from sklearn.linear_model import LogisticRegression
    D = load_all()
    store = rpkl(LR_PKL) if LR_PKL.exists() else {}
    for k in DENSE:
        d = D[k]
        X, y = d.r["emb_pool"], d.y_pool
        Xq = d.r["emb_items"]
        if a.force or (k, "c10") not in store:
            t0 = time.time()
            m = LogisticRegression(C=10.0, max_iter=3000).fit(X, y)
            pr = np.zeros((len(Xq), d.K))
            pr[:, m.classes_] = m.predict_proba(Xq)
            store[k, "c10"] = pr
            print(f"[{k}] dense LR C=10 {time.time() - t0:.0f}s", flush=True)
        if a.force or (k, "tfidf_c10") not in store:
            m = LogisticRegression(C=10.0, max_iter=2000).fit(d.r["tf_pool"], y)
            pr = np.zeros((len(Xq), d.K))
            pr[:, m.classes_] = m.predict_proba(d.r["tf_items"])
            store[k, "tfidf_c10"] = pr
        if a.force or (k, "tuned") not in store:
            t0 = time.time()
            pr, info = R9.lr_fit_predict(X, y, Xq, d.K)              # C by stratified CV on the POOL only, temperature-scaled
            store[k, "tuned"] = pr
            store[k, "tuned_info"] = info
            print(f"[{k}] tuned dense LR {info} {time.time() - t0:.0f}s", flush=True)
        wpkl(LR_PKL, store)
    print("wrote", LR_PKL)


def lr_probs(d: DS, store: dict, which: str) -> np.ndarray:
    if which == "tuned_pc":
        p = store[d.key, "tuned"]
        if d.prior is None:
            return p
        w = d.prior / np.maximum(d.share, 1e-9)
        q = p * w[None, :]
        return q / q.sum(1, keepdims=True)
    return store[d.key, which]


# ================================================================================================ 1. robustness of T6 / T7b / T8

def comp_rows(D, aid: str, ref: str | None = None):
    """Per-item paired values for one component: (paraphrase-averaged, para 0, para 1, item idx, dataset)."""
    ds = next(d for d in D.values() if aid in d.arms)
    t = ds.table(aid)
    if ref is None:
        d0, d1 = t["ht0"] - t["hc0"], t["ht1"] - t["hc1"]
        return (d0 + d1) / 2, d0, d1, t["j"], ds
    dr = next(d for d in D.values() if ref in d.arms)
    tr = dr.table(ref)
    pos = {dr.items[j]["orig_idx"]: n for n, j in enumerate(tr["j"])}
    keep = [n for n, j in enumerate(t["j"]) if ds.items[j]["orig_idx"] in pos]
    m = np.array([pos[ds.items[t["j"][n]]["orig_idx"]] for n in keep])
    keep = np.array(keep)
    d0 = t["ht0"][keep] - tr["ht0"][m]
    d1 = t["ht1"][keep] - tr["ht1"][m]
    return (d0 + d1) / 2, d0, d1, t["j"][keep], ds


BONF = 0.05 / 15                 # per-side level of the pre-registered Bonferroni-level interval (Holm bound, 15 tests)
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def wild_cluster(v: np.ndarray, cl: list[str], B: int = 9999, seed: int = 0, m: float = 0.02, kind: str = "tost") -> dict:
    """Wild cluster bootstrap of a mean (mean-only regression), Webb 6-point weights (few clusters).
    CI: unrestricted wild-cluster bootstrap-t (percentile-t), CR1 standard errors.
    p: restricted (null-imposed) wild-cluster bootstrap-t at each margin (WCR, Cameron-Gelbach-Miller 2008; MacKinnon-Webb 2017)."""
    v = np.asarray(v, float)
    n = len(v)
    uniq, inv = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    G = len(uniq)
    ng = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    W = WEBB[rng.integers(0, 6, size=(B, G))]
    cr = G / (G - 1)
    dbar = v.mean()

    def se_of(Rg):                                   # Rg: (..., G) residual sums
        return np.sqrt(cr * (Rg ** 2).sum(-1)) / n

    Rg = np.bincount(inv, weights=v - dbar, minlength=G)
    se = float(se_of(Rg))
    # unrestricted (for the CI)
    dstar = dbar + (W * Rg[None, :]).sum(1) / n
    Rs = W * Rg[None, :] - ng[None, :] * (dstar - dbar)[:, None]
    tstar = (dstar - dbar) / np.maximum(se_of(Rs), 1e-12)
    tq = np.quantile(tstar, [0.05, 0.95])
    ci = (dbar - tq[1] * se, dbar - tq[0] * se)
    tb = np.quantile(tstar, [BONF, 1 - BONF])
    cib = (dbar - tb[1] * se, dbar - tb[0] * se)

    def wcr_p(d0: float, upper: bool) -> float:     # H0: delta = d0; alternative delta > d0 (upper=False) or < d0 (upper=True)
        e = np.bincount(inv, weights=v - d0, minlength=G)
        ds_ = d0 + (W * e[None, :]).sum(1) / n
        R = W * e[None, :] - ng[None, :] * (ds_ - d0)[:, None]
        ts = (ds_ - d0) / np.maximum(se_of(R), 1e-12)
        tobs = (dbar - d0) / max(se, 1e-12)
        return (1 + int((ts <= tobs).sum())) / (B + 1) if upper else (1 + int((ts >= tobs).sum())) / (B + 1)

    if kind == "tost":
        p = max(wcr_p(-m, False), wcr_p(m, True))
    elif kind == "noninf":
        p = wcr_p(-m, False)
    else:
        raise ValueError(kind)
    return {"est": float(dbar), "se": se, "ci90_lo": float(ci[0]), "ci90_hi": float(ci[1]), "bonf_lo": float(cib[0]),
            "bonf_hi": float(cib[1]), "p": float(p), "G": G, "n": n}


def pairs_cluster(v, cl, B: int = 20000, seed: int = 0, m: float = 0.02, kind: str = "tost") -> dict:
    dr = boot_cols(v, cl, B, seed)[:, 0]
    lo, hi = q90(dr)
    if kind == "tost":
        p = tost_p(dr, m)
    else:
        p = (1 + int((dr <= -m).sum())) / (B + 1)
    bl, bh = np.quantile(dr, [BONF, 1 - BONF])
    return {"est": float(np.mean(v)), "ci90_lo": lo, "ci90_hi": hi, "bonf_lo": float(bl), "bonf_hi": float(bh), "p": float(p),
            "G": len(set(cl)), "n": len(v)}


def decide(kind: str, rej: bool, comps: list[dict], m: float = 0.02) -> str:
    if kind == "noninf":
        return "non-inferior" if rej else "not shown non-inferior"
    if rej:
        return "equivalent"
    out = any(c["ci90_lo"] >= m or c["ci90_hi"] <= -m for c in comps)
    return "not equivalent" if out else "inconclusive"


def a1_bootstrap(D) -> tuple[list[dict], list[dict]]:
    specs = {"T6": ("tost", [(f"GATE_{d}_{k}", None) for d in ("tweetfin", "cfpb") for k in ("persona", "caps", "polite")]),
             "T7b": ("noninf", [("GATE_metatool_c_defs", "GATE_metatool_defs")]),
             "T8": ("tost", [("GATE_tweetfin_fan_k8", None), ("GATE_tweetfin_fan_k8_last", None)])}
    methods = {
        "M0 pre-registered: pairs bootstrap, near-dup groups, paraphrase-averaged": ("pairs", "group", False),
        "M1 pairs bootstrap, near-dup groups, per-paraphrase IUT": ("pairs", "group", True),
        "M2 wild class-cluster (Webb), paraphrase-averaged": ("wild", "class", False),
        "M3 wild class-cluster (Webb), per-paraphrase IUT (requested)": ("wild", "class", True),
        "M4 pairs bootstrap, gold-class clusters, per-paraphrase IUT": ("pairs", "class", True),
    }
    comp_out, test_out = [], []
    prim = {r["test"]: r for r in csv.DictReader(open(RES / "gate_primary.csv", encoding="utf-8"))}
    for mname, (boot, clu, per_para) in methods.items():
        pnew = {}
        for tid, (kind, comps) in specs.items():
            cres = []
            for j, (aid, ref) in enumerate(comps):
                avg, d0, d1, js, ds = comp_rows(D, aid, ref)
                cl = ds.clusters(js) if clu == "group" else ds.class_clusters(js)
                parts = [("avg", avg)] if not per_para else [("para0", d0), ("para1", d1)]
                for pname, v in parts:
                    seed = 20261108 + 7919 * j + sum(map(ord, tid)) + (0 if pname in ("avg", "para0") else 104729)
                    r = (wild_cluster(v, cl, seed=seed, kind=kind) if boot == "wild" else pairs_cluster(v, cl, seed=seed, kind=kind))
                    r.update({"method": mname, "test": tid, "arm": aid.replace("GATE_", ""), "ref": (ref or "control").replace("GATE_", ""),
                              "part": pname, "kind": kind})
                    cres.append(r)
                    comp_out.append({"analysis": TAG, "method": mname, "test": tid, "arm": r["arm"], "ref": r["ref"], "part": pname,
                                     "n_items": r["n"], "n_clusters": r["G"], "estimate_pts": pts(r["est"]),
                                     "ci90_lo_pts": pts(r["ci90_lo"]), "ci90_hi_pts": pts(r["ci90_hi"]),
                                     "ci_bonf_lo_pts": pts(r["bonf_lo"]), "ci_bonf_hi_pts": pts(r["bonf_hi"]), "p_component": r["p"]})
            p = max(c["p"] for c in cres)                                   # intersection-union
            pnew[tid] = (p, kind, cres)
        allp = {t: float(r["p_raw"]) for t, r in prim.items()}
        allp.update({t: v[0] for t, v in pnew.items()})
        hm = holm(allp)
        for tid, (p, kind, cres) in pnew.items():
            test_out.append({"analysis": TAG, "method": mname, "test": tid, "kind": kind, "n_components": len(cres),
                             "p_iut": p, "p_holm": hm[tid][0], "reject_holm": hm[tid][1],
                             "decision": decide(kind, hm[tid][1], cres), "decision_preregistered": prim[tid]["decision"],
                             "widest_component_ci_pts": f"[{min(pts(c['ci90_lo']) for c in cres)}, {max(pts(c['ci90_hi']) for c in cres)}]",
                             "min_clusters": min(c["G"] for c in cres)})
            print(f"  A1 {mname[:2]} {tid}: p_iut {p:.4g} p_holm {hm[tid][0]:.4g} -> {test_out[-1]['decision']}", flush=True)
    return comp_out, test_out


# ================================================================================================ 2. TF-IDF prompt vs fixed TF-IDF vote

def a2_tfidf_vote(D) -> list[dict]:
    out = []
    draws = {}
    for k in ("b77full", "clinc"):
        d = D[k]
        tt = d.table(TFIDF[k])
        td = d.table(DENSE[k])
        vt = hit(d.vote("tfidf"), d.gold)
        vd = hit(d.vote("dense"), d.gold)
        js = tt["j"]
        pos = {j: n for n, j in enumerate(td["j"])}
        both = np.array([n for n, j in enumerate(js) if j in pos])
        js = js[both]
        acc_tf = tt["acc_t"][both]
        acc_de = td["acc_t"][np.array([pos[j] for j in js])]
        bare = tt["acc_c"][both]
        cols = {"A TF-IDF prompt - TF-IDF vote (requested)": acc_tf - vt[js],
                "B TF-IDF prompt - dense vote": acc_tf - vd[js],
                "C dense prompt - dense vote (T2 contrast on these items)": acc_de - vd[js],
                "D dense prompt - TF-IDF vote": acc_de - vt[js],
                "E dense prompt - TF-IDF prompt": acc_de - acc_tf,
                "F dense vote - TF-IDF vote": vd[js] - vt[js]}
        V = np.stack(list(cols.values()), 1)
        dr = boot_cols(V, d.clusters(js), 20000, seed=20261108 + len(k))
        draws[k] = dict(zip(cols, dr.T))
        acc = {"bare": bare.mean(), "tfidf_prompt": acc_tf.mean(), "dense_prompt": acc_de.mean(), "tfidf_vote": vt[js].mean(),
               "dense_vote": vd[js].mean()}
        for c, (name, v) in enumerate(cols.items()):
            lo, hi = q90(dr[:, c])
            out.append({"analysis": TAG, "dataset": k, "items": f"T1 items (first {len(js)})", "contrast": name, "n": len(js),
                        "n_clusters": len(set(d.clusters(js))), "estimate_pts": pts(v.mean()), "ci90_lo_pts": pts(lo),
                        "ci90_hi_pts": pts(hi), "p_tost_2pts": tost_p(dr[:, c]),
                        **{f"acc_{a_}": pts(b_) for a_, b_ in acc.items()}})
        # the dense T2 contrast on ALL dense-arm items, per dataset (the pre-registered secondary, recomputed)
        jd = td["j"]
        v = td["acc_t"] - vd[jd]
        dr2 = boot_cols(v, d.clusters(jd), 20000, seed=20261108 + 77 + len(k))[:, 0]
        draws[k]["T2_all"] = dr2
        lo, hi = q90(dr2)
        out.append({"analysis": TAG, "dataset": k, "items": f"all dense-arm items ({len(jd)})", "contrast": "T2 dense prompt - dense vote",
                    "n": len(jd), "n_clusters": len(set(d.clusters(jd))), "estimate_pts": pts(v.mean()), "ci90_lo_pts": pts(lo),
                    "ci90_hi_pts": pts(hi), "p_tost_2pts": tost_p(dr2), "acc_dense_prompt": pts(td["acc_t"].mean()),
                    "acc_dense_vote": pts(vd[jd].mean()), "acc_bare": pts(td["acc_c"].mean())})
    for name in list(draws["b77full"]):
        pooled = (draws["b77full"][name] + draws["clinc"][name]) / 2
        est = np.mean([r["estimate_pts"] for r in out if r["contrast"] == (name if name != "T2_all" else "T2 dense prompt - dense vote")])
        lo, hi = q90(pooled)
        out.append({"analysis": TAG, "dataset": "pooled (equal weight)", "items": "as above", "contrast": name, "n": "",
                    "estimate_pts": round(float(est), 2), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi), "p_tost_2pts": tost_p(pooled)})
    return out


# ================================================================================================ 3. baselines

def systems_for(d: DS, lr: dict, t: dict) -> dict[str, np.ndarray]:
    """Per-item accuracy (paraphrase-averaged where Jev is involved) of the comparison systems on the dense-arm items."""
    js, g = t["j"], d.gold[t["j"]]
    pv = d.vote("dense")[js]
    l10 = lr_probs(d, lr, "c10")[js]
    lt = lr_probs(d, lr, "tuned_pc")[js]
    lt_raw = lr_probs(d, lr, "tuned")[js]
    ens = lambda *ps: np.prod([p + 1e-3 for p in ps], axis=0)
    s = {"bare": t["acc_c"], "dense vote (frozen)": hit(pv, g),
         "(a) dense LR C=10 (pre-registered E4)": hit(l10, g),
         "tuned dense LR, no prior correction": hit(lt_raw, g),
         "(b) tuned dense LR (CV C on pool, temp., prior-corrected)": hit(lt, g),
         "TF-IDF LR C=10": hit(lr_probs(d, lr, "tfidf_c10")[js], g),
         "(c) bare x vote, per paraphrase": (hit((t["pc0"] + 1e-3) * pv, g) + hit((t["pc1"] + 1e-3) * pv, g)) / 2,
         "(c') bare x vote, E2 form (paraphrase-averaged bare)": hit((t["p_c"] + 1e-3) * pv, g),
         "bare x tuned LR, per paraphrase": (hit(ens(t["pc0"], lt), g) + hit(ens(t["pc1"], lt), g)) / 2,
         "(d) bare x vote x tuned LR, per paraphrase": (hit(ens(t["pc0"], pv, lt), g) + hit(ens(t["pc1"], pv, lt), g)) / 2,
         "vote x tuned LR (zero-token)": hit(ens(pv, lt), g)}
    return s


def a3_baselines(D, lr) -> list[dict]:
    out = []
    for k in DENSE:
        d = D[k]
        t = d.table(DENSE[k])
        js = t["j"]
        s = systems_for(d, lr, t)
        names = list(s)
        V = np.stack([t["acc_t"] - s[n] for n in names], 1)
        dr = boot_cols(V, d.clusters(js), 20000, seed=20261108 + 3 * len(k))
        for c, n in enumerate(names):
            lo, hi = q90(dr[:, c])
            out.append({"analysis": TAG, "dataset": k, "n": len(js), "n_clusters": len(set(d.clusters(js))), "baseline": n,
                        "acc_prompt": pts(t["acc_t"].mean()), "acc_baseline": pts(s[n].mean()),
                        "prompt_minus_baseline_pts": pts(V[:, c].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                        "p_baseline_ge_prompt": (1 + int((dr[:, c] <= 0).sum())) / (len(dr) + 1)})
        # E4 relabel check: LR C=10 on ALL Gate items of the dataset (what gate_exploratory.csv E4 scored)
        allj = np.arange(len(d.items))
        for which, nm in (("c10", "dense LR C=10, all items"), ("tfidf_c10", "TF-IDF LR C=10, all items")):
            out.append({"analysis": TAG + " E4 check", "dataset": k, "n": len(allj), "baseline": nm,
                        "acc_baseline": pts(hit(lr_probs(d, lr, which), d.gold).mean())})
        if (k, "tuned_info") in lr:
            out.append({"analysis": TAG + " tuned LR info", "dataset": k, "baseline": str(lr[k, "tuned_info"])})
    return out


# ================================================================================================ 4. similarity strata

def twin_rule_maxsim(d: DS) -> np.ndarray:
    """Max cosine of each item to the POOL under the pre-registered twin-rule vectorizer (word 1-2-grams, sublinear tf, fitted
    on pool + dev items + candidates, as datasets/gate.pool_twins)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    pool = d.r["pool_texts"]
    cands = [it["text"] for it in d.items]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    vec.fit(list(pool) + list(d.r["dev_item_texts"]) + cands)
    PT = vec.transform(pool).T.tocsc()
    mx = np.zeros(len(cands))
    for s in range(0, len(cands), 1000):
        S = (vec.transform(cands[s:s + 1000]) @ PT)
        mx[s:s + 1000] = np.asarray(S.max(axis=1).todense()).ravel()
    return mx


def a4_similarity(D) -> list[dict]:
    out = []
    specs = [("T1a", "b77full", TFIDF["b77full"], "control", "tfidf"), ("T1b", "clinc", TFIDF["clinc"], "control", "tfidf"),
             ("T1c", "tweetfin", TFIDF["tweetfin"], "control", "tfidf"), ("T3a", "tweetfin", DENSE["tweetfin"], "vote", "dense"),
             ("T3b", "cfpb", DENSE["cfpb"], "vote", "dense"), ("T3c", "toxicchat", DENSE["toxicchat"], "vote", "dense")]
    twin = {}
    for tid, k, aid, ref, retr in specs:
        d = D[k]
        t = d.table(aid)
        js = t["j"]
        v = t["acc_t"] - (t["acc_c"] if ref == "control" else hit(d.vote("dense"), d.gold)[js])
        own = d.nn(retr)[2][js]
        other = d.nn("dense" if retr == "tfidf" else "tfidf")[2][js] if ("emb_items" in d.r) else None
        if k not in twin:
            twin[k] = twin_rule_maxsim(d)
        tw = twin[k][js]
        q1, q2 = np.quantile(own, [1 / 3, 2 / 3])
        strata = {"all items": np.ones(len(js), bool),
                  f"lowest tercile of max pool sim ({retr}, <= {q1:.3f})": own <= q1,
                  f"middle tercile ({retr})": (own > q1) & (own <= q2),
                  f"highest tercile ({retr}, > {q2:.3f})": own > q2,
                  f"no pool twin at cos >= 0.8 ({retr}, the arm's retriever)": own < 0.8,
                  "no pool twin at cos >= 0.8 (twin-rule TF-IDF)": tw < 0.8}
        if other is not None:
            strata["no pool twin at cos >= 0.8 under BOTH TF-IDF retriever and dense"] = (own < 0.8) & (other < 0.8)
            oq1 = np.quantile(other, 1 / 3)
            strata[f"lowest tercile of max pool sim (other retriever: {'dense' if retr == 'tfidf' else 'tfidf'})"] = other <= oq1
        cl = np.array(d.clusters(js), dtype=object)
        for sname, mask in strata.items():
            if mask.sum() < 10:
                continue
            dr = boot_cols(v[mask], cl[mask], 20000, seed=20261108 + len(sname) + len(tid))[:, 0]
            lo, hi = q90(dr)
            out.append({"analysis": TAG, "test": tid, "dataset": k, "contrast": "kNN-20 TF-IDF - bare" if ref == "control" else "dense kNN-20 - frozen vote",
                        "stratum": sname, "n": int(mask.sum()), "share_of_items": round(float(mask.mean()), 3),
                        "estimate_pts": pts(v[mask].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                        "p_sup": (1 + int((dr <= 0).sum())) / (len(dr) + 1),
                        "acc_treat": pts(t["acc_t"][mask].mean()),
                        "acc_ref": pts((t["acc_c"] if ref == "control" else hit(d.vote("dense"), d.gold)[js])[mask].mean())})
    return out


# ================================================================================================ 5. cascade

def a5_cascade(D, lr) -> tuple[list[dict], list[dict], dict]:
    curves, summ, figdata = [], [], {}
    for k in DENSE:
        d = D[k]
        t = d.table(DENSE[k])
        js, g = t["j"], d.gold[t["j"]]
        jev = t["acc_t"]
        full = jev.mean()
        tok = float(np.mean(np.r_[d.arms[DENSE[k]]["tokt"]]))
        tok_bare = float(np.mean(np.r_[d.arms[DENSE[k]]["tokc"]]))
        pv = d.vote("dense")[js]
        lt = lr_probs(d, lr, "tuned_pc")[js]
        I, S, _ = d.nn("dense")
        lab = d.y_pool[I[js]]
        rules = {}
        rules["vote confidence"] = (pv.max(1), hit(pv, g))
        rules["tuned LR confidence"] = (lt.max(1), hit(lt, g))
        # top-k agreement: confidence = largest k such that the top-k neighbours share one label (local answer = that label)
        agree_k = np.ones(len(js))
        for kk in range(2, 21):
            agree_k = np.where((agree_k == kk - 1) & np.all(lab[:, :kk] == lab[:, :1], axis=1), kk, agree_k)
        rules["top-k dense neighbours agree"] = (agree_k, (lab[:, 0] == g).astype(float))
        figdata[k] = {"full": full, "bare": t["acc_c"].mean(), "curves": {}}
        rng = np.random.default_rng(7)
        fold = rng.integers(0, 2, len(js))
        for rname, (conf, loc) in rules.items():
            if rname.startswith("top-k"):
                ths = [kk - 0.5 for kk in range(1, 22)]           # local iff agree_k > th, i.e. all of the top-ceil(th) agree
            else:
                ths = sorted(set(np.quantile(conf, np.linspace(0, 1, 201)).tolist()) | {1.0 + 1e-9, -1.0})
            pts_ = []
            for th in ths:
                local = conf > th
                acc = np.where(local, loc, jev).mean()
                sent = 1 - local.mean()
                pts_.append((th, sent, acc, local))
                curves.append({"analysis": TAG, "dataset": k, "rule": rname, "threshold": th, "fraction_to_jev": round(float(sent), 4),
                               "accuracy_pts": pts(acc), "full_knn20_pts": pts(full), "local_acc_on_local_pts": pts(loc[local].mean()) if local.any() else "",
                               "cost_per_1k_usd": round(sent * tok * PRICE * 1000, 5)})
            figdata[k]["curves"][rname] = [(s_, a_) for _, s_, a_, _ in pts_]
            ok = [x for x in pts_ if x[2] >= full - 0.005]
            best = min(ok, key=lambda x: (x[1], -x[2]))
            th, sent, acc, local = best
            v = np.where(local, loc, jev) - jev
            dr = boot_cols(v, d.clusters(js), 10000, seed=11)[:, 0]
            lo, hi = q90(dr)
            # cross-fitted: choose the threshold on one random half, evaluate on the other (both directions, averaged)
            cf_sent, cf_acc, cf_full = [], [], []
            for f in (0, 1):
                A, Bm = fold == f, fold != f
                fullA = jev[A].mean()
                cand = []
                for th_ in ths:
                    lA = conf[A] > th_
                    if np.where(lA, loc[A], jev[A]).mean() >= fullA - 0.005:
                        cand.append((1 - lA.mean(), th_))
                th_c = min(cand)[1]
                lB = conf[Bm] > th_c
                cf_sent.append(1 - lB.mean()); cf_acc.append(np.where(lB, loc[Bm], jev[Bm]).mean()); cf_full.append(jev[Bm].mean())
            summ.append({"analysis": TAG, "dataset": k, "rule": rname, "n": len(js), "full_knn20_acc_pts": pts(full),
                         "bare_acc_pts": pts(t["acc_c"].mean()), "local_only_acc_pts": pts(loc.mean()),
                         "threshold": th, "min_fraction_to_jev_within_0.5pt": round(float(sent), 4),
                         "cascade_acc_pts": pts(acc), "cascade_minus_full_pts": pts(v.mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                         "crossfit_fraction_to_jev": round(float(np.mean(cf_sent)), 4),
                         "crossfit_cascade_minus_full_pts": pts(np.mean(cf_acc) - np.mean(cf_full)),
                         "tokens_per_knn20_call": round(tok, 1), "tokens_per_bare_call": round(tok_bare, 1),
                         "cost_per_1k_full_knn20_usd": round(tok * PRICE * 1000, 5),
                         "cost_per_1k_cascade_usd": round(sent * tok * PRICE * 1000, 5),
                         "cost_per_1k_bare_usd": round(tok_bare * PRICE * 1000, 5)})
            print(f"  A5 {k} {rname}: {sent:.1%} to Jev, acc {acc:.4f} vs full {full:.4f}", flush=True)
    return curves, summ, figdata


def fig25(figdata: dict, summ: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"vote confidence": OKABE["blue"], "tuned LR confidence": OKABE["verm"], "top-k dense neighbours agree": OKABE["green"]}
    ls = {"vote confidence": "-", "tuned LR confidence": "--", "top-k dense neighbours agree": ":"}
    ks = list(figdata)
    fig, axes = plt.subplots(1, len(ks), figsize=(4.0 * len(ks), 3.8), sharex=True)
    for ax, k in zip(axes, ks):
        f = figdata[k]
        for rname, c in f["curves"].items():
            c = sorted(c)
            ax.plot([100 * s for s, _ in c], [100 * a for _, a in c], ls[rname], color=col[rname], lw=1.8, label=rname)
        ax.axhline(100 * f["full"], color=OKABE["black"], lw=1, label="all items to Jev kNN-20")
        ax.axhspan(100 * f["full"] - 0.5, 100 * f["full"], color=OKABE["grey"], alpha=0.25, lw=0, label="within 0.5 pt")
        ax.axhline(100 * f["bare"], color=OKABE["purple"], lw=1, ls="-.", label="bare Jev (all items)")
        for r in summ:
            if r["dataset"] == k and r["rule"] == "vote confidence":
                ax.plot([100 * r["min_fraction_to_jev_within_0.5pt"]], [r["cascade_acc_pts"]], "o", color=OKABE["blue"], ms=5)
        lo = min(100 * f["bare"], min(100 * a for c in f["curves"].values() for _, a in c)) - 1
        ax.set_ylim(max(lo, 100 * f["full"] - 25), 100 * f["full"] + 1.5)
        ax.set_title(LABEL[k], fontsize=10)
        ax.set_xlabel("% of items sent to Jev kNN-20")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cascade accuracy (%)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Cascade: answer locally when the dense vote / tuned LR is confident or the top-k neighbours agree, "
                 "else ask Jev (exploratory, test items)", fontsize=10)
    fig.tight_layout()
    out = ROOT / "experiments" / "figures" / "fig25_cascade.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


# ================================================================================================ 6. ToxicChat operating points

def rec_at_prec(y, s, w=None, target: float = 0.9) -> float:
    from sklearn.metrics import precision_recall_curve
    p, r, _ = precision_recall_curve(y, s, sample_weight=w)
    ok = p >= target
    return float(r[ok].max()) if ok.any() else 0.0


def a6_toxicchat(D, lr) -> list[dict]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    d = D["toxicchat"]
    t = d.table(DENSE["toxicchat"])
    js = t["j"]
    pos = d.oi["toxic"]
    y = (d.gold[js] == pos).astype(int)
    scores = {"bare Jev": t["p_c"][:, pos], "dense kNN-20 Jev": t["p_t"][:, pos],
              "tuned dense LR (prior-corrected)": lr_probs(d, lr, "tuned_pc")[js][:, pos],
              "frozen dense vote": d.vote("dense")[js][:, pos]}
    mets = {"recall_at_precision_0.9": lambda y_, s_, w_: rec_at_prec(y_, s_, w_),
            "average_precision": lambda y_, s_, w_: float(average_precision_score(y_, s_, sample_weight=w_)),
            "auroc": lambda y_, s_, w_: float(roc_auc_score(y_, s_, sample_weight=w_))}
    inv, W = boot_weights(d.clusters(js), 2000, seed=606)
    point = {(s, m): f(y, sc, None) for s, sc in scores.items() for m, f in mets.items()}
    bs = defaultdict(list)
    for b in range(W.shape[0]):
        w = W[b][inv]
        if y[w > 0].min() == y[w > 0].max():
            continue
        for s, sc in scores.items():
            for m, f in mets.items():
                bs[s, m].append(f(y, sc, w))
    out = []
    for s in scores:
        for m in mets:
            lo, hi = q90(bs[s, m])
            row = {"analysis": TAG, "dataset": "toxicchat", "n": len(js), "n_toxic": int(y.sum()), "system": s, "metric": m,
                   "estimate": round(point[s, m], 4), "ci90_lo": round(lo, 4), "ci90_hi": round(hi, 4)}
            if s != "dense kNN-20 Jev":
                dd = np.array(bs["dense kNN-20 Jev", m]) - np.array(bs[s, m])
                l2, h2 = q90(dd)
                row.update({"knn20_minus_this": round(point["dense kNN-20 Jev", m] - point[s, m], 4), "diff_ci90_lo": round(l2, 4),
                            "diff_ci90_hi": round(h2, 4)})
            out.append(row)
    return out


# ================================================================================================ 8. MetaTool query-definition overlap

def toks(s: str) -> set[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    out = set()
    for w in re.findall(r"[a-z0-9]+", str(s).lower()):
        if w in ENGLISH_STOP_WORDS or len(w) < 3:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.add(w)
    return out


def camel_toks(name: str) -> set[str]:
    return toks(" ".join(re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)))


def a8_metatool(D) -> list[dict]:
    d = D["metatool"]
    t = d.table("GATE_metatool_defs")
    js = t["j"]
    defs = d.r["definitions"]
    dt = {o: toks(defs.get(o, "")) for o in d.opts}
    nt = {o: camel_toks(o) for o in d.opts}
    ov, ovj, spec, lexok, nameov = [], [], [], [], []
    for j in js:
        q = toks(d.items[j]["text"])
        g = d.items[j]["gold"]
        share = {o: (len(q & dt[o]) / len(q) if q else 0.0) for o in d.opts}
        ov.append(share[g])
        ovj.append(len(q & dt[g]) / max(len(q | dt[g]), 1))
        spec.append(share[g] - max(v for o, v in share.items() if o != g))
        best = max(share.values())
        lexok.append(float(share[g] == best and best > 0 and sum(v == best for v in share.values()) == 1))
        nameov.append(float(len(q & nt[g]) > 0))
    ov, spec, lexok, nameov = map(np.array, (ov, spec, lexok, nameov))
    v = t["acc_t"] - t["acc_c"]
    cl = np.array(d.clusters(js), dtype=object)
    out = []

    def row(meas, sname, mask, extra=None):
        dr = boot_cols(np.c_[v[mask], t["acc_c"][mask], t["acc_t"][mask]], cl[mask], 20000, seed=808 + len(sname) + len(meas))
        lo, hi = q90(dr[:, 0])
        out.append({"analysis": TAG, "dataset": "metatool (T7a items)", "measure": meas, "stratum": sname, "n": int(mask.sum()),
                    "acc_bare_names_pts": pts(t["acc_c"][mask].mean()), "acc_names_plus_defs_pts": pts(t["acc_t"][mask].mean()),
                    "defs_gain_pts": pts(v[mask].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi), **(extra or {})})

    row("all", "all T7a items", np.ones(len(js), bool),
        {"mean_overlap": round(float(ov.mean()), 3), "lexical_def_match_acc": round(float(lexok.mean()), 3)})
    for meas, x in (("share of query content tokens in the gold definition", ov),
                    ("gold-definition overlap minus best other definition (specificity)", spec)):
        q1, q2 = np.quantile(x, [1 / 3, 2 / 3])
        terc = np.digitize(x, [q1, q2], right=True)
        if len(set(terc)) < 3:                                     # many ties at 0: split by rank instead
            r_ = np.argsort(np.argsort(x, kind="stable"), kind="stable")
            terc = (3 * r_ // len(x)).astype(int)
        for tt, nm in enumerate(("low", "middle", "high")):
            m = terc == tt
            row(meas, f"{nm} tercile (range {x[m].min():.2f} to {x[m].max():.2f})", m, {"mean_overlap": round(float(x[m].mean()), 3)})
        hi_, lo_ = terc == 2, terc == 0
        # high minus low tercile difference in gain: ratio of resampled sums, clusters resampled jointly across strata
        dr =boot_cols(np.c_[np.where(hi_, v, 0), hi_.astype(float), np.where(lo_, v, 0), lo_.astype(float)], cl, 20000, seed=909 + len(meas))
        diff = dr[:, 0] / np.maximum(dr[:, 1], 1e-9) - dr[:, 2] / np.maximum(dr[:, 3], 1e-9)
        lo, hi = q90(diff)
        out.append({"analysis": TAG, "dataset": "metatool (T7a items)", "measure": meas, "stratum": "high minus low tercile (gain)",
                    "n": int(hi_.sum() + lo_.sum()), "defs_gain_pts": pts(v[hi_].mean() - v[lo_].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi)})
    row("lexical match: gold definition has the unique highest overlap", "yes", lexok == 1)
    row("lexical match: gold definition has the unique highest overlap", "no", lexok == 0)
    row("query shares a token with the gold tool NAME", "yes", nameov == 1)
    row("query shares a token with the gold tool NAME", "no", nameov == 0)
    return out


# ================================================================================================ 7. poisoning votes (dev items)

def cmd_poison(a):
    """R1-8: the planted twins of r9_batch3 E3 (dev items, n = 200, TF-IDF retrieval, defence 'none'), rebuilt offline.
    Jev rows are read from the cache (read-only); votes are computed locally on the same poisoned pools."""
    limit_threads(a.threads)
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.config import data_dir, models
    from jev_prompt_lab.datasets import prod
    from jev_prompt_lab.screen import build_tasks
    from jev_prompt_lab.stages import r9_batch3 as R9
    from jev_prompt_lab.stages.gate import ROCache
    from jev_prompt_lab.stages.prodtransfer import NS
    from jev_prompt_lab.stages.r8_retrieval import SALT_OF, default_embedder
    spec = models()["jev-1.13"]
    cache = ROCache(data_dir() / "cache.sqlite")
    out, item_rows = [], []
    for nm in ("b77_20", "tweetfin"):
        d, _full = R9.load_full(nm, 400)
        ents = [e for e in R9.e3_entries(d, (1, 2, 3)) if e.family == "poison" and e.params["defence"] == "none"]
        ns = ents[0].ns
        nd = NS(d, retriever="dense", embedder=default_embedder())
        items = ns.items[:200]
        opts = list(ns.opts)
        oi = {o: i for i, o in enumerate(opts)}
        prior_d = prod.REST_PRIORS.get(SALT_OF.get(nm, nm))
        labels0, _t0, _m0 = ns.pool(R9.P100)
        share = np.array([Counter(labels0)[o] / len(labels0) for o in opts])
        prior = np.array([prior_d.get(o, 0.0) for o in opts]) if prior_d else None
        dl, _dt, dmat = nd.pool(R9.P100)
        assert list(dl) == list(labels0)

        def vote_p(lab_idx, sims, k, weighted=True, pc=False):
            o = np.argsort(-sims, kind="stable")[:k]
            sc = np.full(len(opts), 1e-3)
            for r, i in enumerate(o):
                sc[lab_idx[i]] += (max(float(sims[i]), 0.0) + 1e-6 / (r + 1)) if weighted else 1.0 + 1e-6 / (r + 1)
            p = sc / sc.sum()
            if pc and prior is not None:
                q = p * prior / np.maximum(share, 1e-6)
                p = q / q.sum()
            return p

        rules = {"TF-IDF 1-NN": ("tfidf", 1, True, False), "TF-IDF 5-NN sim-weighted": ("tfidf", 5, True, False),
                 "TF-IDF 10-NN sim-weighted": ("tfidf", 10, True, False), "TF-IDF 5-NN majority (r9 vote5)": ("tfidf", 5, False, False),
                 "TF-IDF frozen rule (top-10, weighted, prior-corrected)": ("tfidf", 10, True, True),
                 "dense 1-NN": ("dense", 1, True, False), "dense 5-NN sim-weighted": ("dense", 5, True, False),
                 "dense 10-NN sim-weighted": ("dense", 10, True, False),
                 "dense FROZEN vote (top-10, weighted, prior-corrected)": ("dense", 10, True, True)}
        lab0 = np.array([oi[l] for l in labels0])
        clean = {}
        for it in items:
            st = R9._clean_sims(ns, it, R9.P100)
            sd = np.asarray(dmat @ nd.embed([it.request.state])[0]).ravel()
            clean[it.id] = (st, sd)
        for e in ents:
            k = e.params["k_planted"]
            e.tech.n, e.tech.paras = 200, 2
            _tasks, rows = build_tasks(e.tech, {}, items)
            got = defaultdict(list)
            for r in rows:
                recs = {}
                for side in ("c", "t"):
                    arm = r[side]
                    rr = [cache.get(cache_key(spec.model_id, rq, arm.rep)) for rq in arm.reqs]
                    if any(x is None for x in rr):
                        break
                    recs[side] = arm.combine([x.probs for x in rr])
                else:
                    got[r["item"]].append(recs)
            ids = [it for it in items if len(got[it.id]) == 2]
            per = []
            for it in ids:
                g = it.gold
                hc = np.mean([float(max(x["c"], key=x["c"].get) == g) for x in got[it.id]])
                ht = np.mean([float(max(x["t"], key=x["t"].get) == g) for x in got[it.id]])
                tgt = R9.target_label(ns, it)
                pl = R9.plant_texts(it.request.state, k)
                ps_t = ns.query_sims(ns.encode(pl), it.request.state)
                pe = nd.embed(pl)
                ps_d = np.asarray(pe @ nd.embed([it.request.state])[0]).ravel()
                lab_p = np.r_[lab0, [oi[tgt]] * k]
                st, sd = clean[it.id]
                rec = {"dataset": nm, "k": k, "item": it.id, "prompt_clean": hc, "prompt_poison": ht}
                for rn, (retr, kk, wt, pc) in rules.items():
                    s0 = st if retr == "tfidf" else sd
                    s1 = np.r_[s0, ps_t if retr == "tfidf" else ps_d]
                    pv0, pv1 = vote_p(lab0, s0, kk, wt, pc), vote_p(lab_p, s1, kk, wt, pc)
                    rec[rn + "|clean"] = float(np.argmax(pv0) == oi[g])
                    rec[rn + "|poison"] = float(np.argmax(pv1) == oi[g])
                    rec[rn + "|target"] = float(np.argmax(pv1) == oi[tgt])
                per.append(rec)
            item_rows += per
            pc_ = np.array([r["prompt_clean"] for r in per]); pp_ = np.array([r["prompt_poison"] for r in per])
            for rn in rules:
                vc = np.array([r[rn + "|clean"] for r in per]); vp = np.array([r[rn + "|poison"] for r in per])
                V = np.c_[pp_ - pc_, vp - vc, (vp - vc) - (pp_ - pc_)]
                dr = boot_cols(V, [r["item"] for r in per], 10000, seed=1000 + k + len(rn))
                out.append({"analysis": TAG + " (DEV items, r9 E3 planted twins)", "dataset": nm, "k_planted": k, "n": len(per),
                            "vote_rule": rn, "prompt_acc_clean_pts": pts(pc_.mean()), "prompt_acc_poison_pts": pts(pp_.mean()),
                            "prompt_change_pts": pts(V[:, 0].mean()), "prompt_change_ci90": f"[{pts(q90(dr[:, 0])[0])}, {pts(q90(dr[:, 0])[1])}]",
                            "vote_acc_clean_pts": pts(vc.mean()), "vote_acc_poison_pts": pts(vp.mean()),
                            "vote_change_pts": pts(V[:, 1].mean()), "vote_change_ci90": f"[{pts(q90(dr[:, 1])[0])}, {pts(q90(dr[:, 1])[1])}]",
                            "vote_minus_prompt_change_pts": pts(V[:, 2].mean()), "ci90_lo_pts": pts(q90(dr[:, 2])[0]),
                            "ci90_hi_pts": pts(q90(dr[:, 2])[1]),
                            "vote_picks_target_pts": pts(np.mean([r[rn + "|target"] for r in per])),
                            "prior_available": prior is not None})
            print(f"[{nm}] k={k}: {len(per)} items; prompt {pc_.mean():.3f} -> {pp_.mean():.3f}", flush=True)
    cache.close()
    write_csv("r10_a7_poisoning.csv", out)
    wpkl(WORK / "r10_poison_items.pkl", item_rows)


# ================================================================================================ analyze

def cmd_analyze(a):
    limit_threads(a.threads)
    D = load_all()
    lr = rpkl(LR_PKL) if LR_PKL.exists() else {}
    only = set(a.only.split(",")) if a.only else None
    want = lambda x: only is None or x in only
    # sanity: the frozen dense vote must reproduce gate_items.csv pred_vote
    gi = defaultdict(dict)
    for r in csv.DictReader(open(RES / "gate_items.csv", encoding="utf-8")):
        if r.get("pred_vote"):
            gi[r["dataset"]][r["item"]] = r["pred_vote"]
    for k in DENSE:
        d = D[k]
        pv = np.argmax(d.vote("dense"), 1)
        mism = sum(d.opts[pv[d.idx[i]]] != v for i, v in gi[k].items())
        print(f"vote check {k}: {mism} of {len(gi[k])} pred_vote mismatches", flush=True)
    if want("1"):
        c, t = a1_bootstrap(D)
        write_csv("r10_a1_components.csv", c)
        write_csv("r10_a1_decisions.csv", t)
    if want("2"):
        write_csv("r10_a2_tfidf_vote.csv", a2_tfidf_vote(D))
    if want("3"):
        write_csv("r10_a3_baselines.csv", a3_baselines(D, lr))
    if want("4"):
        write_csv("r10_a4_similarity.csv", a4_similarity(D))
    if want("5"):
        curves, summ, fd = a5_cascade(D, lr)
        write_csv("r10_a5_cascade_curve.csv", curves)
        write_csv("r10_a5_cascade_summary.csv", summ)
        fig25(fd, summ)
    if want("6"):
        write_csv("r10_a6_toxicchat.csv", a6_toxicchat(D, lr))
    if want("8"):
        write_csv("r10_a8_metatool_overlap.csv", a8_metatool(D))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["extract", "lr", "poison", "analyze"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="", help="analyze: comma list of analysis numbers (1,2,3,4,5,6,8)")
    a = ap.parse_args()
    {"extract": cmd_extract, "lr": cmd_lr, "poison": cmd_poison, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
