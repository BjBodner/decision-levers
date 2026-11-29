"""Round 8b, second batch of FREE analyses on cached Jev probability vectors (N106, N115, N117, N118, N119).  NO API CALLS, EVER.

Reuses the extraction machinery of analysis_r8_value.py (read-only cache, project technique code, cache misses reported and skipped).
Writes only new files: experiments/results/r8b_*.csv (+ r8b_work/, r8b_cells.pkl), experiments/figures/fig16..fig20_*.png.

    python experiments/analysis_r8b.py extract        # Jev bare / gk20 probabilities per (dataset, retriever, P), neighbours, dense LR -> r8b_cells.pkl
    python experiments/analysis_r8b.py n115           # kNN-vote parity, strata, decomposition      (fig17)
    python experiments/analysis_r8b.py n106           # labels-per-class law, LR crossover           (fig16)
    python experiments/analysis_r8b.py n117           # similarity-binned gain, near-duplicate bin   (fig18)
    python experiments/analysis_r8b.py n118           # per-class gain, confusions, label-suspects   (fig19)
    python experiments/analysis_r8b.py n119           # shortlist value                              (fig20)
    python experiments/analysis_r8b.py all

Conventions.  Probabilities of a system are the mean over the two instruction paraphrases (as analysis_r8_value), argmax of the mean = prediction
(within ~0.25 points of the stage CSVs, which average per-row hits).  Log-probability = log(max(p_gold, 0.005)).  Intervals: item bootstrap, 90%
(5th/95th percentile, the project's convention); all paired comparisons use the SAME resampled items.  Environment as analysis_r8_value.py:
HF_HUB_DISABLE_SYMLINKS_WARNING=1, PYTHONIOENCODING=utf-8, run from the project root with the project venv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import pickle
import sqlite3
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_r8_value as V  # noqa: E402

ROOT, RES, FIG, REP = V.ROOT, V.RES, V.FIG, V.REP
WORK = RES / "r8b_work"
CELLS_PKL = RES / "r8b_cells.pkl"
OKABE = V.OKABE
EPS = 0.005
PLIST = (1, 2, 3, 5, 10, 20, 50, 100)
DENSE_DS = ("b77_20", "tweetfin", "ledgar", "cfpb", "toxicchat")          # datasets where Jev + dense kNN-20 was run (N100)
PROD_DS = ["b77_20", "b77s1", "b77s2", "b77s3", "b77s4", "b77s5", "b77full", "tweetfin", "ledgar", "tickq", "cfpb", "toxicchat",
           "enron05", "enron20"]
ND_DS = ["tweetfin_nd", "ledgar_nd", "cfpb_nd", "tickq_nd", "toxicchat_nd"]
S1_DS = {"b77_20s1": {"arm": "F_gk20", "Pmax": 200, "plist": (1, 5, 20, 100, 200)},
         "clinc": {"arm": "C_gk20", "Pmax": 80, "plist": (1, 5, 20, 80)}}
LABEL = {"b77_20": "Banking77-20 (registered)", "b77_20s1": "Banking77-20 (screen items, 200/class)", "b77s1": "B77 random-20 #1", "b77s2": "B77 random-20 #2",
         "b77s3": "B77 random-20 #3", "b77s4": "B77 random-20 #4", "b77s5": "B77 random-20 #5", "b77full": "Banking77 all 77", "clinc": "CLINC150",
         "tweetfin": "Tweets (finance topics)", "ledgar": "LEDGAR", "tickq": "Helpdesk queues", "cfpb": "CFPB", "toxicchat": "ToxicChat",
         "enron05": "Enron 5% spam", "enron20": "Enron 20% spam", "tweetfin_nd": "Tweets (de-dup)", "ledgar_nd": "LEDGAR (de-dup)",
         "cfpb_nd": "CFPB (de-dup)", "tickq_nd": "Helpdesk (de-dup)", "toxicchat_nd": "ToxicChat (de-dup)"}
B = 2000


def lab(ds: str) -> str:
    return LABEL.get(ds, ds)


# ================================================================================================ embeddings (read-only sources)
class ROEmbedder:
    """bge-small-en-v1.5 unit vectors.  Look-up order: (1) the N100 stage's SQLite embedding cache (opened read-only, SHA-256 keys),
    (2) analysis_r8_value's emb_cache.pkl (read only, SHA-1 keys), (3) compute locally with fastembed and keep in r8b_work/emb_extra.pkl."""

    def __init__(self):
        self.mem: dict[str, np.ndarray] = {}
        self.sq = None
        p = Path.home() / ".jev-prompt-lab" / "emb_cache" / "BAAI_bge-small-en-v1.5.sqlite"
        for uri in (f"file:{p.as_posix()}?mode=ro", f"file:{p.as_posix()}?immutable=1"):
            try:
                c = sqlite3.connect(uri, uri=True, timeout=60)
                c.execute("SELECT COUNT(*) FROM emb").fetchone()
                self.sq = c
                break
            except Exception as e:                       # noqa: BLE001
                print("  embedding sqlite:", uri.split("?")[1], "->", type(e).__name__, str(e)[:80])
        self.old = None
        self.extra_file = WORK / "emb_extra.pkl"
        self.extra: dict[str, np.ndarray] = pickle.load(open(self.extra_file, "rb")) if self.extra_file.exists() else {}
        self.model = None
        self.stats = Counter()

    def embed(self, texts) -> np.ndarray:
        texts = [str(t) for t in texts]
        h2 = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        need = [h for h in dict.fromkeys(h2) if h not in self.mem]
        if need and self.sq is not None:
            for i in range(0, len(need), 500):
                ch = need[i:i + 500]
                for h, dim, blob in self.sq.execute(f"SELECT h, dim, v FROM emb WHERE h IN ({','.join('?' * len(ch))})", ch):
                    self.mem[h] = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
                    self.stats["sqlite"] += 1
        miss = [h for h in dict.fromkeys(h2) if h not in self.mem]
        if miss:
            for h in list(miss):
                if h in self.extra:
                    self.mem[h] = self.extra[h]; self.stats["extra"] += 1
            miss = [h for h in miss if h not in self.mem]
        if miss:
            if self.old is None:
                self.old = pickle.load(open(V._EMB_FILE, "rb")) if Path(V._EMB_FILE).exists() else {}
            first = dict(zip(h2, texts))
            still = []
            for h in miss:
                k1 = hashlib.sha1(first[h].encode("utf-8")).hexdigest()
                if k1 in self.old:
                    self.mem[h] = np.asarray(self.old[k1], dtype=np.float32); self.stats["old_pkl"] += 1
                else:
                    still.append(h)
            if still:
                if self.model is None:
                    from fastembed import TextEmbedding
                    self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
                v = np.array(list(self.model.embed([first[h] for h in still], batch_size=64)), dtype=np.float32)
                v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
                for h, vec in zip(still, v):
                    self.mem[h] = vec; self.extra[h] = vec
                self.stats["computed"] += len(still)
                WORK.mkdir(parents=True, exist_ok=True)
                pickle.dump(self.extra, open(self.extra_file, "wb"), protocol=4)
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return np.stack([self.mem[h] for h in h2])


# ================================================================================================ datasets
def get_dataset(nm: str) -> dict:
    """The dataset namespace dict (items, pool, opts) as the stages built it.  Pickles of analysis_r8_value are read (never written);
    anything else is built once and stored under r8b_work/."""
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / f"ds_{nm}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    src = V.EMB_DIR / f"ds_{nm}.pkl"
    if src.exists():
        d = pickle.load(open(src, "rb"))[0]
    else:
        from jev_prompt_lab.datasets import prod
        from jev_prompt_lab.stages import r8_retrieval as R8
        if nm in prod.BUILDERS_ND:
            d = R8.build_namespace_dict(nm)
        else:
            d = V.build_dataset(nm)[0]
    pickle.dump(d, open(f, "wb"), protocol=4)
    return d


def pool_arrays(d: dict, Pmax: int):
    """Flat pool in class-major order: (labels, texts, rank-within-class).  pool(P) of the stages == rank < P."""
    labels, texts, rank = [], [], []
    for o in d["opts"]:
        for r, t in enumerate(d["pool"][o][:Pmax]):
            labels.append(o); texts.append(t); rank.append(r)
    return labels, texts, np.array(rank)


def neighbours(sim: np.ndarray, rank: np.ndarray, P: int, m: int = 20):
    """Top-m pool rows by similarity among rows with rank < P.  Returns (idx [n,m] int32, -1 if fewer than m candidates; sim [n,m])."""
    s = np.where((rank < P)[None, :], sim, -1e9)
    k = min(m, s.shape[1])
    part = np.argpartition(-s, k - 1, axis=1)[:, :k]
    ps = np.take_along_axis(s, part, 1)
    order = np.argsort(-ps, axis=1, kind="stable")
    idx = np.take_along_axis(part, order, 1)
    sv = np.take_along_axis(ps, order, 1)
    if k < m:
        idx = np.pad(idx, ((0, 0), (0, m - k)), constant_values=0)
        sv = np.pad(sv, ((0, 0), (0, m - k)), constant_values=-1e9)
    idx = np.where(sv < -1e8, -1, idx).astype(np.int32)
    return idx, np.where(sv < -1e8, 0.0, sv).astype(np.float32)


def fit_lr_dense(classes, labels, texts, q_texts, emb: ROEmbedder, C: float = 10.0) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[l] for l in labels])
    present = np.array(sorted(set(y.tolist())))
    clf = LogisticRegression(max_iter=3000, C=C).fit(emb.embed(texts), np.searchsorted(present, y))
    pr = np.zeros((len(q_texts), len(classes)), dtype=np.float32)
    pr[:, present] = clf.predict_proba(emb.embed(q_texts))
    return pr


# ================================================================================================ extraction
def cmd_extract(args):
    V._patch_cache()
    RO = V.ROCache()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from jev_prompt_lab.datasets import public
    from jev_prompt_lab.screen import Technique
    from jev_prompt_lab.stages import prodtransfer as PT
    from jev_prompt_lab.stages import r8_retrieval as R8
    emb = ROEmbedder()
    t0 = time.time()
    spend0 = RO.total_spend()
    old_lr = pickle.load(open(V.LR_PKL, "rb")) if V.LR_PKL.exists() else {}
    D = {"meta": {}, "bare": {}, "jev": {}, "nb": {}, "pool": {}, "lr": {}, "plist": {}, "probe": [], "check": []}
    only = set(args.datasets.split(",")) if args.datasets else None
    csvs = {}
    for fn in ("prodtransfer_r6_text.csv", "prodtransfer_r6_enron.csv", "prodtransfer_r6_toxic.csv", "prodtransfer_r6_b77sel.csv",
               "r8_retrieval_dense.csv", "r8_retrieval_nd.csv"):
        csvs[fn] = V._csv_rows(fn)
    csv_acc = {}
    for fn, rows in csvs.items():
        for tid, r in rows.items():
            csv_acc.setdefault(tid, (float(r["acc_c"]), float(r["acc_t"]), fn))

    def set_meta(ds, classes, items, kind):
        ci = {c: i for i, c in enumerate(classes)}
        D["meta"][ds] = {"classes": list(classes), "K": len(classes), "gold": np.array([ci.get(i.gold, -1) for i in items]),
                         "item_ids": [i.id for i in items], "texts": [i.request.state for i in items], "n": len(items), "kind": kind}

    def build_nb(ds, labels, texts, rank, tf, qtexts, plist):
        ci = {c: i for i, c in enumerate(D["meta"][ds]["classes"])}
        D["pool"][ds] = {"labels": np.array([ci[l] for l in labels]), "texts": texts, "rank": rank}
        Xp, Xq = tf.transform(texts), tf.transform(qtexts)
        sim_t = (Xq @ Xp.T).toarray().astype(np.float32)
        Ep, Eq = emb.embed(texts), emb.embed(qtexts)
        sim_d = (Eq @ Ep.T).astype(np.float32)
        for P in plist:
            D["nb"][(ds, "tfidf", P)] = neighbours(sim_t, rank, P)
            D["nb"][(ds, "dense", P)] = neighbours(sim_d, rank, P)

    def do_lr(ds, classes, d, plist, items):
        qt = [i.request.state for i in items]
        for P in plist:
            k = (ds, P)
            if ds in old_lr and P in old_lr[ds] and "lr_dense" in old_lr[ds][P] and old_lr[ds][P]["lr_dense"].shape == (len(items), len(classes)):
                D["lr"][k] = np.asarray(old_lr[ds][P]["lr_dense"], dtype=np.float32)
                continue
            labels, texts, rank = pool_arrays(d, P)
            if len(set(labels)) < 2:
                continue
            D["lr"][k] = fit_lr_dense(classes, labels, texts, qt, emb)
            print(f"    LR {ds} P={P}: acc {(D['lr'][k].argmax(1) == D['meta'][ds]['gold']).mean():.3f}", flush=True)

    def probe(ds, ns, retr, d, plist, items, classes):
        for P in plist:
            if retr == "tfidf":
                mk = PT.gk_arm(ns, 20, P)
            else:
                mk = R8.examples_arm(ns, lambda it, ns=ns, P=P: R8.retrieved_examples(ns, it, P, 20))
            tech = Technique(f"{ds}_gk20_{retr}_P{P}", ds, mk, "")
            got, miss = V.rows_for(RO, tech, {}, items, list(classes))
            (cP, ctok, csig), (tP, ttok, tsig) = got["c"], got["t"]
            uc, ut = float(V.usable(cP).mean()), float(V.usable(tP).mean())
            D["probe"].append({"dataset": ds, "retriever": retr, "P": P, "n": len(items), "usable_bare": uc, "usable_gk20": ut})
            if ut < 0.5 or uc < 0.5:
                continue
            if ds not in D["bare"]:
                D["bare"][ds] = {"P": cP, "tok": ctok, "sig": csig}
            elif D["bare"][ds]["sig"] != csig:
                print(f"  WARNING {ds} {retr} P={P}: bare control requests differ from the first cell's")
            D["jev"][(ds, retr, P)] = {"P": tP, "tok": ttok, "sig": tsig}
            tid = f"{ds}_gk20_{retr}_P{P}" if retr == "dense" else None
            for cand in ([tid] if tid else []) + ([f"{ds}_gk20_tfidf_P{P}", f"{ds}_gk20_P{P}"] if retr == "tfidf" else []):
                if cand in csv_acc:
                    ac, at, fn = csv_acc[cand]
                    pc = V.norm(V.avg_probs(np.nan_to_num(cP))); pt = V.norm(V.avg_probs(np.nan_to_num(tP)))
                    y = D["meta"][ds]["gold"]
                    ok = V.usable(cP) & V.usable(tP)
                    D["check"].append({"dataset": ds, "retriever": retr, "P": P, "csv": fn, "n_ok": int(ok.sum()), "csv_acc_c": ac, "csv_acc_t": at,
                                       "acc_c": float((pc.argmax(1) == y)[ok].mean()), "acc_t": float((pt.argmax(1) == y)[ok].mean())})
                    break
            print(f"  {ds:<12} {retr:<6} P={P:<4} usable bare {uc:.2f} gk20 {ut:.2f}", flush=True)

    todo = (list(PROD_DS) + ND_DS)
    for ds in todo:
        if only and ds not in only:
            continue
        print(f"== {ds}", flush=True)
        d = get_dataset(ds)
        classes = list(d["opts"])
        items = d["items"]
        set_meta(ds, classes, items, "nd" if ds.endswith("_nd") else "prod")
        nt = PT.NS(d)
        labels, texts, rank = pool_arrays(d, 100)
        build_nb(ds, labels, texts, rank, nt.tf, D["meta"][ds]["texts"], PLIST)
        probe(ds, nt, "tfidf", d, PLIST, items, classes)
        if ds in DENSE_DS:
            nd = PT.NS(d, retriever="dense", embedder=emb)
            probe(ds, nd, "dense", d, PLIST, items, classes)
        D["plist"][ds] = list(PLIST) if not ds.endswith("_nd") else [5, 20, 100]
        do_lr(ds, classes, d, D["plist"][ds], items)
    # ---------------------------------------------------------------- S1 datasets (single pool size; Jev arms from the r8_value store)
    S = V.load_store()
    for ds, spec in S1_DS.items():
        if only and ds not in only:
            continue
        print(f"== {ds} (S1)", flush=True)
        meta = S["meta"][ds]
        classes = meta["classes"]
        if ds == "b77_20s1":
            pools = public.example_pool(per_class=200, seed=0, intents=classes)
            items = public.banking77(300, 0, "dev", classes)
        else:
            classes2, pools = public.clinc_pool(per_class=80, seed=0)
            items = public.clinc150(300, 0, "dev")
            assert list(classes2) == classes[:len(classes2)]
        assert [i.id for i in items] == meta["item_ids"], ds
        d = {"opts": list(classes), "pool": pools, "items": items, "name": ds}
        set_meta(ds, classes, items, "s1")
        labels, texts, rank = pool_arrays(d, spec["Pmax"])
        tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)
        build_nb(ds, labels, texts, rank, tf, D["meta"][ds]["texts"], spec["plist"])
        arms = S["arms"][ds]
        tname = [k for k, a in arms.items() if (spec["arm"], "t") in [tuple(s) for s in a["src"]]][0]
        cname = [k for k, a in arms.items() if (spec["arm"], "c") in [tuple(s) for s in a["src"]]][0]
        D["bare"][ds] = {"P": arms[cname]["P"], "tok": arms[cname]["tok"], "sig": arms[cname]["sig"]}
        D["jev"][(ds, "tfidf", spec["Pmax"])] = {"P": arms[tname]["P"], "tok": arms[tname]["tok"], "sig": arms[tname]["sig"]}
        D["plist"][ds] = list(spec["plist"])
        for P in spec["plist"]:
            if ds in old_lr and P in old_lr[ds]:
                D["lr"][(ds, P)] = np.asarray(old_lr[ds][P]["lr_dense"], dtype=np.float32)
        y = D["meta"][ds]["gold"]
        pt = V.norm(V.avg_probs(np.nan_to_num(arms[tname]["P"])))
        D["check"].append({"dataset": ds, "retriever": "tfidf", "P": spec["Pmax"], "csv": "s1 store", "n_ok": int(V.usable(arms[tname]["P"]).sum()),
                           "csv_acc_c": float("nan"), "csv_acc_t": float("nan"), "acc_c": float("nan"), "acc_t": float((pt.argmax(1) == y).mean())})
    d_spend = RO.total_spend() - spend0       # other processes are spending while this runs; this script has no backend and cannot
    print(f"ledger delta during this run: ${d_spend:.4f} (spent by OTHER processes; this script only reads the cache)")
    D["emb_stats"] = dict(emb.stats)
    pickle.dump(D, open(CELLS_PKL, "wb"), protocol=4)
    V.write_csv(RES / "r8b_probe.csv", D["probe"])
    V.write_csv(RES / "r8b_extract_check.csv", D["check"])
    print(f"extracted {len(D['jev'])} Jev cells over {len(D['bare'])} datasets, {len(D['lr'])} LR fits in {time.time() - t0:.0f}s; embeddings {dict(emb.stats)}")
    bad = [r for r in D["check"] if abs(r["acc_t"] - r["csv_acc_t"]) > 0.0051]
    print("cells with |acc - stage CSV| > 0.5 points:", [(r['dataset'], r['retriever'], r['P'], round(r['acc_t'] - r['csv_acc_t'], 4)) for r in bad])


# <<END-OF-EXTRACT>>


# ================================================================================================ core: systems, bootstrap
def load() -> dict:
    return pickle.load(open(CELLS_PKL, "rb"))


_W: dict = {}


def boot_w(n: int, Bn: int = B, seed: int = 0) -> np.ndarray:
    """Bootstrap multiplicity matrix [Bn, n] (rows sum to n); the same matrix is used for every system of a cell (paired)."""
    key = (n, Bn, seed)
    if key not in _W:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(Bn, n))
        W = np.zeros((Bn, n), dtype=np.float32)
        for b in range(Bn):
            W[b] = np.bincount(idx[b], minlength=n)
        _W[key] = W
    return _W[key]


def q90(x: np.ndarray):
    return float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))


class Sys:
    """One system's probability matrix on the usable items, with per-item metric vectors and bootstrap draws."""

    def __init__(self, p: np.ndarray, y: np.ndarray):
        self.p = p
        self.y = y
        self.n, self.K = p.shape
        self.pred = p.argmax(1)
        self.hit = (self.pred == y).astype(np.float32)
        self.brier = V.brier(p, y).astype(np.float32)
        self.logp = V.logp_gold(p, y, EPS).astype(np.float32)
        self._oh = None

    def _onehots(self):
        if self._oh is None:
            n, K = self.n, self.K
            op = np.zeros((n, K), np.float32); op[np.arange(n), self.pred] = 1
            oy = np.zeros((n, K), np.float32); oy[np.arange(n), self.y] = 1
            self._oh = (op, oy, op * oy)
        return self._oh

    def mf1_draws(self, W: np.ndarray) -> np.ndarray:
        op, oy, tp_m = self._onehots()
        tp, pc, yc = W @ tp_m, W @ op, W @ oy
        den = pc + yc
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-9), 0.0)
        pres = yc > 0
        return (f1 * pres).sum(1) / np.maximum(pres.sum(1), 1)

    def mf1(self) -> float:
        return float(self.mf1_draws(np.ones((1, self.n), np.float32))[0])

    def draws(self, metric: str, W: np.ndarray) -> np.ndarray:
        if metric == "mf1":
            return self.mf1_draws(W)
        return (W @ getattr(self, {"acc": "hit", "brier": "brier", "logp": "logp"}[metric])) / self.n

    def point(self, metric: str) -> float:
        if metric == "mf1":
            return self.mf1()
        return float(getattr(self, {"acc": "hit", "brier": "brier", "logp": "logp"}[metric]).mean())


def vote_probs(idx: np.ndarray, sim: np.ndarray, pool_labels: np.ndarray, K: int, k: int, cap: int | None = None, eps: float = 1e-3) -> np.ndarray:
    """Similarity-weighted kNN vote over the first k neighbours (the baselines' rule: weight = max(cos, 0), 1e-3 smoothing; ties go to the
    class of the nearer neighbour through a 1e-6/(rank+1) term).  cap = at most `cap` neighbours per label (what the prompt shows)."""
    n = idx.shape[0]
    out = np.full((n, K), eps)
    cnt = np.zeros((n, K), dtype=np.int32)
    rows = np.arange(n)
    for r in range(k):
        valid = idx[:, r] >= 0
        labl = pool_labels[np.where(valid, idx[:, r], 0)]
        inc = valid.copy()
        if cap is not None:
            inc &= cnt[rows, labl] < cap
        w = np.maximum(sim[:, r], 0.0) + 1e-6 / (r + 1)
        np.add.at(out, (rows[inc], labl[inc]), w[inc])
        np.add.at(cnt, (rows[inc], labl[inc]), 1)
    return (out / out.sum(1, keepdims=True)).astype(np.float32)


def agreement(idx: np.ndarray, pool_labels: np.ndarray, K: int, k: int = 20):
    """Share of the (valid) top-k neighbours carrying the majority label; the majority label itself."""
    n = idx.shape[0]
    cnt = np.zeros((n, K))
    rows = np.arange(n)
    nv = np.zeros(n)
    for r in range(k):
        valid = idx[:, r] >= 0
        np.add.at(cnt, (rows[valid], pool_labels[idx[valid, r]]), 1)
        nv += valid
    return cnt.max(1) / np.maximum(nv, 1), cnt.argmax(1)


def lp_per_para(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Item-level mean over paraphrases of log(max(p_gold, 0.005)) (the stage CSVs' d_logp convention)."""
    pg = np.take_along_axis(P, y[:, None, None].repeat(P.shape[1], 1), 2)[:, :, 0]
    return np.log(np.maximum(pg, EPS)).mean(1)


class Cell:
    """Everything about one (dataset, retriever, P) cell on the items where both the bare and the gk20 responses are cached."""
    pass


_CELLS: dict = {}


def build_cell(D: dict, ds: str, retr: str, P: int) -> Cell:
    key = (ds, retr, P)
    if key in _CELLS:
        return _CELLS[key]
    meta = D["meta"][ds]
    y_all, K = meta["gold"], meta["K"]
    jv, bare = D["jev"][key], D["bare"][ds]
    ok = V.usable(jv["P"]) & V.usable(bare["P"]) & (y_all >= 0)
    ix = np.where(ok)[0]
    y = y_all[ix]
    c = Cell()
    c.ds, c.retr, c.P, c.ix, c.y, c.K, c.n = ds, retr, P, ix, y, K, len(ix)
    c.classes = meta["classes"]
    pl = D["pool"][ds]["labels"]
    nbs = {r: D["nb"][(ds, r, P)] for r in ("tfidf", "dense")}
    idx, sim = nbs[retr]
    c.nb_idx, c.nb_sim = idx[ix], sim[ix]
    c.tf_top1 = nbs["tfidf"][1][ix, 0]
    c.top1 = sim[ix, 0]
    c.pool_labels = pl
    c.agree, c.maj = agreement(c.nb_idx, pl, K, 20)
    c.top1_label_ok = (pl[np.maximum(c.nb_idx[:, 0], 0)] == y)
    cap = 10 if K == 2 else 3
    pb = V.norm(V.avg_probs(np.nan_to_num(bare["P"][ix]))); pj = V.norm(V.avg_probs(np.nan_to_num(jv["P"][ix])))
    S: dict = {"bare": pb, "jev": pj}
    for k in (5, 10, 20):
        S[f"vote{k}"] = vote_probs(idx[ix], sim[ix], pl, K, k)
    S["vote20s"] = vote_probs(idx[ix], sim[ix], pl, K, 20, cap=cap)
    di, ds_ = nbs["dense"]
    S["vote20d"] = vote_probs(di[ix], ds_[ix], pl, K, 20)
    S["vote5d"] = vote_probs(di[ix], ds_[ix], pl, K, 5)
    lr = D["lr"].get((ds, P))
    if lr is not None:
        S["lr"] = V.norm(lr[ix])
    j = V.norm(pj + EPS); b = V.norm(pb + EPS)
    S["poe"] = V.norm(j * S["vote20"])
    S["avg"] = 0.5 * pj + 0.5 * S["vote20"]
    S["bare_x_vote"] = V.norm(b * S["vote20"])
    if "lr" in S:
        S["jev_lr"] = 0.5 * pj + 0.5 * S["lr"]
    # prior-corrected (non-dev class shares / pool class shares) vote and LR: the fair version for imbalanced traffic
    prior = rest_prior(ds, meta["classes"])
    if prior is not None:
        cnt = np.bincount(pl[D["pool"][ds]["rank"] < P], minlength=K).astype(float)
        psh = cnt / cnt.sum()
        for k_ in ("vote5", "vote10", "vote20", "vote5d", "vote20d"):
            S[k_ + "_pc"] = prior_correct(S[k_], psh, prior)
        if "lr" in S:
            S["lr_pc"] = prior_correct(S["lr"], psh, prior)
        S["poe_pc"] = V.norm(j * S["vote20_pc"])
    cands = [k_ for k_ in ("vote5", "vote10", "vote20", "vote20s", "vote5d", "vote20d", "vote5_pc", "vote10_pc", "vote20_pc", "vote5d_pc", "vote20d_pc") if k_ in S]
    accs = {k_: float((S[k_].argmax(1) == y).mean()) for k_ in cands}
    c.votebest_name = max(cands, key=lambda k_: (accs[k_], -cands.index(k_)))
    S["votebest"] = S[c.votebest_name]
    c.S = {k: Sys(v, y) for k, v in S.items()}
    c.lp_pp_jev = lp_per_para(np.nan_to_num(jv["P"][ix]), y)
    c.lp_pp_bare = lp_per_para(np.nan_to_num(bare["P"][ix]), y)
    c.tok_c, c.tok_t = float(np.nanmean(bare["tok"][ix])), float(np.nanmean(jv["tok"][ix]))
    c.W = boot_w(c.n)
    _CELLS[key] = c
    return c


_PRI: dict = {}


def rest_prior(ds: str, classes: list) -> np.ndarray | None:
    """Class shares among the non-dev rows of the full file (what a team would know as the deployment prior), from the dataset pickles
    of analysis_r8_value (read only).  None when the dataset has no such record (Enron, the screen sets)."""
    base = ds[:-3] if ds.endswith("_nd") else ds
    if base not in _PRI:
        f = V.EMB_DIR / f"ds_{base}.pkl"
        pr = None
        if f.exists():
            cap = pickle.load(open(f, "rb"))[1]
            if cap:
                rest = list(cap.values())[0]["rest"]
                v = np.array([rest.get(c, 0) for c in classes], float)
                if v.sum() > 0:
                    pr = v / v.sum()
        _PRI[base] = pr
    return _PRI[base]


def prior_correct(p: np.ndarray, pool_share: np.ndarray, prior: np.ndarray) -> np.ndarray:
    w = prior / np.maximum(pool_share, 1e-6)
    return V.norm(p * w[None, :])


def cell_keys(D: dict, kind: str = "all") -> list:
    order = {d: i for i, d in enumerate(list(PROD_DS) + ND_DS + list(S1_DS))}
    ks = sorted(D["jev"], key=lambda k: (order.get(k[0], 99), k[1], k[2]))
    return ks


def verdict(lo: float, hi: float, better: str = "A", worse: str = "B") -> str:
    return better if lo > 0 else (worse if hi < 0 else "tie")


def rnd(x, k=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), k)


# ================================================================================================ N115 kNN-vote parity
PAIRS = [("jev", "vote20"), ("jev", "votebest"), ("jev", "vote20_pc"), ("jev", "vote5"), ("jev", "vote20s"), ("jev", "vote20d"), ("jev", "lr"), ("jev", "lr_pc"), ("jev", "bare"),
         ("poe", "votebest"), ("poe_pc", "votebest"), ("votebest", "lr"),
         ("poe", "vote20"), ("poe", "jev"), ("avg", "vote20"), ("avg", "jev"), ("bare_x_vote", "vote20"), ("vote20", "lr"), ("vote20d", "lr"),
         ("jev_lr", "lr"), ("jev_lr", "jev")]
SYSNAMES = ["bare", "jev", "vote5", "vote10", "vote20", "vote20s", "vote20d", "vote5d", "votebest", "vote20_pc", "vote20d_pc", "lr", "lr_pc", "poe", "poe_pc", "avg",
            "bare_x_vote", "jev_lr"]
AG_BINS = [("unanimous (100%)", 0.999, 1.01), ("80-99%", 0.8, 0.999), ("50-79%", 0.5, 0.8), ("<50%", 0.0, 0.5)]


def boot_mean(x: np.ndarray, Bn: int = 1000, seed: int = 0):
    return V.boot_ci(np.asarray(x, float), B=Bn, seed=seed)


def n115_cell(c: Cell):
    rows_sys, rows_del = [], []
    dr = {}
    for nm, s in c.S.items():
        if nm not in SYSNAMES:
            continue
        r = {"dataset": c.ds, "retriever": c.retr, "P": c.P, "system": nm, "n": c.n}
        for m in ("acc", "mf1", "brier", "logp"):
            d = s.draws(m, c.W)
            lo, hi = q90(d)
            r[m] = rnd(s.point(m)); r[m + "_lo"] = rnd(lo); r[m + "_hi"] = rnd(hi)
            dr[(nm, m)] = d
        rows_sys.append(r)
    for a, b in PAIRS:
        if a not in c.S or b not in c.S:
            continue
        r = {"dataset": c.ds, "retriever": c.retr, "P": c.P, "A": a, "B": b, "n": c.n}
        for m in ("acc", "mf1", "brier", "logp"):
            d = dr[(a, m)] - dr[(b, m)]
            lo, hi = q90(d)
            r["d_" + m] = rnd(c.S[a].point(m) - c.S[b].point(m)); r["d_" + m + "_lo"] = rnd(lo); r["d_" + m + "_hi"] = rnd(hi)
        r["acc_verdict"] = verdict(r["d_acc_lo"], r["d_acc_hi"], "A better", "B better")
        rows_del.append(r)
    return rows_sys, rows_del


def strata_masks(c: Cell):
    out = []
    for nm, lo_, hi_ in AG_BINS:
        out.append(("agree", nm, (c.agree >= lo_) & (c.agree < hi_)))
    q = np.quantile(c.top1, [1 / 3, 2 / 3])
    out.append(("top1_sim", "low third", c.top1 <= q[0]))
    out.append(("top1_sim", "middle third", (c.top1 > q[0]) & (c.top1 <= q[1])))
    out.append(("top1_sim", "high third", c.top1 > q[1]))
    return out


def n115_strata(c: Cell):
    rows = []
    for scheme, name, m in strata_masks(c):
        if m.sum() == 0:
            continue
        r = {"dataset": c.ds, "retriever": c.retr, "P": c.P, "scheme": scheme, "stratum": name, "n": int(m.sum()), "share": rnd(m.mean())}
        for nm in ("bare", "jev", "vote20", "vote20d", "votebest", "lr", "poe"):
            if nm in c.S:
                r["acc_" + nm] = rnd(c.S[nm].hit[m].mean())
        for a, b in (("jev", "vote20"), ("jev", "vote20d"), ("jev", "votebest"), ("poe", "vote20"), ("poe", "votebest"), ("jev", "bare"), ("jev", "lr")):
            if a in c.S and b in c.S:
                dd = c.S[a].hit[m] - c.S[b].hit[m]
                mean, lo, hi = boot_mean(dd)
                r[f"d_{a}_{b}"] = rnd(mean); r[f"d_{a}_{b}_lo"] = rnd(lo); r[f"d_{a}_{b}_hi"] = rnd(hi)
        rows.append(r)
    return rows


def n115_decomp(c: Cell):
    """Eight-way partition of the items by (bare right?, Jev right?, vote right?) for the vote of the same retriever (k=20) and the dense vote."""
    rows = []
    for vn in ("vote20", "vote20d", "votebest"):
        b, j, v = c.S["bare"].hit > 0, c.S["jev"].hit > 0, c.S[vn].hit > 0
        n = c.n
        cnt = {f"b{int(bb)}j{int(jj)}v{int(vv)}": int(((b == bb) & (j == jj) & (v == vv)).sum()) for bb in (0, 1) for jj in (0, 1) for vv in (0, 1)}
        gain_items = (j & ~b).sum() - (b & ~j).sum()
        r = {"dataset": c.ds, "retriever": c.retr, "P": c.P, "vote": vn if vn != "votebest" else "votebest:" + c.votebest_name, "n": n, **cnt,
             "gain_over_bare": rnd(gain_items / n),
             "gain_where_vote_right": rnd(((j & ~b & v).sum() - (b & ~j & v).sum()) / n),
             "gain_where_vote_wrong": rnd(((j & ~b & ~v).sum() - (b & ~j & ~v).sum()) / n),
             "vote_right_bare_wrong": rnd((v & ~b).mean()),
             "jev_follows_vote_when_bare_wrong": rnd(((v & ~b & j).sum()) / max((v & ~b).sum(), 1)),
             "jev_right_vote_wrong": rnd((j & ~v).mean()), "vote_right_jev_wrong": rnd((v & ~j).mean()),
             "jev_minus_vote_net": rnd(((j & ~v).sum() - (v & ~j).sum()) / n),
             "jev_right_vote_wrong_bare_wrong": rnd((j & ~v & ~b).mean()),
             "jev_wrong_vote_wrong_same_label": rnd(((~j) & (~v) & (c.S["jev"].pred == c.S[vn].pred)).mean())}
        rows.append(r)
    return rows


def pooled_groups(D: dict):
    """Cells that enter the dataset-equal-weight summaries (largest pool per dataset)."""
    g = {"tfidf_main": [], "dense_main": [], "nd_main": [], "tfidf_banking_clinc": [], "tfidf_other": []}
    for (ds, retr, P) in cell_keys(D):
        if ds in ND_DS and retr == "tfidf" and P == 100:
            g["nd_main"].append((ds, retr, P))
        elif ds in S1_DS:
            g["tfidf_main"].append((ds, retr, P))
        elif ds in PROD_DS and retr == "tfidf" and P == 100:
            g["tfidf_main"].append((ds, retr, P))
        elif ds in PROD_DS and retr == "dense" and P == 100:
            g["dense_main"].append((ds, retr, P))
    for k in g["tfidf_main"]:
        (g["tfidf_banking_clinc"] if (k[0].startswith("b77") or k[0] == "clinc") else g["tfidf_other"]).append(k)
    return g


def n115_pooled(D: dict):
    rows = []
    for gname, keys in pooled_groups(D).items():
        cs = [build_cell(D, *k) for k in keys]
        if not cs:
            continue
        for nm in ("bare", "jev", "vote5", "vote20", "vote20d", "votebest", "lr", "lr_pc", "poe", "avg"):
            for m in ("acc", "mf1", "brier"):
                if not any(nm in c.S for c in cs):
                    continue
                pts = [c.S[nm].point(m) for c in cs if nm in c.S]
                dr = np.mean([c.S[nm].draws(m, c.W) for c in cs if nm in c.S], axis=0)
                lo, hi = q90(dr)
                rows.append({"group": gname, "system": nm, "metric": m, "n_datasets": len(pts), "mean": rnd(np.mean(pts)), "lo": rnd(lo), "hi": rnd(hi)})
        for a, b in (("jev", "vote20"), ("jev", "votebest"), ("jev", "vote20d"), ("jev", "lr"), ("poe", "vote20"), ("poe", "votebest"), ("poe", "jev"), ("jev", "bare"), ("votebest", "lr")):
            for m in ("acc", "mf1", "brier"):
                use = [c for c in cs if a in c.S and b in c.S]
                if not use:
                    continue
                dr = np.mean([c.S[a].draws(m, c.W) - c.S[b].draws(m, c.W) for c in use], axis=0)
                pt = np.mean([c.S[a].point(m) - c.S[b].point(m) for c in use])
                lo, hi = q90(dr)
                rows.append({"group": gname, "system": f"{a} - {b}", "metric": m, "n_datasets": len(use), "mean": rnd(pt), "lo": rnd(lo), "hi": rnd(hi)})
        # strata pooled with equal dataset weights
        for scheme, nm_, _ in strata_masks(cs[0]):
            pass
        schemes = [(s, n) for s, n, _ in strata_masks(cs[0])]
        for scheme, name in schemes:
            per = []
            for c in cs:
                m = [mm for s, n, mm in strata_masks(c) if s == scheme and n == name][0]
                if m.sum() >= 10:
                    per.append((c, m))
            if not per:
                continue
            for a, b in (("jev", "vote20"), ("jev", "votebest"), ("jev", "vote20d"), ("poe", "votebest"), ("jev", "bare")):
                draws, pts = [], []
                for c, m in per:
                    if a in c.S and b in c.S:
                        dd = (c.S[a].hit - c.S[b].hit)[m].astype(float)
                        rng = np.random.default_rng(7)
                        draws.append(dd[rng.integers(0, len(dd), size=(1000, len(dd)))].mean(1)); pts.append(dd.mean())
                lo, hi = q90(np.mean(draws, axis=0))
                rows.append({"group": gname, "system": f"{a} - {b}", "metric": "acc", "scheme": scheme, "stratum": name, "n_datasets": len(pts),
                             "n_items": int(sum(m.sum() for _, m in per)), "mean": rnd(np.mean(pts)), "lo": rnd(lo), "hi": rnd(hi)})
    return rows


def cmd_n115(args):
    D = load()
    S_, D_, ST, DC = [], [], [], []
    for k in cell_keys(D):
        c = build_cell(D, *k)
        a, b = n115_cell(c)
        S_ += a; D_ += b; ST += n115_strata(c); DC += n115_decomp(c)
        j, v, vd = c.S["jev"].point("acc"), c.S["vote20"].point("acc"), c.S["vote20d"].point("acc")
        print(f"{k[0]:<12} {k[1]:<6} P={k[2]:<4} n={c.n:<5} bare {c.S['bare'].point('acc'):.3f} jev {j:.3f} vote20 {v:.3f} vote20d {vd:.3f} "
              f"lr {c.S['lr'].point('acc') if 'lr' in c.S else float('nan'):.3f} poe {c.S['poe'].point('acc'):.3f} best-vote {c.S['votebest'].point('acc'):.3f} ({c.votebest_name})", flush=True)
    V.write_csv(RES / "r8b_n115_systems.csv", S_)
    V.write_csv(RES / "r8b_n115_deltas.csv", D_)
    V.write_csv(RES / "r8b_n115_strata.csv", ST)
    V.write_csv(RES / "r8b_n115_decomp.csv", DC)
    V.write_csv(RES / "r8b_n115_pooled.csv", n115_pooled(D))
    fig17(D)


# ================================================================================================ N106 labels-per-class law
GRID_C = np.linspace(0.05, 3.0, 119)
PGRID = np.logspace(0, 4, 241)


def fit_anchored(Pv: np.ndarray, Y: np.ndarray, b0: np.ndarray):
    """acc(P) = a - (a - b0) * (1 + P)^(-c), anchored at P = 0 (b0 = bare accuracy for Jev, chance 1/K for the supervised systems).
    For each bootstrap row (Y [Bn, m], b0 [Bn]) and each c on a grid the best a is closed-form (clipped to [0, 1]); the best c wins."""
    s = (1.0 + Pv[None, :]) ** (-GRID_C[:, None])                  # [C, m]
    num = Y @ (1 - s).T - b0[:, None] * (s * (1 - s)).sum(1)[None, :]
    den = ((1 - s) ** 2).sum(1)[None, :]
    a = np.clip(num / den, 0.0, 1.0)                                # [Bn, C]
    fit = a[:, :, None] * (1 - s)[None] + b0[:, None, None] * s[None]
    sse = ((Y[:, None, :] - fit) ** 2).sum(2)
    ci = sse.argmin(1)
    r = np.arange(len(Y))
    return a[r, ci], GRID_C[ci], sse[r, ci]


def curve(a: np.ndarray, c: np.ndarray, b0: np.ndarray, Pg: np.ndarray) -> np.ndarray:
    s = (1.0 + Pg[None, :]) ** (-c[:, None])
    return a[:, None] * (1 - s) + b0[:, None] * s


def fit_free_vec(Pv: np.ndarray, Y: np.ndarray):
    """acc(P) = a - (a - b) P^(-c) for each bootstrap row of Y [Bn, m]: for each c on a grid (a, b) solve a 2-column least squares, then are
    clipped to [0, 1]; the c with the smallest SSE wins.  Returns a, b, c, sse (each [Bn])."""
    best = None
    for c in GRID_C:
        t = Pv ** (-c)
        X = np.stack([1 - t, t], 1)
        coef = Y @ np.linalg.pinv(X).T
        coef = np.clip(coef, 0.0, 1.0)
        fit = coef[:, :1] * (1 - t)[None, :] + coef[:, 1:] * t[None, :]
        sse = ((Y - fit) ** 2).sum(1)
        if best is None:
            best = [coef[:, 0].copy(), coef[:, 1].copy(), np.full(len(Y), c), sse.copy()]
        else:
            m = sse < best[3]
            best[0][m], best[1][m], best[2][m], best[3][m] = coef[m, 0], coef[m, 1], c, sse[m]
    return tuple(best)


def fit_free_b(Pv: np.ndarray, y: np.ndarray):
    """The brief's form acc(P) = a - (a - b) * P^(-c) with free b (the accuracy at P = 1); point estimate only."""
    from scipy.optimize import least_squares
    f = lambda th: th[0] - (th[0] - th[1]) * Pv ** (-th[2]) - y
    best = None
    for c0 in (0.3, 0.8, 1.5):
        r = least_squares(f, [min(1.0, y.max() + 0.02), y[0], c0], bounds=([0, 0, 0.01], [1, 1, 6]))
        if best is None or r.cost < best.cost:
            best = r
    return best.x, math.sqrt(2 * best.cost / len(Pv))


def ds_series(D: dict, ds: str):
    """Per-system {P: Sys} for one dataset on a common item set, plus the common W, bare per-paraphrase log-probs and bare Sys."""
    meta = D["meta"][ds]
    y_all, K = meta["gold"], meta["K"]
    ok = V.usable(D["bare"][ds]["P"]) & (y_all >= 0)
    jk = [k for k in D["jev"] if k[0] == ds and V.usable(D["jev"][k]["P"]).mean() >= 0.95]      # drop partially cached cells (nd P=1)
    for k in jk:
        ok &= V.usable(D["jev"][k]["P"])
    ix = np.where(ok)[0]
    y = y_all[ix]
    pl = D["pool"][ds]["labels"]
    out: dict = {}
    bare = D["bare"][ds]["P"][ix]
    lpb = lp_per_para(np.nan_to_num(bare), y)
    out["bare"] = {0: Sys(V.norm(V.avg_probs(np.nan_to_num(bare))), y)}
    lp_extra: dict = {}
    for (d_, retr, P) in jk:
        Pt = np.nan_to_num(D["jev"][(d_, retr, P)]["P"][ix])
        nm = f"jev_{retr}"
        out.setdefault(nm, {})[P] = Sys(V.norm(V.avg_probs(Pt)), y)
        lp_extra[(nm, P)] = lp_per_para(Pt, y)
    for P in D["plist"][ds]:
        if (ds, P) in D["lr"]:
            out.setdefault("lr", {})[P] = Sys(V.norm(D["lr"][(ds, P)][ix]), y)
        for retr, tag in (("tfidf", ""), ("dense", "_dense")):
            nb = D["nb"].get((ds, retr, P))
            if nb is None:
                continue
            for k in (5, 20):
                out.setdefault(f"vote{k}{tag}" if tag else f"vote{k}_tfidf", {})[P] = Sys(vote_probs(nb[0][ix], nb[1][ix], pl, K, k), y)
    return out, lpb, lp_extra, ix, K, boot_w(len(ix))


def cmd_n106(args):
    D = load()
    pts, fits, cross, slopes = [], [], [], []
    store = {}
    for ds in [d for d in list(PROD_DS) + ND_DS + list(S1_DS) if d in D["meta"] and any(k[0] == d for k in D["jev"])]:
        series, lpb, lp_extra, ix, K, W = ds_series(D, ds)
        n = len(ix)
        acc_d: dict = {}
        for sysn, byP in series.items():
            if sysn == "bare":
                continue
            for P, s in sorted(byP.items()):
                da = s.draws("acc", W)
                acc_d[(sysn, P)] = da
                lpi = lp_extra[(sysn, P)] if (sysn, P) in lp_extra else s.logp
                gain = lpi - lpb
                dg = (W @ gain) / n
                lo, hi = q90(da); glo, ghi = q90(dg)
                pts.append({"dataset": ds, "system": sysn, "P": P, "n": n, "acc": rnd(s.point("acc")), "acc_lo": rnd(lo), "acc_hi": rnd(hi),
                            "mf1": rnd(s.point("mf1")), "dlogp_vs_bare": rnd(gain.mean()), "dlogp_lo": rnd(glo), "dlogp_hi": rnd(ghi),
                            "bare_acc": rnd(series["bare"][0].point("acc"))})
        bare_d = series["bare"][0].draws("acc", W)
        store[ds] = {"series": {k: {P: s.point("acc") for P, s in v.items()} for k, v in series.items()}, "K": K, "n": n}
        # ---- fits with bootstrap.  Jev: anchored at P=0 (bare accuracy), 2 parameters (a, c).  LR and votes (8 pool sizes): the brief's form
        #      acc(P) = a - (a - b) P^(-c) with free b, a <= 1.  Fits with <4 points are not identified and are reported as observed only.
        fitted: dict = {}
        for sysn in series:
            if sysn == "bare":
                continue
            Ps = sorted(series[sysn])
            if len(Ps) < (3 if sysn.startswith("jev") else 4):
                continue
            Pv = np.array(Ps, float)
            Y = np.stack([acc_d[(sysn, P)] for P in Ps], 1).astype(float)
            Y0 = np.array([series[sysn][P].point("acc") for P in Ps])
            if sysn.startswith("jev"):
                b0 = bare_d.astype(float)
                a, c, sse = fit_anchored(Pv, Y, b0)
                a0, c0, sse0 = fit_anchored(Pv, Y0[None, :], np.array([series["bare"][0].point("acc")]))
                fitted[sysn] = (lambda Pg, a=a, c=c, b0=b0: curve(a, c, b0, Pg))
                row = {"dataset": ds, "system": sysn, "model": "anchored a-(a-bare)(1+P)^-c", "n_points": len(Ps), "P_range": f"{Ps[0]}-{Ps[-1]}",
                       "a": rnd(a0[0]), "a_lo": rnd(q90(a)[0]), "a_hi": rnd(q90(a)[1]), "b": rnd(series["bare"][0].point("acc")), "c": rnd(c0[0]),
                       "c_lo": rnd(q90(c)[0]), "c_hi": rnd(q90(c)[1]), "rmse": rnd(math.sqrt(sse0[0] / len(Ps))), "obs_top": rnd(Y0[-1]),
                       "a_at_bound": bool(a0[0] >= 0.999)}
            else:
                a, bb, c, sse = fit_free_vec(Pv, Y)
                a0, b0_, c0, sse0 = fit_free_vec(Pv, Y0[None, :])
                fitted[sysn] = (lambda Pg, a=a, bb=bb, c=c: a[:, None] * (1 - Pg[None, :] ** (-c[:, None])) + bb[:, None] * Pg[None, :] ** (-c[:, None]))
                row = {"dataset": ds, "system": sysn, "model": "a-(a-b)P^-c", "n_points": len(Ps), "P_range": f"{Ps[0]}-{Ps[-1]}",
                       "a": rnd(a0[0]), "a_lo": rnd(q90(a)[0]), "a_hi": rnd(q90(a)[1]), "b": rnd(b0_[0]), "c": rnd(c0[0]), "c_lo": rnd(q90(c)[0]), "c_hi": rnd(q90(c)[1]),
                       "rmse": rnd(math.sqrt(sse0[0] / len(Ps))), "obs_top": rnd(Y0[-1]), "a_at_bound": bool(a0[0] >= 0.999)}
            fits.append(row)
        # ---- slope from 20 to 100 labels per class (accuracy points per factor-5), data not model
        for sysn in series:
            if sysn != "bare" and (sysn, 20) in acc_d and (sysn, 100) in acc_d:
                dd = acc_d[(sysn, 100)] - acc_d[(sysn, 20)]
                lo, hi = q90(dd)
                slopes.append({"dataset": ds, "system": sysn, "d_acc_20_to_100": rnd(series[sysn][100].point("acc") - series[sysn][20].point("acc")),
                               "lo": rnd(lo), "hi": rnd(hi)})
        # ---- crossover LR vs Jev
        if "lr" in series:
            for jn in [k for k in series if k.startswith("jev_")]:
                shared = sorted(set(series["lr"]) & set(series[jn]))
                if not shared:
                    continue
                obs = []
                for P in shared:
                    dd = acc_d[("lr", P)] - acc_d[(jn, P)]
                    lo, hi = q90(dd)
                    d0 = series["lr"][P].point("acc") - series[jn][P].point("acc")
                    obs.append((P, d0, lo, hi))
                first_ge = next((P for P, d0, lo, hi in obs if d0 >= 0), None)
                first_sig = next((P for P, d0, lo, hi in obs if lo > 0), None)
                row = {"dataset": ds, "jev": jn, "shared_P": "/".join(map(str, shared)),
                       "lr_minus_jev_by_P": "; ".join(f"P{P}: {d0 * 100:+.1f} [{lo * 100:+.1f},{hi * 100:+.1f}]" for P, d0, lo, hi in obs),
                       "first_P_lr_ge_jev": first_ge, "first_P_lr_sig_better": first_sig}
                if "lr" in fitted and jn in fitted:
                    diff = fitted["lr"](PGRID) - fitted[jn](PGRID)
                    cm = np.minimum.accumulate(diff[:, ::-1], axis=1)[:, ::-1] >= 0
                    anyok = cm.any(1)
                    first = np.where(anyok, cm.argmax(1), -1)
                    pstar = np.where(anyok, PGRID[np.maximum(first, 0)], np.inf)
                    fin = np.isfinite(pstar)
                    qs = np.quantile(pstar, [0.05, 0.5, 0.95])
                    row.update({"fit_Pstar_median": rnd(qs[1], 1) if np.isfinite(qs[1]) else "inf", "fit_Pstar_lo": rnd(qs[0], 1) if np.isfinite(qs[0]) else "inf",
                                "fit_Pstar_hi": rnd(qs[2], 1) if np.isfinite(qs[2]) else "inf",
                                "share_Pstar_le_100": rnd((pstar <= 100).mean()), "share_Pstar_le_1000": rnd((pstar <= 1000).mean()),
                                "share_never_le_1e4": rnd((~fin).mean())})
                    a_l = fitted["lr"](np.array([1e4]))[:, 0]; a_j = fitted[jn](np.array([1e4]))[:, 0]
                    row.update({"fit_acc_at_1e4_lr": rnd(a_l.mean()), "fit_acc_at_1e4_jev": rnd(a_j.mean()),
                                "fit_diff_at_1e4_lo": rnd(q90(a_l - a_j)[0]), "fit_diff_at_1e4_hi": rnd(q90(a_l - a_j)[1])})
                cross.append(row)
        print(f"{ds:<12} n={n:<5} fits: {[k for k in fitted]}", flush=True)
    V.write_csv(RES / "r8b_n106_points.csv", pts)
    V.write_csv(RES / "r8b_n106_fits.csv", fits)
    V.write_csv(RES / "r8b_n106_crossover.csv", cross)
    V.write_csv(RES / "r8b_n106_slopes_20_100.csv", slopes)
    fig16(pts, fits, cross)


# ================================================================================================ N117 similarity-binned gain
TF_EDGES = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0001]
DN_EDGES = [0.0, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0001]
NEARDUP = 0.9                      # TF-IDF cosine of the nearest pool text (the N92 / audit definition of a near-duplicate)


def gain_row(c: Cell, m: np.ndarray, base: dict) -> dict:
    gi = (c.S["jev"].hit - c.S["bare"].hit)[m].astype(float)
    gl = (c.lp_pp_jev - c.lp_pp_bare)[m].astype(float)
    r = dict(base)
    r.update({"n": int(m.sum()), "share_items": rnd(m.mean())})
    if m.sum() == 0:
        return r
    r["acc_bare"] = rnd(c.S["bare"].hit[m].mean()); r["acc_gk20"] = rnd(c.S["jev"].hit[m].mean()); r["acc_vote20"] = rnd(c.S["vote20"].hit[m].mean())
    if "lr" in c.S:
        r["acc_lr"] = rnd(c.S["lr"].hit[m].mean())
    mean, lo, hi = boot_mean(gi, seed=3); r["d_acc"], r["d_acc_lo"], r["d_acc_hi"] = rnd(mean), rnd(lo), rnd(hi)
    mean, lo, hi = boot_mean(gl, seed=4); r["d_logp"], r["d_logp_lo"], r["d_logp_hi"] = rnd(mean), rnd(lo), rnd(hi)
    tot_a = (c.S["jev"].hit - c.S["bare"].hit).sum(); tot_l = (c.lp_pp_jev - c.lp_pp_bare).sum()
    r["share_of_total_acc_gain"] = rnd(gi.sum() / tot_a) if abs(tot_a) > 0.5 else None
    r["share_of_total_logp_gain"] = rnd(gl.sum() / tot_l) if abs(tot_l) > 1e-9 else None
    r["top1_label_correct"] = rnd(c.top1_label_ok[m].mean())
    return r


def n117_cell(c: Cell) -> list:
    rows = []
    edges = TF_EDGES if c.retr == "tfidf" else DN_EDGES
    base = {"dataset": c.ds, "retriever": c.retr, "P": c.P}
    for i in range(len(edges) - 1):
        m = (c.top1 >= edges[i]) & (c.top1 < edges[i + 1])
        if m.sum():
            rows.append(gain_row(c, m, {**base, "scheme": "abs", "bin": f"[{edges[i]:.2f},{min(edges[i + 1], 1.0):.2f})", "lo_edge": edges[i], "hi_edge": min(edges[i + 1], 1.0)}))
    q = np.quantile(c.top1, [0, .25, .5, .75, 1.0])
    for i in range(4):
        m = (c.top1 >= q[i]) & ((c.top1 <= q[i + 1]) if i == 3 else (c.top1 < q[i + 1]))
        rows.append(gain_row(c, m, {**base, "scheme": "quartile", "bin": f"Q{i + 1}", "lo_edge": float(q[i]), "hi_edge": float(q[i + 1])}))
    nd_ = c.tf_top1 >= NEARDUP
    rows.append(gain_row(c, nd_, {**base, "scheme": "neardup", "bin": "near-duplicate (TF-IDF top-1 cos >= 0.9)"}))
    rows.append(gain_row(c, ~nd_, {**base, "scheme": "neardup", "bin": "no near-duplicate"}))
    rows.append(gain_row(c, nd_ & c.top1_label_ok, {**base, "scheme": "neardup", "bin": "near-dup and top-1 label = gold (pure lookup)"}))
    rows.append(gain_row(c, np.ones(c.n, bool), {**base, "scheme": "all", "bin": "all items"}))
    return rows


def cmd_n117(args):
    D = load()
    rows = []
    for k in cell_keys(D):
        c = build_cell(D, *k)
        rows += n117_cell(c)
    V.write_csv(RES / "r8b_n117_simbins.csv", rows)
    nd = [r for r in rows if r["scheme"] == "neardup" and r["P"] in (100, 200, 80)]
    for r in nd:
        if r["bin"].startswith("near-duplicate"):
            print(f"{r['dataset']:<12} {r['retriever']:<6} P={r['P']:<4} near-dup items {r['n']:>3} ({100 * (r['share_items'] or 0):.1f}%) d_acc {r.get('d_acc')} share of acc gain {r.get('share_of_total_acc_gain')}")
    fig18(rows)


# ================================================================================================ N118 per-class gain and error taxonomy
N118_CELLS = [("b77_20", "tfidf", 100), ("b77_20", "dense", 100), ("tweetfin", "tfidf", 100), ("tweetfin", "dense", 100),
              ("cfpb", "tfidf", 100), ("cfpb", "dense", 100), ("b77full", "tfidf", 100), ("ledgar", "tfidf", 100), ("tickq", "tfidf", 100)]
LIST_N = 30


def clean_text(t: str, n: int = 320) -> str:
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[: n - 3] + "..."


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 4:
        return float("nan")
    r = spearmanr(a, b)
    return float(r.correlation)


def n118_cell(D: dict, c: Cell, rows_class, rows_group, rows_pairs, rows_sus, rows_sum):
    cls = c.classes
    y = c.y
    sysn = [s for s in ("bare", "jev", "lr", "vote20") if s in c.S]
    pool_cnt = np.bincount(c.pool_labels[D["pool"][c.ds]["rank"] < c.P], minlength=c.K)
    sup = np.bincount(y, minlength=c.K)
    cl_rows = []
    for k in range(c.K):
        m = y == k
        if m.sum() == 0:
            continue
        r = {"dataset": c.ds, "retriever": c.retr, "P": c.P, "class": cls[k], "dev_support": int(m.sum()), "pool_size": int(pool_cnt[k])}
        for s in sysn:
            r["recall_" + s] = rnd(c.S[s].hit[m].mean())
        r["d_recall_jev_bare"] = rnd(r["recall_jev"] - r["recall_bare"])
        if "lr" in c.S:
            r["d_recall_jev_lr"] = rnd(r["recall_jev"] - r["recall_lr"])
        r["d_recall_jev_vote"] = rnd(r["recall_jev"] - r["recall_vote20"])
        cl_rows.append(r)
    rows_class += cl_rows
    # ---- groups by dev support (terciles of classes with support >= 3); recall = accuracy over items of the group
    ok_cls = [k for k in range(c.K) if sup[k] >= 3]
    if len(ok_cls) >= 6:
        order = sorted(ok_cls, key=lambda k: (sup[k], k))
        thirds = np.array_split(order, 3)
        for gname, ks in zip(("rarest third of classes", "middle third", "most frequent third"), thirds):
            m = np.isin(y, ks)
            r = {"dataset": c.ds, "retriever": c.retr, "P": c.P, "group": gname, "n_classes": len(ks), "n_items": int(m.sum()),
                 "support_range": f"{sup[ks].min()}-{sup[ks].max()}"}
            for s in sysn:
                r["acc_" + s] = rnd(c.S[s].hit[m].mean())
            for a, b in (("jev", "bare"), ("jev", "lr"), ("jev", "vote20")):
                if a in c.S and b in c.S:
                    mean, lo, hi = boot_mean((c.S[a].hit - c.S[b].hit)[m].astype(float), seed=5)
                    r[f"d_{a}_{b}"], r[f"d_{a}_{b}_lo"], r[f"d_{a}_{b}_hi"] = rnd(mean), rnd(lo), rnd(hi)
            rows_group.append(r)
    sup_v = np.array([r["dev_support"] for r in cl_rows if r["dev_support"] >= 3]); g_v = np.array([r["d_recall_jev_bare"] for r in cl_rows if r["dev_support"] >= 3])
    gl_v = np.array([r["d_recall_jev_lr"] for r in cl_rows if r["dev_support"] >= 3 and "d_recall_jev_lr" in r])
    sup_l = np.array([r["dev_support"] for r in cl_rows if r["dev_support"] >= 3 and "d_recall_jev_lr" in r])
    n_gain = int((g_v > 0).sum()); n_lose = int((g_v < 0).sum())
    # ---- confusion pairs after retrieval (Jev gk20) and the same pairs for bare / LR / vote
    err = c.S["jev"].pred != y
    pairs = Counter(zip(y[err].tolist(), c.S["jev"].pred[err].tolist()))
    for (g, p), nn in pairs.most_common(12):
        r = {"dataset": c.ds, "retriever": c.retr, "P": c.P, "gold": cls[g], "predicted": cls[p], "jev_errors": nn, "share_of_jev_errors": rnd(nn / max(err.sum(), 1))}
        for s in ("bare", "lr", "vote20"):
            if s in c.S:
                r[s + "_errors"] = int(((y == g) & (c.S[s].pred == p)).sum())
        rows_pairs.append(r)
    # ---- label-suspects: Jev, dense LR and the (same-retriever) kNN vote all give the same label, different from gold
    jp, lp_, vp = c.S["jev"].pred, c.S["lr"].pred if "lr" in c.S else None, c.S["vote20"].pred
    cons = (jp == vp) & (jp != y) & ((jp == lp_) if lp_ is not None else True)            # tier A: all three agree on a label != gold
    tB = (jp == lp_) & (jp != y) & ~cons if lp_ is not None else np.zeros(c.n, bool)       # tier B: Jev and the LR agree, the vote differs
    tC = (jp == vp) & (jp != y) & ~cons & ~tB                                              # tier C: Jev and the vote agree, the LR differs
    tier = np.where(cons, 0, np.where(tB, 1, np.where(tC, 2, 9)))
    idxs = np.where(tier < 9)[0]
    conf = np.array([(c.S["jev"].p[i, jp[i]] + (c.S["lr"].p[i, jp[i]] if lp_ is not None else 0) + c.S["vote20"].p[i, jp[i]]) / 3 for i in idxs]) if len(idxs) else np.array([])
    order = idxs[np.lexsort((-conf, tier[idxs]))] if len(idxs) else idxs
    texts = D["meta"][c.ds]["texts"]
    vd = c.S["vote20d"].pred
    TN = {0: "A: Jev + LR + vote agree", 1: "B: Jev + LR agree (vote differs)", 2: "C: Jev + vote agree (LR differs)"}
    for rank_, i in enumerate(order, 1):
        nb = c.nb_idx[i][:3]
        rows_sus.append({"dataset": c.ds, "retriever": c.retr, "P": c.P, "tier": TN[int(tier[i])], "rank": rank_, "item_id": D["meta"][c.ds]["item_ids"][c.ix[i]],
                         "text": clean_text(texts[c.ix[i]]), "gold": cls[y[i]], "jev_label": cls[jp[i]], "bare_pred": cls[c.S["bare"].pred[i]],
                         "lr_pred": cls[lp_[i]] if lp_ is not None else "", "vote_pred": cls[vp[i]],
                         "p_jev_on_its_label": rnd(c.S["jev"].p[i, jp[i]], 3), "p_gold_jev": rnd(c.S["jev"].p[i, y[i]], 3), "dense_vote_agrees_with_jev": bool(vd[i] == jp[i]),
                         "top3_neighbour_labels": " ;; ".join(cls[c.pool_labels[j]] for j in nb if j >= 0), "top1_sim": rnd(c.top1[i], 3)})
    # ---- residual-error proxies (no manual judgement here)
    n_err = int(err.sum())
    pj = c.S["jev"].p
    top2 = np.argsort(-pj, axis=1)[:, :2]
    gold_top2 = np.array([y[i] in top2[i] for i in range(c.n)])
    nb_lab = [set(c.pool_labels[j] for j in c.nb_idx[i] if j >= 0) for i in range(c.n)]
    gold_in_nb = np.array([y[i] in nb_lab[i] for i in range(c.n)])
    un = Counter(tuple(sorted(p)) for p in pairs.elements())
    top5_pairs = sum(v for _, v in Counter(tuple(sorted((g, p))) for (g, p), nn in pairs.items() for _ in range(nn)).most_common(5))
    agree2 = (jp == (lp_ if lp_ is not None else vp)) | (jp == vp)
    rows_sum.append({"dataset": c.ds, "retriever": c.retr, "P": c.P, "n": c.n, "jev_errors": n_err, "jev_acc": rnd(1 - n_err / c.n),
                     "consensus_wrong_all3": int(cons.sum()), "consensus_share_of_errors": rnd(cons.sum() / max(n_err, 1)),
                     "consensus_share_of_items": rnd(cons.mean()),
                     "errors_where_at_least_one_other_agrees": rnd((err & agree2).sum() / max(n_err, 1)),
                     "errors_with_gold_in_jev_top2": rnd((err & gold_top2).sum() / max(n_err, 1)),
                     "errors_with_gold_among_top20_neighbour_labels": rnd((err & gold_in_nb).sum() / max(n_err, 1)),
                     "errors_gold_absent_from_neighbours": rnd((err & ~gold_in_nb).sum() / max(n_err, 1)),
                     "top5_confused_pairs_share_of_errors": rnd(top5_pairs / max(n_err, 1)),
                     "n_classes_gain_vs_lose_jev_vs_bare": f"{n_gain}/{n_lose}",
                     "spearman_support_vs_recall_gain_jev_bare": rnd(spearman(sup_v, g_v), 3),
                     "spearman_support_vs_recall_gain_jev_lr": rnd(spearman(sup_l, gl_v), 3) if len(gl_v) else None})


def cmd_n118(args):
    D = load()
    rc, rg, rp, rs, rm = [], [], [], [], []
    for k in N118_CELLS:
        if k not in D["jev"]:
            continue
        c = build_cell(D, *k)
        n118_cell(D, c, rc, rg, rp, rs, rm)
        print(f"{k[0]:<10} {k[1]:<6} P={k[2]} errors {rm[-1]['jev_errors']:>3}/{c.n}; consensus-wrong {rm[-1]['consensus_wrong_all3']} "
              f"({100 * (rm[-1]['consensus_share_of_errors'] or 0):.0f}% of errors)", flush=True)
    V.write_csv(RES / "r8b_n118_class.csv", rc)
    V.write_csv(RES / "r8b_n118_groups.csv", rg)
    V.write_csv(RES / "r8b_n118_pairs.csv", rp)
    V.write_csv(RES / "r8b_n118_suspects.csv", rs)
    V.write_csv(RES / "r8b_n118_summary.csv", rm)
    fig19(rc, rm)


# ================================================================================================ N119 shortlist value
def cmd_n119(args):
    D = load()
    rows = []
    for k in cell_keys(D):
        c = build_cell(D, *k)
        pb = c.S["bare"].p
        y, K = c.y, c.K
        gain = c.S["jev"].point("acc") - c.S["bare"].point("acc")
        for kk in (5, 10, 20):
            mask = np.zeros((c.n, K), bool)
            for r in range(kk):
                v = c.nb_idx[:, r] >= 0
                mask[np.where(v)[0], c.pool_labels[c.nb_idx[v, r]]] = True
            rec = mask[np.arange(c.n), y]
            pr = pb * mask
            zero = pr.sum(1) <= 0
            pr = np.where(zero[:, None], 0.0, pr)
            lab1 = c.pool_labels[np.maximum(c.nb_idx[:, 0], 0)]
            pr[zero, lab1[zero]] = 1.0                    # fallback: no bare mass on the shortlist -> the nearest neighbour's label
            pr = V.norm(pr)
            sh = Sys(pr, y)
            d = sh.draws("acc", c.W) - c.S["bare"].draws("acc", c.W)
            lo, hi = q90(d)
            dj = c.S["jev"].draws("acc", c.W) - c.S["bare"].draws("acc", c.W)
            ratio_ci = (None, None)
            if gain > 0.01:
                ra = d / np.where(np.abs(dj) > 1e-9, dj, np.nan)
                ratio_ci = q90(ra[np.isfinite(ra)]) if np.isfinite(ra).any() else (None, None)
            size = mask.sum(1).mean()
            rows.append({"dataset": c.ds, "retriever": c.retr, "P": c.P, "n": c.n, "K": K, "k": kk, "shortlist_size_mean": rnd(size, 2),
                         "shortlist_size_over_K": rnd(size / K), "gold_in_shortlist": rnd(rec.mean()),
                         "gold_in_shortlist_lo": rnd(q90((c.W @ rec) / c.n)[0]), "gold_in_shortlist_hi": rnd(q90((c.W @ rec) / c.n)[1]),
                         "acc_bare": rnd(c.S["bare"].point("acc")), "acc_bare_in_shortlist": rnd(sh.point("acc")),
                         "d_vs_bare": rnd(sh.point("acc") - c.S["bare"].point("acc")), "d_vs_bare_lo": rnd(lo), "d_vs_bare_hi": rnd(hi),
                         "acc_gk20": rnd(c.S["jev"].point("acc")), "acc_vote20": rnd(c.S["vote20"].point("acc")),
                         "gk20_gain": rnd(gain), "share_of_gk20_gain_captured": rnd((sh.point("acc") - c.S["bare"].point("acc")) / gain) if gain > 0.01 else None,
                         "share_lo": rnd(ratio_ci[0]) if ratio_ci[0] is not None else None, "share_hi": rnd(ratio_ci[1]) if ratio_ci[1] is not None else None,
                         "fallback_rate": rnd(zero.mean()), "mf1_bare_in_shortlist": rnd(sh.point("mf1")), "mf1_bare": rnd(c.S["bare"].point("mf1")),
                         "brier_bare_in_shortlist": rnd(sh.point("brier")), "brier_bare": rnd(c.S["bare"].point("brier")), "brier_gk20": rnd(c.S["jev"].point("brier")),
                         "tok_bare": rnd(c.tok_c, 1), "tok_gk20": rnd(c.tok_t, 1), "tok_shortlist_lower_bound": rnd(c.tok_c * size / K, 1)})
    V.write_csv(RES / "r8b_n119_shortlist.csv", rows)
    for r in rows:
        if r["P"] in (100, 200, 80) and r["retriever"] == "tfidf" and r["k"] in (5, 20):
            print(f"{r['dataset']:<12} k={r['k']:<3} recall {r['gold_in_shortlist']:.3f} size {r['shortlist_size_mean']:.1f}/{r['K']} bare {r['acc_bare']:.3f} -> {r['acc_bare_in_shortlist']:.3f} "
                  f"(gk20 {r['acc_gk20']:.3f}) captured {r['share_of_gk20_gain_captured']}")
    fig20(rows)


# ================================================================================================ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9, "figure.dpi": 130,
                         "savefig.dpi": 160, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
    return plt


STY = {"jev_tfidf": ("Jev + TF-IDF kNN-20", OKABE["orange"], "o", "-"), "jev_dense": ("Jev + dense kNN-20", OKABE["verm"], "s", "-"),
       "lr": ("dense logistic regression", OKABE["blue"], "^", "-"), "vote20_dense": ("dense kNN-20 vote (no model)", OKABE["green"], "D", "--"),
       "vote20_tfidf": ("TF-IDF kNN-20 vote", OKABE["sky"], "v", ":")}
PANELS = ["b77_20", "b77_rand", "b77full", "clinc", "b77_20s1", "tweetfin", "ledgar", "cfpb", "tickq", "toxicchat"]


def fig16(pts, fits, cross):
    plt = _plt()
    import pandas as pd
    df = pd.DataFrame(pts)
    fdf = pd.DataFrame(fits)
    cdf = pd.DataFrame(cross)
    for metric, ylabel, fn in (("acc", "accuracy", "fig16_label_law.png"), ("dlogp_vs_bare", "gain in mean log p(gold) over bare Jev (nats)", "fig16b_label_law_logp.png")):
        fig, axes = plt.subplots(2, 5, figsize=(17, 6.6))
        for ax, ds in zip(axes.ravel(), PANELS):
            if ds == "b77_rand":
                sub = df[df.dataset.isin([f"b77s{i}" for i in range(1, 6)])]
                sub = sub.groupby(["system", "P"], as_index=False).agg({metric: "mean", "bare_acc": "mean"})
                title, bare = "B77 random 20-class subsets (mean of 5)", sub.bare_acc.mean()
            else:
                sub = df[df.dataset == ds]
                title = lab(ds); bare = sub.bare_acc.iloc[0] if len(sub) else None
            if len(sub) == 0:
                ax.axis("off"); continue
            if metric == "acc" and bare is not None:
                ax.axhline(bare, color="black", ls="--", lw=0.9, label="bare Jev (no examples)")
            for sysn, (nm, col, mk, ls) in STY.items():
                s = sub[sub.system == sysn].sort_values("P")
                if len(s) == 0:
                    continue
                ax.plot(s.P, s[metric], color=col, marker=mk, ls=ls, lw=1.4, ms=4.5, label=nm)
                if metric == "acc" and ds != "b77_rand" and sysn in ("jev_tfidf", "lr"):
                    f = fdf[(fdf.dataset == ds) & (fdf.system == sysn)]
                    if len(f):
                        a, c = float(f.a.iloc[0]), float(f.c.iloc[0])
                        b0 = bare if sysn.startswith("jev") else 1.0 / max(2, 1)
                        if sysn == "lr":
                            continue
                        Pg = np.logspace(0, math.log10(1000), 60)
                        ax.plot(Pg, a - (a - b0) * (1 + Pg) ** (-c), color=col, lw=0.8, alpha=0.5, ls=(0, (1, 1.5)))
            if metric == "acc" and ds != "b77_rand":
                c_ = cdf[(cdf.dataset == ds) & (cdf.jev == "jev_tfidf")]
                if len(c_) and c_.first_P_lr_ge_jev.notna().any():
                    p0 = float(c_.first_P_lr_ge_jev.dropna().iloc[0])
                    ax.axvline(p0, color=OKABE["blue"], lw=0.8, alpha=0.6)
                    ax.text(p0, ax.get_ylim()[0], f" LR>=Jev\n at P={int(p0)}", color=OKABE["blue"], fontsize=6.5, va="bottom", ha="right" if p0 > 20 else "left")
            ax.set_xscale("log"); ax.set_title(title); ax.set_xlabel("labelled examples per class (P)")
            if metric != "acc":
                ax.axhline(0, color="black", lw=0.6)
        axes[0, 0].set_ylabel(ylabel); axes[1, 0].set_ylabel(ylabel)
        h, l = axes[0, 0].get_legend_handles_labels()
        for ax in axes.ravel():
            hh, ll = ax.get_legend_handles_labels()
            for a_, b_ in zip(hh, ll):
                if b_ not in l:
                    h.append(a_); l.append(b_)
        fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8)
        fig.suptitle("Labels-per-class law: Jev + retrieved examples vs dense logistic regression vs a retriever-only kNN vote (same items, same pools)"
                     if metric == "acc" else "Gain in log p(gold) over bare Jev, same systems", fontsize=10)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / fn); plt.close(fig)
        print("wrote", (FIG / fn).relative_to(ROOT))


def fig17(D):
    import pandas as pd
    plt = _plt()
    sysd = pd.read_csv(RES / "r8b_n115_systems.csv", keep_default_na=False)
    pooled = pd.read_csv(RES / "r8b_n115_pooled.csv", keep_default_na=False)
    g = pooled_groups(D)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axes[0]
    keys = g["tfidf_main"] + g["dense_main"]
    ypos = list(range(len(keys)))[::-1]
    for yp, k in zip(ypos, keys):
        for nm, col, mk in (("vote20", OKABE["grey"], "x"), ("votebest", OKABE["green"], "D"), ("lr", OKABE["blue"], "^"), ("jev", OKABE["orange"], "o")):
            r = sysd[(sysd.dataset == k[0]) & (sysd.retriever == k[1]) & (sysd.P == k[2]) & (sysd.system == nm)]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(float(r.acc), yp, xerr=[[float(r.acc) - float(r.acc_lo)], [float(r.acc_hi) - float(r.acc)]], color=col, marker=mk, ms=5, lw=0.9, capsize=0)
    ax.set_yticks(ypos); ax.set_yticklabels([f"{lab(k[0])}, {'dense' if k[1] == 'dense' else 'TF-IDF'} retr., P={k[2]}" for k in keys], fontsize=7)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c_, marker=m_, ls="", label=l_) for l_, c_, m_ in (
        ("Jev + kNN-20 (gk20)", OKABE["orange"], "o"), ("kNN-20 vote, same retriever", OKABE["grey"], "x"),
        ("best retriever-only vote (12 variants, picked on dev)", OKABE["green"], "D"), ("dense LR", OKABE["blue"], "^"))], fontsize=7, loc="lower left", frameon=True)
    ax.set_xlabel("accuracy (90% item-bootstrap interval)"); ax.set_title("Same items, same pool: Jev vs the retriever-only vote")
    for ax, scheme, ttl in ((axes[1], "agree", "Jev - best retriever-only vote, by neighbour agreement (top-20)"), (axes[2], "top1_sim", "Jev - best retriever-only vote, by top-1 similarity")):
        for off, (grp, col) in zip((-0.15, 0.15), (("tfidf_main", OKABE["orange"]), ("dense_main", OKABE["verm"]))):
            s = pooled[(pooled.group == grp) & (pooled.system == "jev - votebest") & (pooled.metric == "acc") & (pooled.scheme == scheme)] if "scheme" in pooled else None
            if s is None or len(s) == 0:
                continue
            order = [n for n, _, _ in AG_BINS] if scheme == "agree" else ["low third", "middle third", "high third"]
            xs, ys, lo, hi = [], [], [], []
            for i, o in enumerate(order):
                r = s[s.stratum == o]
                if len(r):
                    xs.append(i + off); ys.append(float(r["mean"].iloc[0]) * 100); lo.append(float(r["mean"].iloc[0]) * 100 - float(r.lo.iloc[0]) * 100); hi.append(float(r.hi.iloc[0]) * 100 - float(r["mean"].iloc[0]) * 100)
            ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker="o", ls="", capsize=3, label=f"{'TF-IDF' if grp.startswith('tfidf') else 'dense'} retriever ({int(s.n_datasets.max())} datasets)")
        ax.axhline(0, color="black", lw=0.7); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=7, rotation=15)
        ax.set_ylabel("accuracy difference, points (dataset-equal weights)"); ax.set_title(ttl, fontsize=8); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig17_vote_parity.png"); plt.close(fig)
    print("wrote", (FIG / "fig17_vote_parity.png").relative_to(ROOT))


def fig18(rows):
    import pandas as pd
    plt = _plt()
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    sub = df[(df.scheme == "abs") & (df.retriever == "tfidf") & (df.P == 100) & (df.n >= 15) & (df.dataset.isin(["b77_20", "b77full", "tweetfin", "ledgar", "cfpb", "tickq", "toxicchat"]))]
    cols = [OKABE["orange"], OKABE["blue"], OKABE["green"], OKABE["verm"], OKABE["purple"], OKABE["sky"], "#555555"]
    for col, ds in zip(cols, ["b77_20", "b77full", "tweetfin", "ledgar", "cfpb", "tickq", "toxicchat"]):
        s = sub[sub.dataset == ds].sort_values("lo_edge")
        ax.errorbar((s.lo_edge + s.hi_edge) / 2, s.d_acc * 100, yerr=[(s.d_acc - s.d_acc_lo) * 100, (s.d_acc_hi - s.d_acc) * 100], color=col, marker="o", ms=4, lw=1, capsize=2, label=lab(ds))
    ax.axvline(0.9, color="black", ls=":", lw=0.8); ax.text(0.905, ax.get_ylim()[1] * 0.92, "near-dup", fontsize=7)
    ax.axhline(0, color="black", lw=0.6); ax.set_xlabel("TF-IDF top-1 cosine to the pool (bin centre; bins with n>=15)"); ax.set_ylabel("accuracy gain of gk20 over bare, points")
    ax.set_title("Gain by top-1 similarity (P=100, TF-IDF retrieval)"); ax.legend(fontsize=6.5)
    ax = axes[1]
    nd = df[(df.scheme == "neardup") & (df.bin.str.startswith("near-duplicate")) & (df.retriever == "tfidf") & (df.P.isin([100, 80, 200]))]
    nd = nd[nd.dataset.isin(list(PROD_DS) + ND_DS + list(S1_DS))].sort_values("share_items", ascending=False)
    ax.barh(range(len(nd)), nd.share_items * 100, color=OKABE["grey"])
    ax.set_yticks(range(len(nd))); ax.set_yticklabels([lab(d) for d in nd.dataset], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("% of dev items with a TF-IDF near-duplicate (cos >= 0.9) in the pool"); ax.set_title("Near-duplicate prevalence")
    ax = axes[2]
    nd2 = nd[nd.share_of_total_logp_gain.notna()].sort_values("share_items", ascending=False)
    ax.barh(range(len(nd2)), nd2.share_of_total_logp_gain * 100, color=OKABE["orange"], label="share of total log-prob gain")
    ax.barh(range(len(nd2)), nd2.share_items * 100, height=0.35, color=OKABE["grey"], label="share of items")
    ax.set_yticks(range(len(nd2))); ax.set_yticklabels([lab(d) for d in nd2.dataset], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("% (items in the near-duplicate bin)"); ax.set_title("How much of the gain is a lookup"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig18_sim_binned_gain.png"); plt.close(fig)
    print("wrote", (FIG / "fig18_sim_binned_gain.png").relative_to(ROOT))


def fig19(rc, rm):
    import pandas as pd
    plt = _plt()
    df = pd.DataFrame(rc)
    sm = pd.DataFrame(rm)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    for ax, ds in zip(axes[:3], ["b77_20", "tweetfin", "cfpb"]):
        s = df[(df.dataset == ds) & (df.retriever == "tfidf") & (df.dev_support >= 3)]
        ax.scatter(s.dev_support, s.d_recall_jev_bare * 100, color=OKABE["orange"], s=22, label="gk20 - bare")
        if "d_recall_jev_lr" in s:
            ax.scatter(s.dev_support, s.d_recall_jev_lr * 100, color=OKABE["blue"], s=22, marker="^", label="gk20 - dense LR")
        ax.axhline(0, color="black", lw=0.6); ax.set_xscale("log"); ax.set_xlabel("class support among dev items"); ax.set_title(lab(ds))
        ax.set_ylabel("per-class recall difference, points")
        ax.legend(fontsize=7)
    ax = axes[3]
    s = sm[(sm.retriever == "tfidf") & (sm.P == 100)].copy()
    s["lab"] = s.dataset.map(lab)
    ax.barh(range(len(s)), (1 - s.jev_acc) * 100, color=OKABE["grey"], label="Jev gk20 error rate")
    ax.barh(range(len(s)), s.consensus_wrong_all3 / s.n * 100, color=OKABE["verm"], height=0.5, label="Jev, dense LR and kNN vote agree on a wrong label")
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.lab, fontsize=7); ax.invert_yaxis(); ax.set_xlabel("% of dev items"); ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Residual errors with a three-way consensus")
    fig.tight_layout(); fig.savefig(FIG / "fig19_class_gain_and_errors.png"); plt.close(fig)
    print("wrote", (FIG / "fig19_class_gain_and_errors.png").relative_to(ROOT))


def fig20(rows):
    import pandas as pd
    plt = _plt()
    df = pd.DataFrame(rows)
    keep = df[(df.retriever == "tfidf") & (df.P.isin([100, 80, 200])) & (df.dataset.isin(["b77_20", "b77full", "clinc", "b77_20s1", "tweetfin", "ledgar", "cfpb", "tickq"]))]
    dss = list(dict.fromkeys(keep.dataset))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    w = 0.14
    for i, ds in enumerate(dss):
        s5, s20 = keep[(keep.dataset == ds) & (keep.k == 5)].iloc[0], keep[(keep.dataset == ds) & (keep.k == 20)].iloc[0]
        vals = [(s5.acc_bare, OKABE["grey"], "bare Jev"), (s5.acc_bare_in_shortlist, OKABE["sky"], "bare restricted to top-5 neighbours' labels"),
                (s20.acc_bare_in_shortlist, OKABE["blue"], "bare restricted to top-20 neighbours' labels"), (s5.acc_gk20, OKABE["orange"], "Jev + kNN-20 (gk20)"),
                (s5.acc_vote20, OKABE["green"], "kNN-20 vote")]
        for j, (v, col, nm) in enumerate(vals):
            ax.bar(i + (j - 2) * w, v, w, color=col, label=nm if i == 0 else None)
    ax.set_xticks(range(len(dss))); ax.set_xticklabels([lab(d).replace(" (", "\n(") for d in dss], fontsize=7); ax.set_ylabel("accuracy"); ax.legend(fontsize=6.5, loc="lower right")
    ax.set_ylim(0.2, 1.0); ax.set_title("Shortlist (labels only, no example texts) vs full retrieval; largest pool, TF-IDF")
    ax = axes[1]
    for ds, col in zip(dss, [OKABE["orange"], OKABE["blue"], OKABE["green"], OKABE["verm"], OKABE["purple"], OKABE["sky"], "#555555", OKABE["yellow"]]):
        s = keep[keep.dataset == ds].sort_values("k")
        ax.plot(s.k, s.gold_in_shortlist, marker="o", color=col, label=lab(ds), lw=1.2)
    ax.set_xlabel("k neighbours used to form the shortlist"); ax.set_ylabel("recall of the gold label in the shortlist"); ax.set_xticks([5, 10, 20]); ax.legend(fontsize=6.5)
    ax.set_title("Gold label in the neighbours' label set")
    fig.tight_layout(); fig.savefig(FIG / "fig20_shortlist.png"); plt.close(fig)
    print("wrote", (FIG / "fig20_shortlist.png").relative_to(ROOT))


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "n115", "n106", "n117", "n118", "n119", "all"])
    ap.add_argument("--datasets", default=None, help="extract only these datasets (comma list)")
    a = ap.parse_args()
    cmds = {"extract": cmd_extract, "n115": cmd_n115, "n106": cmd_n106, "n117": cmd_n117, "n118": cmd_n118, "n119": cmd_n119}
    if a.cmd == "all":
        for k in ("extract", "n115", "n106", "n117", "n118", "n119"):
            print(f"\n===== {k} =====", flush=True)
            cmds[k](a)
    else:
        cmds[a.cmd](a)


if __name__ == "__main__":
    main()
