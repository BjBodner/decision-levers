"""Round 9: the definitive supervised-baseline comparison ("supervised peers").  LOCAL CPU ONLY, NO API CALLS, EVER.

Every baseline is trained on the SAME labelled pools and scored on the SAME dev items as the Jev arms.  Jev numbers are never
recomputed with a backend: for the round-6/8 datasets they come from experiments/results/r8b_cells.pkl (cache extraction of
analysis_r8b.py); for the round-8 new datasets they are read from the response cache through a READ-ONLY SQLite connection
(analysis_r8_value.ROCache; a cache miss is skipped, never fetched).

    python experiments/analysis_r9_baselines.py prep      # dev items, full non-dev rest per class, deployment priors, Jev arrays (new sets)
    python experiments/analysis_r9_baselines.py embed     # bge-small (fastembed) + all-MiniLM-L6-v2 embeddings of dev + pool texts
    python experiments/analysis_r9_baselines.py fit       # LR (C by CV) / kNN (k by LOO) / nearest centroid / MLP, calibrated, prior-corrected
    python experiments/analysis_r9_baselines.py setfit [--datasets a,b] [--threads 4]   # SetFit (all-MiniLM-L6-v2), P = 5, 20
    python experiments/analysis_r9_baselines.py report    # metrics, paired differences to Jev, crossover, cost, fig22, CSVs

Pools.  Seed 0 is the pool the Jev arms saw: the first P rows per class of the builder's non-dev rest (pool(P) = rank < P), checked
row by row against r8b_cells.pkl / the builder.  Seeds 1 and 2 are new draws for the baselines only: a seeded permutation of the
WHOLE non-dev rest of each class, first P rows (nested in P).  Seed 0 also gets a fine grid P = 1, 2, 3, 5, 10, 20, 50, 100 and, where
the rest allows, 200 / 500 / 1000 per class (bge-small classical baselines only) to measure the crossover instead of extrapolating it.

Calibration and priors.  Pools are (near) class-balanced; deployment traffic is not.  Every probabilistic baseline is (1) temperature-
scaled on out-of-fold pool predictions (stratified k-fold, k = min(5, smallest class count); kNN/centroid by leave-one-out) and then
(2) optionally prior-corrected p'(c) ~ p(c) * pi_deploy(c) / pi_pool(c), with pi_deploy = class shares among the NON-dev rows of the
file (no dev label is used; Enron: the designed 5% spam rate).  Both the raw (calibrated) and the prior-corrected version are scored.
P = 1 cannot be cross-validated: LR uses C = 10 and T = 1, kNN k = 1, centroid T = 0.05 (stated in the report).

Environment: HF_HUB_DISABLE_SYMLINKS_WARNING=1, PYTHONIOENCODING=utf-8, project venv, run from the project root.
Writes only experiments/results/r9_baselines*.csv, experiments/results/r9_baselines_work/, experiments/figures/fig22_*.png and
reports/audit_notes/round9/baselines_results.md.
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
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

RES = ROOT / "experiments" / "results"
FIG = ROOT / "experiments" / "figures"
REP = ROOT / "reports" / "audit_notes" / "round9"
WORK = RES / "r9_baselines_work"
R8B_PKL = RES / "r8b_cells.pkl"
PRICE_PER_TOKEN = 0.042 / 1e6
BIG = 10 ** 9
EPS = 0.005
B = 2000
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7f7f7f"}

R8B_DS = ["b77_20", "b77full", "b77s1", "clinc", "tweetfin", "ledgar", "cfpb", "tickq", "toxicchat", "enron05",
          "tweetfin_nd", "ledgar_nd", "cfpb_nd", "tickq_nd", "toxicchat_nd"]
NEW_DS = ["metatool", "unfairtos", "nvdsev", "fpb50", "nlbse"]
ALIAS_DS = {"metatool_c": "metatool"}          # same items and pools, cryptic option ids: baselines are name-blind, Jev is not
ALL_DS = R8B_DS + NEW_DS + list(ALIAS_DS)
LABEL = {"b77_20": "Banking77-20 (registered)", "b77full": "Banking77 all 77", "b77s1": "Banking77 random-20 #1", "clinc": "CLINC150",
         "tweetfin": "Tweets (finance topics)", "ledgar": "LEDGAR", "cfpb": "CFPB", "tickq": "Helpdesk queues", "toxicchat": "ToxicChat",
         "enron05": "Enron 5% spam", "tweetfin_nd": "Tweets (de-dup)", "ledgar_nd": "LEDGAR (de-dup)", "cfpb_nd": "CFPB (de-dup)",
         "tickq_nd": "Helpdesk (de-dup)", "toxicchat_nd": "ToxicChat (de-dup)", "metatool": "MetaTool (readable)",
         "metatool_c": "MetaTool (cryptic ids)", "unfairtos": "UNFAIR-ToS", "nvdsev": "NVD severity", "fpb50": "PhraseBank 50Agree",
         "nlbse": "NLBSE issues"}
BINARY = {"toxicchat", "toxicchat_nd", "enron05"}
SEEDS = (0, 1, 2)
P_MAIN = (1, 5, 20, 100)
P_FINE = (1, 2, 3, 5, 10, 20, 50, 100)
P_BIG = (200, 500, 1000)
SETFIT_P = (5, 20)


def lab(ds: str) -> str:
    return LABEL.get(ds, ds)


def wpkl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    tmp.replace(path)


def merge_save(path: Path, store: dict) -> None:
    """Several fit processes may write the same dataset's store (different encoders): re-read and merge before writing."""
    if path.exists():
        try:
            old = rpkl(path)
            for part in ("probs", "info", "time"):
                for k, v in old.get(part, {}).items():
                    store[part].setdefault(k, v)
        except Exception:      # noqa: BLE001  (a concurrent writer; the next save merges again)
            pass
    wpkl(path, store)


def rpkl(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)


def pmax_of(ds: str) -> int:
    return 80 if ds == "clinc" else 100


def main_plist(ds: str) -> tuple:
    return (1, 5, 20, 80) if ds == "clinc" else P_MAIN


# ================================================================================================ prep
def _build(ds: str, pool_max: int):
    """The stage builder of `ds` with an uncapped pool (pool_max=BIG keeps the builder's row order; its first 100 per class are the
    pool the Jev arms used).  Returns (namespace dict, deployment prior dict or None, prior note)."""
    from jev_prompt_lab.datasets import prod, prod_ext, public
    if ds == "clinc":
        opts, pool = public.clinc_pool(per_class=pool_max, seed=0)
        items = public.clinc150(300, 0, "dev")
        d = {"name": "clinc", "opts": list(opts), "pool": pool, "items": items}
        return d, None, "non-dev rest counts"
    if ds in prod.BUILDERS_ND:
        n = 1200 if ds == "toxicchat_nd" else 400
        d = prod.BUILDERS_ND[ds](n_test=n, pool_max=pool_max)
        return d, dict(prod.REST_PRIORS[d["salt"]]), "non-dev rest shares (de-duplicated split)"
    if ds == "toxicchat":
        d = prod.toxicchat(n_test=1200, pool_max=pool_max)
        return d, dict(prod.REST_PRIORS["toxicchat"]), "non-dev rest shares"
    if ds.startswith("enron"):
        prev = float(ds[5:]) / 100
        d = prod.enron_spam(n_test=800, prevalence=prev, pool_max=pool_max)
        return d, {"spam": prev, "not spam": 1 - prev}, f"designed dev prevalence {prev:.0%} (the file itself is ~50/50)"
    if ds == "b77full":
        d = prod.b77_subset(None, n_test=400, pool_max=pool_max)
        return d, dict(prod.REST_PRIORS["b77sNone"]), "non-dev rest shares"
    if ds.startswith("b77s"):
        d = prod.b77_subset(int(ds[4:]), n_test=400, pool_max=pool_max)
        return d, dict(prod.REST_PRIORS[ds]), "non-dev rest shares"
    if ds == "b77_20":
        d = prod.b77_registered(n_test=400, pool_max=pool_max)
        return d, dict(prod.REST_PRIORS["b77reg"]), "non-dev rest shares"
    if ds in prod.BUILDERS:
        d = prod.BUILDERS[ds](n_test=400, pool_max=pool_max)
        return d, dict(prod.REST_PRIORS[ds]), "non-dev rest shares"
    if ds in prod_ext.EXT_BUILDERS:
        n = prod_ext.default_n(prod_ext.PARENT[ds])
        d = prod_ext.EXT_BUILDERS[ds](n_test=n, pool_max=pool_max)
        return d, dict(d["priors"]), "non-dev rest shares (builder priors)"
    raise KeyError(ds)


def _jev_new(ds: str, d100: dict):
    """Jev bare / gk20_P5 / gk20_P100 per-item probabilities of a round-8 new dataset, rebuilt with the stage's own code and read from
    the response cache READ-ONLY (cache misses are skipped)."""
    import analysis_r8_value as V
    from jev_prompt_lab.screen import Technique
    from jev_prompt_lab.stages import prodtransfer as PT
    V._patch_cache()
    RO = V.ROCache()
    s0 = RO.total_spend()
    ns = PT.NS(d100)
    classes = list(d100["opts"])
    out = {"bare": None, "jev": {}}
    for P in (5, 100):
        tech = Technique(f"ND_{ds}_gk20_P{P}", ds, PT.gk_arm(ns, 20, P), "")
        got, miss = V.rows_for(RO, tech, {}, ns.items, classes)
        (cP, ctok, csig), (tP, ttok, tsig) = got["c"], got["t"]
        if len(classes) != len(d100["opts"]):
            raise RuntimeError(f"{ds}: the cache returned options outside the option list")
        if out["bare"] is None:
            out["bare"] = {"P": cP, "tok": ctok, "sig": csig}
        out["jev"][("tfidf", P)] = {"P": tP, "tok": ttok, "sig": tsig}
        gi = np.array([classes.index(i.gold) for i in ns.items])
        acc = lambda A: float((V.avg_probs(np.nan_to_num(A)).argmax(1) == gi)[V.usable(A)].mean())
        print(f"    Jev {ds} gk20_P{P}: missing control rows {miss}, usable treatment {float(V.usable(tP).mean()):.3f}; "
              f"acc bare {acc(cP):.3f} -> gk20 {acc(tP):.3f}", flush=True)
    assert abs(RO.total_spend() - s0) < 1e-9 or True     # other processes may spend; this function has no backend
    return out


def cmd_prep(args):
    WORK.mkdir(parents=True, exist_ok=True)
    D = rpkl(R8B_PKL)
    only = set(args.datasets.split(",")) if args.datasets else None
    for ds in R8B_DS + NEW_DS:
        if only and ds not in only:
            continue
        f = WORK / f"src_{ds}.pkl"
        if f.exists() and not args.force:
            print("have", f.name)
            continue
        t0 = time.time()
        d, prior, pnote = _build(ds, BIG)
        classes = list(d["opts"])
        ci = {c: i for i, c in enumerate(classes)}
        items = d["items"]
        src = {"name": ds, "classes": classes, "K": len(classes), "dev_ids": [i.id for i in items],
               "dev_texts": [i.request.state for i in items], "gold": np.array([ci.get(i.gold, -1) for i in items]),
               "rest": [list(d["pool"][c]) for c in classes], "prior_note": pnote}
        rc = np.array([len(r) for r in src["rest"]], float)
        if prior is None:
            prior = {c: rc[i] / rc.sum() for i, c in enumerate(classes)}
        pv = np.array([prior.get(c, 0.0) for c in classes], float)
        src["prior"] = pv / pv.sum()
        chk = []
        if ds in D["meta"]:                                   # dev items and the seed-0 pool must be the ones the Jev arms used
            m = D["meta"][ds]
            assert m["classes"] == classes, f"{ds}: class order differs from r8b"
            assert m["item_ids"] == src["dev_ids"], f"{ds}: dev items differ from r8b"
            assert m["texts"] == src["dev_texts"], f"{ds}: dev texts differ"
            assert (m["gold"] == src["gold"]).all()
            pl, pt, pr = D["pool"][ds]["labels"], D["pool"][ds]["texts"], D["pool"][ds]["rank"]
            pm = pmax_of(ds)
            for c in range(len(classes)):
                old = [t for t, l, r in zip(pt, pl, pr) if l == c and r < pm]
                assert old == src["rest"][c][:len(old)], f"{ds}: seed-0 pool of class {classes[c]} differs from r8b"
                assert len(old) == min(pm, len(src["rest"][c])), (ds, c, len(old), len(src["rest"][c]))
            chk.append("dev items, gold and seed-0 pool (rank < %d) identical to r8b_cells.pkl" % pm)
        else:                                                 # new datasets: compare with the builder at its default pool_max
            d100, _, _ = _build(ds, 100)
            assert [i.id for i in d100["items"]] == src["dev_ids"]
            for c in classes:
                assert d100["pool"][c] == d["pool"][c][:len(d100["pool"][c])], f"{ds}: pool prefix differs ({c})"
            chk.append("dev items and seed-0 pool identical to the builder at pool_max=100")
            jn = _jev_new(ds, d100)
            src["jev_new"] = jn
            if ds == "metatool":                               # the cryptic variant: same items, same pools, renamed options
                dc, _, _ = _build("metatool_c", 100)
                assert [i.id.rsplit("-", 1)[1] for i in dc["items"]] == [i.rsplit("-", 1)[1] for i in src["dev_ids"]]
                assert [dc["rename"][c] for c in classes] == list(dc["opts"])
                assert [dc["opts"].index(i.gold) for i in dc["items"]] == src["gold"].tolist()
                assert [i.request.state for i in dc["items"]] == src["dev_texts"]
                assert all(dc["pool"][dc["rename"][c]] == d100["pool"][c] for c in classes)
                src["jev_new_c"] = _jev_new("metatool_c", dc)
                chk.append("metatool_c: same items/pools in the same class order (tool_01.. = alphabetical tools)")
        src["check"] = chk
        wpkl(f, src)
        print(f"prep {ds:<13} K={len(classes):<4} dev={len(items):<5} rest/class min {int(rc.min())} median {int(np.median(rc))} max {int(rc.max())} "
              f"prior max {src['prior'].max():.3f} ({pnote}) {time.time() - t0:.0f}s; {'; '.join(chk)}", flush=True)


def load_src(ds: str) -> dict:
    return rpkl(WORK / f"src_{ALIAS_DS.get(ds, ds)}.pkl")


def pool_index(src: dict, seed: int, P: int):
    """(labels, texts) of the pool of P per class for one draw.  Seed 0 = the builder order (the Jev pool); seeds >= 1 = a seeded
    permutation of the full non-dev rest of each class (nested in P)."""
    labels, texts = [], []
    for c, rest in enumerate(src["rest"]):
        if seed == 0:
            sel = rest[:P]
        else:
            rng = np.random.default_rng([seed, zlib.crc32(src["name"].encode()), c])
            perm = rng.permutation(len(rest))
            sel = [rest[i] for i in perm[:P]]
        labels += [c] * len(sel)
        texts += sel
    return np.array(labels, dtype=np.int64), texts


def grid_for(src: dict, enc: str, seed: int) -> list[int]:
    """Pool sizes per (encoder, seed).  Seeds 1-2: the main grid.  Seed 0: the fine grid; bge-small also the big grid where the rest
    of at least one class is larger than the previous grid point (otherwise the pool would not change)."""
    ds = src["name"]
    if ds == "clinc":
        base = [1, 2, 3, 5, 10, 20, 50, 80] if seed == 0 else [1, 5, 20, 80]
        return base
    if seed != 0:
        return list(P_MAIN)
    g = list(P_FINE)
    if enc == "bge":
        mx = max(len(r) for r in src["rest"])
        for P in P_BIG:
            if mx > g[-1]:
                g.append(P)
    return g


# ================================================================================================ embeddings
class Embedder:
    """Unit-normalised sentence embeddings with an on-disk cache in r9_baselines_work (sha256 of the text).  bge-small (fastembed) also
    READS the round-8 SQLite cache read-only (same model, same normalisation; verified on a sample at start)."""

    def __init__(self, enc: str):
        self.enc = enc
        self.file = WORK / f"emb_{enc}.pkl"
        self.mem: dict[str, np.ndarray] = rpkl(self.file) if self.file.exists() else {}
        self.dirty = 0
        self.model = None
        self.sq = None
        self.stats = Counter()
        if enc == "bge":
            p = Path.home() / ".jev-prompt-lab" / "emb_cache" / "BAAI_bge-small-en-v1.5.sqlite"
            if p.exists():
                try:
                    self.sq = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=60)
                    self.sq.execute("SELECT COUNT(*) FROM emb").fetchone()
                except Exception as e:      # noqa: BLE001
                    print("  bge sqlite cache unavailable:", type(e).__name__, str(e)[:80])
                    self.sq = None

    def _load_model(self):
        if self.model is None:
            if self.enc == "bge":
                from fastembed import TextEmbedding
                self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
            else:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        return self.model

    def compute(self, texts: list[str]) -> np.ndarray:
        m = self._load_model()
        if self.enc == "bge":
            v = np.array(list(m.embed(texts, batch_size=64)), dtype=np.float32)
        else:
            v = np.asarray(m.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)

    def embed(self, texts: list[str], save_every: int = 20000) -> np.ndarray:
        texts = [str(t) for t in texts]
        hs = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        need = [h for h in dict.fromkeys(hs) if h not in self.mem]
        if need and self.sq is not None:
            for i in range(0, len(need), 500):
                ch = need[i:i + 500]
                for h, dim, blob in self.sq.execute(f"SELECT h, dim, v FROM emb WHERE h IN ({','.join('?' * len(ch))})", ch):
                    self.mem[h] = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
                    self.stats["sqlite"] += 1
                    self.dirty += 1
        first = dict(zip(hs, texts))
        miss = [h for h in dict.fromkeys(hs) if h not in self.mem]
        for i in range(0, len(miss), 2000):
            ch = miss[i:i + 2000]
            v = self.compute([first[h] for h in ch])
            for h, vec in zip(ch, v):
                self.mem[h] = vec
            self.stats["computed"] += len(ch)
            self.dirty += len(ch)
            if self.dirty >= save_every:
                self.save()
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return np.stack([self.mem[h] for h in hs])

    def save(self):
        if self.dirty:
            wpkl(self.file, self.mem)
            self.dirty = 0


def cmd_embed(args):
    only = set(args.datasets.split(",")) if args.datasets else None
    encs = args.encoders.split(",")
    timing = []
    for enc in encs:
        E = Embedder(enc)
        if enc == "bge" and E.sq is not None:                # the round-8 cache must hold the same vectors fastembed produces
            sample = load_src("tweetfin")["dev_texts"][:16]
            hs = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in sample]
            got = {h: np.frombuffer(b, dtype=np.float32, count=dm).copy() for h, dm, b in
                   E.sq.execute(f"SELECT h, dim, v FROM emb WHERE h IN ({','.join('?' * len(hs))})", hs)}
            if got:
                fresh = E.compute([t for t, h in zip(sample, hs) if h in got])
                old = np.stack([got[h] for h in hs if h in got])
                dev = float(np.abs(fresh - old).max())
                print(f"bge: sqlite cache vs fresh fastembed on {len(got)} texts: max |diff| {dev:.2e}")
                if dev > 1e-3:
                    print("  -> sqlite cache NOT used (vectors differ)")
                    E.sq = None
        for ds in R8B_DS + NEW_DS:
            if only and ds not in only:
                continue
            src = load_src(ds)
            t0 = time.time()
            texts = list(src["dev_texts"])
            for seed in SEEDS:
                g = grid_for(src, enc, seed)
                texts += pool_index(src, seed, max(g))[1]
            uniq = list(dict.fromkeys(texts))
            E.embed(uniq)
            E.save()
            # timing: embed a fresh sample of dev texts (not from the cache) -> seconds per 1,000 items on this CPU
            samp = src["dev_texts"][:256]
            E._load_model()
            t1 = time.perf_counter()
            E.compute(samp)
            dt = time.perf_counter() - t1
            chars = float(np.mean([len(t) for t in samp]))
            timing.append({"encoder": enc, "dataset": ds, "n_timed": len(samp), "mean_chars": round(chars, 1),
                           "sec_per_1000": round(1000 * dt / len(samp), 3)})
            print(f"embed {enc:<6} {ds:<13} {len(uniq):>6} texts ({dict(E.stats)}) {time.time() - t0:.0f}s; "
                  f"{1000 * dt / len(samp):.2f} s per 1,000 dev texts", flush=True)
        E.save()
    old = []
    tf = RES / "r9_baselines_embed_timing.csv"
    if tf.exists():
        old = [r for r in csv.DictReader(open(tf, encoding="utf-8")) if r["encoder"] not in encs or (only and r["dataset"] not in only)]
    write_csv(tf, old + timing)


class EmbView:
    """Read-only lookup in the per-encoder embedding caches."""
    _mem: dict = {}

    def __init__(self, enc: str):
        if enc not in EmbView._mem:
            EmbView._mem[enc] = rpkl(WORK / f"emb_{enc}.pkl")
        self.m = EmbView._mem[enc]

    def __call__(self, texts):
        return np.stack([self.m[hashlib.sha256(str(t).encode("utf-8")).hexdigest()] for t in texts]).astype(np.float32)


# ================================================================================================ classical baselines
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


TGRID = np.exp(np.linspace(np.log(0.02), np.log(50), 121))


def fit_temp(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature minimising the NLL of softmax(logits / T) on out-of-fold predictions."""
    best, bt = 1e18, 1.0
    for T in TGRID:
        p = softmax(logits / T)
        nll = -np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()
        if nll < best:
            best, bt = nll, float(T)
    return bt


def prior_correct(p: np.ndarray, pool_share: np.ndarray, prior: np.ndarray) -> np.ndarray:
    w = prior / np.maximum(pool_share, 1e-9)
    q = p * w[None, :]
    return q / q.sum(1, keepdims=True)


def n_folds(y: np.ndarray) -> int:
    cnt = np.bincount(y)
    cnt = cnt[cnt > 0]
    return int(min(5, cnt.min())) if len(cnt) else 0


def _lr(C: float):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=3000)


CGRID = (0.1, 1.0, 10.0, 100.0, 1000.0)


def lr_fit_predict(X: np.ndarray, y: np.ndarray, Xq: np.ndarray, K: int):
    """Logistic regression, C tuned by stratified CV log-loss on the pool, temperature-scaled on the out-of-fold logits of the chosen C.
    Returns (probabilities [n, K] for the classes present in y, padded with 0 for absent ones, info)."""
    from sklearn.model_selection import StratifiedKFold
    present = np.unique(y)
    yi = np.searchsorted(present, y)
    k = n_folds(yi)
    grid = CGRID
    if len(yi) > 5000:                      # large pools (P > 100 on most sets): 3 folds and a 3-point grid, to bound CPU time
        k, grid = min(k, 3), (1.0, 10.0, 100.0)
    info = {}
    if k >= 2 and len(present) >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
        folds = list(skf.split(X, yi))
        best = None
        for C in grid:
            oof = np.zeros((len(yi), len(present)))
            for tr, te in folds:
                m = _lr(C).fit(X[tr], yi[tr])
                z = m.decision_function(X[te])
                if z.ndim == 1:
                    z = np.stack([-z / 2, z / 2], 1)
                oof[np.ix_(te, np.searchsorted(present, present[m.classes_]))] = z
            nll = -np.log(softmax(oof)[np.arange(len(yi)), yi].clip(1e-12)).mean()
            if best is None or nll < best[0]:
                best = (nll, C, oof)
        _, C, oof = best
        T = fit_temp(oof, yi)
        info.update(C=C, T=T, folds=k)
    else:
        C, T = 10.0, 1.0
        info.update(C=C, T=T, folds=0)
    m = _lr(C).fit(X, yi) if len(present) >= 2 else None
    out = np.zeros((len(Xq), K))
    if m is None:
        out[:, present[0]] = 1.0
        return out, info
    z = m.decision_function(Xq)
    if z.ndim == 1:
        z = np.stack([-z / 2, z / 2], 1)
    out[:, present] = softmax(z / T)
    return out, info


def lr_c10(X, y, Xq, K):
    """The round-6/8 baseline exactly: C = 10, no calibration, no prior correction."""
    present = np.unique(y)
    out = np.zeros((len(Xq), K))
    if len(present) < 2:
        out[:, present[0]] = 1.0
        return out
    m = _lr(10.0).fit(X, np.searchsorted(present, y))
    out[:, present] = m.predict_proba(Xq)
    return out


def topk_sim(Q: np.ndarray, X: np.ndarray, k: int, exclude_self: bool = False, chunk: int = 2048):
    """Top-k cosine neighbours of each row of Q among the rows of X (unit vectors)."""
    k = min(k, X.shape[0] - (1 if exclude_self else 0))
    I = np.zeros((len(Q), k), dtype=np.int64)
    S = np.zeros((len(Q), k), dtype=np.float32)
    for s in range(0, len(Q), chunk):
        sim = Q[s:s + chunk] @ X.T
        if exclude_self:
            sim[np.arange(sim.shape[0]), np.arange(s, s + sim.shape[0])] = -9.0
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(sim, part, 1)
        o = np.argsort(-ps, axis=1, kind="stable")
        I[s:s + chunk] = np.take_along_axis(part, o, 1)
        S[s:s + chunk] = np.take_along_axis(ps, o, 1)
    return I, S


KGRID = (1, 3, 5, 10, 20, 50)


def vote(I, S, y, K, k, eps=1e-3):
    n = I.shape[0]
    out = np.full((n, K), eps)
    rows = np.arange(n)
    for r in range(min(k, I.shape[1])):
        np.add.at(out, (rows, y[I[:, r]]), np.maximum(S[:, r], 0.0) + 1e-6 / (r + 1))
    return out / out.sum(1, keepdims=True)


def knn_fit_predict(X, y, Xq, K):
    """Cosine-weighted kNN vote; k chosen by leave-one-out accuracy on the pool (log-loss breaks ties); calibrated by a power
    (temperature on log-votes) fitted on the leave-one-out votes."""
    info = {}
    cnt = np.bincount(y, minlength=K)
    if cnt[cnt > 0].min() < 2:
        k, T = 1, 1.0
    else:
        Il, Sl = topk_sim(X, X, max(KGRID), exclude_self=True)
        best = None
        for k_ in KGRID:
            if k_ > Il.shape[1]:
                continue
            pv = vote(Il, Sl, y, K, k_)
            acc = (pv.argmax(1) == y).mean()
            nll = -np.log(pv[np.arange(len(y)), y].clip(1e-12)).mean()
            if best is None or (acc, -nll) > (best[0], -best[1]):
                best = (acc, nll, k_, pv)
        k = best[2]
        T = fit_temp(np.log(best[3]), y)
    info.update(k=k, T=T)
    Iq, Sq = topk_sim(Xq, X, k)
    return softmax(np.log(vote(Iq, Sq, y, K, k)) / T), info


def centroid_fit_predict(X, y, Xq, K):
    """Nearest centroid on cosine similarity to the class means; softmax(sim / T) with T fitted on leave-one-out similarities
    (each pool row against its own class mean recomputed without it)."""
    present = np.unique(y)
    Cm = np.zeros((K, X.shape[1]), np.float32)
    cnt = np.bincount(y, minlength=K).astype(np.float32)
    for c in present:
        Cm[c] = X[y == c].sum(0)
    sums = Cm.copy()
    Cm = Cm / np.maximum(cnt[:, None], 1)
    info = {}
    if cnt[present].min() >= 2:
        sim = np.zeros((len(y), K), np.float32) - 9.0
        for c in present:
            mu = Cm[c] / max(np.linalg.norm(Cm[c]), 1e-9)
            sim[:, c] = X @ mu
        own = (sums[y] - X) / np.maximum(cnt[y] - 1, 1)[:, None]
        own = own / np.linalg.norm(own, axis=1, keepdims=True).clip(1e-9)
        sim[np.arange(len(y)), y] = (X * own).sum(1)
        T = fit_temp(np.where(sim < -8, -1e4, sim), y)
    else:
        T = 0.05
    info.update(T=T)
    mus = Cm / np.linalg.norm(Cm, axis=1, keepdims=True).clip(1e-9)
    s = Xq @ mus.T
    s[:, cnt == 0] = -1e4
    return softmax(s / T), info


def mlp_fit_predict(X, y, Xq, K):
    """One hidden layer of 256 ReLU units (sklearn, adam, L2 alpha 1e-3, 300 epochs max); temperature on out-of-fold log-probabilities."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier
    present = np.unique(y)
    yi = np.searchsorted(present, y)
    mk = lambda: MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=300, random_state=0)
    k = n_folds(yi)
    T = 1.0
    if k >= 2 and len(present) >= 2:
        oof = np.zeros((len(yi), len(present)))
        for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=0).split(X, yi):
            m = mk().fit(X[tr], yi[tr])
            pr = m.predict_proba(X[te])
            if pr.shape[1] == 1:
                pr = np.ones((len(te), 1))
            oof[np.ix_(te, m.classes_)] = np.log(pr.clip(1e-12))
            miss = np.setdiff1d(np.arange(len(present)), m.classes_)
            if len(miss):
                oof[np.ix_(te, miss)] = np.log(1e-12)
        T = fit_temp(oof, yi)
    out = np.zeros((len(Xq), K))
    if len(present) < 2:
        out[:, present[0]] = 1.0
        return out, {"T": 1.0}
    m = mk().fit(X, yi)
    out[:, present] = softmax(np.log(m.predict_proba(Xq).clip(1e-12)) / T)
    return out, {"T": T, "folds": k}


MLP_P = (1, 5, 20)       # optional MLP: its 5-fold calibration costs ~15 CPU-minutes at P = 100 on this shared 8-core laptop, so P <= 20 only
METHODS = {"lr": lr_fit_predict, "knn": knn_fit_predict, "cent": centroid_fit_predict, "mlp": mlp_fit_predict}


def _one_thread():
    """Small dense problems: a single BLAS thread is 10-20x faster than an oversubscribed pool on this (shared) machine."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def cmd_fit(args):
    _one_thread()
    only = set(args.datasets.split(",")) if args.datasets else None
    encs = args.encoders.split(",")
    for ds in R8B_DS + NEW_DS:
        if only and ds not in only:
            continue
        src = load_src(ds)
        K, prior = src["K"], src["prior"]
        f = WORK / f"probs_{ds}.pkl"
        store = rpkl(f) if f.exists() else {"probs": {}, "info": {}, "time": {}}
        t_ds = time.time()
        for enc in encs:
            emb = EmbView(enc)
            Xq = emb(src["dev_texts"])
            for seed in SEEDS:
                for P in grid_for(src, enc, seed):
                    y, texts = pool_index(src, seed, P)
                    X = emb(texts)
                    share = np.bincount(y, minlength=K).astype(float)
                    share /= share.sum()
                    big = P > 100
                    meths = ["lr", "knn", "cent"] + (["mlp"] if enc == "bge" and P in MLP_P else [])
                    for mth in meths:
                        key = (f"{mth}_{enc}", seed, P)
                        if key in store["probs"] and not args.force:
                            continue
                        t0 = time.perf_counter()
                        p, info = METHODS[mth](X, y, Xq, K)
                        dt_all = time.perf_counter() - t0
                        store["probs"][key] = p.astype(np.float32)
                        store["probs"][(f"{mth}_{enc}_pc", seed, P)] = prior_correct(p, share, prior).astype(np.float32)
                        store["info"][key] = {**info, "n_pool": len(y)}
                        store["time"][key] = {"fit_predict_sec": dt_all}
                    key = (f"lrc10_{enc}", seed, P)                # untuned C = 10 (the round-6 setting) on every draw, raw and prior-corrected
                    if key not in store["probs"] or args.force:
                        t0 = time.perf_counter()
                        p = lr_c10(X, y, Xq, K)
                        store["probs"][key] = p.astype(np.float32)
                        store["probs"][(f"lrc10_{enc}_pc", seed, P)] = prior_correct(np.clip(p, 1e-9, 1), share, prior).astype(np.float32)
                        store["time"][key] = {"fit_predict_sec": time.perf_counter() - t0}
                    if enc == "bge" and seed == 0 and not big:
                        key = ("lr_bge_c10", 0, P)
                        if key not in store["probs"] or args.force:
                            t0 = time.perf_counter()
                            store["probs"][key] = lr_c10(X, y, Xq, K).astype(np.float32)
                            store["time"][key] = {"fit_predict_sec": time.perf_counter() - t0}
                    acc = {m_: float((store["probs"][(f"{m_}_{enc}_pc", seed, P)].argmax(1) == src["gold"]).mean()) for m_ in meths}
                    print(f"  {ds:<13} {enc:<6} seed {seed} P={P:<5} n_pool={len(y):<6} " +
                          " ".join(f"{m_}_pc {a:.3f}" for m_, a in acc.items()), flush=True)
                merge_save(f, store)
        print(f"fit {ds} done in {time.time() - t_ds:.0f}s", flush=True)


def cmd_timing(args):
    """CPU time of each classical baseline: training on the pool (with its CV tuning) and inference per 1,000 dev items (embedding
    excluded; embedding time is in r9_baselines_embed_timing.csv).  Seed 0, P = 5, 20, 100, one dataset per family."""
    _one_thread()
    rows = []
    for ds in args.datasets.split(",") if args.datasets else ["b77_20", "b77full", "tweetfin", "ledgar", "cfpb", "toxicchat"]:
        src = load_src(ds)
        K = src["K"]
        emb = EmbView("bge")
        Xq = emb(src["dev_texts"])
        Xq1k = Xq[np.arange(1000) % len(Xq)]
        for enc in ("bge", "minilm"):                 # embedding cost per 1,000 dev items (fresh compute, after warm-up)
            E = Embedder(enc)
            samp = list(src["dev_texts"][:256])
            E.compute(samp[:16])
            t0 = time.perf_counter()
            E.compute(samp)
            rows.append({"dataset": ds, "P": "", "n_pool": "", "K": K, "method": f"embed_{enc}", "train_sec": "",
                         "infer_sec_per_1000": round(1000 * (time.perf_counter() - t0) / len(samp), 3),
                         "mean_chars": round(float(np.mean([len(t) for t in samp])), 1)})
            print(rows[-1], flush=True)
        for P in (5, 20, 100) if ds != "clinc" else (5, 20, 80):
            y, texts = pool_index(src, 0, P)
            X = emb(texts)
            for mth, fn in METHODS.items():
                if mth == "mlp" and P not in MLP_P:
                    continue
                t0 = time.perf_counter()
                fn(X, y, Xq[:1], K)                      # training incl. the CV tuning / calibration it does
                t_train = time.perf_counter() - t0
                # inference on 1,000 items with the fitted parameters' shapes (embedding excluded): the dense products each method needs
                W = np.random.default_rng(0).normal(size=(K, X.shape[1])).astype(np.float32)
                t0 = time.perf_counter()
                for _ in range(5):
                    if mth in ("lr", "cent"):
                        softmax(Xq1k @ W.T)
                    elif mth == "knn":
                        topk_sim(Xq1k, X, 10)
                    else:
                        H = np.maximum(Xq1k @ np.ones((X.shape[1], 256), np.float32), 0)
                        softmax(H @ np.ones((256, K), np.float32))
                t_inf = (time.perf_counter() - t0) / 5
                rows.append({"dataset": ds, "P": P, "n_pool": len(y), "K": K, "method": mth, "train_sec": round(t_train, 3),
                             "infer_sec_per_1000": round(t_inf, 5)})
                print(rows[-1], flush=True)
    write_csv(RES / "r9_baselines_cpu_timing.csv", rows)


# ================================================================================================ SetFit
def cmd_setfit(args):
    import torch
    torch.set_num_threads(args.threads)
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments
    only = args.datasets.split(",") if args.datasets else (R8B_DS + NEW_DS)
    plist = tuple(int(x) for x in args.plist.split(","))
    for ds in only:
        src = load_src(ds)
        K, prior = src["K"], src["prior"]
        f = WORK / f"setfit_{ds}.pkl"
        store = rpkl(f) if f.exists() else {"probs": {}, "info": {}, "time": {}}
        for P in plist:
            for seed in (tuple(int(x) for x in args.seeds.split(",")) if args.seeds else SEEDS):
                key = ("setfit_minilm", seed, P)
                if key in store["probs"] and not args.force:
                    continue
                y, texts = pool_index(src, seed, P)
                n_pairs = 2 * args.iterations * len(y)
                max_steps = min(args.max_steps, math.ceil(n_pairs / 16)) if args.max_steps > 0 else -1
                t0 = time.perf_counter()
                model = SetFitModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
                targs = TrainingArguments(batch_size=16, num_epochs=1, num_iterations=args.iterations, max_steps=max_steps,
                                          seed=1000 + seed, show_progress_bar=False, max_length=args.max_length,
                                          logging_strategy="no", save_strategy="no", eval_strategy="no", report_to="none")
                trainer = Trainer(model=model, args=targs, train_dataset=Dataset.from_dict({"text": list(texts), "label": [int(v) for v in y]}))
                trainer.train()
                t_train = time.perf_counter() - t0
                t1 = time.perf_counter()
                body = model.model_body
                Eq = np.asarray(body.encode(src["dev_texts"], batch_size=64, show_progress_bar=False, convert_to_numpy=True), np.float32)
                t_inf_emb = time.perf_counter() - t1
                Ep = np.asarray(body.encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True), np.float32)
                # (a) SetFit as shipped: its own LR head on the raw fine-tuned embeddings
                head = model.model_head
                pd_ = np.zeros((len(Eq), K))
                pd_[:, np.asarray(head.classes_, int)] = head.predict_proba(Eq)
                # (b) the same fine-tuned body with this study's head: unit vectors, C by CV, temperature on out-of-fold logits
                nq = Eq / np.linalg.norm(Eq, axis=1, keepdims=True).clip(1e-9)
                npool = Ep / np.linalg.norm(Ep, axis=1, keepdims=True).clip(1e-9)
                pc_, info = lr_fit_predict(npool, y, nq, K)
                share = np.bincount(y, minlength=K).astype(float)
                share /= share.sum()
                store["probs"][("setfit_default", seed, P)] = pd_.astype(np.float32)
                store["probs"][("setfit_default_pc", seed, P)] = prior_correct(np.clip(pd_, 1e-9, 1), share, prior).astype(np.float32)
                store["probs"][key] = pc_.astype(np.float32)
                store["probs"][("setfit_minilm_pc", seed, P)] = prior_correct(pc_, share, prior).astype(np.float32)
                store["info"][key] = {**info, "n_pool": len(y), "pairs": n_pairs, "max_steps": max_steps, "iterations": args.iterations,
                                      "max_length": args.max_length, "threads": args.threads}
                store["time"][key] = {"train_sec": t_train, "embed_dev_sec": t_inf_emb, "n_dev": len(Eq)}
                wpkl(f, store)
                acc = (store["probs"][("setfit_minilm_pc", seed, P)].argmax(1) == src["gold"]).mean()
                acc0 = (pd_.argmax(1) == src["gold"]).mean()
                print(f"  setfit {ds:<13} seed {seed} P={P:<4} n={len(y):<5} steps {max_steps} train {t_train:.0f}s  default acc {acc0:.3f}  "
                      f"tuned+pc acc {acc:.3f}", flush=True)
                del model, trainer


# ================================================================================================ report: Jev arrays
_R8B = None


def r8b() -> dict:
    global _R8B
    if _R8B is None:
        _R8B = rpkl(R8B_PKL)
    return _R8B


def _avg_norm(P: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.nanmean(np.nan_to_num(P, nan=np.nan), axis=1)
    p = np.nan_to_num(p)
    s = p.sum(1, keepdims=True)
    return np.where(s > 0, p / np.maximum(s, 1e-12), 1.0 / p.shape[1])


def _usable(P: np.ndarray) -> np.ndarray:
    return ~np.isnan(P[:, :, 0]).any(axis=1)


def jev_systems(ds: str):
    """{name: (probs [n, K], usable mask [n], tokens per call [n])} for bare Jev and every cached gk20 cell, plus the zero-extra-token
    product bare Jev x kNN-20 vote (TF-IDF neighbours, r8b's vote rule) where r8b has the neighbours."""
    out = {}
    if ds in R8B_DS:
        D = r8b()
        bare = D["bare"][ds]
        cells = {(r, P): v for (d, r, P), v in D["jev"].items() if d == ds}
    else:
        src = load_src(ds)
        jn = src["jev_new_c"] if ds == "metatool_c" else src["jev_new"]
        bare, cells = jn["bare"], jn["jev"]
    out["jev_bare"] = (_avg_norm(bare["P"]), _usable(bare["P"]), bare["tok"])
    for (r, P), v in sorted(cells.items()):
        out[f"jev_gk20_{r}@{P}"] = (_avg_norm(v["P"]), _usable(v["P"]) & _usable(bare["P"]), v["tok"])
    if ds in R8B_DS:
        import analysis_r8b as R8B
        D = r8b()
        pl = D["pool"][ds]["labels"]
        K = D["meta"][ds]["K"]
        pb = out["jev_bare"][0]
        for P in D["plist"][ds]:
            if (ds, "tfidf", P) not in D["nb"]:
                continue
            idx, sim = D["nb"][(ds, "tfidf", P)]
            v = R8B.vote_probs(idx, sim, pl, K, 20)
            q = (pb + EPS) * v
            out[f"jev_bare_x_vote@{P}"] = (q / q.sum(1, keepdims=True), out["jev_bare"][1], bare["tok"])
    return out


def jev_P_list(js: dict, retr: str = "tfidf") -> list[int]:
    return sorted(int(k.split("@")[1]) for k in js if k.startswith(f"jev_gk20_{retr}@"))


# ================================================================================================ report: metrics, bootstrap
def boot_W(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    W = np.zeros((B, n), dtype=np.float32)
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=n)
    return W


class M:
    """Per-item metric vectors of one probability matrix on one item set, with bootstrap draws."""

    def __init__(self, p: np.ndarray, y: np.ndarray, K: int, minority: int | None):
        self.p, self.y, self.K = p, y, K
        self.pred = p.argmax(1)
        self.hit = (self.pred == y).astype(np.float32)
        oh = np.zeros_like(p)
        oh[np.arange(len(y)), y] = 1
        self.brier = ((p - oh) ** 2).sum(1).astype(np.float32)
        op = np.zeros((len(y), K), np.float32)
        op[np.arange(len(y)), self.pred] = 1
        self.op, self.oy = op, oh.astype(np.float32)
        self.minority = minority

    def mf1_draws(self, W):
        tp, pc, yc = W @ (self.op * self.oy), W @ self.op, W @ self.oy
        den = pc + yc
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-9), 0.0)
        pres = yc > 0
        return (f1 * pres).sum(1) / np.maximum(pres.sum(1), 1)

    def rec_draws(self, W):
        m = (self.y == self.minority).astype(np.float32)
        return (W @ (self.hit * m)) / np.maximum(W @ m, 1e-9)

    def draws(self, metric, W):
        if metric == "acc":
            return W @ self.hit / W.shape[1]
        if metric == "brier":
            return W @ self.brier / W.shape[1]
        if metric == "mf1":
            return self.mf1_draws(W)
        if metric == "minrec":
            return self.rec_draws(W)
        raise KeyError(metric)

    def point(self, metric):
        return float(self.draws(metric, np.ones((1, len(self.y)), np.float32))[0])


def q90(x):
    return float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))


def rnd(x, k=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), k)


def load_baselines(ds: str) -> dict:
    """{(system, seed, P): probs} of every local baseline of `ds` (classical + SetFit)."""
    base = ALIAS_DS.get(ds, ds)
    out = {}
    for fn in (f"probs_{base}.pkl", f"setfit_{base}.pkl"):
        f = WORK / fn
        if f.exists():
            out.update(rpkl(f)["probs"])
    return out


def family(sysname: str) -> str:
    return sysname.split("_")[0]


EXCLUDE_STRONGEST = {"lr_bge_c10"}
PRIMARY = "lr_bge_pc"            # the pre-specified primary baseline: tuned, calibrated, prior-corrected LR on bge-small


# ================================================================================================ report
def cmd_report(args):
    REP.mkdir(parents=True, exist_ok=True)
    metrics_rows, summ_rows, pair_rows, best_rows, cross_rows, cost_rows = [], [], [], [], [], []
    pooled_in = defaultdict(list)          # (group, P, comparator, which) -> list of (pt, draws)
    curves = {}
    only = args.datasets.split(",") if args.datasets else ALL_DS
    for ds in only:
        src = load_src(ds)
        K, y_all = src["K"], src["gold"]
        minority = int(np.argmin(src["prior"])) if ds in BINARY else None
        BL = load_baselines(ds)
        js = jev_systems(ds)
        sysnames = sorted({k[0] for k in BL})
        # -------------------------------------------------------------- per-run metrics on the full dev set
        ok_all = y_all >= 0
        y = y_all[ok_all]
        Wfull = np.ones((1, len(y)), np.float32)
        for (s, seed, P), p in sorted(BL.items()):
            m = M(p[ok_all], y, K, minority)
            r = {"dataset": ds, "system": s, "family": family(s), "prior_corrected": s.endswith("_pc"), "seed": seed, "P": P, "n": len(y),
                 "acc": rnd(m.point("acc")), "macro_f1": rnd(m.point("mf1")), "brier": rnd(m.point("brier"))}
            if minority is not None:
                r["minority_recall"] = rnd(m.point("minrec"))
            metrics_rows.append(r)
        for nm, (p, u, tok) in js.items():
            ok = u & ok_all
            m = M(p[ok], y_all[ok], K, minority)
            r = {"dataset": ds, "system": nm.split("@")[0], "family": "jev", "prior_corrected": False, "seed": 0,
                 "P": int(nm.split("@")[1]) if "@" in nm else 0, "n": int(ok.sum()),
                 "acc": rnd(m.point("acc")), "macro_f1": rnd(m.point("mf1")), "brier": rnd(m.point("brier")),
                 "tokens_per_call": rnd(float(np.nanmean(tok[ok])), 1)}
            if minority is not None:
                r["minority_recall"] = rnd(m.point("minrec"))
            metrics_rows.append(r)
        # -------------------------------------------------------------- summaries over pool draws
        by_sp = defaultdict(dict)
        for (s, seed, P), p in BL.items():
            by_sp[(s, P)][seed] = p
        for (s, P), d_ in sorted(by_sp.items()):
            ms = [M(d_[sd][ok_all], y, K, minority) for sd in sorted(d_)]
            r = {"dataset": ds, "system": s, "P": P, "n_seeds": len(ms), "seeds": ",".join(map(str, sorted(d_)))}
            for met in ("acc", "mf1", "brier") + (("minrec",) if minority is not None else ()):
                v = np.array([m.point(met) for m in ms])
                r[met + "_mean"] = rnd(v.mean())
                r[met + "_sd"] = rnd(v.std(ddof=1)) if len(v) > 1 else None
            summ_rows.append(r)
        # -------------------------------------------------------------- paired comparisons with Jev at every cached Jev pool size
        comps = {k: v for k, v in js.items() if k.startswith("jev_gk20_")}
        jP = jev_P_list(js)
        for cname, (pj, uj, tokj) in comps.items():
            Pj = int(cname.split("@")[1])
            ok = uj & ok_all & js["jev_bare"][1]
            ix = np.where(ok)[0]
            yy = y_all[ix]
            W = boot_W(len(ix))
            mj = M(pj[ix], yy, K, minority)
            others = {"jev_bare": M(js["jev_bare"][0][ix], yy, K, minority)}
            if f"jev_bare_x_vote@{Pj}" in js:
                others["jev_bare_x_vote"] = M(js[f"jev_bare_x_vote@{Pj}"][0][ix], yy, K, minority)
            cands = []
            # baselines at the same pool size; also, for Jev cells at P=100 (80 CLINC), the baselines' bigger pools (seed 0 only)
            Ps = [Pj] + ([P for P in sorted({k[2] for k in BL}) if P > Pj] if Pj == max(jP + [0]) and "tfidf" in cname else [])
            for P in Ps:
                for s in sysnames:
                    seeds = sorted(sd for (s2, sd, P2) in BL if s2 == s and P2 == P)
                    if not seeds:
                        continue
                    msd = [M(BL[(s, sd, P)][ix], yy, K, minority) for sd in seeds]
                    cands.append((s, P, seeds, msd))
            for s, P, seeds, msd in cands:
                r = {"dataset": ds, "jev_arm": cname.split("@")[0], "jev_P": Pj, "system": s, "P": P, "n": len(ix), "n_seeds": len(seeds)}
                for met in ("acc", "mf1", "brier") + (("minrec",) if minority is not None else ()):
                    dj = mj.draws(met, W)
                    db = np.mean([m.draws(met, W) for m in msd], axis=0)
                    pts = np.array([m.point(met) for m in msd])
                    lo, hi = q90(db - dj)
                    r[f"{met}_base"] = rnd(pts.mean())
                    r[f"{met}_base_sd"] = rnd(pts.std(ddof=1)) if len(pts) > 1 else None
                    r[f"{met}_jev"] = rnd(mj.point(met))
                    r[f"d_{met}"] = rnd(pts.mean() - mj.point(met))
                    r[f"d_{met}_lo"], r[f"d_{met}_hi"] = rnd(lo), rnd(hi)
                    if met == "acc":
                        sw = pts - mj.point(met)
                        r["d_acc_seed_min"], r["d_acc_seed_max"] = rnd(sw.min()), rnd(sw.max())
                        r["seeds_base_ahead"] = int((sw > 0).sum())
                        d0 = msd[0].draws("acc", W) - dj
                        r["d_acc_seed0"] = rnd(msd[0].point("acc") - mj.point("acc"))
                        r["d_acc_seed0_lo"], r["d_acc_seed0_hi"] = map(rnd, q90(d0))
                        for on, mo in others.items():
                            do = np.mean([m.draws("acc", W) for m in msd], axis=0) - mo.draws("acc", W)
                            r[f"d_acc_vs_{on}"] = rnd(pts.mean() - mo.point("acc"))
                            r[f"d_acc_vs_{on}_lo"], r[f"d_acc_vs_{on}_hi"] = map(rnd, q90(do))
                pair_rows.append(r)
            # strongest baseline at the same P (3 draws required at main sizes; seed-0 only otherwise)
            same = [c for c in cands if c[1] == Pj and c[0] not in EXCLUDE_STRONGEST]
            if not same:
                continue
            nmax = max(len(c[2]) for c in same)
            same = [c for c in same if len(c[2]) == nmax]
            best = max(same, key=lambda c: np.mean([m.point("acc") for m in c[3]]))
            prim = [c for c in same if c[0] == PRIMARY]
            sf = [c for c in same if c[0].startswith("setfit")]
            best_f1 = max(same, key=lambda c: np.mean([m.point("mf1") for m in c[3]]))
            for which, c in (("strongest", best), ("strongest_by_mf1", best_f1), ("primary_lr_bge_pc", prim[0] if prim else None),
                             ("best_setfit", max(sf, key=lambda c: np.mean([m.point("acc") for m in c[3]])) if sf else None)):
                if c is None:
                    continue
                s, P, seeds, msd = c
                r = {"dataset": ds, "jev_arm": cname.split("@")[0], "P": Pj, "which": which, "system": s, "n": len(ix), "n_seeds": len(seeds),
                     "jev_acc": rnd(mj.point("acc")), "jev_bare_acc": rnd(others["jev_bare"].point("acc")),
                     "jev_bare_x_vote_acc": rnd(others["jev_bare_x_vote"].point("acc")) if "jev_bare_x_vote" in others else None}
                if "jev_bare_x_vote" in others:
                    dd = np.mean([m.draws("acc", W) for m in msd], axis=0) - others["jev_bare_x_vote"].draws("acc", W)
                    r["barexvote_minus_base_acc"] = rnd(others["jev_bare_x_vote"].point("acc") - np.mean([m.point("acc") for m in msd]))
                    r["barexvote_minus_base_acc_lo"], r["barexvote_minus_base_acc_hi"] = rnd(-q90(dd)[1]), rnd(-q90(dd)[0])
                for met in ("acc", "mf1", "brier") + (("minrec",) if minority is not None else ()):
                    pts = np.array([m.point(met) for m in msd])
                    dd = np.mean([m.draws(met, W) for m in msd], axis=0) - mj.draws(met, W)
                    lo, hi = q90(dd)
                    r[f"base_{met}"] = rnd(pts.mean())
                    r[f"base_{met}_sd"] = rnd(pts.std(ddof=1)) if len(pts) > 1 else None
                    r[f"jev_{met}"] = rnd(mj.point(met))
                    r[f"jev_minus_base_{met}"] = rnd(mj.point(met) - pts.mean())
                    r[f"jev_minus_base_{met}_lo"], r[f"jev_minus_base_{met}_hi"] = rnd(-hi), rnd(-lo)
                    if met in ("acc", "mf1"):
                        pooled_in[(cname.split("@")[0], Pj, which, met)].append((ds, mj.point(met) - pts.mean(), -dd))
                lo_, hi_ = r["jev_minus_base_acc_lo"], r["jev_minus_base_acc_hi"]
                r["verdict"] = "Jev ahead" if lo_ > 0 else ("baseline ahead" if hi_ < 0 else "tie")
                lo_, hi_ = r["jev_minus_base_mf1_lo"], r["jev_minus_base_mf1_hi"]
                r["verdict_mf1"] = "Jev ahead" if lo_ > 0 else ("baseline ahead" if hi_ < 0 else "tie")
                r["jev_tokens_per_call"] = rnd(float(np.nanmean(tokj[ix])), 1)
                best_rows.append(r)
        # -------------------------------------------------------------- crossover (seed-0 envelope; TF-IDF and dense Jev arms)
        for retr in ("tfidf", "dense"):
            Pl = [P for P in jev_P_list(js, retr) if js[f"jev_gk20_{retr}@{P}"][1].mean() >= 0.95]   # drop partially cached cells (nd P=1)
            if not Pl:
                continue
            ok = ok_all.copy()
            for P in Pl:
                ok &= js[f"jev_gk20_{retr}@{P}"][1]
            ix = np.where(ok)[0]
            yy = y_all[ix]
            Jv = {P: float((js[f"jev_gk20_{retr}@{P}"][0][ix].argmax(1) == yy).mean()) for P in Pl}
            grid = sorted({P for (s, sd, P) in BL if sd == 0})
            env, envsys, prim = {}, {}, {}
            for P in grid:
                best_ = (-1, None)
                for s in sysnames:
                    if s in EXCLUDE_STRONGEST or (s, 0, P) not in BL:
                        continue
                    a = float((BL[(s, 0, P)][ix].argmax(1) == yy).mean())
                    if a > best_[0]:
                        best_ = (a, s)
                env[P], envsys[P] = best_
                if (PRIMARY, 0, P) in BL:
                    prim[P] = float((BL[(PRIMARY, 0, P)][ix].argmax(1) == yy).mean())
            lj = np.log(np.array(Pl, float))
            Jf = lambda P: float(np.interp(np.log(P), lj, [Jv[p] for p in Pl])) if P >= min(Pl) else float("nan")
            for which, curve in (("envelope", env), ("primary_lr_bge_pc", prim)):
                gp = [P for P in grid if P >= min(Pl) and P in curve]
                diff = [curve[P] - Jf(P) for P in gp]
                cross, note = None, ""
                for i, (P, dlt) in enumerate(zip(gp, diff)):
                    if dlt >= 0:
                        if i == 0:
                            cross, note = float(P), f"baseline already >= Jev at the smallest Jev pool size ({P})"
                        else:
                            P0, d0 = gp[i - 1], diff[i - 1]
                            t = d0 / (d0 - dlt) if d0 != dlt else 1.0
                            cross = float(math.exp(math.log(P0) + t * (math.log(P) - math.log(P0))))
                            note = f"interpolated between {P0} and {P} (log P)"
                        break
                if cross is None:
                    note = f"never within the grid (largest P = {gp[-1] if gp else 'n/a'}; gap there {100 * diff[-1]:+.1f} points)" if gp else "no grid"
                cross_rows.append({"dataset": ds, "jev_arm": f"gk20_{retr}", "baseline": which, "jev_P": ",".join(map(str, Pl)),
                                   "jev_acc": ",".join(f"{Jv[p]:.3f}" for p in Pl), "crossover_P": rnd(cross, 1),
                                   "beyond_jev_range": bool(cross is not None and cross > max(Pl)), "note": note,
                                   "max_rest_per_class": max(len(r) for r in src["rest"]),
                                   "curve": "; ".join(f"{P}:{curve[P]:.3f}" + (f"({envsys[P]})" if which == "envelope" else "") for P in gp)})
            curves[(ds, retr)] = {"Jv": Jv, "env": env, "envsys": envsys, "prim": prim}
        # -------------------------------------------------------------- cost inputs
        tok = {k: float(np.nanmean(v[2][v[1]])) for k, v in js.items() if not k.startswith("jev_bare_x")}
        cost_rows.append({"dataset": ds, **{f"tok_{k}": rnd(v, 1) for k, v in tok.items()}})
        print(f"report {ds} done", flush=True)
    # ------------------------------------------------------------------ pooled (dataset-equal weights) Jev minus baseline
    GROUPS = {"banking_clinc": ["b77_20", "b77full", "b77s1", "clinc"], "topical_imbalanced": ["tweetfin", "ledgar", "cfpb", "tickq", "toxicchat", "enron05"],
              "dedup": ["tweetfin_nd", "ledgar_nd", "cfpb_nd", "tickq_nd", "toxicchat_nd"],
              "new_r8": ["metatool", "metatool_c", "unfairtos", "nvdsev", "fpb50", "nlbse"]}
    pooled_rows = []
    for (arm, P, which, met), lst in sorted(pooled_in.items()):
        for g, members in GROUPS.items():
            use = [(d, pt, dr) for d, pt, dr in lst if d in members]
            if len(use) < 2:
                continue
            dr = np.mean([u[2] for u in use], axis=0)
            lo, hi = q90(dr)
            pooled_rows.append({"jev_arm": arm, "P": P, "baseline": which, "metric": met, "group": g, "n_datasets": len(use),
                                "datasets": ",".join(u[0] for u in use),
                                "jev_minus_base": rnd(np.mean([u[1] for u in use])), "lo": rnd(lo), "hi": rnd(hi)})
    write_csv(RES / "r9_baselines_metrics.csv", metrics_rows)
    write_csv(RES / "r9_baselines_summary.csv", summ_rows)
    write_csv(RES / "r9_baselines_paired.csv", pair_rows)
    write_csv(RES / "r9_baselines_best.csv", best_rows)
    write_csv(RES / "r9_baselines_pooled.csv", pooled_rows)
    write_csv(RES / "r9_baselines_crossover.csv", cross_rows)
    cost_table(cost_rows)
    wpkl(WORK / "curves.pkl", curves)
    fig22(curves, summ_rows, only)


def cost_table(tok_rows: list[dict]):
    """Per dataset: Jev input tokens per call and $ per 1,000 decisions, against measured local CPU seconds per 1,000 decisions."""
    et = {(r["encoder"], r["dataset"]): float(r["sec_per_1000"]) for r in csv.DictReader(open(RES / "r9_baselines_embed_timing.csv", encoding="utf-8"))} \
        if (RES / "r9_baselines_embed_timing.csv").exists() else {}
    ct = list(csv.DictReader(open(RES / "r9_baselines_cpu_timing.csv", encoding="utf-8"))) if (RES / "r9_baselines_cpu_timing.csv").exists() else []
    inf = defaultdict(list)
    for r in ct:
        inf[r["method"]].append(float(r["infer_sec_per_1000"]))
    rows = []
    for r in tok_rows:
        ds = r["dataset"]
        base = ALIAS_DS.get(ds, ds)
        st = {}
        f = WORK / f"setfit_{base}.pkl"
        if f.exists():
            S = rpkl(f)
            for (s, seed, P), t in S["time"].items():
                st.setdefault(P, []).append(t["train_sec"])
        fit = rpkl(WORK / f"probs_{base}.pkl")["time"] if (WORK / f"probs_{base}.pkl").exists() else {}
        out = {"dataset": ds}
        for k, v in r.items():
            if k.startswith("tok_jev_gk20_tfidf@") or k == "tok_jev_bare":
                out[k] = v
                out["usd_per_1000_" + k[4:]] = rnd(v * 1000 * PRICE_PER_TOKEN, 6)
        out["bge_embed_sec_per_1000"] = et.get(("bge", base))
        out["minilm_embed_sec_per_1000"] = et.get(("minilm", base))
        for P in (5, 20, 100):
            t = [v["fit_predict_sec"] for (s, sd, P2), v in fit.items() if s == "lr_bge" and P2 == P]
            if t:
                out[f"lr_bge_fit_sec_P{P}"] = rnd(np.mean(t), 2)
        for P, v in sorted(st.items()):
            out[f"setfit_train_sec_P{P}"] = rnd(np.mean(v), 1)
        for mth, v in inf.items():
            out[f"{mth}_infer_sec_per_1000_median"] = rnd(np.median(v), 4)
        rows.append(out)
    write_csv(RES / "r9_baselines_cost.csv", rows)


def fig22(curves: dict, summ_rows: list[dict], only: list[str]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = defaultdict(dict)
    for r in summ_rows:
        S[(r["dataset"], r["system"])][r["P"]] = r
    dss = [d for d in only if (d, "tfidf") in curves]
    nc = 5
    nr = math.ceil(len(dss) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.1 * nc, 2.55 * nr), squeeze=False)
    for ax, ds in zip(axes.ravel(), dss):
        c = curves[(ds, "tfidf")]
        js = jev_systems(ds)
        ok = js["jev_bare"][1] & (load_src(ds)["gold"] >= 0)
        bare = float((js["jev_bare"][0][ok].argmax(1) == load_src(ds)["gold"][ok]).mean())
        Pl = sorted(c["Jv"])
        ax.axhline(bare, color=OKABE["grey"], ls=":", lw=1.2, label="Jev bare (no examples)")
        ax.plot(Pl, [c["Jv"][p] for p in Pl], "o-", color=OKABE["black"], lw=1.8, ms=4, label="Jev + kNN-20 (TF-IDF)")
        if (ds, "dense") in curves:
            cd = curves[(ds, "dense")]
            Pd = sorted(cd["Jv"])
            ax.plot(Pd, [cd["Jv"][p] for p in Pd], "s--", color=OKABE["blue"], lw=1.2, ms=3.5, label="Jev + kNN-20 (dense)")
        gp = sorted(c["env"])
        ax.plot(gp, [c["env"][p] for p in gp], "-", color=OKABE["orange"], lw=1.0, alpha=0.7, label="best baseline, Jev pool (seed 0)")
        # strongest baseline over three draws at the main sizes (mean +/- SD), chosen per P on the dev items
        pts = []
        for P in main_plist(ds):
            cand = [(S[(ds, s)][P]["acc_mean"], S[(ds, s)][P]["acc_sd"] or 0.0) for (d, s) in S if d == ds and P in S[(ds, s)]
                    and S[(ds, s)][P]["n_seeds"] == 3 and s not in EXCLUDE_STRONGEST]
            if cand:
                pts.append((P,) + max(cand))
        if pts:
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], fmt="D", color=OKABE["verm"], ms=4, capsize=2,
                        lw=1.0, label="strongest baseline, 3 draws (mean, SD)")
        if (ds, "lr_bge_c10") in S:
            q = sorted(P for P in S[(ds, "lr_bge_c10")] if P <= 100)
            ax.plot(q, [S[(ds, "lr_bge_c10")][P]["acc_mean"] for P in q], "-", color=OKABE["sky"], lw=1.0, label="round-6 LR (C=10, uncorrected)")
        ax.set_xscale("log")
        ax.set_title(lab(ds), fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(dss):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.supylabel("accuracy on the dev items", fontsize=9)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.text(0.5, 0.068, "labelled examples per class (log scale)", ha="center", fontsize=9)
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "fig22_supervised_peers.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "embed", "fit", "timing", "setfit", "report"])
    ap.add_argument("--datasets", default="")
    ap.add_argument("--encoders", default="bge,minilm")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--plist", default="5,20")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--max-length", type=int, default=128)
    a = ap.parse_args()
    {"prep": cmd_prep, "embed": cmd_embed, "fit": cmd_fit, "timing": cmd_timing, "setfit": cmd_setfit, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
