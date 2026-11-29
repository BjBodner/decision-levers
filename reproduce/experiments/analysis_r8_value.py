"""Round 8, "free analyses" on the cached Jev probability vectors (N94-N99).  NO API CALLS, EVER.

One reproducible entry point with subcommands.  Every request is rebuilt offline with the project's own technique
code, looked up in the SQLite cache through a READ-ONLY connection (mode=ro), and any cache miss is reported and
skipped (never fetched).

    python experiments/analysis_r8_value.py extract     # rebuild arms -> results/r8_value_arms.pkl (+ CSV check vs the stage CSVs)
    python experiments/analysis_r8_value.py baselines   # dense / TF-IDF logistic regressions on the SAME pools -> r8_value_lrprobs.pkl
    python experiments/analysis_r8_value.py conformal   # N94: split-conformal sets + selective risk control
    python experiments/analysis_r8_value.py stack       # N95: stacking Jev + dense / TF-IDF LR  (+ the '92.0%' row)
    python experiments/analysis_r8_value.py stackctl    # N95 control: dense LR given the same dev labels the stacker saw
    python experiments/analysis_r8_value.py oos         # N96: retriever similarity vs Jev for CLINC out-of-scope
    python experiments/analysis_r8_value.py value       # N97: value per token / per dollar  (fig11)
    python experiments/analysis_r8_value.py priors      # N99: post-hoc priors vs in-prompt priors, shift, prior-corrected LR
    python experiments/analysis_r8_value.py recipe      # practitioner recipe table
    python experiments/analysis_r8_value.py figures     # fig12 (automation), fig13 (stacking), fig14 (out-of-scope AUROC)
    python experiments/analysis_r8_value.py all

Environment: HF_HUB_DISABLE_SYMLINKS_WARNING=1, PYTHONIOENCODING=utf-8 (public datasets come from the local Hugging Face cache;
CFPB is streamed from the public Hub once and then pickled under results/r8_value_emb/).  Run from the project root with the project venv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import random
import sqlite3
import sys
import time
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "experiments" / "results"
FIG = ROOT / "experiments" / "figures"
REP = ROOT / "reports" / "audit_notes" / "round8"
DBPATH = Path.home() / ".jev-prompt-lab" / "data" / "cache.sqlite"
ARMS_PKL = RES / "r8_value_arms.pkl"
LR_PKL = RES / "r8_value_lrprobs.pkl"
EMB_DIR = RES / "r8_value_emb"
MID = "jev-1.13.0"
PRICE_PER_TOKEN = 0.042 / 1e6          # $ per input token (ledger rate)
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7f7f7f"}

# dataset families used for grouping in the report
TEXT4 = ["tweetfin", "ledgar", "tickq", "cfpb"]
B77SEL = ["b77s1", "b77s2", "b77s3", "b77s4", "b77s5", "b77full"]
ENRON = ["enron05", "enron20"]


# ================================================================================================ read-only cache
class ROCache:
    """Read-only view of the response cache with the same get()/rows() contract as jev_prompt_lab.cache.Cache."""

    def __init__(self, path: Path = DBPATH):
        self.db = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, timeout=60)

    def get(self, key):
        from jev_prompt_lab.types import Record
        row = self.db.execute("SELECT record FROM responses WHERE key=?", (key,)).fetchone()
        return Record.from_json(row[0]) if row else None

    def rows(self, stage=None):
        from jev_prompt_lab.types import Record
        q = ("SELECT o.alias, r.model_req, r.model_ret, o.stage, o.tag, r.record FROM obs o "
             "JOIN responses r ON r.key = o.key")
        args: tuple = ()
        if stage:
            q += " WHERE o.stage=?"
            args = (stage,)
        for alias, mreq, mret, st, tag, rec in self.db.execute(q, args):
            yield alias, mreq, mret, st, json.loads(tag), Record.from_json(rec)

    def total_spend(self):
        return self.db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0]

    def flush(self):
        pass


def _patch_cache():
    import jev_prompt_lab.cache as C
    C.Cache = ROCache          # techniques.build_ctx() opens a Cache for the S0b partner map: make it read-only



# ================================================================================================ datasets (built once, pickled)
def build_dataset(nm: str):
    """Build a production-style dataset namespace with the project's own builders; also capture the class counts of the full
    file, of the dev items, of the pool BEFORE the per-class cap, and of the capped pool (used by the prior analyses)."""
    from jev_prompt_lab.datasets import prod
    cap: dict = {}
    orig = prod._split

    def wrapped(rows, n_test, pool_max, seed, salt, opts, *a, **k):
        rows = list(rows)
        test, pool = orig(rows, n_test, pool_max, seed, salt, opts, *a, **k)
        allc = Counter(g for _, g in rows); tc = Counter(g for _, g in test)
        cap[salt] = {"all": {o: allc.get(o, 0) for o in opts}, "dev": {o: tc.get(o, 0) for o in opts},
                     "rest": {o: allc.get(o, 0) - tc.get(o, 0) for o in opts}, "capped": {o: len(pool.get(o, [])) for o in opts},
                     "PRIORS": dict(prod.PRIORS.get(salt, {}))}
        return test, pool
    prod._split = wrapped
    try:
        if nm == "toxicchat": d = prod.toxicchat(n_test=1200)
        elif nm.startswith("enron"): d = prod.enron_spam(n_test=800, prevalence=float(nm[5:]) / 100)
        elif nm.startswith("b77s"): d = prod.b77_subset(int(nm[4:]), n_test=400)
        elif nm == "b77full": d = prod.b77_subset(None, n_test=400)
        else: d = prod.BUILDERS[nm](n_test=400)
    finally:
        prod._split = orig
    return d, cap


def get_dataset(nm: str):
    """Cached (d, cap).  Also restores prod.PRIORS (components.instr_text reads it to render the in-prompt priors)."""
    from jev_prompt_lab.datasets import prod
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    f = EMB_DIR / f"ds_{nm}.pkl"
    if f.exists():
        d, cap = pickle.load(open(f, "rb"))
    else:
        d, cap = build_dataset(nm)
        pickle.dump((d, cap), open(f, "wb"), protocol=4)
    for salt, c in cap.items():
        prod.PRIORS[salt] = c["PRIORS"]
    return d, cap


# ================================================================================================ extraction
class Store:
    """arms[ds][arm] = {"P": [n_items, n_paras, K] (nan where a response is missing), "tok": [n_items, n_paras], "sig", "src"}"""

    def __init__(self):
        self.meta: dict = {}
        self.arms: dict = {}
        self.miss: list = []
        self.check: list = []


def _sig(keys) -> str:
    return hashlib.md5("|".join(keys).encode()).hexdigest()[:12]


def rows_for(RO, tech, ctx, items, classes: list):
    """Rebuild every request of `tech`, read both arms from the cache. Returns (arms dict side->(P,tok,sig), n_missing_rows)."""
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.screen import build_tasks
    tech.n = len(items)
    _t, rows = build_tasks(tech, ctx, items)
    idx = {it.id: i for i, it in enumerate(items)}
    npara = max(r["para"] for r in rows) + 1
    out = {}
    miss = 0
    cidx = {c: i for i, c in enumerate(classes)}
    for side in ("c", "t"):
        P = np.full((len(items), npara, len(classes)), np.nan, dtype=np.float32)
        tok = np.full((len(items), npara), np.nan, dtype=np.float32)
        keys = []
        for r in rows:
            arm = r[side]
            ks = [cache_key(MID, rq, arm.rep) for rq in arm.reqs]
            keys.append("+".join(ks))
            recs = [RO.get(k) for k in ks]
            if any(x is None for x in recs):
                if side == "c":
                    miss += 1
                continue
            probs = arm.combine([x.probs for x in recs])
            for o in probs:
                if o not in cidx:
                    cidx[o] = len(classes); classes.append(o)
                    P = np.concatenate([P, np.full(P.shape[:2] + (1,), np.nan, dtype=np.float32)], axis=2)
            vec = np.zeros(len(classes), dtype=np.float32)
            for o, v in probs.items():
                vec[cidx[o]] = v
            ii = idx[r["item"]]
            P[ii, r["para"], :len(vec)] = vec
            tok[ii, r["para"]] = sum(x.input_tokens for x in recs)
        out[side] = (P, tok, _sig(keys))
    return out, miss


def _add_arm(S: Store, ds: str, name: str, P, tok, sig, src):
    A = S.arms.setdefault(ds, {})
    for k, a in A.items():                           # same requests under another name: merge
        if a["sig"] == sig:
            a["src"].append(src)
            return k
    if name in A:
        name = name + "#" + sig[:4]
    A[name] = {"P": P, "tok": tok, "sig": sig, "src": [src]}
    return name


def _pad_classes(S: Store, ds: str):
    """Different techniques may add classes (e.g. 'none of these'); pad all arrays to the final class list."""
    K = len(S.meta[ds]["classes"])
    for a in S.arms[ds].values():
        k0 = a["P"].shape[2]
        if k0 < K:
            a["P"] = np.concatenate([a["P"], np.full(a["P"].shape[:2] + (K - k0,), np.nan, dtype=np.float32)], axis=2)


def _csv_rows(name):
    p = RES / name
    if not p.exists():
        return {}
    return {r["tech"]: r for r in csv.DictReader(p.open(encoding="utf-8"))}


def _check_vs_csv(S: Store, ds: str, tech_id: str, cP, tP, gold, classes, csvrow, tag):
    """Re-derive acc_c / acc_t / d_logp (clip 0.005, the screen's definition) and compare with the stage CSV row."""
    if not csvrow:
        return
    cidx = {c: i for i, c in enumerate(classes)}
    gi = np.array([cidx.get(g, -1) for g in gold])
    ok = ~np.isnan(cP[:, :, 0]).any(1) & ~np.isnan(tP[:, :, 0]).any(1)
    def per_row(P):
        pg = np.where(gi[:, None] >= 0, np.take_along_axis(P, np.maximum(gi, 0)[:, None, None].repeat(P.shape[1], 1), 2)[:, :, 0], 0)
        lp = np.log(np.maximum(pg, 0.005))
        hit = (P.argmax(2) == gi[:, None]).astype(float)
        return lp, hit
    lc, hc = per_row(np.nan_to_num(cP)); lt, ht = per_row(np.nan_to_num(tP))
    r = {"src": tag, "dataset": ds, "tech": tech_id, "n_ok": int(ok.sum()),
         "acc_c": float(hc[ok].mean()), "acc_t": float(ht[ok].mean()), "d_logp": float((lt - lc)[ok].mean(1).mean())}
    r["csv_acc_c"] = float(csvrow["acc_c"]); r["csv_acc_t"] = float(csvrow["acc_t"]); r["csv_d_logp"] = float(csvrow["d_logp"])
    r["match"] = bool(abs(r["acc_t"] - r["csv_acc_t"]) < 1e-6 and abs(r["d_logp"] - r["csv_d_logp"]) < 1e-6
                      and abs(r["acc_c"] - r["csv_acc_c"]) < 1e-6)
    S.check.append(r)


def cmd_extract(args):
    _patch_cache()
    RO = ROCache()
    from jev_prompt_lab import techniques as TQ
    from jev_prompt_lab.datasets import prod
    from jev_prompt_lab.stages import abstain as AB
    from jev_prompt_lab.stages import components as CP
    from jev_prompt_lab.stages import prodtransfer as PT
    from jev_prompt_lab.stages import round7 as R7
    S = Store()
    t0 = time.time()
    spend0 = RO.total_spend()

    CAPS: dict = {}
    nss: dict = {}

    def get_ns(nm: str):
        if nm in nss:
            return nss[nm]
        d, cap = get_dataset(nm)
        CAPS[nm] = cap
        nss[nm] = PT.NS(d)
        return nss[nm]

    def register(ds, ns_like, items, kind, pool_info=None, prior_salt=None):
        cap = list(CAPS.get(ds, {}).values())
        S.meta[ds] = {"classes": list(ns_like["opts"]), "gold": [i.gold for i in items], "item_ids": [i.id for i in items],
                      "n_opts": len(ns_like["opts"]), "kind": kind, "pool_info": pool_info, "prior_salt": prior_salt,
                      "cap": cap[0] if cap else None}
        S.arms.setdefault(ds, {})

    def run_tech(ds, t, ctx, items, namefn, tag, csvmap, primary=False):
        classes = S.meta[ds]["classes"]
        got, miss = rows_for(RO, t, ctx, items, classes)
        if miss:
            S.miss.append((ds, t.id, miss))
        (cP, ctok, csig), (tP, ttok, tsig) = got["c"], got["t"]
        _add_arm(S, ds, "bare" if "bare" not in S.arms[ds] else f"{t.id}__ctl", cP, ctok, csig, (t.id, "c"))
        _add_arm(S, ds, namefn(t.id), tP, ttok, tsig, (t.id, "t"))
        if t.id in csvmap:
            _check_vs_csv(S, ds, t.id, cP, tP, S.meta[ds]["gold"], S.meta[ds]["classes"], csvmap[t.id], tag)
        print(f"  {ds:<10} {t.id:<34} miss_rows={miss}", flush=True)

    strip = lambda ds: (lambda tid: tid[len(ds) + 1:] if tid.startswith(ds + "_") else tid)

    # ---------------------------------------------------------------- prodtransfer-style datasets
    plan = [("prodtransfer_r6_text.csv", TEXT4, (1, 5, 20, 100)), ("prodtransfer_r6_enron.csv", ENRON, (100,)),
            ("prodtransfer_r6_toxic.csv", ["toxicchat"], (20, 100)), ("prodtransfer_r6_b77sel.csv", B77SEL, (20, 100))]
    for csvname, names, pools in plan:
        cm = _csv_rows(csvname)
        for nm in names:
            ns = get_ns(nm)
            salt = {"tweetfin": "tweetfin", "ledgar": "ledgar", "tickq": "tickq", "cfpb": "cfpb", "toxicchat": "toxicchat"}.get(nm, None)
            if nm.startswith("b77s"):
                salt = nm
            if nm == "b77full":
                salt = "b77sNone"
            register(nm, ns.d, ns.items, "prod", {"n_pool_per_class": {o: len(ns.d["pool"][o]) for o in ns.opts}}, salt)
            ts = [t for t in PT.techniques(ns, pools) if not t.id.startswith("AA_")]
            for k, t in enumerate(ts):
                run_tech(nm, t, {}, ns.items, strip(nm), csvname, cm, primary=(k == 0))
    # ---------------------------------------------------------------- components (priors, descriptions, instruction parts)
    comps_all = json.load(open(CP.COMP, encoding="utf-8"))
    cm = _csv_rows("components_r8.csv")
    for dn in CP.DATASETS:
        ns = get_ns(dn) if dn != "b77_20" else get_ns("b77_20")
        ds = dn
        if ds not in S.meta:
            register(ds, ns.d, ns.items, "prod", {"n_pool_per_class": {o: len(ns.d["pool"][o]) for o in ns.opts}}, CP.SALT[dn])
        for k, t in enumerate(CP.techniques(ns, comps_all[ns.name])):
            run_tech(ds, t, {}, ns.items, lambda tid, ds=ds: tid.replace(f"R8_{ds}_", "R8_"), "components_r8.csv", cm, primary=(k == 0 and "bare" not in S.arms[ds]))
    # ---------------------------------------------------------------- round 7 (persona, caps, polite, statement, padding)
    cm = _csv_rows("round7.csv")
    for dn in R7.DATASETS:
        ns = get_ns(dn)
        for t in R7.null_arms(ns) + R7.phrasing_arms(ns):
            if t.id.split("_")[-1] in ("pad25", "pad60", "persona", "caps", "polite", "statement"):
                run_tech(dn, t, {}, ns.items, lambda tid, dn=dn: tid.replace(f"_{dn}_", "_"), "round7.csv", cm)

    # ---------------------------------------------------------------- S1 (Banking77-20 original dev items, CLINC150)
    ctx = TQ.build_ctx()
    for ds, key, csvs in (("b77_20s1", "b77_20", ("s1_r1.csv", "s1_r2.csv", "s1_r3.csv", "s1_r3b.csv")), ("clinc", "clinc", ("s1_r4_clinc.csv",))):
        items = ctx[key][:300]
        opts = ctx["intents"] if key == "b77_20" else ctx["clinc_ns"]["opts"]
        register(ds, {"opts": opts}, items, "s1", {"pool_per_class": 200 if key == "b77_20" else 80})
        first = True
        for cname in csvs:
            cm = _csv_rows(cname)
            for tid in cm:
                t = TQ.BY_ID.get(tid)
                if t is None or t.dataset != key or tid.startswith("AA_") or tid.startswith("NUL_") or tid.startswith("PLT_"):
                    continue
                if tid in {a_t[0] for a in S.arms[ds].values() for a_t in a["src"]}:
                    continue
                run_tech(ds, t, ctx, items, lambda x: x, cname, cm, primary=first)
                first = False
    # ---------------------------------------------------------------- out-of-scope (CLINC + oos)
    d = AB.build()
    ns = PT.NS(d)
    register("clinc_oos", d, ns.items, "oos", {"pool_per_class": 100})
    cm = {}
    for k, t in enumerate(AB.techniques(ns)):
        nm = "gk20_none" if t.id == "OOS_none" else "gk20"
        t.n = len(ns.items)
        classes = S.meta["clinc_oos"]["classes"]
        got, miss = rows_for(RO, t, {}, ns.items, classes)
        if miss:
            S.miss.append(("clinc_oos", t.id, miss))
        (cP, ctok, csig), (tP, ttok, tsig) = got["c"], got["t"]
        suf = "_none" if t.id == "OOS_none" else ""
        _add_arm(S, "clinc_oos", "bare" + suf, cP, ctok, csig, (t.id, "c"))
        _add_arm(S, "clinc_oos", "gk20" + suf, tP, ttok, tsig, (t.id, "t"))
        print(f"  clinc_oos  {t.id:<34} miss_rows={miss}", flush=True)
    for ds in S.meta:
        _pad_classes(S, ds)
    spend1 = RO.total_spend()
    assert abs(spend1 - spend0) < 1e-6, "ledger changed during a cache-only run (another process is spending?)"
    pickle.dump({"meta": S.meta, "arms": S.arms, "miss": S.miss, "check": S.check}, open(ARMS_PKL, "wb"), protocol=4)
    # sanity CSV
    with open(RES / "r8_value_extract_check.csv", "w", encoding="utf-8", newline="") as f:
        if S.check:
            w = csv.DictWriter(f, fieldnames=list(S.check[0])); w.writeheader(); w.writerows(S.check)
    nm = sum(1 for r in S.check if r["match"])
    print(f"\nextracted {sum(len(a) for a in S.arms.values())} arms over {len(S.arms)} datasets in {time.time() - t0:.0f}s; "
          f"CSV re-derivation matches {nm}/{len(S.check)}; missing (ds, tech, rows): {S.miss}")
    for r in S.check:
        if not r["match"]:
            print("  MISMATCH", r)


def load_store() -> dict:
    return pickle.load(open(ARMS_PKL, "rb"))


# <<END-OF-EXTRACT>>

# ================================================================================================ shared metrics
EPS = 0.005                  # the screen's log-probability clip (half a grid step)


def idx_gold(meta: dict) -> np.ndarray:
    ci = {c: i for i, c in enumerate(meta["classes"])}
    return np.array([ci.get(g, -1) for g in meta["gold"]])


def avg_probs(P: np.ndarray) -> np.ndarray:
    """[n, paras, K] -> [n, K] mean over paraphrases (NaN rows stay NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(P, axis=1)


def usable(P: np.ndarray) -> np.ndarray:
    return ~np.isnan(P[:, :, 0]).any(axis=1)


def norm(p: np.ndarray) -> np.ndarray:
    s = p.sum(1, keepdims=True)
    return np.where(s > 0, p / np.maximum(s, 1e-12), 1.0 / p.shape[1])


def macro_f1_idx(pred: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if w is None else w
    f = []
    for c in np.unique(y):
        tp = w[(pred == c) & (y == c)].sum(); fp = w[(pred == c) & (y != c)].sum(); fn = w[(pred != c) & (y == c)].sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    oh = np.zeros_like(p); oh[np.arange(len(y)), y] = 1.0
    return ((p - oh) ** 2).sum(1)


def logp_gold(p: np.ndarray, y: np.ndarray, clip: float) -> np.ndarray:
    return np.log(np.maximum(p[np.arange(len(y)), y], clip))


def metrics_basic(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, clip: float = EPS) -> dict:
    """acc, macro-F1, Brier, mean log p(gold) for probability vectors p [n,K] (rows already normalised)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pred = p.argmax(1)
    ok = (pred == y).astype(float)
    return {"acc": float((ok * w).sum() / w.sum()), "macro_f1": macro_f1_idx(pred, y, w),
            "brier": float((brier(p, y) * w).sum() / w.sum()), "logp": float((logp_gold(p, y, clip) * w).sum() / w.sum())}


def boot_ci(x: np.ndarray, B: int = 2000, seed: int = 0, q=(0.05, 0.95)):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(m, q[0])), float(np.quantile(m, q[1]))


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def pool_of_arm(arm: str) -> int | None:
    import re
    m = re.search(r"gk20_P(\d+)$", arm)
    return int(m.group(1)) if m else None


# ================================================================================================ local baselines (same pools)
_EMB = None
_EMB_CACHE: dict = {}
_EMB_FILE = EMB_DIR / "emb_cache.pkl"


def embed(texts: list[str]) -> np.ndarray:
    """bge-small-en-v1.5 (fastembed, local), unit-normalised, cached on disk by text hash."""
    global _EMB
    if not _EMB_CACHE and _EMB_FILE.exists():
        _EMB_CACHE.update(pickle.load(open(_EMB_FILE, "rb")))
    h = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
    todo = [(k, t) for k, t in dict(zip(h, texts)).items() if k not in _EMB_CACHE]
    if todo:
        if _EMB is None:
            from fastembed import TextEmbedding
            _EMB = TextEmbedding("BAAI/bge-small-en-v1.5")
        v = np.array(list(_EMB.embed([t for _, t in todo], batch_size=64)), dtype=np.float32)
        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
        for (k, _), vec in zip(todo, v):
            _EMB_CACHE[k] = vec
        EMB_DIR.mkdir(parents=True, exist_ok=True)
        pickle.dump(_EMB_CACHE, open(_EMB_FILE, "wb"), protocol=4)
    return np.stack([_EMB_CACHE[k] for k in h])


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def temp_scale(dec: np.ndarray, y: np.ndarray) -> float:
    """Temperature that minimises NLL of softmax(dec / T) (dec [n, K_present]; y indexes the present columns)."""
    best, bt = 1e9, 1.0
    for T in np.exp(np.linspace(np.log(0.2), np.log(20), 60)):
        p = softmax(dec / T)
        nll = -np.log(p[np.arange(len(y)), y].clip(1e-9)).mean()
        if nll < best:
            best, bt = nll, T
    return bt


def lr_family(classes: list[str], labels: list[str], texts: list[str], q_texts: list[str],
              C_dense: float = 10.0, C_tfidf: float = 10.0) -> dict:
    """Local logistic regressions trained on exactly the labelled pool: dense (bge-small) raw and temperature-scaled
    (temperature from cross-validated pool predictions), TF-IDF (vectoriser fitted on the POOL ONLY; the audit flagged the
    earlier transductive fit), and a distance-weighted 5-NN dense vote.  Output arrays are aligned to `classes`."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[l] for l in labels])
    present = np.array(sorted(set(y.tolist())))
    yy = np.searchsorted(present, y)
    E, Eq = embed(texts), embed(q_texts)
    tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode").fit(texts)
    X, Xq = tf.transform(texts), tf.transform(q_texts)
    K = len(classes)
    out = {}

    def full(proba):
        pr = np.zeros((proba.shape[0], K), dtype=np.float32)
        pr[:, present] = proba
        return pr
    clf = LogisticRegression(max_iter=3000, C=C_dense).fit(E, yy)
    out["lr_dense"] = full(clf.predict_proba(Eq))
    cv = min(5, min(Counter(yy.tolist()).values()))
    if cv >= 2:
        dec = cross_val_predict(LogisticRegression(max_iter=3000, C=C_dense), E, yy, cv=cv, method="decision_function")
        d_q = clf.decision_function(Eq)
        if dec.ndim == 1:                              # binary: turn the single margin into two logits
            dec = np.stack([-dec / 2, dec / 2], 1); d_q = np.stack([-d_q / 2, d_q / 2], 1)
        T = temp_scale(dec, yy)
        out["lr_dense_cal"] = full(softmax(d_q / T))
    clf2 = LogisticRegression(max_iter=3000, C=C_tfidf).fit(X, yy)
    out["lr_tfidf"] = full(clf2.predict_proba(Xq))
    sim = Eq @ E.T
    knn = np.full((len(q_texts), K), 1e-3)
    for j in range(len(q_texts)):
        for i in np.argsort(-sim[j])[:5]:
            knn[j, y[i]] += max(sim[j, i], 0.0)
    out["knn_dense"] = (knn / knn.sum(1, keepdims=True)).astype(np.float32)
    return out


def cmd_baselines(args):
    """Dense / TF-IDF LR on the SAME pools and dev items as every Jev kNN arm (P per class = the first P of the pool)."""
    from jev_prompt_lab.datasets import prod, public
    S = load_store()
    out: dict = {}
    only = set(args.datasets.split(",")) if getattr(args, "datasets", None) else None
    for ds, meta in S["meta"].items():
        if ds.startswith("_") or ds in ("clinc_oos",) or (only and ds not in only):
            continue
        Ps = sorted({pool_of_arm(a) for a in S["arms"][ds] if pool_of_arm(a)})
        if meta["kind"] == "prod":
            if not Ps:
                continue
            d, _cap = get_dataset(ds)
            pools = {o: d["pool"][o] for o in d["opts"]}
            items = d["items"]; classes = d["opts"]
            pcs = list(Ps)
            if ds in TEXT4:
                pcs = [1, 5, 20, 100]
        else:                                   # S1: b77_20s1 (200/class pool_big) and clinc (80/class)
            if ds == "b77_20s1":
                intents = meta["classes"]
                pools = public.example_pool(per_class=200, seed=0, intents=intents)
                items = public.banking77(300, 0, "dev", intents); classes = intents
                pcs = [1, 5, 20, 100, 200]
            else:
                classes, pools = public.clinc_pool(per_class=80, seed=0)
                items = public.clinc150(300, 0, "dev")
                pcs = [1, 5, 20, 80]
        assert [i.id for i in items] == meta["item_ids"], f"item order differs for {ds}"
        assert list(classes) == meta["classes"][:len(classes)], f"class order differs for {ds}"
        q_texts = [i.request.state for i in items]
        out[ds] = {}
        for P in pcs:
            labels, texts = [], []
            for o in classes:
                for t in pools[o][:P]:
                    labels.append(o); texts.append(t)
            if len(set(labels)) < 2:
                continue
            fam = lr_family(meta["classes"], labels, texts, q_texts)
            out[ds][P] = fam
            y = idx_gold(meta)
            msg = " ".join(f"{k} {(v.argmax(1) == y).mean():.3f}" for k, v in fam.items())
            print(f"{ds:<9} P={P:<4} n_pool={len(texts):<5} {msg}", flush=True)
    old = pickle.load(open(LR_PKL, "rb")) if (only and LR_PKL.exists()) else {}
    old.update(out)
    pickle.dump(old, open(LR_PKL, "wb"), protocol=4)
    print("wrote", LR_PKL.relative_to(ROOT))


def load_lr() -> dict:
    return pickle.load(open(LR_PKL, "rb"))


# <<END-OF-BASELINES>>

# ================================================================================================ N94 conformal prediction
JITTER = 1e-3        # probabilities sit on a 0.01 grid (0.005 after averaging two paraphrases): tie-break scores with U(0, 1e-3)
ALPHAS = (0.05, 0.10)
DELTA = 0.10         # failure probability of the selective-risk guarantee


def _score_matrix(p: np.ndarray, method: str, rng: np.random.Generator) -> np.ndarray:
    """Non-conformity score of EVERY label for every item.  lac: 1 - p_y (+ jitter).  aps: randomised adaptive score
    (cumulative mass of strictly more likely labels + U * p_y)."""
    n, K = p.shape
    if method == "lac":
        return 1.0 - p + JITTER * rng.random((n, K))
    order = np.argsort(-p - 1e-9 * rng.random((n, K)), axis=1)         # random tie-break among equal probabilities
    ps = np.take_along_axis(p, order, 1)
    cum = np.cumsum(ps, 1)
    u = rng.random((n, 1))
    sc_sorted = cum - ps + u * ps
    S = np.empty_like(sc_sorted)
    np.put_along_axis(S, order, sc_sorted, 1)
    return S


def _kth_quantile(s: np.ndarray, alpha: float) -> float:
    nc = len(s)
    k = math.ceil((nc + 1) * (1 - alpha))
    return np.inf if k > nc else float(np.sort(s)[k - 1])


_UCB: dict = {}


def _ucb_table(nmax: int, delta: float) -> np.ndarray:
    """T[n, k] = one-sided Clopper-Pearson upper bound (confidence 1-delta) for k errors among n accepted; computed once."""
    key = (delta, nmax)
    if key not in _UCB:
        from scipy.stats import beta
        n = np.arange(nmax + 1)[:, None].astype(float); k = np.arange(nmax + 1)[None, :].astype(float)
        with np.errstate(all="ignore"):
            T = beta.ppf(1 - delta, k + 1, np.maximum(n - k, 1e-9))
        T = np.where(k >= n, 1.0, T)
        _UCB[key] = np.nan_to_num(T, nan=1.0)
    return _UCB[key]


def _beta_ucb(k: np.ndarray, n: np.ndarray, delta: float) -> np.ndarray:
    T = _ucb_table(700, delta)
    return T[np.asarray(n, int), np.asarray(k, int)]


_RCP_GRID = np.r_[1.0, 0.995, np.arange(0.99, -0.001, -0.01)]       # candidate confidence thresholds, strictest first


def rcp_threshold(conf: np.ndarray, err: np.ndarray, alpha: float, delta: float = DELTA) -> float:
    """Selective risk control (fixed-sequence testing over a fixed grid of confidence thresholds, Clopper-Pearson bound): the loosest
    threshold lam such that the upper confidence bound on the error among ACCEPTED items (conf >= lam) is <= alpha for it and for every
    stricter grid value that has enough accepted items for the bound to be able to reach alpha.  The grid is fixed in advance (a data-dependent grid of unique confidences
    would start with one or two accepted items and fail at once)."""
    order = np.argsort(-conf, kind="stable")
    c, e = conf[order], err[order]
    ce = np.cumsum(e)
    # number accepted at each lam = count of conf >= lam
    n_acc = np.searchsorted(-c, -_RCP_GRID - 1e-12, side="right")
    best = np.inf
    for lam, n in zip(_RCP_GRID, n_acc):
        if n == 0:
            continue
        if _beta_ucb(np.array([0]), np.array([n]), delta)[0] > alpha:
            continue                              # too few accepted items for the bound to reach alpha even with zero errors: no test (decided from scores only)
        k = int(ce[n - 1])
        if _beta_ucb(np.array([k]), np.array([n]), delta)[0] <= alpha:
            best = lam
        else:
            break
    return best


def conformal_eval(p: np.ndarray, y: np.ndarray, nsplit: int = 200, seed: int = 0, binary_mondrian: bool = False) -> list[dict]:
    """Random 50/50 calibration/evaluation splits of the dev items.  Returns one record per (method, alpha)."""
    p = norm(np.nan_to_num(p))
    n, K = p.shape
    rng = np.random.default_rng(seed)
    acc: dict = {}
    pred_all = p.argmax(1)
    conf_all = p.max(1)
    err_all = (pred_all != y).astype(float)
    for sp in range(nsplit):
        perm = rng.permutation(n)
        cal, te = perm[: n // 2], perm[n // 2:]
        for method in ("lac", "aps"):
            S = _score_matrix(p, method, rng)
            for a in ALPHAS:
                q = _kth_quantile(S[cal, y[cal]], a)
                sets = S[te] <= q
                size = sets.sum(1)
                inset = sets[np.arange(len(te)), y[te]]
                single = size == 1
                rec = acc.setdefault((method, a), {k: [] for k in ("cov", "size", "single", "empty", "err_single", "cov_pos", "cov_neg", "flag_pos")})
                rec["cov"].append(inset.mean()); rec["size"].append(size.mean()); rec["single"].append(single.mean())
                rec["empty"].append((size == 0).mean())
                rec["err_single"].append(float((~inset[single]).mean()) if single.any() else np.nan)
                if binary_mondrian and K == 2 and method == "lac":
                    # class-conditional (Mondrian) LAC: a separate quantile per true class -> per-class coverage guarantee
                    qs = []
                    for c in range(2):
                        sc = S[cal][y[cal] == c][:, c]
                        qs.append(_kth_quantile(sc, a) if len(sc) else np.inf)
                    sets_m = S[te] <= np.array(qs)[None, :]
                    sz = sets_m.sum(1); inm = sets_m[np.arange(len(te)), y[te]]
                    r2 = acc.setdefault(("mondrian_lac", a), {k: [] for k in ("cov", "size", "single", "empty", "err_single", "cov_pos", "cov_neg", "flag_pos")})
                    r2["cov"].append(inm.mean()); r2["size"].append(sz.mean()); r2["single"].append((sz == 1).mean())
                    r2["empty"].append((sz == 0).mean())
                    r2["err_single"].append(float((~inm[sz == 1]).mean()) if (sz == 1).any() else np.nan)
                    pos = y[te] == 0           # class index 0 = first option (toxic / spam in these builders)
                    r2["cov_pos"].append(inm[pos].mean() if pos.any() else np.nan)
                    r2["cov_neg"].append(inm[~pos].mean() if (~pos).any() else np.nan)
                    r2["flag_pos"].append(sets_m[:, 0].mean())             # share of items whose set contains the positive class
        for a in ALPHAS:                                                   # selective risk control
            thr = rcp_threshold(conf_all[cal], err_all[cal], a)
            accm = conf_all[te] >= thr
            rec = acc.setdefault(("rcp", a), {k: [] for k in ("accept", "err_acc", "viol")})
            rec["accept"].append(accm.mean())
            e = err_all[te][accm].mean() if accm.any() else np.nan
            rec["err_acc"].append(e)
            rec["viol"].append(float(e > a) if accm.any() else 0.0)
    out = []
    for (method, a), rec in acc.items():
        r = {"method": method, "alpha": a, "n_splits": nsplit, "n": n, "acc_argmax": float(1 - err_all.mean())}
        for k, v in rec.items():
            v = np.array(v, float)
            if np.isnan(v).all():
                continue
            r[k] = float(np.nanmean(v))
        if method in ("lac", "aps", "mondrian_lac"):
            r["cov_p05"] = float(np.quantile(rec["cov"], 0.05)); r["cov_p95"] = float(np.quantile(rec["cov"], 0.95))
            r["frac_splits_cov_ge_target"] = float(np.mean(np.array(rec["cov"]) >= 1 - a))
        if method == "rcp":
            r["viol"] = float(np.mean(rec["viol"]))
        out.append(r)
    # oracle accept rate (labels of the evaluation items used to choose the threshold; no guarantee): largest coverage with err <= alpha
    order = np.argsort(-conf_all, kind="stable")
    ce = np.cumsum(err_all[order]) / np.arange(1, n + 1)
    c_sorted = conf_all[order]
    for a in ALPHAS:
        ends = np.r_[c_sorted[:-1] > c_sorted[1:], True]
        okk = np.where(ends & (ce <= a))[0]
        out.append({"method": "oracle_selective", "alpha": a, "n": n, "accept": float((okk[-1] + 1) / n) if len(okk) else 0.0,
                    "err_acc": float(ce[okk[-1]]) if len(okk) else np.nan, "acc_argmax": float(1 - err_all.mean())})
    return out


def lever_family(arm: str) -> str:
    if arm == "bare":
        return "bare"
    if arm.startswith("LR:"):
        return "supervised"
    if "_wr" in arm:
        return "kNN, wrong-label pool"
    if "gk20_P" in arm:
        return "kNN (gk20)"
    if arm.startswith(("rg20", "F_rg20", "C_rg20")):
        return "random-20"
    if arm.startswith(("fx", "P5_k")):
        return "fixed examples"
    if arm.startswith("R8_B_add_priors"):
        return "priors in prompt"
    if arm.startswith("R8_A_") or arm in ("P1", "P2_obj"):
        return "descriptions"
    if arm.startswith("R8_B_") or arm.startswith("R7E_"):
        return "instruction text"
    return "other"


def conformal_arm_ok(arm: str) -> bool:
    """Skip the many single-component ablation arms; keep every lever of the paper's story."""
    if arm.startswith("R8_"):
        return arm in ("R8_A_all_str", "R8_A_add_what", "R8_B_add_priors", "R8_B_all", "R8_B_add_role")
    if arm.startswith(("R7N_", "R7E_")):
        return arm.endswith(("persona", "pad60"))
    return True


def all_conformal_inputs(S: dict, LR: dict | None):
    """Yield (dataset, arm_label, source, P_int_or_None, p [n,K], y [n])."""
    for ds, meta in S["meta"].items():
        if ds.startswith("_") or ds == "clinc_oos":
            continue
        y = idx_gold(meta)
        for arm, a in S["arms"][ds].items():
            if "__ctl" in arm or not conformal_arm_ok(arm):
                continue
            ok = usable(a["P"])
            if ok.sum() < 50:
                continue
            yield ds, arm, "jev", pool_of_arm(arm), avg_probs(a["P"]), y, ok
        if LR and ds in LR:
            for P, fam in LR[ds].items():
                for k in ("lr_dense_cal", "lr_dense", "lr_tfidf"):
                    if k in fam:
                        if k == "lr_dense" and "lr_dense_cal" in fam:
                            continue
                        yield ds, f"LR:{'dense' if k.startswith('lr_dense') else 'tfidf'}@P{P}", k, int(P), fam[k], y, np.ones(len(y), bool)


def cmd_conformal(args):
    S = load_store()
    LR = load_lr() if LR_PKL.exists() else None
    if LR is None:
        print("WARNING: no local baselines yet (run `baselines`); LR rows will be missing")
    rows = []
    t0 = time.time()
    for ds, arm, src, P, p, y, ok in all_conformal_inputs(S, LR):
        binary = S["meta"][ds]["n_opts"] == 2
        res = conformal_eval(p[ok], y[ok], nsplit=args.splits, seed=1, binary_mondrian=binary)
        for r in res:
            r.update({"dataset": ds, "arm": arm, "family": lever_family(arm), "source": src, "pool_per_class": P,
                      "n_opts": S["meta"][ds]["n_opts"]})
            rows.append(r)
        if len(rows) % 200 < len(res):
            print(f"  {ds:<9} {arm:<26} ({time.time() - t0:.0f}s)", flush=True)
    write_csv(RES / "r8_value_conformal.csv", rows)
    # prevalence of the guarantee: how often do splits meet coverage? (printed headline)
    print_conformal_headline(rows)


def print_conformal_headline(rows):
    import collections
    sel = [r for r in rows if r["method"] in ("lac", "rcp") and r["alpha"] == 0.05 and r["arm"] in ("bare", "gk20_P100", "gk20_P20")]
    for r in sel:
        key = "single" if r["method"] == "lac" else "accept"
        print(f"{r['dataset']:<9} {r['arm']:<10} {r['method']:<4} a=.05 automation {r[key]:.3f}")

# <<END-OF-CONFORMAL>>

# ================================================================================================ N95 stacking
def log_feat(p: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(p, EPS))


def fit_cl(F: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Conditional-logit stacker with weights shared across classes: P(k) ~ softmax_k(sum_s w_s * F[:, k, s]).
    F [n, K, m] = log-probabilities of m sources; m weights only, so 300-1200 dev items suffice."""
    from scipy.optimize import minimize
    n, K, m = F.shape

    def f(w):
        z = F @ w
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        nll = (lse - z[np.arange(n), y]).mean() + l2 * (w @ w)
        pr = np.exp(z - lse[:, None])
        g = (np.einsum("nk,nkm->nm", pr, F) - F[np.arange(n), y]).mean(0) + 2 * l2 * w
        return nll, g
    r = minimize(f, np.full(m, 1.0 / m), jac=True, method="L-BFGS-B")
    return r.x


def apply_cl(F: np.ndarray, w: np.ndarray) -> np.ndarray:
    return softmax(F @ w)


def oof_predict(n: int, y: np.ndarray, fit_predict, folds: int = 5, repeats: int = 3, seed: int = 0) -> np.ndarray:
    """Cross-fitted probabilities: every item is predicted by a model that never saw it; averaged over `repeats` fold assignments."""
    acc = None
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        perm = rng.permutation(n)
        out = None
        for f in range(folds):
            te = perm[f::folds]
            tr = np.setdiff1d(perm, te)
            pr = fit_predict(tr, te)
            if out is None:
                out = np.zeros((n, pr.shape[1]))
            out[te] = pr
        acc = out if acc is None else acc + out
    return acc / repeats


def stack_methods(J: np.ndarray, B: np.ndarray, L: np.ndarray, T: np.ndarray, y: np.ndarray, K: int) -> dict:
    """All combiners for one (dataset, pool size). J = Jev kNN-20, B = Jev bare, L = dense LR, T = TF-IDF LR (all [n, K])."""
    n = len(y)
    out: dict = {"jev_gk20": J, "jev_bare": B, "lr_dense": L, "lr_tfidf": T}
    for tag, X in (("dense", L), ("tfidf", T)):
        out[f"avg_{tag}"] = norm(0.5 * J + 0.5 * X)
        out[f"geo_{tag}"] = softmax(0.5 * log_feat(J) + 0.5 * log_feat(X))
        out[f"switch_{tag}"] = np.where((J.max(1) >= X.max(1))[:, None], J, X)         # trust whichever is more confident
        # confidence switch with a tuned threshold: use Jev when its max-prob >= tau, else the LR
        def fp(tr, te, X=X):
            cj = J.max(1)
            best, bt = -1, 1.0
            for t in np.unique(np.r_[np.quantile(cj[tr], np.linspace(0, 1, 21)), 1.01]):
                pred = np.where(cj[tr] >= t, J[tr].argmax(1), X[tr].argmax(1))
                a = (pred == y[tr]).mean()
                if a > best + 1e-12:
                    best, bt = a, t
            return np.where((cj[te] >= bt)[:, None], J[te], X[te])
        out[f"switchtau_{tag}"] = oof_predict(n, y, fp, repeats=3)
        F = np.stack([log_feat(J), log_feat(X)], 2)
        out[f"stack_{tag}"] = oof_predict(n, y, lambda tr, te: apply_cl(F[te], fit_cl(F[tr], y[tr])))
        F3 = np.stack([log_feat(J), log_feat(X), log_feat(B)], 2)
        out[f"stack_{tag}_bare"] = oof_predict(n, y, lambda tr, te: apply_cl(F3[te], fit_cl(F3[tr], y[tr])))
    F4 = np.stack([log_feat(J), log_feat(L), log_feat(T)], 2)
    out["stack_both"] = oof_predict(n, y, lambda tr, te: apply_cl(F4[te], fit_cl(F4[tr], y[tr])))
    out["avg_both"] = norm((J + L + T) / 3)
    if K <= 30:                                           # full multinomial LR on [log p_jev, log p_lr]: only sensible for few classes
        from sklearn.linear_model import LogisticRegression
        Z = np.concatenate([log_feat(J), log_feat(L)], 1)

        def fp_m(tr, te):
            cl = LogisticRegression(C=0.3, max_iter=2000).fit(Z[tr], y[tr])
            pr = np.zeros((len(te), K)); pr[:, cl.classes_] = cl.predict_proba(Z[te])
            return pr
        out["mlr_dense"] = oof_predict(n, y, fp_m, repeats=2)
    return {k: norm(np.asarray(v, float)) for k, v in out.items()}


STACK_POOLS = {"b77_20s1": [200], "clinc": [80]}


def stack_cells(S: dict, LR: dict):
    """(dataset, P, jev arm) for every cell where Jev's kNN arm and the local baselines share the same pool."""
    for ds, meta in S["meta"].items():
        if ds.startswith("_") or ds not in LR or ds == "clinc_oos":
            continue
        for arm in S["arms"][ds]:
            P = pool_of_arm(arm)
            if P is None and ds == "b77_20s1" and arm == "F_gk20":
                P = 200
            if P is None and ds == "clinc" and arm == "C_gk20":
                P = 80
            if P is None or "_wr" in arm or P not in LR[ds]:
                continue
            yield ds, P, arm


def cmd_stack(args):
    S = load_store(); LR = load_lr()
    rows, wrows = [], []
    t0 = time.time()
    for ds, P, arm in stack_cells(S, LR):
        meta = S["meta"][ds]; K = meta["n_opts"]; y = idx_gold(meta)
        Pj, Pb = S["arms"][ds][arm]["P"], S["arms"][ds]["bare"]["P"]
        ok = usable(Pj) & usable(Pb)
        J, B = norm(avg_probs(Pj)[ok]), norm(avg_probs(Pb)[ok])
        fam = LR[ds][P]
        L = norm(fam.get("lr_dense_cal", fam["lr_dense"]).astype(float)[ok]); T = norm(fam["lr_tfidf"].astype(float)[ok])
        yy = y[ok]
        meths = stack_methods(J, B, L, T, yy, K)
        best_comp = {tag: max(("jev_gk20", f"lr_{tag}"), key=lambda m: (meths[m].argmax(1) == yy).mean()) for tag in ("dense", "tfidf")}
        hit = {m: (p.argmax(1) == yy).astype(float) for m, p in meths.items()}
        for m, p in meths.items():
            r = {"dataset": ds, "pool_per_class": P, "jev_arm": arm, "method": m, "n": len(yy), "n_opts": K}
            r.update(metrics_basic(p, yy))
            for rr in conformal_eval(p, yy, nsplit=args.splits // 2, seed=3):
                if rr["method"] == "lac":
                    r[f"auto_lac_a{int(rr['alpha'] * 100):02d}"] = rr["single"]; r[f"size_lac_a{int(rr['alpha'] * 100):02d}"] = rr["size"]
                    r[f"cov_lac_a{int(rr['alpha'] * 100):02d}"] = rr["cov"]
                elif rr["method"] == "rcp":
                    r[f"auto_rcp_a{int(rr['alpha'] * 100):02d}"] = rr["accept"]; r[f"errauto_rcp_a{int(rr['alpha'] * 100):02d}"] = rr.get("err_acc", float("nan"))
            tag = "tfidf" if m.endswith("tfidf") or "_tfidf" in m else "dense"
            if m not in ("jev_gk20", "jev_bare", "lr_dense", "lr_tfidf") and "both" not in m:
                bc = best_comp[tag]
                d = hit[m] - hit[bc]
                mean, lo, hi = boot_ci(d, B=2000, seed=7)
                r.update({"best_component": bc, "d_acc_vs_best_pts": 100 * mean, "ci90_lo_pts": 100 * lo, "ci90_hi_pts": 100 * hi,
                          "verdict": "win" if lo > 0 else ("loss" if hi < 0 else "tie")})
            elif "both" in m:
                bc = max(("jev_gk20", "lr_dense", "lr_tfidf"), key=lambda mm: hit[mm].mean())
                mean, lo, hi = boot_ci(hit[m] - hit[bc], B=2000, seed=7)
                r.update({"best_component": bc, "d_acc_vs_best_pts": 100 * mean, "ci90_lo_pts": 100 * lo, "ci90_hi_pts": 100 * hi,
                          "verdict": "win" if lo > 0 else ("loss" if hi < 0 else "tie")})
            rows.append(r)
        F = np.stack([log_feat(J), log_feat(L)], 2)
        w = fit_cl(F, yy)
        wrows.append({"dataset": ds, "pool_per_class": P, "w_jev": w[0], "w_lr_dense": w[1], "sum": w.sum()})
        F3 = np.stack([log_feat(J), log_feat(L), log_feat(B)], 2)
        w3 = fit_cl(F3, yy)
        wrows[-1].update({"w3_jev": w3[0], "w3_lr_dense": w3[1], "w3_jev_bare": w3[2]})
        print(f"{ds:<9} P={P:<4} jev {hit['jev_gk20'].mean():.3f} lrD {hit['lr_dense'].mean():.3f} lrT {hit['lr_tfidf'].mean():.3f} | "
              f"avg {hit['avg_dense'].mean():.3f} geo {hit['geo_dense'].mean():.3f} stack {hit['stack_dense'].mean():.3f} "
              f"| w=({w[0]:.2f},{w[1]:.2f}) ({time.time() - t0:.0f}s)", flush=True)
    write_csv(RES / "r8_value_stack.csv", rows)
    write_csv(RES / "r8_value_stack_weights.csv", wrows)
    reproduce_920(S, LR)


def reproduce_920(S: dict, LR: dict):
    """The paper's '92.0%' row: average of Jev(global kNN, m=40) and the TF-IDF logistic regression on Banking77-20.  It had no
    CSV.  Re-derived here from the cache, with the original single-paraphrase setup and with both paraphrases, plus the dense LR."""
    from jev_prompt_lab.datasets import public
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    ds = "b77_20s1"
    if ds not in S["meta"] or "F_gk40" not in S["arms"][ds]:
        print("no F_gk40 arm for the 92.0 reproduction"); return
    meta = S["meta"][ds]; intents = meta["classes"]
    pool = public.example_pool(per_class=200, seed=0, intents=intents)
    texts = [t for c in intents for t in pool[c]]; yp = np.array([i for i, c in enumerate(intents) for _ in pool[c]])
    items = public.banking77(300, 0, "dev", intents)
    assert [i.id for i in items] == meta["item_ids"]
    q = [i.request.state for i in items]
    tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)       # = techniques._round2_ctx (fitted on the pool only)
    X, Xq = tf.transform(texts), tf.transform(q)
    y = idx_gold(meta)
    lrs = {"tfidf_C100": LogisticRegression(C=100, max_iter=2000).fit(X, yp).predict_proba(Xq),
           "tfidf_C10": LogisticRegression(C=10, max_iter=2000).fit(X, yp).predict_proba(Xq)}
    E, Eq = embed(texts), embed(q)
    lrs["dense_C10"] = LogisticRegression(C=10, max_iter=3000).fit(E, yp).predict_proba(Eq)
    lrs["dense_C100"] = LogisticRegression(C=100, max_iter=3000).fit(E, yp).predict_proba(Eq)
    rows = []
    for jarm in ("F_gk40", "F_gk20"):
        Pj = S["arms"][ds][jarm]["P"]; Pb = S["arms"][ds]["bare"]["P"]
        for scope in ("para0", "avg_both_paras", "per_para_mean"):
            for lrname, L in lrs.items():
                def probs(P):
                    return norm(np.nan_to_num(P[:, 0])) if scope == "para0" else norm(np.nan_to_num(avg_probs(P)))
                if scope == "per_para_mean":
                    accs = {}
                    for nm, wgt in (("jev", 1.0), ("lr", 0.0), ("avg", 0.5)):
                        a = []
                        for para in range(Pj.shape[1]):
                            pj = norm(np.nan_to_num(Pj[:, para]))
                            a.append(((wgt * pj + (1 - wgt) * L).argmax(1) == y).mean())
                        accs[nm] = float(np.mean(a))
                    pj_hit = None
                    rows.append({"jev_arm": jarm, "scope": scope, "lr": lrname, "acc_jev": accs["jev"], "acc_lr": accs["lr"], "acc_avg": accs["avg"]})
                    continue
                pj = probs(Pj)
                avg = norm(0.5 * pj + 0.5 * L)
                a7 = norm(0.7 * pj + 0.3 * L)
                hj, hl, ha = (pj.argmax(1) == y), (L.argmax(1) == y), (avg.argmax(1) == y)
                rows.append({"jev_arm": jarm, "scope": scope, "lr": lrname, "n": len(y), "acc_jev": hj.mean(), "acc_lr": hl.mean(),
                             "acc_avg_w50": ha.mean(), "acc_avg_w70": (a7.argmax(1) == y).mean(),
                             "brier_jev": brier(pj, y).mean(), "brier_lr": brier(L, y).mean(), "brier_avg": brier(avg, y).mean(),
                             "both_correct": int((hj & hl).sum()), "only_jev": int((hj & ~hl).sum()), "only_lr": int((~hj & hl).sum()),
                             "neither": int((~hj & ~hl).sum()), "d_avg_vs_best_pts": 100 * (ha.mean() - max(hj.mean(), hl.mean()))})
    write_csv(RES / "r8_value_920.csv", rows)
    for r in rows:
        if r["jev_arm"] == "F_gk40" and r["lr"] in ("tfidf_C100", "dense_C10") and "acc_avg_w50" in r:
            print(f"  920 {r['scope']:<15} {r['lr']:<11} jev {r['acc_jev']:.3f} lr {r['acc_lr']:.3f} avg {r['acc_avg_w50']:.3f} "
                  f"only_jev {r['only_jev']} only_lr {r['only_lr']}")

# <<END-OF-STACK>>

# ================================================================================================ N96 out-of-scope control
NONE = "none of these"


def auroc_fast(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) with ties counted half (pos = in-scope, neg = out-of-scope)."""
    from scipy.stats import rankdata
    allv = np.r_[pos, neg]
    r = rankdata(allv)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def oos_features(S: dict) -> dict:
    """Per-item scores for the 450 CLINC+oos queries: retriever similarity (TF-IDF as Jev saw it, dense bge-small), a supervised
    dense LR max-prob (MSP baseline), and Jev max-prob / 1-p(none) for the four cached arms."""
    from jev_prompt_lab.datasets import public  # noqa: F401  (ensures dataset cache is warm)
    from jev_prompt_lab.stages import abstain as AB
    from jev_prompt_lab.stages.prodtransfer import NS
    from sklearn.linear_model import LogisticRegression
    d = AB.build()
    ns = NS(d)
    meta = S["meta"]["clinc_oos"]
    assert [i.id for i in ns.items] == meta["item_ids"]
    labels, texts, mat = ns.pool(100)
    q = [i.request.state for i in ns.items]
    Xq = ns.tf.transform(q)
    f: dict = {}
    sim_tf = (Xq @ mat.T).toarray()
    f["maxcos_tfidf"] = sim_tf.max(1)
    f["top5cos_tfidf"] = np.sort(sim_tf, 1)[:, -5:].mean(1)
    E, Eq = embed(texts), embed(q)
    sim = Eq @ E.T
    f["maxcos_dense"] = sim.max(1)
    f["top5cos_dense"] = np.sort(sim, 1)[:, -5:].mean(1)
    ci = {c: i for i, c in enumerate(meta["classes"])}
    yp = np.array([ci[l] for l in labels])
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(E, yp)
    f["lr_dense_maxprob"] = clf.predict_proba(Eq).max(1)
    f["dense_knn_vote_conf"] = None
    nonidx = meta["classes"].index(NONE) if NONE in meta["classes"] else None
    for arm, a in S["arms"]["clinc_oos"].items():
        p = avg_probs(a["P"])
        real = np.delete(p, nonidx, axis=1) if nonidx is not None else p
        f[f"{arm}:maxprob"] = real.max(1)
        if arm.endswith("_none"):
            pn = np.nan_to_num(p[:, nonidx])
            f[f"{arm}:1-pnone"] = 1 - pn
            f[f"{arm}:abstain"] = (pn >= real.max(1)).astype(float)
        f[f"{arm}:_p"] = p
    f.pop("dense_knn_vote_conf")
    f["is_oos"] = np.array([g == "oos" for g in meta["gold"]])
    f["gold_idx"] = np.array([ci.get(g, -1) for g in meta["gold"]])
    f["nonidx"] = nonidx
    return f


def oof_logit(Xf: np.ndarray, yb: np.ndarray, repeats: int = 5, folds: int = 5, seed: int = 0) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n = len(yb)
    acc = np.zeros(n)
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        perm = rng.permutation(n)
        for fo in range(folds):
            te = perm[fo::folds]; tr = np.setdiff1d(perm, te)
            sc = StandardScaler().fit(Xf[tr])
            cl = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(sc.transform(Xf[tr]), yb[tr])
            acc[te] += cl.decision_function(sc.transform(Xf[te]))
    return acc / repeats


def cmd_oos(args):
    S = load_store()
    f = oos_features(S)
    oos = f["is_oos"]; ins = ~oos
    n_in, n_oos = int(ins.sum()), int(oos.sum())
    rng = np.random.default_rng(0)
    bi = rng.integers(0, n_in, size=(2000, n_in)); bo = rng.integers(0, n_oos, size=(2000, n_oos))

    def eval_score(name: str, s: np.ndarray, group: str, extra: dict | None = None):
        a = auroc_fast(s[ins], s[oos])
        s_in, s_oo = s[ins], s[oos]
        boots = np.array([auroc_fast(s_in[bi[b]], s_oo[bo[b]]) for b in range(300)])
        thr = np.quantile(s_in, 0.05)
        rej = float((s_oo < thr).mean())
        rej_b = np.array([(s_oo[bo[b]] < np.quantile(s_in[bi[b]], 0.05)).mean() for b in range(300)])
        r = {"group": group, "score": name, "auroc": a, "auroc_lo": float(np.quantile(boots, 0.05)), "auroc_hi": float(np.quantile(boots, 0.95)),
             "oos_rejected_at_95keep": rej, "rej_lo": float(np.quantile(rej_b, 0.05)), "rej_hi": float(np.quantile(rej_b, 0.95)),
             "one_minus_auroc": 1 - a}
        r.update(extra or {})
        return r

    rows = []
    # 1) single scores
    singles = [("retriever: max cosine (TF-IDF, as Jev saw it)", f["maxcos_tfidf"], "retriever"),
               ("retriever: max cosine (dense bge-small)", f["maxcos_dense"], "retriever"),
               ("retriever: mean top-5 cosine (TF-IDF)", f["top5cos_tfidf"], "retriever"),
               ("retriever: mean top-5 cosine (dense)", f["top5cos_dense"], "retriever"),
               ("supervised dense LR: max-prob (MSP)", f["lr_dense_maxprob"], "supervised")]
    for arm in ("bare", "gk20", "bare_none", "gk20_none"):
        singles.append((f"Jev {arm}: max-prob", f[f"{arm}:maxprob"], "jev"))
        if arm.endswith("_none"):
            singles.append((f"Jev {arm}: 1 - p(none)", f[f"{arm}:1-pnone"], "jev"))
    for nm, sc, g in singles:
        rows.append(eval_score(nm, sc, g))
    # 2) cross-fitted combinations
    yb = oos.astype(int)           # target: 1 = out-of-scope; the decision score is the negated logit so that "high = in-scope"
    ret = np.c_[f["maxcos_dense"], f["maxcos_tfidf"]]
    combos = {
        "retriever only (dense + TF-IDF cosines)": ret,
        "Jev gk20: max-prob": np.c_[f["gk20:maxprob"]],
        "Jev gk20+none: max-prob + (1 - p(none))": np.c_[f["gk20_none:maxprob"], f["gk20_none:1-pnone"]],
        "Jev bare+none: max-prob + (1 - p(none))": np.c_[f["bare_none:maxprob"], f["bare_none:1-pnone"]],
        "retriever + Jev gk20 max-prob": np.c_[ret, f["gk20:maxprob"]],
        "retriever + Jev gk20+none (both)": np.c_[ret, f["gk20_none:maxprob"], f["gk20_none:1-pnone"]],
        "retriever + Jev bare+none (no examples in the prompt)": np.c_[ret, f["bare_none:maxprob"], f["bare_none:1-pnone"]],
        "retriever + Jev bare max-prob": np.c_[ret, f["bare:maxprob"]],
        "everything (retriever, LR, four Jev arms)": np.c_[ret, f["lr_dense_maxprob"], f["bare:maxprob"], f["gk20:maxprob"], f["bare_none:maxprob"],
                                                              f["bare_none:1-pnone"], f["gk20_none:maxprob"], f["gk20_none:1-pnone"]],
    }
    for nm, Xf in combos.items():
        sc = -oof_logit(Xf, yb)
        rows.append(eval_score(nm, sc, "combination (cross-fitted LR)"))
    # 3) attribution to the retriever
    A = {r["score"]: r["auroc"] for r in rows}
    a_ret = A["retriever: max cosine (dense bge-small)"]; a_ret_tf = A["retriever: max cosine (TF-IDF, as Jev saw it)"]
    a_jev = A["Jev gk20_none: 1 - p(none)"]
    attr = []
    for label, a_r in (("dense max cosine", a_ret), ("TF-IDF max cosine", a_ret_tf), ("retriever combo (cross-fitted)", A["retriever only (dense + TF-IDF cosines)"])):
        for jl, a_j in (("Jev gk20_none: 1-p(none)", a_jev), ("Jev gk20: max-prob", A["Jev gk20: max-prob"]), ("Jev bare+none: 1-p(none)", A["Jev bare_none: 1 - p(none)"])):
            attr.append({"retriever_signal": label, "jev_signal": jl, "auroc_retriever": a_r, "auroc_jev": a_j,
                         "skill_share_retriever": (a_r - 0.5) / (a_j - 0.5),
                         "misordered_pairs_retriever": 1 - a_r, "misordered_pairs_jev": 1 - a_j,
                         "share_of_retriever_errors_removed_by_jev": 1 - (1 - a_j) / max(1 - a_r, 1e-9)})
    # 4) in-scope abstentions counted as errors
    acc_rows = []
    gi = f["gold_idx"]; nonidx = f["nonidx"]
    for arm in ("bare", "gk20", "bare_none", "gk20_none"):
        p = f[f"{arm}:_p"]
        pin = p[ins]; yin = gi[ins]
        real = np.delete(pin, nonidx, 1)               # none sits at the end, so gold indices are unchanged
        acc_excl = float((real.argmax(1) == yin).mean())
        acc_incl = float((np.nan_to_num(pin).argmax(1) == yin).mean())
        r = {"arm": arm, "n_in": int(ins.sum()), "in_scope_acc_excluding_none": acc_excl, "in_scope_acc_none_counts_as_error": acc_incl}
        if arm.endswith("_none"):
            ab = f[f"{arm}:abstain"]
            r["in_scope_false_abstain"] = float(ab[ins].mean()); r["oos_recall_argmax_none"] = float(ab[oos].mean())
            # a deployable operating point: abstain iff p(none) >= t, t chosen so that 5% of in-scope are abstained
            pn = 1 - f[f"{arm}:1-pnone"]
            t = np.quantile(pn[ins], 0.95)
            r["oos_recall_at_5pct_in_scope_abstain"] = float((pn[oos] >= t).mean())
        acc_rows.append(r)
    write_csv(RES / "r8_value_oos.csv", rows)
    write_csv(RES / "r8_value_oos_attribution.csv", attr)
    write_csv(RES / "r8_value_oos_accuracy.csv", acc_rows)
    for r in rows:
        print(f"{r['group'][:14]:<14} {r['score']:<58} AUROC {r['auroc']:.4f} [{r['auroc_lo']:.4f},{r['auroc_hi']:.4f}]  rej@95keep {r['oos_rejected_at_95keep']:.3f}")
    for r in attr[:3]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in acc_rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

# <<END-OF-OOS>>

# ================================================================================================ N97 value per token
def lever_label(arm: str) -> tuple[str, str]:
    """(family, label) of an arm for the value-per-token ranking.  Labels group the same lever across datasets."""
    import re
    m = re.fullmatch(r"gk20_P(\d+)", arm)
    if m:
        return "retrieved examples", f"kNN-20 retrieval, {m.group(1)}/class pool"
    m = re.search(r"_wr(\d+)$", arm)
    if m:
        return "retrieved examples (noisy pool)", f"kNN-20, 100/class pool with {m.group(1)}% wrong labels"
    m = re.fullmatch(r"N31_wrong(\d)", arm)
    if m:
        return "retrieved examples (noisy pool)", f"3 fixed examples/option, {m.group(1)} of 3 labels wrong"
    m = re.fullmatch(r"F_gk(\d+)", arm)
    if m:
        return "retrieved examples", f"kNN-{m.group(1)} retrieval, 200/class pool"
    m = re.fullmatch(r"C_gk(\d+)", arm)
    if m:
        return "retrieved examples", f"kNN-{m.group(1)} retrieval, 80/class pool"
    if arm == "N02_knn3":
        return "retrieved examples", "class-conditional kNN, k=3 per option"
    m = re.fullmatch(r"F_knn(\d+)(_nodup)?", arm)
    if m:
        return "retrieved examples", f"class-conditional kNN, k={m.group(1)} per option"
    if arm in ("rg20_P100", "F_rg20", "C_rg20"):
        return "random examples", "20 random examples"
    m = re.fullmatch(r"fx(\d+)", arm)
    if m:
        return "fixed examples", f"{m.group(1)} fixed example(s) per option"
    m = re.fullmatch(r"P5_k(\d+)", arm)
    if m:
        return "fixed examples", f"{m.group(1)} fixed example(s) per option"
    names = {"what": "definition (what)", "when": "when-to-select", "cues": "typical cues", "not_for": "not-for (negatives)",
             "all_str": "all four description fields", "all_obj": "all four fields as object"}
    m = re.fullmatch(r"R8_A_add_(\w+)", arm)
    if m:
        return "option descriptions", "descriptions: " + names[m.group(1)]
    m = re.fullmatch(r"R8_A_(all_str|all_obj)", arm)
    if m:
        return "option descriptions", "descriptions: " + names[m.group(1)]
    m = re.fullmatch(r"R8_B_add_(\w+)", arm)
    if m:
        k = m.group(1)
        return ("priors in prompt", "class priors stated in the prompt") if k == "priors" else \
            ("instruction text", {"role": "generic role ('expert classifier')", "domain": "domain sentence", "rules": "tie-break rule",
                                  "format": "format sentence"}[k])
    if arm == "R8_B_all":
        return "instruction text", "all five instruction components"
    m = re.fullmatch(r"R7E_(persona|caps|polite|statement)", arm)
    if m:
        return "instruction text", {"persona": "persona ('senior expert, 20 years')", "caps": "ALL-CAPS emphasis", "polite": "politeness",
                                    "statement": "statement-form instruction"}[m.group(1)]
    m = re.fullmatch(r"R7N_(pad\d+)", arm)
    if m:
        return "null control", f"random-word padding ({m.group(1)[3:]} words)"
    if arm == "P1":
        return "option descriptions", "descriptions: one-line definitions"
    if arm.startswith("R8_A_loo") or arm.startswith("R8_B_loo") or arm.startswith("R8_C"):
        return "ablation (not vs bare)", arm
    return "other", arm


def row_stats(Pt: np.ndarray, Pc: np.ndarray, tokt: np.ndarray, tokc: np.ndarray, y: np.ndarray, clips=(0.001, 0.005, 0.01)) -> dict:
    """Paired item-level gains of arm t over control c (per-row log-probs and hits averaged over paraphrases, then items)."""
    ok = usable(Pt) & usable(Pc) & (y >= 0)
    Pt, Pc, y = np.nan_to_num(Pt[ok]), np.nan_to_num(Pc[ok]), y[ok]
    n, npar, K = Pt.shape
    gi = np.broadcast_to(y[:, None, None], (n, npar, 1))
    pgt = np.take_along_axis(Pt, gi, 2)[:, :, 0]
    pgc = np.take_along_axis(Pc, gi, 2)[:, :, 0]
    out = {"n": int(n)}
    items = {}
    for c in clips:
        d = (np.log(np.maximum(pgt, c)) - np.log(np.maximum(pgc, c))).mean(1)
        items[c] = d
        out[f"d_logp_{c:g}"] = float(d.mean())
    ht = (Pt.argmax(2) == y[:, None]).mean(1); hc = (Pc.argmax(2) == y[:, None]).mean(1)
    out["acc_c"], out["acc_t"], out["d_acc"] = float(hc.mean()), float(ht.mean()), float((ht - hc).mean())
    pt_, pc_ = norm(avg_probs(Pt)), norm(avg_probs(Pc))
    out["d_macro_f1"] = macro_f1_idx(pt_.argmax(1), y) - macro_f1_idx(pc_.argmax(1), y)
    out["d_brier"] = float((brier(pt_, y) - brier(pc_, y)).mean())
    rng = np.random.default_rng(0)
    bi = rng.integers(0, n, size=(1000, n))
    out["d_logp_0.01_lo"], out["d_logp_0.01_hi"] = (float(v) for v in np.quantile(items[0.01][bi].mean(1), [0.05, 0.95]))
    dd = ht - hc
    out["d_acc_lo"], out["d_acc_hi"] = (float(v) for v in np.quantile(dd[bi].mean(1), [0.05, 0.95]))
    tt, tc = np.nanmean(tokt[ok]), np.nanmean(tokc[ok])
    out["tok_c"], out["tok_t"], out["d_tok"] = float(tc), float(tt), float(tt - tc)
    return out


def cmd_value(args):
    S = load_store()
    rows = []
    for ds, meta in S["meta"].items():
        if ds.startswith("_") or ds == "clinc_oos":
            continue
        y = idx_gold(meta)
        base = S["arms"][ds]["bare"]
        for arm, a in S["arms"][ds].items():
            if arm == "bare" or "__ctl" in arm:
                continue
            fam, lab = lever_label(arm)
            st = row_stats(a["P"], base["P"], a["tok"], base["tok"], y)
            dt = st["d_tok"]
            r = {"dataset": ds, "arm": arm, "family": fam, "lever": lab, "n_opts": meta["n_opts"], **st}
            r["cost_per_M_decisions_usd"] = st["tok_t"] * PRICE_PER_TOKEN * 1e6
            r["added_cost_per_M_decisions_usd"] = dt * PRICE_PER_TOKEN * 1e6
            if dt >= 25:                                           # below ~25 added tokens a per-kilotoken ratio is noise / noise
                for key, nm in (("d_logp_0.01", "nats01"), ("d_logp_0.001", "nats001"), ("d_logp_0.005", "nats005")):
                    r[f"{nm}_per_ktok"] = st[key] / (dt / 1000)
                    r[f"{nm}_per_usd"] = st[key] / (dt * PRICE_PER_TOKEN)
                r["acc_pts_per_ktok"] = 100 * st["d_acc"] / (dt / 1000)
                r["f1_pts_per_ktok"] = 100 * st["d_macro_f1"] / (dt / 1000)
                r["extra_correct_per_usd"] = st["d_acc"] / (dt * PRICE_PER_TOKEN)
                r["extra_correct_f1eq_per_usd"] = st["d_macro_f1"] / (dt * PRICE_PER_TOKEN)
            r["ratio_valid"] = dt >= 25
            rows.append(r)
    write_csv(RES / "r8_value_value_per_token.csv", rows)
    summ = summarize_levers(rows)
    write_csv(RES / "r8_value_value_by_lever.csv", summ)
    plot_value(rows, summ)
    for s in summ[:25]:
        print(f"{s['lever']:<46} n_ds={s['n_datasets']:<2} dtok {s['mean_d_tok']:7.0f}  nats(.01)/ktok {s['pooled_nats01_per_ktok']:+7.3f}  "
              f"acc pts/ktok {s['pooled_acc_pts_per_ktok']:+6.2f}  F1 pts/ktok {s['pooled_f1_pts_per_ktok']:+6.2f}")


def summarize_levers(rows: list[dict]) -> list[dict]:
    """Pooled value per kilotoken for each lever label: sum of gains over datasets / sum of added kilotokens (so that datasets
    with few added tokens cannot dominate), with a dataset-level bootstrap interval."""
    by: dict = {}
    for r in rows:
        if r["family"] in ("ablation (not vs bare)",):
            continue
        by.setdefault((r["family"], r["lever"]), []).append(r)
    out = []
    rng = np.random.default_rng(0)
    for (fam, lab), rs in by.items():
        dtok = np.array([r["d_tok"] for r in rs])
        def pooled(key):
            g = np.array([r[key] for r in rs])
            return g, float(g.sum() / (dtok.sum() / 1000)) if dtok.sum() > 0 else float("nan")
        g1, v1 = pooled("d_logp_0.01"); g2, v2 = pooled("d_logp_0.001"); g3, v3 = pooled("d_acc"); g4, v4 = pooled("d_macro_f1")
        g5, _ = pooled("d_logp_0.005")
        small = dtok.mean() < 25                       # below ~25 added tokens a per-kilotoken ratio is noise over noise
        if small:
            v1 = v2 = v3 = v4 = float("nan")
        boot = []
        if len(rs) >= 3 and dtok.sum() > 0:
            for _ in range(500):
                ii = rng.integers(0, len(rs), len(rs))
                if dtok[ii].sum() > 0:
                    boot.append(g1[ii].sum() / (dtok[ii].sum() / 1000))
        out.append({"family": fam, "lever": lab, "n_datasets": len(rs), "mean_d_tok": float(dtok.mean()),
                    "mean_d_logp_0.01": float(g1.mean()), "mean_d_logp_0.001": float(g2.mean()), "mean_d_acc_pts": 100 * float(g3.mean()),
                    "mean_d_f1_pts": 100 * float(g4.mean()),
                    "pooled_nats01_per_ktok": v1, "pooled_nats001_per_ktok": v2, "pooled_acc_pts_per_ktok": 100 * v3, "pooled_f1_pts_per_ktok": 100 * v4,
                    "nats01_per_ktok_lo": float(np.quantile(boot, 0.1)) if boot else float("nan"),
                    "nats01_per_ktok_hi": float(np.quantile(boot, 0.9)) if boot else float("nan"),
                    "extra_correct_per_usd": float(g3.sum() / (dtok.sum() * PRICE_PER_TOKEN)) if dtok.sum() > 0 else float("nan"),
                    "nats01_per_usd": float(g1.sum() / (dtok.sum() * PRICE_PER_TOKEN)) if dtok.sum() > 0 else float("nan"),
                    "cost_added_per_M_decisions_usd": float(dtok.mean() * PRICE_PER_TOKEN * 1e6),
                    "datasets": ",".join(r["dataset"] for r in rs)})
    out.sort(key=lambda r: -(r["pooled_nats01_per_ktok"] if r["pooled_nats01_per_ktok"] == r["pooled_nats01_per_ktok"] else -9e9))
    for r in out:
        if r["mean_d_tok"] < 25:
            for k in ("extra_correct_per_usd", "nats01_per_usd"):
                r[k] = float("nan")
    return out


FAMILY_COLORS = {"retrieved examples": OKABE["blue"], "retrieved examples (noisy pool)": OKABE["sky"], "random examples": OKABE["grey"],
                 "fixed examples": OKABE["green"], "option descriptions": OKABE["orange"], "priors in prompt": OKABE["verm"],
                 "instruction text": OKABE["purple"], "null control": "#bbbbbb", "other": "#999999"}


def plot_value(rows: list[dict], summ: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keep = [s for s in summ if s["lever"] and s["n_datasets"] >= 1 and s["mean_d_tok"] >= 25 and s["family"] != "other"]
    # keep the figure readable: the P sweep of kNN-20 on the production sets, one row per lever label, at most 26 rows
    keep.sort(key=lambda s: s["pooled_nats01_per_ktok"])
    keep = keep[-26:]
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.34 * len(keep) + 1.6), sharey=True)
    yy = np.arange(len(keep))
    for ax, key, xl, ttl in ((axes[0], "pooled_nats01_per_ktok", "extra log-probability of the gold option (nats, clip 0.01) per 1,000 added tokens",
                              "Confidence in the right answer"),
                             (axes[1], "pooled_acc_pts_per_ktok", "accuracy points per 1,000 added tokens", "Accuracy")):
        vals = [s[key] for s in keep]
        ax.barh(yy, vals, color=[FAMILY_COLORS.get(s["family"], "#999") for s in keep], alpha=0.85, height=0.7)
        for i, s in enumerate(keep):          # dataset dots
            rs = [r for r in rows if r["lever"] == s["lever"] and r["family"] == s["family"] and r.get("ratio_valid")]
            kk = "nats01_per_ktok" if key.startswith("pooled_nats") else "acc_pts_per_ktok"
            ax.scatter([r[kk] for r in rs], [i] * len(rs), s=9, color="black", alpha=0.55, zorder=3)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(xl, fontsize=9); ax.set_title(ttl, fontsize=11)
        ax.grid(axis="x", alpha=0.25)
        lo = min(min(vals), 0); hi = max(vals)
        ax.set_xlim(lo - 0.05 * (hi - lo), hi * 1.12 if hi > 0 else 1)
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([f"{s['lever']}  (+{s['mean_d_tok']:.0f} tok, {s['n_datasets']} ds)" for s in keep], fontsize=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for f, c in FAMILY_COLORS.items() if any(s["family"] == f for s in keep)]
    labels = [f for f in FAMILY_COLORS if any(s["family"] == f for s in keep)]
    axes[1].legend(handles, labels, loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Value per token: what the model is shown beats what it is told   (bars: pooled over datasets; dots: single datasets)", fontsize=12, y=0.985)
    fig.text(0.01, 0.005, r"Jev 1.13 at \$0.042 per million input tokens: 1,000 added tokens cost \$0.000042 per decision. Levers adding fewer than 25 tokens are omitted "
             "(ratio unstable). Grey bars: random-word padding, the noise floor of this ratio.", fontsize=7.5, color="#555")
    fig.subplots_adjust(left=0.30, right=0.99, top=0.94, bottom=0.07, wspace=0.05)
    fig.savefig(FIG / "fig11_value_per_token.png", dpi=170)
    plt.close(fig)
    # scatter: gain vs added tokens
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for fam, col in FAMILY_COLORS.items():
        rs = [r for r in rows if r["family"] == fam and r["d_tok"] > -50]
        if rs:
            ax.scatter([max(r["d_tok"], 1) for r in rs], [r["d_logp_0.01"] for r in rs], s=14, color=col, alpha=0.75, label=fam)
    ax.set_xscale("log"); ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("added input tokens per decision (log scale)"); ax.set_ylabel("change in mean log p(gold), clip 0.01 (nats)")
    ax.set_title("Every lever x dataset: gain against added tokens"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig11b_gain_vs_tokens.png", dpi=160); plt.close(fig)

# <<END-OF-VALUE>>

# ================================================================================================ N99 post-hoc class priors
A_GRID = (0.5, 1.0, 2.0)


def item_stats(P3: np.ndarray, y: np.ndarray) -> dict:
    """Per-item arrays (per-row quantities averaged over the paraphrases), the screen's definitions."""
    n, npar, K = P3.shape
    gi = np.broadcast_to(y[:, None, None], (n, npar, 1))
    pg = np.take_along_axis(P3, gi, 2)[:, :, 0]
    return {"lp005": np.log(np.maximum(pg, 0.005)).mean(1), "lp01": np.log(np.maximum(pg, 0.01)).mean(1),
            "lp001": np.log(np.maximum(pg, 0.001)).mean(1), "hit": (P3.argmax(2) == y[:, None]).mean(1),
            "brier": np.mean([brier(norm(P3[:, j]), y) for j in range(npar)], axis=0)}


def wmean(x: np.ndarray, w: np.ndarray | None) -> float:
    return float(x.mean()) if w is None else float((x * w).sum() / w.sum())


def agg_stats(P3: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> dict:
    st = item_stats(P3, y)
    pa = norm(avg_probs(P3))
    out = {"acc": wmean(st["hit"], w), "macro_f1": macro_f1_idx(pa.argmax(1), y, w), "brier": wmean(st["brier"], w),
           "logp005": wmean(st["lp005"], w), "logp01": wmean(st["lp01"], w), "logp001": wmean(st["lp001"], w)}
    if P3.shape[2] == 2:
        out.update(binary_stats(pa, y, w))
    return out


def binary_stats(pa: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> dict:
    """Class index 0 is the positive class (toxic / spam in the builders)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pos = y == 0
    pred = pa.argmax(1) == 0
    tp = w[pred & pos].sum(); fp = w[pred & ~pos].sum(); fn = w[~pred & pos].sum()
    score = pa[:, 0]
    order = np.argsort(-score, kind="stable")
    ws, ps = w[order], pos[order]
    ctp = np.cumsum(ws * ps); cn = np.cumsum(ws)
    ap = float((ctp / cn * ws * ps).sum() / max((ws * ps).sum(), 1e-12))
    return {"prec": float(tp / max(tp + fp, 1e-12)), "rec": float(tp / max(tp + fn, 1e-12)), "f1_pos": float(2 * tp / max(2 * tp + fp + fn, 1e-12)),
            "ap": ap, "flag_rate": float((w * pred).sum() / w.sum())}


def reweight(P3: np.ndarray, pi: np.ndarray, a: float) -> np.ndarray:
    pi = np.maximum(np.asarray(pi, float), 1e-6)
    wgt = pi ** a
    wgt = wgt[None, None, :] if wgt.ndim == 1 else wgt[:, None, :]
    q = P3 * wgt
    s = q.sum(2, keepdims=True)
    return np.where(s > 0, q / np.maximum(s, 1e-12), P3)


def prior_sources(S: dict, ds: str, y: np.ndarray) -> dict:
    meta = S["meta"][ds]; classes = meta["classes"]; K = len(classes); n = len(y)
    cap = meta.get("cap")
    dev_cnt = np.bincount(y[y >= 0], minlength=K).astype(float)
    src: dict = {}
    if cap:
        allv = np.array([cap["all"][c] for c in classes], float)
        rest = np.array([cap["rest"][c] for c in classes], float)
        capped = np.array([cap["capped"][c] for c in classes], float)
        src["natural_all (in-prompt arm's numbers, includes dev rows)"] = allv / allv.sum()
        src["pool_rest (all non-dev rows)"] = rest / rest.sum()
        src["pool_capped (the 100/class pool)"] = capped / capped.sum()
        rest_cnt = rest
    else:                                     # Enron: prevalence is a design parameter of the dev set, the pool is 50/50
        prev = float(ds[5:]) / 100
        src["nominal_prevalence"] = np.array([prev, 1 - prev])
        src["pool_capped (the 100/class pool)"] = np.array([0.5, 0.5])
        rest_cnt = None
    # leave-one-out count priors for the dev items (own label removed)
    loo = np.tile(dev_cnt, (n, 1)); loo[np.arange(n), y] -= 1
    src["dev_loo (dev rows only, own label removed)"] = (loo + 0.5) / (loo + 0.5).sum(1, keepdims=True)
    if rest_cnt is not None:
        pl = loo + rest_cnt[None, :]
        src["pool+dev_loo (non-dev rows + other dev rows)"] = (pl + 0.5) / (pl + 0.5).sum(1, keepdims=True)
    ref = [v for k, v in src.items() if k.startswith(("pool_rest", "nominal"))][0]
    src["uniform"] = np.full(K, 1.0 / K)
    rng = np.random.default_rng(0)
    src["shuffled (random permutation of pool_rest)"] = np.stack([ref[rng.permutation(K)] for _ in range(20)])      # [20, K]: averaged over 20 draws
    ranks = np.argsort(np.argsort(-ref))                 # rank 0 = most frequent class
    src["wrong (rank-reversed pool_rest)"] = np.sort(ref)[ranks]       # the most frequent class gets the smallest prior and vice versa
    return src


def em_prior(pa: np.ndarray, pi0: np.ndarray, w: np.ndarray | None = None, iters: int = 100) -> np.ndarray:
    """Saerens-Latinne-Decaestecker EM: estimate the deployment class prior from UNLABELLED posteriors, given the prior pi0 under
    which they are (assumed) calibrated."""
    w = np.ones(len(pa)) if w is None else w
    pi = pi0.copy()
    for _ in range(iters):
        q = pa * (pi / pi0)[None, :]
        q = q / q.sum(1, keepdims=True)
        new = (q * w[:, None]).sum(0) / w.sum()
        if np.abs(new - pi).max() < 1e-7:
            pi = new; break
        pi = new
    return np.maximum(pi, 1e-6)


def kl_rows(target: np.ndarray, model: np.ndarray) -> float:
    t = np.maximum(avg_probs(target), 0.005); m = np.maximum(avg_probs(model), 0.005)
    t = t / t.sum(1, keepdims=True); m = m / m.sum(1, keepdims=True)
    return float((t * (np.log(t) - np.log(m))).sum(1).mean())


PRIOR_DATASETS = ["tweetfin", "ledgar", "tickq", "cfpb", "b77_20", "b77s1", "b77s2", "b77s3", "b77s4", "b77s5", "b77full",
                  "enron05", "enron20", "toxicchat"]


def cmd_priors(args):
    S = load_store(); LR = load_lr() if LR_PKL.exists() else {}
    t1, t2, t3, t4 = [], [], [], []
    for ds in PRIOR_DATASETS:
        if ds not in S["meta"] or "bare" not in S["arms"][ds]:
            continue
        meta = S["meta"][ds]; y = idx_gold(meta); K = meta["n_opts"]
        arms = S["arms"][ds]
        ok = usable(arms["bare"]["P"])
        P0 = np.nan_to_num(arms["bare"]["P"][ok]); yy = y[ok]
        n = len(yy)
        src = {k: (v[ok] if v.ndim == 2 and v.shape[0] == len(y) else v) for k, v in prior_sources(S, ds, y).items()}
        base = agg_stats(P0, yy)
        base_items = item_stats(P0, yy)
        prompt_arm = "R8_B_add_priors" if "R8_B_add_priors" in arms else None
        Pp = np.nan_to_num(arms[prompt_arm]["P"][ok]) if prompt_arm else None
        rng = np.random.default_rng(1)
        bi = rng.integers(0, n, size=(1000, n))

        def row(label, a, P3, kind, src_name=None):
            st = agg_stats(P3, yy); it = item_stats(P3, yy)
            r = {"dataset": ds, "n_opts": K, "n": n, "method": label, "kind": kind, "source": src_name, "a": a, **{k: v for k, v in st.items()}}
            for key, nm in (("hit", "d_acc"), ("lp01", "d_logp01"), ("lp005", "d_logp005"), ("lp001", "d_logp001")):
                d = it[key] - base_items[key]
                r[nm] = float(d.mean())
                if nm in ("d_acc", "d_logp01"):
                    r[nm + "_lo"], r[nm + "_hi"] = (float(v) for v in np.quantile(d[bi].mean(1), [0.05, 0.95]))
            r["d_macro_f1"] = st["macro_f1"] - base["macro_f1"]; r["d_brier"] = st["brier"] - base["brier"]
            return r, it
        r0, _ = row("bare", None, P0, "baseline"); t1.append(r0)
        posthoc_items = {}
        for name, pi in src.items():
            for a in A_GRID:
                if pi.ndim == 2 and pi.shape[0] == 20:          # shuffled: average the metric over the 20 permutations
                    accs = [row("tmp", a, reweight(P0, pi[j], a), "tmp")[0] for j in range(20)]
                    r = dict(accs[0]); r.update({"method": f"posthoc a={a:g}", "kind": "posthoc", "source": name})
                    for k in accs[0]:
                        if isinstance(accs[0][k], float):
                            r[k] = float(np.mean([x[k] for x in accs]))
                    t1.append(r)
                    continue
                r, it = row(f"posthoc a={a:g}", a, reweight(P0, pi, a), "posthoc", name); t1.append(r)
                posthoc_items[(name, a)] = it
        # model-implied-prior correction: p' ~ p * pi / pbar  (label-free: pbar = mean bare probability over the dev items)
        pbar = norm(avg_probs(P0)).mean(0)
        ref_name = [k for k in src if k.startswith(("pool_rest", "nominal"))][0]
        for a in A_GRID:
            r, _ = row(f"posthoc a={a:g} / model-implied", a, reweight(P0, np.maximum(src[ref_name], 1e-6) / np.maximum(pbar, 1e-6), a), "posthoc", ref_name + " / mean bare prob"); t1.append(r)
        if prompt_arm:
            r, itp = row("in-prompt priors (R8_B_add_priors)", None, Pp, "in-prompt", "natural_all"); t1.append(r)
            # (1) how much of the in-prompt shift is a one-parameter prior correction of the bare vector?
            kl0 = kl_rows(Pp, P0)
            best = min(((kl_rows(Pp, reweight(P0, src[ref_name], a)), a) for a in np.arange(0.0, 3.01, 0.1)), key=lambda t: t[0])
            best_all = min(((kl_rows(Pp, reweight(P0, src[[k for k in src if k.startswith("natural_all")][0]], a)), a) for a in np.arange(0.0, 3.01, 0.1)), key=lambda t: t[0])
            # (2) paired comparison with the post-hoc correction a=1 from pool-only priors and from LOO priors
            d_acc = {}
            for nm in (ref_name, "pool+dev_loo (non-dev rows + other dev rows)", "dev_loo (dev rows only, own label removed)"):
                if (nm, 1.0) in posthoc_items:
                    for key, lab in (("hit", "d_acc"), ("lp01", "d_logp01")):
                        diff = itp[key] - posthoc_items[(nm, 1.0)][key]
                        lo, hi = np.quantile(diff[bi].mean(1), [0.05, 0.95])
                        d_acc[(nm, lab)] = (float(diff.mean()), float(lo), float(hi))
            # (3) post-hoc correction applied ON TOP of the in-prompt arm (double counting if the prompt already applied the prior)
            stacked = {}
            for a in (0.5, 1.0):
                r, _ = row(f"in-prompt + posthoc a={a:g}", a, reweight(Pp, src[ref_name], a), "in-prompt+posthoc", ref_name); t1.append(r); stacked[a] = r
            rec = {"dataset": ds, "kl_prompt_vs_bare": kl0, "a_hat_pool_rest": best[1], "kl_at_a_hat": best[0], "explained_fraction_pool_rest": 1 - best[0] / kl0,
                   "a_hat_natural_all": best_all[1], "explained_fraction_natural_all": 1 - best_all[0] / kl0,
                   "d_acc_prompt": float(itp["hit"].mean() - base_items["hit"].mean()),
                   "d_logp01_prompt": float(itp["lp01"].mean() - base_items["lp01"].mean()),
                   "d_acc_posthoc_a1_rest": posthoc_items[(ref_name, 1.0)]["hit"].mean() - base_items["hit"].mean(),
                   "d_logp01_posthoc_a1_rest": posthoc_items[(ref_name, 1.0)]["lp01"].mean() - base_items["lp01"].mean(),
                   "d_acc_prompt_plus_posthoc_a1": stacked[1.0]["d_acc"], "d_acc_prompt_plus_posthoc_a05": stacked[0.5]["d_acc"],
                   "d_logp01_prompt_plus_posthoc_a1": stacked[1.0]["d_logp01"],
                   }
            for (nm, lab), (m, lo, hi) in d_acc.items():
                short = "rest" if nm.startswith("pool_rest") else ("poolplusdev" if nm.startswith("pool+dev") else "devloo")
                rec[f"prompt_minus_posthoc_{short}_{lab}"] = m; rec[f"prompt_minus_posthoc_{short}_{lab}_lo"] = lo; rec[f"prompt_minus_posthoc_{short}_{lab}_hi"] = hi
            t2.append(rec)
        # ----- prevalence shift: re-weight the dev items to a different class mix and ask who survives
        dev_freq = np.bincount(yy, minlength=K) / n
        ref = src[ref_name]
        targets = {}
        if K == 2:
            for q in (0.02, 0.05, 0.10, 0.20, 0.50):
                targets[f"pos={q:.0%}"] = np.array([q, 1 - q])
        else:
            targets["uniform"] = np.full(K, 1.0 / K)
            targets["rank-reversed"] = np.sort(ref)[np.argsort(np.argsort(-ref))]
        for tname, q in targets.items():
            qv = np.where(dev_freq > 0, q, 0.0)
            qv = qv / qv.sum()
            w = qv[yy] / np.maximum(dev_freq[yy], 1e-12)
            pi_train = ref
            methods = {"bare": P0, "posthoc train prior (mismatched)": reweight(P0, pi_train, 1.0),
                       "posthoc deployment prior (oracle)": reweight(P0, np.maximum(qv, 1e-6), 1.0)}
            pa0 = norm(avg_probs(P0))
            pi_hat = em_prior(pa0, np.full(K, 1.0 / K), w)
            methods["posthoc EM-estimated prior"] = reweight(P0, pi_hat, 1.0)
            methods["posthoc deployment prior / model-implied"] = reweight(P0, np.maximum(qv, 1e-6) / np.maximum(pbar, 1e-6), 1.0)
            if prompt_arm:
                methods["in-prompt priors (train prior stated)"] = Pp
            for mname, P3 in methods.items():
                st = agg_stats(P3, yy, w)
                t3.append({"dataset": ds, "target": tname, "method": mname, "n_eff": float(w.sum() ** 2 / (w ** 2).sum()),
                           "est_pos_prior": float(pi_hat[0]) if K == 2 else None, "target_pos_prior": float(qv[0]) if K == 2 else None, **st})
        # ----- binary: prior-corrected supervised baselines (enriched pool, natural prevalence at deployment)
        if K == 2 and ds in LR:
            pi_dep = ref
            for P, fam in LR[ds].items():
                for key in ("lr_dense", "lr_tfidf"):
                    L = norm(fam[key].astype(float)[ok])
                    for corr in ("uncorrected", "prior-corrected (x pi_deploy / 0.5)"):
                        pc = L if corr == "uncorrected" else norm(L * (np.maximum(pi_dep, 1e-6) / 0.5)[None, :])
                        st = binary_stats(pc, yy); st.update(metrics_basic(pc, yy))
                        t4.append({"dataset": ds, "pool_per_class": P, "model": key, "variant": corr, **st})
                gk = f"gk20_P{P}"
                if gk in arms:
                    Pj = np.nan_to_num(arms[gk]["P"][ok])
                    for corr in ("uncorrected", "prior-corrected (x pi_deploy / pi_implied)"):
                        pjj = norm(avg_probs(Pj))
                        pc = pjj if corr == "uncorrected" else norm(pjj * (np.maximum(pi_dep, 1e-6) / np.maximum(norm(avg_probs(Pj)).mean(0), 1e-6))[None, :])
                        st = binary_stats(pc, yy); st.update(metrics_basic(pc, yy))
                        t4.append({"dataset": ds, "pool_per_class": P, "model": f"jev {gk}", "variant": corr, **st})
            for arm in ("bare", "R8_B_add_priors"):
                if arm in arms:
                    Pj = norm(avg_probs(np.nan_to_num(arms[arm]["P"][ok])))
                    for corr in ("uncorrected", "prior-corrected (x pi_deploy / pi_implied)"):
                        pc = Pj if corr == "uncorrected" else norm(Pj * (np.maximum(pi_dep, 1e-6) / np.maximum(Pj.mean(0), 1e-6))[None, :])
                        st = binary_stats(pc, yy); st.update(metrics_basic(pc, yy))
                        t4.append({"dataset": ds, "pool_per_class": 0, "model": f"jev {arm}", "variant": corr, **st})
        print(f"{ds:<9} bare acc {base['acc']:.3f}" + (f" | in-prompt d_acc {t2[-1]['d_acc_prompt'] * 100:+.2f} posthoc(a=1,rest) {t2[-1]['d_acc_posthoc_a1_rest'] * 100:+.2f} "
                                                       f"a_hat {t2[-1]['a_hat_pool_rest']:.1f} explained {t2[-1]['explained_fraction_pool_rest']:.2f}" if prompt_arm else ""), flush=True)
    write_csv(RES / "r8_value_priors.csv", t1)
    write_csv(RES / "r8_value_priors_vs_prompt.csv", t2)
    write_csv(RES / "r8_value_priors_shift.csv", t3)
    write_csv(RES / "r8_value_priors_lr_binary.csv", t4)
    plot_priors(t1, t2, t3)


def plot_priors(t1, t2, t3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds_list = [d for d in PRIOR_DATASETS if any(r["dataset"] == d for r in t1)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    series = [("posthoc a=1", "pool_rest", "post-hoc a=1, priors from non-dev rows", OKABE["blue"]),
              ("posthoc a=1", "shuffled", "post-hoc a=1, shuffled priors", OKABE["grey"]),
              ("posthoc a=1", "wrong", "post-hoc a=1, rank-reversed priors", OKABE["verm"]),
              ("in-prompt priors (R8_B_add_priors)", None, "priors stated in the prompt", OKABE["orange"])]
    x = np.arange(len(ds_list)); wd = 0.2
    for k, (m, srcp, lab, col) in enumerate(series):
        vals = []
        for d in ds_list:
            rs = [r for r in t1 if r["dataset"] == d and r["method"] == m and (srcp is None or (r["source"] or "").startswith(srcp or "") or (r["source"] or "").startswith("nominal") and srcp == "pool_rest")]
            vals.append(100 * rs[0]["d_acc"] if rs else np.nan)
        ax.bar(x + (k - 1.5) * wd, vals, wd, label=lab, color=col)
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(ds_list, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("accuracy change vs bare (points)"); ax.set_title("Class priors: stated in the prompt vs applied after the call", fontsize=10)
    ax.legend(fontsize=7, frameon=False); ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    for d, col in zip(("toxicchat", "enron05", "enron20"), (OKABE["blue"], OKABE["green"], OKABE["orange"])):
        for m, ls in (("bare", "-"), ("posthoc train prior (mismatched)", "--"), ("posthoc deployment prior (oracle)", ":")):
            rs = sorted([r for r in t3 if r["dataset"] == d and r["method"] == m], key=lambda r: r["target_pos_prior"])
            if rs:
                ax.plot([r["target_pos_prior"] for r in rs], [r["f1_pos"] for r in rs], ls, color=col, marker="o", ms=3,
                        label=f"{d}: {m}" if d == "toxicchat" else None)
    ax.set_xscale("log"); ax.set_xlabel("deployment prevalence of the positive class"); ax.set_ylabel("F1 of the positive class (re-weighted dev items)")
    ax.set_title("Prevalence shift (colour = dataset; solid bare, dashed train prior, dotted oracle prior)", fontsize=9); ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig15_priors_posthoc.png", dpi=160); plt.close(fig)

# <<END-OF-PRIORS>>

# ================================================================================================ E1 practitioner recipe
DS_TYPE = {"tweetfin": "short text, informative names (20)", "cfpb": "long narratives, informative names (8)",
           "ledgar": "contract paragraphs (25 types)", "tickq": "noisy synthetic queues (10)",
           "b77_20": "cryptic names, 20 intents (registered subset)", "b77s1": "cryptic names, random 20 of 77", "b77s2": "cryptic names, random 20 of 77",
           "b77s3": "cryptic names, random 20 of 77", "b77s4": "cryptic names, random 20 of 77", "b77s5": "cryptic names, random 20 of 77",
           "b77full": "cryptic names, 77 intents", "b77_20s1": "cryptic names, 20 confusable intents (screen)", "clinc": "150 intents",
           "toxicchat": "rare positive (9% toxic)", "enron05": "binary spam, 5% prevalence", "enron20": "binary spam, 20% prevalence"}


def cmd_recipe(args):
    S = load_store()
    cf = list(csv.DictReader(open(RES / "r8_value_conformal.csv", encoding="utf-8")))
    st = list(csv.DictReader(open(RES / "r8_value_stack.csv", encoding="utf-8"))) if (RES / "r8_value_stack.csv").exists() else []
    def get(ds, arm, method, alpha, key):
        for r in cf:
            if r["dataset"] == ds and r["arm"] == arm and r["method"] == method and abs(float(r["alpha"]) - alpha) < 1e-9 and r.get(key, "") != "":
                return float(r[key])
        return float("nan")
    rows = []
    for ds, meta in S["meta"].items():
        if ds.startswith("_") or ds == "clinc_oos":
            continue
        y = idx_gold(meta)
        arms = S["arms"][ds]
        bare_tok = float(np.nanmean(arms["bare"]["tok"]))
        cells = [("Jev bare (names only)", "bare", None)]
        for arm in arms:
            P = pool_of_arm(arm)
            if P is None and ds == "b77_20s1" and arm == "F_gk20": P = 200
            if P is None and ds == "clinc" and arm == "C_gk20": P = 80
            if P is not None and "_wr" not in arm and arm != "gk20_P100_wr10":
                cells.append((f"Jev + retrieved examples", arm, P))
        for label, arm, P in cells:
            if arm not in arms:
                continue
            ok = usable(arms[arm]["P"])
            p = norm(avg_probs(arms[arm]["P"])[ok]); yy = y[ok]
            m = metrics_basic(p, yy)
            tok = float(np.nanmean(arms[arm]["tok"]))
            r = {"dataset": ds, "type": DS_TYPE.get(ds, ds), "n_opts": meta["n_opts"], "system": label, "labels_per_class": P if P is not None else 0, "arm": arm,
                 "acc": m["acc"], "macro_f1": m["macro_f1"], "brier": m["brier"], "tokens_per_call": tok, "usd_per_M_decisions": tok * PRICE_PER_TOKEN * 1e6,
                 "auto_conf_a05": get(ds, arm, "lac", 0.05, "single"), "auto_conf_a10": get(ds, arm, "lac", 0.10, "single"),
                 "auto_rcp_a05": get(ds, arm, "rcp", 0.05, "accept"), "auto_rcp_a10": get(ds, arm, "rcp", 0.10, "accept"),
                 "auto_oracle_a05": get(ds, arm, "oracle_selective", 0.05, "accept"), "setsize_a05": get(ds, arm, "lac", 0.05, "size")}
            rows.append(r)
            if P is not None:
                for sysname, key in (("dense LR (no Jev call)", "LR:dense@P%d" % P), ("TF-IDF LR (no Jev call)", "LR:tfidf@P%d" % P)):
                    cm = [c for c in cf if c["dataset"] == ds and c["arm"] == key and c["method"] == "lac" and abs(float(c["alpha"]) - 0.05) < 1e-9]
                    if not cm:
                        continue
                    lra = float(cm[0]["acc_argmax"])
                    rows.append({"dataset": ds, "type": DS_TYPE.get(ds, ds), "n_opts": meta["n_opts"], "system": sysname, "labels_per_class": P, "arm": key, "acc": lra,
                                 "tokens_per_call": 0.0, "usd_per_M_decisions": 0.0,
                                 "auto_conf_a05": get(ds, key, "lac", 0.05, "single"), "auto_conf_a10": get(ds, key, "lac", 0.10, "single"),
                                 "auto_rcp_a05": get(ds, key, "rcp", 0.05, "accept"), "auto_rcp_a10": get(ds, key, "rcp", 0.10, "accept"),
                                 "auto_oracle_a05": get(ds, key, "oracle_selective", 0.05, "accept"), "setsize_a05": get(ds, key, "lac", 0.05, "size")})
                for s in st:
                    if s["dataset"] == ds and int(s["pool_per_class"]) == P and s["method"] in ("stack_dense", "avg_dense") and s["jev_arm"] == arm:
                        rows.append({"dataset": ds, "type": DS_TYPE.get(ds, ds), "n_opts": meta["n_opts"], "system": "Jev + dense LR, " + ("stacked" if s["method"] == "stack_dense" else "averaged"),
                                     "labels_per_class": P, "arm": s["method"], "acc": float(s["acc"]), "macro_f1": float(s["macro_f1"]), "brier": float(s["brier"]),
                                     "tokens_per_call": tok, "usd_per_M_decisions": tok * PRICE_PER_TOKEN * 1e6,
                                     "auto_conf_a05": float(s.get("auto_lac_a05") or "nan"), "auto_conf_a10": float(s.get("auto_lac_a10") or "nan"),
                                     "auto_rcp_a05": float(s.get("auto_rcp_a05") or "nan"), "auto_rcp_a10": float(s.get("auto_rcp_a10") or "nan")})
    write_csv(RES / "r8_value_recipe.csv", rows)


def cmd_stackctl(args):
    """Label-matched control for the multinomial stacker: it is fitted on ~80% of the dev items (cross-fitted), i.e. it sees extra
    labels.  Give the plain dense LR the same labels (pool of P per class + the same dev-train folds) and compare."""
    from sklearn.linear_model import LogisticRegression
    S = load_store(); LR = load_lr()
    st = {(r["dataset"], int(r["pool_per_class"]), r["method"]): r for r in csv.DictReader(open(RES / "r8_value_stack.csv", encoding="utf-8"))}
    rows = []
    for ds, P, arm in stack_cells(S, LR):
        meta = S["meta"][ds]
        if meta["kind"] != "prod":
            continue
        d, _ = get_dataset(ds)
        classes = meta["classes"]; ci = {c: i for i, c in enumerate(classes)}
        y = idx_gold(meta); n = len(y)
        texts, labels = [], []
        for o in classes:
            for t in d["pool"][o][:P]:
                texts.append(t); labels.append(ci[o])
        E = embed(texts); Eq = embed([i.request.state for i in d["items"]])
        yp = np.array(labels)
        acc = np.zeros(n)
        accs = []
        for rep in range(2):
            perm = np.random.default_rng(rep).permutation(n)
            hit = np.zeros(n)
            for f in range(5):
                te = perm[f::5]; tr = np.setdiff1d(perm, te)
                X = np.vstack([E, Eq[tr]]); yy = np.r_[yp, y[tr]]
                cl = LogisticRegression(max_iter=3000, C=10.0).fit(X, yy)
                hit[te] = (cl.classes_[cl.predict_proba(Eq[te]).argmax(1)] == y[te])
            accs.append(hit.mean())
        g = lambda m, k="acc": float(st[(ds, P, m)][k]) if (ds, P, m) in st else float("nan")
        rows.append({"dataset": ds, "pool_per_class": P, "n_dev_labels_used": int(0.8 * n), "pool_labels": len(texts),
                     "acc_lr_pool_only": g("lr_dense"), "acc_lr_pool_plus_dev_labels": float(np.mean(accs)),
                     "acc_jev_gk20": g("jev_gk20"), "acc_avg_dense_no_dev_labels": g("avg_dense"), "acc_geo_dense_no_dev_labels": g("geo_dense"),
                     "acc_stack_cl_dev_labels": g("stack_dense"), "acc_stack_mlr_dev_labels": g("mlr_dense")})
        print(f"{ds:<9} P={P:<4} LR pool {rows[-1]['acc_lr_pool_only']:.3f} LR pool+dev {rows[-1]['acc_lr_pool_plus_dev_labels']:.3f} | jev {rows[-1]['acc_jev_gk20']:.3f} "
              f"avg {rows[-1]['acc_avg_dense_no_dev_labels']:.3f} stack_cl {rows[-1]['acc_stack_cl_dev_labels']:.3f} mlr {rows[-1]['acc_stack_mlr_dev_labels']:.3f}", flush=True)
    write_csv(RES / "r8_value_stack_labelmatched.csv", rows)

# <<END-OF-RECIPE>>

# ================================================================================================ figures 12-14
def cmd_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    c = pd.read_csv(RES / "r8_value_conformal.csv"); st = pd.read_csv(RES / "r8_value_stack.csv")
    # ---- fig12: automation rate at 5% error against labels per class
    groups = {"tweetfin (20 classes, informative names)": ["tweetfin"], "cfpb (8 products, long text)": ["cfpb"], "ledgar (25 clause types)": ["ledgar"],
              "Banking77, 5 random 20-intent subsets (mean)": ["b77s1", "b77s2", "b77s3", "b77s4", "b77s5"], "Banking77, all 77 intents": ["b77full"],
              "tickq (synthetic queues)": ["tickq"]}
    fig, axes = plt.subplots(2, 6, figsize=(21, 7.2), sharey="row")
    Ps = [5, 20, 100]
    for j, (title, dss) in enumerate(groups.items()):
        for i, (m, key, ylab) in enumerate((("rcp", "accept", "automated share at 5% error among decisions (risk-controlled)"),
                                              ("lac", "single", "share with a single-label conformal set at 95% coverage"))):
            ax = axes[i, j]

            def get(arm, method=m, k=key, src=c):
                x = src[src.dataset.isin(dss) & (src.arm == arm) & (src.method == method) & np.isclose(src.alpha, 0.05)]
                return float(x[k].mean()) if len(x) else np.nan
            bare = get("bare")
            ax.axhline(bare, color=OKABE["grey"], ls=":", lw=1.2, label="Jev bare")
            ax.plot(Ps, [get(f"gk20_P{P}") for P in Ps], "-o", color=OKABE["blue"], label="Jev + retrieved examples")
            ax.plot(Ps, [get(f"LR:dense@P{P}") for P in Ps], "-s", color=OKABE["orange"], label="dense LR (no Jev call)")
            col = f"auto_{'rcp' if m == 'rcp' else 'lac'}_a05"
            ax.plot(Ps, [float(st[st.dataset.isin(dss) & (st.pool_per_class == P) & (st.method == "avg_dense")][col].mean()) for P in Ps],
                    "-^", color=OKABE["green"], label="average of both")
            ax.set_xscale("log"); ax.set_xticks(Ps); ax.set_xticklabels(Ps); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(title, fontsize=9)
            if i == 1:
                ax.set_xlabel("labelled examples per class")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Share of decisions that can be automated at 5% error: retrieval vs supervised vs both (200 random calibration/evaluation splits)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig12_conformal_automation.png", dpi=150); plt.close(fig)
    # ---- fig13: stacking gains
    meths = [("avg_dense", "average (no tuning)", OKABE["green"]), ("geo_dense", "geometric average", OKABE["sky"]),
             ("stack_dense", "weighted log-pool (2 weights, CV)", OKABE["blue"]), ("mlr_dense", "multinomial stacker (<=30 classes, CV)", OKABE["verm"])]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    bins = [("1", [1]), ("5", [5]), ("20", [20]), ("80-200", [80, 100, 200])]
    x = np.arange(len(bins)); wd = 0.2
    for k, (m, lab, col) in enumerate(meths):
        mu, se = [], []
        for _, Pl in bins:
            d = st[(st.method == m) & st.pool_per_class.isin(Pl)].d_acc_vs_best_pts.dropna()
            mu.append(d.mean() if len(d) else np.nan); se.append(d.std() / np.sqrt(len(d)) if len(d) > 1 else 0)
        ax[0].bar(x + (k - 1.5) * wd, mu, wd, yerr=se, label=lab, color=col, capsize=2)
    ax[0].axhline(0, color="black", lw=0.8); ax[0].set_xticks(x); ax[0].set_xticklabels([b[0] for b in bins]); ax[0].set_xlabel("labelled examples per class")
    ax[0].set_ylabel("gain over the better component (accuracy points)"); ax[0].legend(fontsize=7, frameon=False); ax[0].grid(axis="y", alpha=0.25)
    d = st[st.method == "avg_dense"].copy(); d["cell"] = d.dataset + "/P" + d.pool_per_class.astype(str)
    d = d.sort_values("d_acc_vs_best_pts")
    ax[1].errorbar(d.d_acc_vs_best_pts, np.arange(len(d)), xerr=[d.d_acc_vs_best_pts - d.ci90_lo_pts, d.ci90_hi_pts - d.d_acc_vs_best_pts], fmt="o", ms=3, color=OKABE["green"], lw=0.8)
    ax[1].axvline(0, color="black", lw=0.8); ax[1].set_yticks(np.arange(len(d))); ax[1].set_yticklabels(d.cell, fontsize=5.5)
    ax[1].set_xlabel("simple average vs better component: accuracy points, 90% paired-bootstrap interval"); ax[1].grid(axis="x", alpha=0.25)
    fig.suptitle("Stacking Jev (kNN-20) with a dense logistic regression on the same pool", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig13_stacking.png", dpi=150); plt.close(fig)
    # ---- fig14: out-of-scope AUROC
    o = pd.read_csv(RES / "r8_value_oos.csv")
    keep = ["retriever: max cosine (TF-IDF, as Jev saw it)", "retriever: max cosine (dense bge-small)", "supervised dense LR: max-prob (MSP)", "Jev bare: max-prob", "Jev gk20: max-prob",
            "Jev bare_none: 1 - p(none)", "Jev gk20_none: 1 - p(none)", "retriever + Jev bare+none (no examples in the prompt)", "retriever + Jev gk20+none (both)"]
    lab = {"retriever: max cosine (TF-IDF, as Jev saw it)": "retriever: max cosine, TF-IDF", "retriever: max cosine (dense bge-small)": "retriever: max cosine, dense",
           "supervised dense LR: max-prob (MSP)": "dense LR max-prob", "Jev bare: max-prob": "Jev bare, max-prob", "Jev gk20: max-prob": "Jev + kNN-20, max-prob",
           "Jev bare_none: 1 - p(none)": "Jev bare + 'none of these', 1-p(none)", "Jev gk20_none: 1 - p(none)": "Jev + kNN-20 + 'none', 1-p(none)",
           "retriever + Jev bare+none (no examples in the prompt)": "cosines + Jev bare+none", "retriever + Jev gk20+none (both)": "cosines + Jev kNN-20+none"}
    d = o[o.score.isin(keep) & (~o.group.str.startswith("combination") | o.score.str.startswith("retriever +"))].set_index("score").loc[keep]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = [OKABE["orange"]] * 2 + [OKABE["grey"]] + [OKABE["blue"]] * 4 + [OKABE["green"]] * 2
    ax.barh(np.arange(len(d)), d.auroc - 0.85, left=0.85, color=cols)
    ax.errorbar(d.auroc, np.arange(len(d)), xerr=[d.auroc - d.auroc_lo, d.auroc_hi - d.auroc], fmt="none", color="black", lw=1)
    ax.set_yticks(np.arange(len(d))); ax.set_yticklabels([lab[k] for k in d.index], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0.85, 1.0); ax.set_xlabel("AUROC, in-scope vs out-of-scope (CLINC150 + 150 oos; 90% bootstrap interval)")
    for i, v in enumerate(d.auroc):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_title("How much of the out-of-scope AUROC is the retriever?", fontsize=10); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig14_oos_auroc.png", dpi=160); plt.close(fig)
    print("figures written")

# <<END-OF-FIGS>>


# ================================================================================================ entry point
def main() -> None:
    cmds = {k[4:]: v for k, v in globals().items() if k.startswith("cmd_")}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=sorted(cmds) + ["all"])
    ap.add_argument("--splits", type=int, default=200, help="random calibration/evaluation splits (conformal)")
    ap.add_argument("--datasets", default=None, help="comma list (baselines only)")
    a = ap.parse_args()
    if a.cmd == "all":
        for c in ("extract", "baselines", "conformal", "stack", "stackctl", "oos", "value", "priors", "recipe", "figures"):
            if c in cmds:
                print(f"\n===== {c} =====", flush=True)
                cmds[c](a)
    else:
        cmds[a.cmd](a)


if __name__ == "__main__":
    main()
