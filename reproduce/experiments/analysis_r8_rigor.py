"""Round 8 rigor re-analyses on the response cache ($0; NO API CALLS, EVER).

    N92  de-duplicated re-analysis of every production-style arm and of the dense / TF-IDF LR baselines
    N93  clip-free metrics (delta p, delta Brier, smoothed log score, clipped log scores) + null calibration with a
         pre-specified interval rule and leave-one-dataset-out margin selection
    N98  whole-study multiplicity (item-level and class-clustered), effective number of independent nulls, corrected
         minimum detectable effects

Safety: the SQLite cache is opened with ``mode=ro`` through a reader that only has ``get`` / ``rows``. ``Cache`` in the
project package is replaced by that reader before any project module can open it, no backend is ever constructed, no
``run_technique`` / ``run_tasks`` is called, and the only network read is the streamed CFPB sample that
``datasets.prod.cfpb()`` itself performs (public data, no key; skipped if unreachable).

Reproduce (from the project root, venv python):

    set HF_HUB_DISABLE_SYMLINKS_WARNING=1 & set PYTHONIOENCODING=utf-8
    python experiments/analysis_r8_rigor.py extract      # per-item data for every arm from the cache (obs table)
    python experiments/analysis_r8_rigor.py dedup        # N92 -> r8_dedup.csv, r8_dedup_rates.csv
    python experiments/analysis_r8_rigor.py metrics      # N93 -> r8_metrics.csv, r8_null_cv.csv, r8_claims.csv
    python experiments/analysis_r8_rigor.py multiplicity # N98 -> r8_multiplicity.csv, r8_mde.csv, r8_null_eff.csv
    python experiments/analysis_r8_rigor.py all

Intermediate pickles go to R8_WORK (default ~/.jev-prompt-lab/r8_work), never into the project tree.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("R8_SRC", ROOT / "src"))
sys.path.insert(0, str(SRC))
RES = ROOT / "experiments" / "results"
DB = Path(os.environ.get("JPL_DATA_DIR", Path.home() / ".jev-prompt-lab" / "data")) / "cache.sqlite"
WORK = Path(os.environ.get("R8_WORK", Path.home() / ".jev-prompt-lab" / "r8_work"))
WORK.mkdir(parents=True, exist_ok=True)
MID = {"jev-1.13": "jev-1.13.0", "jev-1.14": "jev-1.14.0"}
B_MAIN = 4000          # bootstrap draws, same as screen.summarize (seed 0)
B_DEDUP = 2000
LOGP_FLOOR = 0.005

# ------------------------------------------------------------------------------------------------ read-only cache
sys.argv_backup = list(sys.argv)
if any(a.startswith("--live") for a in sys.argv):          # hard guard: this script never spends
    raise SystemExit("analysis_r8_rigor.py is cache-only; --live is not supported")


class ROCache:
    """Read-only view of the response cache. Deliberately has no put / observe / add_spend."""

    def __init__(self, path=DB):
        self.db = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, timeout=60)

    def get(self, key):
        from jev_prompt_lab.types import Record
        row = self.db.execute("SELECT record FROM responses WHERE key=?", (key,)).fetchone()
        return Record.from_json(row[0]) if row else None

    def rows(self, stage=None):
        from jev_prompt_lab.types import Record
        q = ("SELECT o.alias, r.model_req, r.model_ret, o.stage, o.tag, r.record FROM obs o "
             "JOIN responses r ON r.key = o.key")
        args = ()
        if stage:
            q += " WHERE o.stage=?"
            args = (stage,)
        for alias, mreq, mret, st, tag, rec in self.db.execute(q, args):
            yield alias, mreq, mret, st, json.loads(tag), Record.from_json(rec)

    def total_spend(self):
        return self.db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0]


def patch_cache():
    import jev_prompt_lab.cache as C
    C.Cache = ROCache            # build_ctx() opens a Cache for the S0b partner map: make it read-only
    return C


# ------------------------------------------------------------------------------------------------ universe
CSV_SOURCES = [("s1_r1.csv", "s1_r1"), ("s1_r1_jev114.csv", "s1_r1_jev114"), ("s1_r2.csv", "s1_r2"),
               ("s1_r3.csv", "s1_r3"), ("s1_r3b.csv", "s1_r3b"), ("s1_r4_clinc.csv", "s1_r4_clinc"),
               ("s1_r4_jev114.csv", "s1_r4_jev114"), ("nullcal_r5.csv", "nullcal_r5"), ("round7.csv", "round7"),
               ("components_r8.csv", "components_r8"), ("prodtransfer_r6_text.csv", "pt_text"),
               ("prodtransfer_r6_b77sel.csv", "pt_b77sel"), ("prodtransfer_r6_enron.csv", "pt_enron"),
               ("prodtransfer_r6_toxic.csv", "pt_toxic"), ("shortlist_r1.csv", "shortlist")]
NUL_SETS = {"nullcal_r5": "A", "round7": "B"}


def family_of(tech: str, src: str) -> str:
    if tech.startswith(("AA_", "NUL_", "R7N_")):
        return "nulls"
    if tech.startswith("PLT_"):
        return "planted"
    if tech.startswith("R7E_"):
        return "phrasing"
    if tech.startswith("R8_"):
        return "components"
    if src == "shortlist":
        return "shortlist"
    if re.search(r"_wr\d+$", tech) or tech.startswith(("N31_wrong", "P7")):
        return "label_noise"
    if re.search(r"_(gk|rg|fx)\d*(_P\d+)?$", tech) or tech.startswith(("F_", "C_", "N02_knn3", "P5_k", "P5obj")) \
            and "defs" not in tech:
        return "retrieval"
    return "other_levers"


def build_universe() -> pd.DataFrame:
    frames = []
    for f, src in CSV_SOURCES:
        d = pd.read_csv(RES / f, keep_default_na=False, na_values=[""])
        d["src"] = src
        if "model" not in d:
            d["model"] = "jev-1.13"
        d["model"] = d["model"].fillna("jev-1.13")
        frames.append(d)
    m = pd.concat(frames, ignore_index=True, sort=False)
    m["dupkey"] = m.model + "|" + m.tech + "|" + m.d_logp.round(10).astype(str)
    m = m.drop_duplicates("dupkey").reset_index(drop=True)
    m["alias"] = m.model
    m["cancel"] = (m.d_logp == 0) & (m.ci90_lo == 0)
    m["dataset"] = m.dataset.fillna("b77_77_shortlist")
    m["family"] = [family_of(t, s) for t, s in zip(m.tech, m.src)]
    m["kind2"] = np.where(m.tech.str.startswith("AA_"), "aa", np.where(m.tech.str.startswith(("NUL_", "R7N_")), "null",
                 np.where(m.tech.str.startswith("PLT_"), "planted", np.where(m.tech.str.startswith("R7E_"), "phrasing",
                          "substantive"))))
    m["informative"] = ~m.cancel
    m["nullset"] = [NUL_SETS.get(s, "") if k == "null" else "" for s, k in zip(m.src, m.kind2)]
    m["itemset"] = m.dataset + "|" + m.src.map(lambda s: "comp" if s == "components_r8" else
                                                   "r7" if s == "round7" else "pt" if s.startswith("pt_") else "s1")
    return m


# ------------------------------------------------------------------------------------------------ arm data
@dataclass
class Arm:
    alias: str
    tech: str
    dataset: str
    paras: int
    items: list            # item ids in first-seen order
    gold: list             # gold per item
    idx: np.ndarray        # row -> item index
    para: np.ndarray
    pgc: np.ndarray
    pgt: np.ndarray
    hc: np.ndarray
    ht: np.ndarray
    brc: np.ndarray
    brt: np.ndarray
    fl: np.ndarray
    hit2c: np.ndarray      # per ITEM: argmax of the paraphrase-averaged probabilities is gold (control / treatment)
    hit2t: np.ndarray
    tok_c: float = float("nan")
    tok_t: float = float("nan")
    route: str = "obs"
    aa_flip: float | None = None

    @property
    def n(self):
        return len(self.items)

    def key(self):
        return (self.alias, self.tech)


def _argmax(p):
    return max(p, key=p.get)


def _brier(p, g):
    return sum((v - (1.0 if k == g else 0.0)) ** 2 for k, v in p.items())


def arm_from_pairs(alias, tech, dataset, pairs, paras, route="obs", toks=None):
    """pairs: list of (item, para, gold, pc_dict, pt_dict). Items missing either side are skipped by the caller."""
    items, ix = [], {}
    gold = []
    rows = defaultdict(list)
    for it, para, g, pc, pt in pairs:
        if it not in ix:
            ix[it] = len(items); items.append(it); gold.append(g)
        rows["idx"].append(ix[it]); rows["para"].append(para)
        rows["pgc"].append(pc.get(g, 0.0)); rows["pgt"].append(pt.get(g, 0.0))
        rows["hc"].append(float(_argmax(pc) == g)); rows["ht"].append(float(_argmax(pt) == g))
        rows["brc"].append(_brier(pc, g)); rows["brt"].append(_brier(pt, g))
        rows["fl"].append(float(_argmax(pt) != _argmax(pc)))
    # paraphrase-averaged probabilities per item (accuracy definition 2: used for recall)
    n = len(items)
    sc, st = [defaultdict(float) for _ in range(n)], [defaultdict(float) for _ in range(n)]
    cnt = np.zeros(n)
    for it, para, g, pc, pt in pairs:
        i = ix[it]; cnt[i] += 1
        for k, v in pc.items():
            sc[i][k] += v
        for k, v in pt.items():
            st[i][k] += v
    hit2c = np.array([float(_argmax(sc[i]) == gold[i]) for i in range(n)])
    hit2t = np.array([float(_argmax(st[i]) == gold[i]) for i in range(n)])
    a = Arm(alias, tech, dataset, paras, items, gold, np.array(rows["idx"]), np.array(rows["para"]),
            np.array(rows["pgc"]), np.array(rows["pgt"]), np.array(rows["hc"]), np.array(rows["ht"]),
            np.array(rows["brc"]), np.array(rows["brt"]), np.array(rows["fl"]), hit2c, hit2t, route=route)
    if toks:
        a.tok_c, a.tok_t = toks
    return a


# ------------------------------------------------------------------------------------------------ statistics
METRICS = ["logp_c0.001", "logp_c0.005", "logp_c0.01", "logp_s0.01", "dp", "neg_brier", "acc"]
METRIC_LABEL = {"logp_c0.001": "log score, clip 0.001", "logp_c0.005": "log score, clip 0.005 (paper)",
                "logp_c0.01": "log score, clip 0.01", "logp_s0.01": "smoothed log(p+0.01)",
                "dp": "delta p(gold)", "neg_brier": "Brier gain (-delta Brier)", "acc": "accuracy"}


def row_diff(a: Arm, m: str) -> np.ndarray:
    if m.startswith("logp_c"):
        f = float(m[6:])
        return np.log(np.maximum(a.pgt, f)) - np.log(np.maximum(a.pgc, f))
    if m == "logp_s0.01":
        return np.log(a.pgt + 0.01) - np.log(a.pgc + 0.01)
    if m == "dp":
        return a.pgt - a.pgc
    if m == "neg_brier":
        return a.brc - a.brt
    if m == "acc":
        return a.ht - a.hc
    raise KeyError(m)


def item_mean(vals: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(idx, weights=vals, minlength=n) / np.maximum(np.bincount(idx, minlength=n), 1)


_IDX: dict = {}


def boot_idx(n: int, B: int = B_MAIN) -> np.ndarray:
    k = (n, B)
    if k not in _IDX:
        _IDX[k] = np.random.default_rng(0).integers(0, n, size=(B, n))     # identical stream to screen.summarize
    return _IDX[k]


def boot_ci(v: np.ndarray, B: int = B_MAIN, q=(0.05, 0.95)):
    m = v[boot_idx(len(v), B)].mean(axis=1)
    lo, hi = np.quantile(m, q)
    return float(lo), float(hi)


def para_signs(a: Arm, d: np.ndarray) -> list:
    out = []
    for p in range(a.paras):
        s = d[a.para == p]
        out.append(float(np.sign(s.mean())) if len(s) else 0.0)
    return out


def arm_metric(a: Arm, m: str, B: int = B_MAIN) -> dict:
    d = row_diff(a, m)
    v = item_mean(d, a.idx, a.n)
    lo, hi = boot_ci(v, B)
    return {"mean": float(v.mean()), "lo": lo, "hi": hi, "signs": para_signs(a, d), "vec": v}


def flip_rate(a: Arm) -> float:
    return float(item_mean(a.fl, a.idx, a.n).mean())


def cp_interval(k: float, n: float, alpha=0.05):
    from scipy import stats
    lo = 0.0 if k <= 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k >= n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


# ------------------------------------------------------------------------------------------------ extraction
def _tag_ok(t):
    return "cond" not in t and "exp" not in t


def load_obs(want: dict) -> dict:
    """want: {(alias, tech): max_paras}. Returns {(alias, tech): {(arm, item, para, k): (gold, probs, tokens)}}."""
    db = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=60)
    out = defaultdict(dict)
    conflicts = Counter()
    cur = db.execute("SELECT o.alias, o.tag, r.record FROM obs o JOIN responses r ON r.key = o.key WHERE o.stage='S1'")
    n = 0
    for alias, tag, rec in cur:
        n += 1
        t = json.loads(tag)
        key = (alias, t["tech"])
        if key not in want or not _tag_ok(t):
            continue
        if t["para"] >= want[key]:
            continue
        rid = (t["arm"], t["item_id"], t["para"], t.get("k", 0))
        r = json.loads(rec)
        if rid in out[key]:
            if out[key][rid][3] != t["req"]:
                conflicts[key] += 1
            continue
        out[key][rid] = (t["gold"], r["probs"], r.get("input_tokens", 0), t["req"])
    print(f"scanned {n:,} S1 observation rows; request-hash conflicts in {len(conflicts)} techs", flush=True)
    return out, conflicts


def natkey(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def arm_from_obs(alias, tech, dataset, obs, paras):
    pairs, tc, tt = [], [], []
    its = {(k[1], k[2]) for k in obs}
    for it, para in sorted(its, key=lambda x: (natkey(x[0]), x[1])):     # dataset order, as in the original summarize
        c, t = obs.get(("c", it, para, 0)), obs.get(("t", it, para, 0))
        if c is None or t is None:
            continue
        pairs.append((it, para, c[0], c[1], t[1])); tc.append(c[2]); tt.append(t[2])
    if not pairs:
        return None
    return arm_from_pairs(alias, tech, dataset, pairs, paras, "obs", (float(np.mean(tc)), float(np.mean(tt))))


def check_vs_csv(a: Arm, row) -> tuple:
    m = arm_metric(a, "logp_c0.005", B_MAIN)
    ok = abs(m["mean"] - row.d_logp) < 1e-6
    ci = abs(m["lo"] - row.ci90_lo) < 1e-6 and abs(m["hi"] - row.ci90_hi) < 1e-6
    return ok, ci, m["mean"] - row.d_logp


_CTX = None


def rebuild_s1(tech_id: str, alias: str, paras: int):
    """Fallback for multi-request / renamed-option arms: rebuild the technique's requests with the project code and
    read every response from the READ-ONLY cache. Any cache miss aborts this arm (never fetched)."""
    global _CTX
    patch_cache()
    from jev_prompt_lab import techniques as TQ
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.screen import build_tasks
    if tech_id not in TQ.BY_ID:
        return None, "unknown technique id"
    if _CTX is None:
        _CTX = TQ.build_ctx()
    t = replace(TQ.BY_ID[tech_id], paras=paras)
    ro = ROCache()
    _tasks, rows = build_tasks(t, _CTX, _CTX[t.dataset])
    pairs, miss, toks = [], 0, ([], [])
    for r in rows:
        recs = {}
        for nm in ("c", "t"):
            arm = r[nm]
            rr = [ro.get(cache_key(MID[alias], rq, arm.rep)) for rq in arm.reqs]
            if any(x is None for x in rr):
                miss += 1; recs = None; break
            recs[nm] = arm.combine([x.probs for x in rr])
            toks[0 if nm == "c" else 1].append(sum(x.input_tokens for x in rr))
        if recs:
            pairs.append((r["item"], r["para"], r["gold"], recs["c"], recs["t"]))
    if miss:
        return None, f"{miss} cache misses"
    return arm_from_pairs(alias, tech_id, t.dataset, pairs, paras, "rebuild",
                          (float(np.mean(toks[0])), float(np.mean(toks[1])))), "ok"


def stage_extract(force=False):
    path = WORK / "arms.pkl"
    if path.exists() and not force:
        print("arms.pkl exists; use --force to rebuild"); return
    U = build_universe()
    print(f"universe: {len(U)} distinct rows, {int(U.informative.sum())} informative", flush=True)
    want = {}
    for r in U.itertuples():
        if r.src == "shortlist":
            continue
        ps = json.loads(r.para_signs) if isinstance(r.para_signs, str) else [0, 0]
        want[(r.alias, r.tech)] = max(want.get((r.alias, r.tech), 0), len(ps))
    # paraphrase-4 arms: same technique ids with para 0..3 (stages/paraphrase4.py)
    p4 = pd.read_csv(RES / "paraphrase4_r5_summary.csv")
    for t in p4.tech:
        want[("jev-1.13", t)] = max(want.get(("jev-1.13", t), 0), 4)
    obs, conflicts = load_obs(want)
    arms, log = {}, []
    for r in U.itertuples():
        if r.src == "shortlist":
            log.append((r.alias, r.tech, "csv-only", "shortlist: per-item option sets differ, no per-item pairing"))
            continue
        k = (r.alias, r.tech)
        if k in arms:
            continue
        paras = len(json.loads(r.para_signs))
        a = arm_from_obs(r.alias, r.tech, r.dataset, obs.get(k, {}), paras) if k in obs else None
        status = "obs"
        if a is not None:
            ok, ci, diff = check_vs_csv(a, r)
            if not ok:
                status = f"obs-mismatch({diff:+.2e})"
                a = None
        else:
            status = "obs-missing"
        if a is None and r.src.startswith(("s1", "nullcal")):
            a, why = rebuild_s1(r.tech, r.alias, paras)
            if a is not None:
                ok, ci, diff = check_vs_csv(a, r)
                status = "rebuild" if ok else f"rebuild-mismatch({diff:+.2e})"
                if not ok:
                    a = None
            else:
                status += f"; rebuild failed: {why}"
        if a is not None:
            a.aa_flip = None if pd.isna(r.aa_flip) else float(r.aa_flip)
            arms[k] = a
        log.append((r.alias, r.tech, "ok" if a is not None else "FAILED", status))
    # four-paraphrase versions (kept under a separate key)
    arms4 = {}
    for r in p4.itertuples():
        k = ("jev-1.13", r.tech)
        a = arm_from_obs("jev-1.13", r.tech, r.dataset, obs.get(k, {}), 4)
        if a is not None:
            a.tech = f"P4:{r.tech}"
            a.aa_flip = {"b77_20": 0.0117, "severity": 0.0067}.get(r.dataset)
            arms4[a.tech] = a
    pickle.dump({"universe": U, "arms": arms, "arms4": arms4, "log": log, "conflicts": dict(conflicts)},
                open(path, "wb"))
    bad = [x for x in log if x[2] != "ok"]
    print(f"arms with per-item data: {len(arms)} of {len(U)}; paraphrase-4 arms: {len(arms4)}")
    for b in bad:
        print("  not reconstructed:", b)
    print("request-hash conflicts (stale duplicate runs in obs):", {k: v for k, v in conflicts.items()
                                                                     if k in arms})


def load_arms():
    d = pickle.load(open(WORK / "arms.pkl", "rb"))
    return d["universe"], d["arms"], d["arms4"], d["log"]


# ================================================================================================ item order (exact CI reproduction)
def reorder_arm(a: Arm, order: list) -> Arm:
    """Permute an arm's items into the dataset order used by summarize() so bootstrap indices line up exactly."""
    pos = {i: k for k, i in enumerate(order)}
    perm = sorted(range(a.n), key=lambda k: (pos.get(a.items[k], 10 ** 9), natkey(a.items[k])))
    inv = np.empty(a.n, int)
    inv[perm] = np.arange(a.n)
    a.items = [a.items[k] for k in perm]
    a.gold = [a.gold[k] for k in perm]
    a.idx = inv[a.idx]
    a.hit2c, a.hit2t = a.hit2c[perm], a.hit2t[perm]
    return a


def stage_fix_order():
    """Re-order the S1 / nullcal arms into the context order (build_ctx; cache read-only, nothing is sent)."""
    global _CTX
    d = pickle.load(open(WORK / "arms.pkl", "rb"))
    patch_cache()
    from jev_prompt_lab import techniques as TQ
    if _CTX is None:
        _CTX = TQ.build_ctx()
    U, arms = d["universe"], d["arms"]
    src = {(r.alias, r.tech): r.src for r in U.itertuples()}
    n_ok = n_bad = 0
    for k, a in arms.items():
        if a.route == "rebuild" or not src[k].startswith(("s1", "nullcal")) or a.dataset not in _CTX:
            continue
        reorder_arm(a, [it.id for it in _CTX[a.dataset]])
    for k, a in d["arms4"].items():
        if a.dataset in _CTX:
            reorder_arm(a, [it.id for it in _CTX[a.dataset]])
    pickle.dump(d, open(WORK / "arms.pkl", "wb"))
    bad = []
    for r in U.itertuples():
        a = arms.get((r.alias, r.tech))
        if a is None:
            continue
        ok, ci, _ = check_vs_csv(a, r)
        n_ok += ci
        if not ci:
            bad.append((r.tech, r.alias, a.route))
    print(f"bootstrap interval reproduces the CSV for {n_ok} of {len(arms)} arms; not reproduced: {bad[:40]}")


# ================================================================================================ N92 de-duplication
def norm_text(t) -> str:
    return " ".join(str(t).lower().split())


def build_dataset(name: str) -> dict:
    from jev_prompt_lab.datasets import prod
    if name == "toxicchat":
        return prod.toxicchat(n_test=1200)
    if name.startswith("enron"):
        return prod.enron_spam(n_test=800, prevalence=float(name[5:]) / 100)
    if name == "b77full":
        return prod.b77_subset(None, n_test=400)
    if name.startswith("b77s"):
        return prod.b77_subset(int(name[4:]), n_test=400)
    if name == "b77_20reg":
        return prod.b77_registered(n_test=400)
    return prod.BUILDERS[name](n_test=400)


def builder_key(src: str, dataset: str):
    if src == "components_r8":
        return "b77_20reg" if dataset == "b77_20" else dataset
    if src in ("round7", "pt_text", "pt_b77sel", "pt_enron", "pt_toxic"):
        return dataset
    return None


POOL_SIZES = (1, 3, 5, 20, 100)
POSITIVE = {"toxicchat": "toxic", "enron05": "spam", "enron20": "spam"}


def prep_dataset(name: str, ro: ROCache) -> dict:
    """Rebuild one dataset namespace, verify it against the cache (control requests must be cache HITS), and compute
    exact / near-duplicate flags between dev items and the example pool for each pool size."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.screen import seed_of
    from jev_prompt_lab.transforms import permute_options
    d = build_dataset(name)
    opts, pool, items = d["opts"], d["pool"], d["items"]
    ids = [i.id for i in items]
    gold = [i.gold for i in items]
    texts_i = [i.request.state for i in items]
    hits = tot = 0                       # verification: the bare control rebuilt from the item text must be a cache HIT
    for it in items:
        for para in range(2):
            b = permute_options(replace(it.request, instructions=d["instr"][para % len(d["instr"])]), seed_of(it.id))
            tot += 1
            hits += ro.get(cache_key(MID["jev-1.13"], b, 0)) is not None
    labels, texts, rank = [], [], []
    for o in opts:
        for r, t in enumerate(pool[o][:100]):
            labels.append(o); texts.append(t); rank.append(r)
    labels, rank = np.array(labels), np.array(rank)
    tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode").fit(texts + texts_i)
    S = (tf.transform(texts_i) @ tf.transform(texts).T).toarray()
    ntexts = [norm_text(t) for t in texts]
    flags = {}
    dev_seen, dev_internal = set(), np.zeros(len(items), bool)
    for j, t in enumerate(texts_i):
        k = norm_text(t)
        dev_internal[j] = k in dev_seen
        dev_seen.add(k)
    for P in POOL_SIZES:
        cols = np.where(rank < P)[0]
        ex_set = defaultdict(set)
        for c in cols:
            ex_set[ntexts[c]].add(labels[c])
        sub = S[:, cols]
        top = sub.argmax(1)
        s1 = sub[np.arange(len(items)), top]
        l1 = labels[cols][top]
        exact_any = np.array([norm_text(t) in ex_set for t in texts_i])
        exact_gold = np.array([g in ex_set.get(norm_text(t), ()) for t, g in zip(texts_i, gold)])
        nn_gold = np.array([l == g for l, g in zip(l1, gold)])
        flags[P] = {"exact_any": exact_any, "exact_gold": exact_gold, "top1_sim": s1, "top1_gold": nn_gold,
                    "near90_gold": (s1 >= 0.9) & nn_gold, "near90_wrong": (s1 >= 0.9) & ~nn_gold,
                    "near80_gold": (s1 >= 0.8) & nn_gold,
                    "dup90": exact_any | ((s1 >= 0.9) & nn_gold), "dup80": exact_any | ((s1 >= 0.8) & nn_gold),
                    "n_pool": int(len(cols))}
    return {"name": name, "opts": opts, "ids": ids, "gold": gold, "texts_i": texts_i,
            "pool": {o: pool[o][:100] for o in opts}, "instr": d["instr"], "flags": flags,
            "dev_internal": dev_internal, "ctrl_hits": (hits, tot)}


def stage_prep_dedup(force=False):
    path = WORK / "dedup_prep.pkl"
    if path.exists() and not force:
        return pickle.load(open(path, "rb"))
    patch_cache()
    ro = ROCache()
    U, arms, _a4, _log = load_arms()
    want = sorted({builder_key(r.src, r.dataset) for r in U.itertuples() if builder_key(r.src, r.dataset)})
    prep = {}
    for nm in want:
        t0 = time.time()
        try:
            if nm == "cfpb":              # streamed from the public hub dataset (no key); network read allowed here only
                os.environ["HF_HUB_OFFLINE"] = "0"
                import huggingface_hub.constants as hc
                hc.HF_HUB_OFFLINE = False
                import datasets.config as dc
                dc.HF_HUB_OFFLINE = False
            prep[nm] = prep_dataset(nm, ro)
            if nm == "cfpb":                  # back to offline for every other dataset
                os.environ["HF_HUB_OFFLINE"] = "1"
                import huggingface_hub.constants as hc
                hc.HF_HUB_OFFLINE = True
                import datasets.config as dc
                dc.HF_HUB_OFFLINE = True
            h, t = prep[nm]["ctrl_hits"]
            print(f"prepared {nm}: {len(prep[nm]['ids'])} items, control-request cache hits {h}/{t} ({time.time() - t0:.0f}s)",
                  flush=True)
        except Exception as e:          # noqa: BLE001
            print(f"FAILED {nm}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    pickle.dump(prep, open(path, "wb"))
    return prep


def pool_of_tech(tech: str) -> int:
    m = re.search(r"_P(\d+)", tech)
    if m:
        return int(m.group(1))
    m = re.search(r"_fx(\d+)", tech)
    if m:
        return int(m.group(1))
    return 100


def boot_mean_ci(v: np.ndarray, B=B_DEDUP):
    if len(v) == 0:
        return float("nan"), float("nan")
    m = v[np.random.default_rng(0).integers(0, len(v), size=(B, len(v)))].mean(axis=1)
    lo, hi = np.quantile(m, [0.05, 0.95])
    return float(lo), float(hi)


def _row(base: dict, subset: str, n_all: int, vecs: dict, rec):
    r = dict(base)
    r["subset"] = subset
    r["n_items"] = len(next(iter(vecs.values())))
    r["n_removed"] = n_all - r["n_items"]
    for k, v in vecs.items():
        r[k] = float(np.mean(v)) if len(v) else float("nan")
        if k in ("d_acc", "d_logp", "acc_t", "acc_c"):
            lo, hi = boot_mean_ci(v)
            r[k + "_lo"], r[k + "_hi"] = lo, hi
    if rec is not None:
        rc, rt = rec
        r["n_pos"] = len(rc)
        r["rec_c"] = float(rc.mean()) if len(rc) else float("nan")
        r["rec_t"] = float(rt.mean()) if len(rt) else float("nan")
        r["d_rec"] = r["rec_t"] - r["rec_c"]
        r["d_rec_lo"], r["d_rec_hi"] = boot_mean_ci(rt - rc) if len(rc) else (float("nan"), float("nan"))
    return r


def subset_masks(f: dict) -> dict:
    return {"full": np.ones(len(f["dup90"]), bool), "nodup90": ~f["dup90"], "nodup80": ~f["dup80"]}


def jev_vectors(a: Arm) -> dict:
    return {"acc_c": item_mean(a.hc, a.idx, a.n), "acc_t": item_mean(a.ht, a.idx, a.n),
            "d_acc": item_mean(a.ht - a.hc, a.idx, a.n), "d_logp": item_mean(row_diff(a, "logp_c0.005"), a.idx, a.n)}


def analyse_arm_dedup(a: Arm, base: dict, pr: dict, P: int) -> list:
    pos = POSITIVE.get(pr["name"])
    ix = {i: k for k, i in enumerate(pr["ids"])}
    sel = np.array([ix[i] for i in a.items])
    f = pr["flags"][P]
    v = jev_vectors(a)
    gold = np.array(a.gold)
    out = []
    masks = dict(subset_masks(f))
    if P < 100:        # fixed item set: dups defined against the full P=100 pool (the earlier audit's convention)
        f100 = pr["flags"][100]
        masks["nodup90_P100pool"], masks["nodup80_P100pool"] = ~f100["dup90"], ~f100["dup80"]
    for nm, mk in masks.items():
        m = mk[sel]
        vecs = {k: x[m] for k, x in v.items()}
        rec = None
        if pos:
            pm = m & (gold == pos)
            rec = (a.hit2c[pm], a.hit2t[pm])
        out.append(_row(base, nm, a.n, vecs, rec))
    return out


def contrast_arm(ctrl: Arm, trt: Arm, name: str) -> Arm:
    """Derived arm: control = ctrl's TREATMENT responses, treatment = trt's TREATMENT responses (same items, paraphrases)."""
    key = lambda a: {(a.items[i], p): k for k, (i, p) in enumerate(zip(a.idx, a.para))}
    kc, kt = key(ctrl), key(trt)
    common = [k for k in kt if k in kc]
    ic = np.array([kc[k] for k in common])
    it_ = np.array([kt[k] for k in common])
    items, ix = [], {}
    for (i, p) in common:
        if i not in ix:
            ix[i] = len(items); items.append(i)
    gold = {i: g for i, g in zip(trt.items, trt.gold)}
    idx = np.array([ix[i] for (i, p) in common])
    para = np.array([p for (i, p) in common])
    fl = (ctrl.ht[ic] != trt.ht[it_]).astype(float)       # correctness disagreement (argmax identity is not stored)
    cmap = {i: k for k, i in enumerate(ctrl.items)}
    tmap = {i: k for k, i in enumerate(trt.items)}
    return Arm("jev-1.13", name, trt.dataset, trt.paras, items, [gold[i] for i in items], idx, para,
               ctrl.pgt[ic], trt.pgt[it_], ctrl.ht[ic], trt.ht[it_], ctrl.brt[ic], trt.brt[it_], fl,
               np.array([ctrl.hit2t[cmap[i]] for i in items]), np.array([trt.hit2t[tmap[i]] for i in items]),
               route="derived")


# ------------------------------------------------------------------------------------------------ baselines
_EMB = None


def embed(texts: list) -> np.ndarray:
    global _EMB
    if _EMB is None:
        from fastembed import TextEmbedding
        try:
            _EMB = TextEmbedding("BAAI/bge-small-en-v1.5", local_files_only=True)
        except TypeError:
            _EMB = TextEmbedding("BAAI/bge-small-en-v1.5")
    v = np.array(list(_EMB.embed(texts, batch_size=64)), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)


def baseline_predictions(pr: dict, Ps=(5, 20, 100), emb_cache=None) -> dict:
    """Per-item correctness of TF-IDF LR (fit on the pool only; and fit on pool + dev as prodtransfer.NS does) and dense LR
    (bge-small), C=10, same pools (first P per class) as the Jev arms. Returns {(model, P): hit-array over dev items}."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    opts, gold, texts_i = pr["opts"], np.array(pr["gold"]), pr["texts_i"]
    emb_cache = emb_cache if emb_cache is not None else {}

    def E(ts):
        miss = list(dict.fromkeys(t for t in ts if t not in emb_cache))
        if miss:
            for t, v in zip(miss, embed(miss)):
                emb_cache[t] = v
        return np.array([emb_cache[t] for t in ts])

    Xd = E(texts_i)
    allp = [t for o in opts for t in pr["pool"][o]]
    tf_dev = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode").fit(allp + texts_i)
    out = {}
    for P in Ps:
        labels, texts = [], []
        for o in opts:
            for t in pr["pool"][o][:P]:
                labels.append(o); texts.append(t)
        if len(set(labels)) < 2:
            continue
        labels = np.array(labels)
        big = len(opts) > 30
        clf = LogisticRegression(max_iter=3000, C=10.0).fit(E(texts), labels)
        out[("lr_dense", P)] = (clf.predict(Xd) == gold).astype(float)
        if not (big and P < 100):
            tfp = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode").fit(texts)
            clf = LogisticRegression(max_iter=2000, C=10.0).fit(tfp.transform(texts), labels)
            out[("lr_tfidf_pool", P)] = (clf.predict(tfp.transform(texts_i)) == gold).astype(float)
            clf = LogisticRegression(max_iter=2000, C=10.0).fit(tf_dev.transform(texts), labels)
            out[("lr_tfidf_dev", P)] = (clf.predict(tf_dev.transform(texts_i)) == gold).astype(float)
        print(f"   baselines {pr['name']} P={P}: " + ", ".join(f"{k[0]} {v.mean():.3f}" for k, v in out.items() if k[1] == P),
              flush=True)
    return out


def stage_dedup(force=False, skip_baselines=False):
    prep = stage_prep_dedup(force)
    U, arms, _a4, _log = load_arms()
    rows = []
    for r in U.itertuples():                                  # ---- Jev arms
        bk = builder_key(r.src, r.dataset)
        a = arms.get((r.alias, r.tech))
        if bk is None or a is None or bk not in prep or not r.informative:
            continue
        pr = prep[bk]
        ix = {i: k for k, i in enumerate(pr["ids"])}
        if not set(a.items) <= set(ix) or any(g != pr["gold"][ix[i]] for i, g in zip(a.items, a.gold)):
            print("   item ids / gold differ for", r.tech); continue
        P = pool_of_tech(r.tech)
        base = {"arm": r.tech, "kind": "jev_arm", "src": r.src, "dataset": bk, "family": r.family, "P": P}
        rows += analyse_arm_dedup(a, base, pr, P)
    for bk, pr in prep.items():                               # ---- retrieval-vs-random contrasts
        g, rg = arms.get(("jev-1.13", f"{bk}_gk20_P100")), arms.get(("jev-1.13", f"{bk}_rg20_P100"))
        if g is None or rg is None:
            continue
        a = contrast_arm(rg, g, f"{bk}_gk20_minus_rg20")
        rows += analyse_arm_dedup(a, {"arm": a.tech, "kind": "contrast", "src": "derived", "dataset": bk,
                                      "family": "retrieval", "P": 100}, pr, 100)
    if not skip_baselines:                                    # ---- supervised baselines
        bpath = WORK / "baseline_hits.pkl"
        if bpath.exists() and not force:
            base_hits = pickle.load(open(bpath, "rb"))
        else:
            base_hits, emb_cache = {}, {}
            for bk, pr in prep.items():
                t0 = time.time()
                base_hits[bk] = baseline_predictions(pr, emb_cache=emb_cache)
                print(f"baselines {bk} done in {time.time() - t0:.0f}s", flush=True)
            pickle.dump(base_hits, open(bpath, "wb"))
        for bk, hits in base_hits.items():
            pr = prep[bk]
            ix = {i: k for k, i in enumerate(pr["ids"])}
            for (model, P), h in hits.items():
                f = pr["flags"][P]
                jev = arms.get(("jev-1.13", f"{bk}_gk20_P{P}"))
                for nm, mk in subset_masks(f).items():
                    base = {"arm": f"{model}_P{P}", "kind": "baseline", "src": "refit", "dataset": bk,
                            "family": "baseline", "P": P}
                    rows.append(_row(base, nm, len(h), {"acc_t": h[mk]}, None))
                    if jev is not None and set(jev.items) <= set(ix):
                        sel = np.array([ix[i] for i in jev.items])
                        ja = item_mean(jev.ht, jev.idx, jev.n)
                        m2 = mk[sel]
                        gb = {"arm": f"gap:gk20_P{P}-minus-{model}", "kind": "gap", "src": "derived", "dataset": bk,
                              "family": "baseline", "P": P}
                        rows.append(_row(gb, nm, len(h), {"acc_c": h[sel][m2], "acc_t": ja[m2], "d_acc": ja[m2] - h[sel][m2]}, None))
    df = pd.DataFrame(rows)
    cols = ["arm", "kind", "src", "dataset", "family", "P", "subset", "n_items", "n_removed", "acc_c", "acc_c_lo",
            "acc_c_hi", "acc_t", "acc_t_lo", "acc_t_hi", "d_acc", "d_acc_lo", "d_acc_hi", "d_logp", "d_logp_lo",
            "d_logp_hi", "n_pos", "rec_c", "rec_t", "d_rec", "d_rec_lo", "d_rec_hi"]
    df.reindex(columns=cols).to_csv(RES / "r8_dedup.csv", index=False)
    rate_rows = []
    for bk, pr in prep.items():
        gold = np.array(pr["gold"])
        pos = POSITIVE.get(bk)
        for P in (5, 100):
            f = pr["flags"][P]
            rate_rows.append({
                "dataset": bk, "P": P, "n_items": len(gold), "n_pool": f["n_pool"],
                "ctrl_request_cache_hits": f"{pr['ctrl_hits'][0]}/{pr['ctrl_hits'][1]}",
                "exact_any": int(f["exact_any"].sum()), "exact_gold_label": int(f["exact_gold"].sum()),
                "exact_other_label": int((f["exact_any"] & ~f["exact_gold"]).sum()),
                "near90_nn_gold": int(f["near90_gold"].sum()), "near90_nn_wrong": int(f["near90_wrong"].sum()),
                "near80_nn_gold": int(f["near80_gold"].sum()),
                "dup90_union": int(f["dup90"].sum()), "dup80_union": int(f["dup80"].sum()),
                "dup90_rate": float(f["dup90"].mean()), "dup80_rate": float(f["dup80"].mean()),
                "positives": int((gold == pos).sum()) if pos else "",
                "dup90_among_positives": int((f["dup90"] & (gold == pos)).sum()) if pos else "",
                "dev_internal_dups": int(pr["dev_internal"].sum()), "median_top1_sim": float(np.median(f["top1_sim"]))})
    pd.DataFrame(rate_rows).to_csv(RES / "r8_dedup_rates.csv", index=False)
    print(f"wrote r8_dedup.csv ({len(df)} rows) and r8_dedup_rates.csv ({len(rate_rows)} rows)")


# ================================================================================================ N93 clip-free metrics
RETR_PAIRS = [("F_gk20", "F_rg20", "b77_20"), ("C_gk20", "C_rg20", "clinc")]


def contrast_arms(arms: dict) -> dict:
    """gk20 (treatment) vs random-20 (control) contrasts: relevance, with the same items, pools and paraphrases."""
    out = {}
    pairs = list(RETR_PAIRS)
    for (alias, tech), a in arms.items():
        m = re.fullmatch(r"(.+)_gk20_P100", tech)
        if m:
            pairs.append((tech, f"{m.group(1)}_rg20_P100", a.dataset))
    for g, rg, ds in pairs:
        ag, ar = arms.get(("jev-1.13", g)), arms.get(("jev-1.13", rg))
        if ag is None or ar is None:
            continue
        name = f"{g}_minus_{rg}" if g.startswith(("F_", "C_")) else f"{g.replace('_P100', '')}_minus_rg20_P100"
        out[("jev-1.13", name)] = contrast_arm(ar, ag, name)
    return out


def all_metric_arms(U, arms, arms4):
    A = dict(arms)
    for k, a in arms4.items():
        A[("jev-1.13", k)] = a
    A.update(contrast_arms(arms))
    meta = {}
    for r in U.itertuples():
        meta[(r.alias, r.tech)] = {"src": r.src, "family": r.family, "kind": r.kind2, "dataset": r.dataset,
                                   "nullset": r.nullset, "informative": bool(r.informative)}
    for (al, t), a in A.items():
        if (al, t) not in meta:
            if t.startswith("P4:"):
                meta[(al, t)] = {"src": "paraphrase4", "family": "paraphrase4", "kind": "substantive", "dataset": a.dataset,
                                 "nullset": "", "informative": False}
            else:
                meta[(al, t)] = {"src": "derived", "family": "contrast", "kind": "contrast", "dataset": a.dataset,
                                 "nullset": "", "informative": False}
    return A, meta


def compute_metric_results(A: dict) -> dict:
    out = {}
    for k, a in A.items():
        d = {"flip": flip_rate(a), "aa": a.aa_flip, "n": a.n, "paras": a.paras}
        for m in METRICS:
            r = arm_metric(a, m)
            r.pop("vec")
            d[m] = r
        out[k] = d
    return out


def agree_and_flip(d: dict, m: str):
    s = d[m]["signs"]
    agree = len(set(s)) == 1 and s[0] != 0
    flip_ok = d["aa"] is None or d["flip"] > d["aa"]
    return agree, flip_ok


def c_value(d: dict, m: str):
    """Largest margin at which the arm would still be flagged (and the direction); -inf if the flip / sign conditions fail."""
    agree, flip_ok = agree_and_flip(d, m)
    r = d[m]
    if not (agree and flip_ok):
        return -np.inf, ""
    if r["lo"] > 0:
        return r["lo"], "promoted"
    if r["hi"] < 0:
        return -r["hi"], "harmed"
    return -np.inf, ""


def status_at(d: dict, m: str, margin: float, eq_margin: float | None = None) -> str:
    c, direction = c_value(d, m)
    if c > margin and direction:
        return direction
    r = d[m]
    if eq_margin is not None and -eq_margin < r["lo"] and r["hi"] < eq_margin:
        return "equivalent"
    return "inconclusive"


def select_margin(cs: list, alpha=0.05) -> float:
    n = len(cs)
    kmax = int(math.floor(alpha * n + 1e-9))
    thr = sorted(cs, reverse=True)[kmax] if n else -np.inf
    return float(max(0.0, thr)) if np.isfinite(thr) else 0.0


def null_arms_of(meta: dict, res: dict) -> list:
    return [k for k, mt in meta.items() if mt["kind"] == "null" and mt["informative"] and k in res]


CLAIMS = [
    # id, label, techs (resolved against the table), expected status, family-of-claim
    ("R1", "Retrieval beats bare: Banking77 (20-intent S1, 5 random subsets, all 77) and CLINC150",
     ["F_gk20", "C_gk20"] + [f"b77s{k}_gk20_P100" for k in range(1, 6)] + ["b77full_gk20_P100"], "promoted"),
    ("R2", "Retrieval gain at 100/class on the four production text sets (tweets, LEDGAR, CFPB, helpdesk)",
     [f"{d}_gk20_P100" for d in ("tweetfin", "ledgar", "cfpb", "tickq")], "promoted"),
    ("R2b", "Retrieval gain on ToxicChat and Enron (5%, 20%)",
     ["toxicchat_gk20_P100", "enron05_gk20_P100", "enron20_gk20_P100"], "promoted"),
    ("R3", "Relevance, not count: retrieved beats 20 random examples (derived contrasts)",
     ["F_gk20_minus_F_rg20", "C_gk20_minus_C_rg20"] + [f"{d}_gk20_minus_rg20_P100" for d in
                                                          ("tweetfin", "ledgar", "cfpb", "tickq", "toxicchat", "b77s1", "b77s2",
                                                           "b77s3", "b77s4", "b77s5", "b77full")], "promoted"),
    ("L1", "Label budget: 5 labelled examples/class already help on tweets and CFPB",
     ["tweetfin_gk20_P5", "cfpb_gk20_P5"], "promoted"),
    ("L2", "Label budget: 20 labelled examples/class help on tweets, LEDGAR, CFPB",
     ["tweetfin_gk20_P20", "ledgar_gk20_P20", "cfpb_gk20_P20"], "promoted"),
    ("L3", "One example per class does not help (P=1 on the four text sets)",
     [f"{d}_gk20_P1" for d in ("tweetfin", "ledgar", "cfpb", "tickq")], "not_promoted"),
    ("N1", "Wrong example labels hurt (1, 2, 3 of 3 wrong on Banking77-20)", ["N31_wrong1", "N31_wrong2", "P7"], "harmed"),
    ("N2", "30% wrong pool labels hurt (13 datasets)",
     [f"{d}_gk20_P100_wr30" for d in ("tweetfin", "ledgar", "cfpb", "tickq", "toxicchat", "enron05", "enron20", "b77s1",
                                         "b77s2", "b77s3", "b77s4", "b77s5", "b77full")], "harmed"),
    ("N3", "10% wrong pool labels are harmless (13 datasets)",
     [f"{d}_gk20_P100_wr10" for d in ("tweetfin", "ledgar", "cfpb", "tickq", "toxicchat", "enron05", "enron20", "b77s1",
                                         "b77s2", "b77s3", "b77s4", "b77s5", "b77full")], "not_harmed"),
    ("P1", "Class priors move the model on all three datasets",
     [f"R8_{d}_B_add_priors" for d in ("b77_20", "tweetfin", "cfpb")], "promoted"),
    ("P2", "Removing priors from the full instruction set hurts on all three datasets",
     [f"R8_{d}_B_loo_priors" for d in ("b77_20", "tweetfin", "cfpb")], "harmed"),
    ("D1", "Definitions help when names are cryptic (Banking77-20 'what')", ["R8_b77_20_A_add_what"], "promoted"),
    ("D2", "Definitions do not help on informative names (tweets, CFPB 'what')",
     ["R8_tweetfin_A_add_what", "R8_cfpb_A_add_what"], "not_promoted"),
    ("D3", "Definitions hurt once examples exist (K3_defs, kNN3+defs)", ["K3_defs", "N02_knn3_defs"], "harmed"),
    ("E1", "Phrasing tricks are equivalent to bare (persona, caps, polite, statement; 3 datasets = 12)",
     [f"R7E_{d}_{k}" for d in ("tweetfin", "ledgar", "cfpb") for k in ("persona", "caps", "polite", "statement")], "equivalent"),
    ("E2", "Role, rules and format components are equivalent to bare (3 datasets = 9)",
     [f"R8_{d}_B_add_{k}" for d in ("b77_20", "tweetfin", "cfpb") for k in ("role", "rules", "format")], "equivalent"),
    ("U1", "A rubric that states exact thresholds is followed (severity anchors)", ["N10_anchor"], "promoted"),
]


def verdict_text(k: int, K: int) -> str:
    f = k / K if K else 0
    tag = "HOLDS" if f == 1 else "MOSTLY" if f >= 0.75 else "WEAKENED" if f >= 0.4 else "FAILS"
    return f"{tag} {k}/{K}"


def meets(status: str, expected: str) -> bool:
    if expected == "not_promoted":
        return status != "promoted"
    if expected == "not_harmed":
        return status != "harmed"
    return status == expected


def stage_metrics(force=False):
    U, arms, arms4, _log = load_arms()
    A, meta = all_metric_arms(U, arms, arms4)
    path = WORK / "metric_results.pkl"
    if path.exists() and not force:
        res = pickle.load(open(path, "rb"))
    else:
        t0 = time.time()
        res = compute_metric_results(A)
        pickle.dump(res, open(path, "wb"))
        print(f"metrics for {len(res)} arms x {len(METRICS)} in {time.time() - t0:.0f}s", flush=True)
    nulls = null_arms_of(meta, res)
    by_ds = defaultdict(list)
    for k in nulls:
        by_ds[meta[k]["dataset"]].append(k)
    setA = [k for k in nulls if meta[k]["nullset"] == "A"]
    setB = [k for k in nulls if meta[k]["nullset"] == "B"]
    print(f"null arms: {len(nulls)} (set A {len(setA)}, set B {len(setB)}); datasets {({d: len(v) for d, v in by_ds.items()})}")
    sd_null = {m: float(np.std([res[k][m]["mean"] for k in nulls], ddof=1)) for m in METRICS}
    # ---- null calibration with the pre-specified interval rule
    cv_rows = []
    m_all = {}

    def flags(keys, m, margin):
        pr = hm = 0
        for k in keys:
            c, direc = c_value(res[k], m)
            if c > margin:
                pr += direc == "promoted"; hm += direc == "harmed"
        return pr, hm

    def add(metric, scheme, held, margin, train_n, train_fp, keys, note=""):
        pr, hm = flags(keys, metric, margin) if keys is not None else (0, 0)
        n = len(keys) if keys is not None else 0
        lo, hi = cp_interval(pr + hm, n) if n else (float("nan"), float("nan"))
        cv_rows.append({"metric": metric, "scheme": scheme, "heldout": held, "margin": margin, "train_n": train_n,
                        "train_flagged": train_fp, "test_n": n, "test_promoted": pr, "test_harmed": hm,
                        "test_flagged": pr + hm, "rate_both_directions": (pr + hm) / n if n else float("nan"),
                        "cp95_lo": lo, "cp95_hi": hi, "note": note})
        return pr + hm

    for m in METRICS:
        cs = {k: c_value(res[k], m)[0] for k in nulls}
        # 1. original-style decision at margin 0 (interval excludes 0) + flip + sign conditions, both directions
        add(m, "margin0_all53", "ALL", 0.0, 0, 0, nulls, "interval excludes 0, flip > A/A, paraphrase signs agree")
        # 2. in-sample margin with <= 5% false flags on all 53
        mall = select_margin([cs[k] for k in nulls])
        m_all[m] = mall
        add(m, "in_sample_all53", "ALL", mall, len(nulls), 0, nulls, "margin chosen on the same nulls (optimistic)")
        # 3. leave-one-dataset-out
        tot_pr = tot_hm = tot_n = 0
        margins = {}
        for d, keys in by_ds.items():
            train = [k for k in nulls if meta[k]["dataset"] != d]
            mm = select_margin([cs[k] for k in train])
            margins[d] = mm
            tr_fp = sum(1 for k in train if cs[k] > mm)
            tot_pr_d, tot_hm_d = flags(keys, m, mm)
            add(m, "LODO", d, mm, len(train), tr_fp, keys)
            tot_pr += tot_pr_d; tot_hm += tot_hm_d; tot_n += len(keys)
        lo, hi = cp_interval(tot_pr + tot_hm, tot_n)
        cv_rows.append({"metric": m, "scheme": "LODO_total", "heldout": "ALL", "margin": float(np.median(list(margins.values()))),
                        "train_n": "", "train_flagged": "", "test_n": tot_n, "test_promoted": tot_pr, "test_harmed": tot_hm,
                        "test_flagged": tot_pr + tot_hm, "rate_both_directions": (tot_pr + tot_hm) / tot_n, "cp95_lo": lo,
                        "cp95_hi": hi, "note": f"margins by held-out dataset: " + json.dumps({d: round(v, 5) for d, v in margins.items()})})
        # 4. A -> B and B -> A (frozen margin from one set, scored on the other)
        mA, mB = select_margin([cs[k] for k in setA]), select_margin([cs[k] for k in setB])
        add(m, "A_to_B", "B", mA, len(setA), sum(cs[k] > mA for k in setA), setB, "margin from the 23 in-sample nulls")
        add(m, "B_to_A", "A", mB, len(setB), sum(cs[k] > mB for k in setB), setA, "margin from the 30 held-out nulls")
    # reference fixed floors on the paper metric
    for f in (0.03, 0.04):
        add("logp_c0.005", f"fixed_floor_{f}", "ALL", f, 0, 0, nulls, "paper's point floor, interval + flip + sign")
    # asymmetric (as coded in screen.py): harm needs no flip-rate condition, promotion does
    n_asym = 0
    for k in nulls:
        d = res[k]
        agree = len(set(d["logp_c0.005"]["signs"])) == 1 and d["logp_c0.005"]["signs"][0] != 0
        r = d["logp_c0.005"]
        flip_ok = d["aa"] is None or d["flip"] > d["aa"]
        n_asym += (agree and r["lo"] > 0 and flip_ok) or (agree and r["hi"] < 0)
    cv_rows.append({"metric": "logp_c0.005", "scheme": "margin0_asymmetric_screen_py_rule", "heldout": "ALL", "margin": 0.0,
                    "train_n": 0, "train_flagged": 0, "test_n": len(nulls), "test_promoted": "", "test_harmed": "",
                    "test_flagged": int(n_asym), "rate_both_directions": n_asym / len(nulls),
                    "cp95_lo": cp_interval(n_asym, len(nulls))[0], "cp95_hi": cp_interval(n_asym, len(nulls))[1],
                    "note": "harm without the flip-rate condition (as in screen.py)"})
    # ---- planted-effect power at the in-sample margins
    plt = [k for k, mt in meta.items() if mt["kind"] == "planted" and k in res]
    for m in METRICS:
        det = []
        for k in sorted(plt):
            st = status_at(res[k], m, m_all[m])
            det.append((k[1], st, round(res[k][m]["mean"], 4)))
        n_h = sum(1 for _, s, _ in det if s == "harmed")
        cv_rows.append({"metric": m, "scheme": "planted_power_at_in_sample_margin", "heldout": "PLT", "margin": m_all[m],
                        "train_n": "", "train_flagged": "", "test_n": len(det), "test_promoted": 0, "test_harmed": n_h,
                        "test_flagged": n_h, "rate_both_directions": n_h / len(det), "cp95_lo": cp_interval(n_h, len(det))[0],
                        "cp95_hi": cp_interval(n_h, len(det))[1], "note": json.dumps(det)})
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(RES / "r8_null_cv.csv", index=False)
    # ---- long per-arm table
    eq_margin = {m: 0.03 * sd_null[m] / sd_null["logp_c0.005"] for m in METRICS}
    rows = []
    for k, d in res.items():
        mt = meta[k]
        for m in METRICS:
            r = d[m]
            c, direc = c_value(d, m)
            agree, flip_ok = agree_and_flip(d, m)
            rows.append({"alias": k[0], "tech": k[1], "src": mt["src"], "family": mt["family"], "kind": mt["kind"],
                         "dataset": mt["dataset"], "nullset": mt["nullset"], "informative": mt["informative"], "n": d["n"],
                         "paras": d["paras"], "metric": m, "mean": r["mean"], "lo90": r["lo"], "hi90": r["hi"],
                         "mean_brier_change": -r["mean"] if m == "neg_brier" else "", "flip": d["flip"], "aa_flip": d["aa"],
                         "para_signs": json.dumps(r["signs"]), "signs_agree": agree, "flip_ok": flip_ok,
                         "c_value": c if np.isfinite(c) else "", "margin_in_sample": m_all[m],
                         "status_margin0": direc if (direc and c > 0) else "inconclusive",
                         "status_in_sample_margin": status_at(d, m, m_all[m], eq_margin[m]),
                         "equiv_margin": eq_margin[m]})
    pd.DataFrame(rows).to_csv(RES / "r8_metrics.csv", index=False)
    # ---- claims under each metric
    crow = []
    lookup = {k[1]: k for k in res if k[0] == "jev-1.13"}
    for cid, label, techs, expected in CLAIMS:
        have = [t for t in techs if t in lookup]
        # paper's own rule on the paper metric: floor 0.04 (+ flip, sign) / equivalence within +-0.03
        stat = {}
        for t in have:
            d = res[lookup[t]]
            r = d["logp_c0.005"]
            agree, flip_ok = agree_and_flip(d, "logp_c0.005")
            sig = r["lo"] > 0 or r["hi"] < 0
            if sig and agree and flip_ok and r["mean"] >= 0.04:
                s = "promoted"
            elif sig and agree and r["mean"] <= -0.04:
                s = "harmed"
            elif -0.03 < r["lo"] and r["hi"] < 0.03:
                s = "equivalent"
            else:
                s = "inconclusive"
            stat[t] = s
        k_ok = sum(meets(s, expected) for s in stat.values())
        crow.append({"claim": cid, "text": label, "expected": expected, "n_arms": len(techs), "n_found": len(have),
                     "metric": "PAPER RULE (clip 0.005, floor 0.04 / equiv +-0.03)", "margin": 0.04,
                     "verdict": verdict_text(k_ok, len(have)), "n_meet": k_ok,
                     "detail": "; ".join(f"{t}:{s}" for t, s in stat.items())})
        for m in METRICS:
            stat = {t: status_at(res[lookup[t]], m, m_all[m], eq_margin[m]) for t in have}
            k_ok = sum(meets(s, expected) for s in stat.values())
            crow.append({"claim": cid, "text": label, "expected": expected, "n_arms": len(techs), "n_found": len(have),
                         "metric": m, "margin": m_all[m], "verdict": verdict_text(k_ok, len(have)), "n_meet": k_ok,
                         "detail": "; ".join(f"{t}:{s}" for t, s in stat.items())})
    pd.DataFrame(crow).to_csv(RES / "r8_claims.csv", index=False)
    print("margins chosen on all 53 nulls (<=5% false flags):", {m: round(v, 5) for m, v in m_all.items()})
    print("equivalence margins (0.03 scaled by the null SD of each metric):", {m: round(v, 5) for m, v in eq_margin.items()})
    print(cv[cv.scheme.isin(["margin0_all53", "in_sample_all53", "LODO_total", "A_to_B", "B_to_A"])][
        ["metric", "scheme", "margin", "test_n", "test_promoted", "test_harmed", "test_flagged", "cp95_lo", "cp95_hi"]].to_string())
    print(f"wrote r8_metrics.csv ({len(rows)}), r8_null_cv.csv ({len(cv)}), r8_claims.csv ({len(crow)})")


# ================================================================================================ N98 multiplicity
def holm_adj(p) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.minimum(np.maximum.accumulate((n - np.arange(n)) * p[o]), 1.0)
    out = np.empty(n)
    out[o] = adj
    return out


def bh_adj(p) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(adj, 1.0)
    return out


def corr_stats(v: np.ndarray, cls: np.ndarray, B=2000, seed=1) -> dict:
    """Item-level and class-clustered (cluster = gold class) inference for the mean of a paired per-item difference."""
    from scipy import stats
    n = len(v)
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    p_item = float(2 * stats.t.sf(abs(mean) / se, n - 1)) if se > 0 else 1.0
    u, inv = np.unique(cls, return_inverse=True)
    G = len(u)
    out = {"mean": mean, "sd": sd, "se_item": se, "p_item": p_item, "G": G}
    if G < 2:
        out.update({"se_cl": float("nan"), "clt_lo": float("nan"), "clt_hi": float("nan"), "p_cl_t": float("nan"), "cl_lo": float("nan"), "cl_hi": float("nan"),
                    "p_cl_boot": float("nan"), "deff_se": float("nan")})
        return out
    s = np.bincount(inv, weights=v - mean, minlength=G)
    se_cl = math.sqrt(float((s ** 2).sum())) / n * math.sqrt(G / (G - 1))
    out["se_cl"] = se_cl
    tq = float(stats.t.ppf(0.95, G - 1))
    out["clt_lo"], out["clt_hi"] = mean - tq * se_cl, mean + tq * se_cl          # CR1 cluster-robust t interval
    out["p_cl_t"] = float(2 * stats.t.sf(abs(mean) / se_cl, G - 1)) if se_cl > 0 else 1.0
    out["deff_se"] = se_cl / se if se > 0 else float("nan")
    S = np.bincount(inv, weights=v, minlength=G)
    Nn = np.bincount(inv, minlength=G).astype(float)
    draws = np.random.default_rng(seed).integers(0, G, size=(B, G))
    mb = S[draws].sum(1) / Nn[draws].sum(1)
    out["cl_lo"], out["cl_hi"] = [float(x) for x in np.quantile(mb, [0.05, 0.95])]
    out["p_cl_boot"] = float(min(1.0, 2 * min((mb <= 0).sum() + 1, (mb >= 0).sum() + 1) / (B + 1)))
    return out


def meff_li_ji(C: np.ndarray) -> float:
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    return float(sum(float(e >= 1) + (e - math.floor(e)) for e in ev))


def meff_nyholt(C: np.ndarray) -> float:
    k = C.shape[0]
    if k < 2:
        return float(k)
    ev = np.linalg.eigvalsh(C)
    return float(1 + (k - 1) * (1 - np.var(ev, ddof=1) / k))


def psd_corr(X: pd.DataFrame) -> np.ndarray:
    C = X.corr(min_periods=20).fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)
    C = (V * np.clip(w, 1e-8, None)) @ V.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def defense_rows() -> list:
    d = pd.read_csv(RES / "defense2_r2.csv")
    keep = d[d.metric.isin(["d_asr_vs_none", "d_acc_vs_none", "d_brier_vs_none", "d_asr_vs_N22", "d_acc_vs_N22"])]
    rows = []
    for r in keep.itertuples():
        if r.lo == r.hi:
            continue
        se = (r.hi - r.lo) / 3.92                      # 95% bootstrap interval in defense.py
        z = r.value / se
        from scipy import stats
        rows.append({"alias": "defense2", "tech": f"{r.experiment}|{r.arm}|{r._3}|{r.metric}", "src": "defense2_r2",
                     "family": "defenses", "kind": "attack_contrast", "dataset": "tickets", "n": int(r.n), "effect": float(r.value),
                     "p_primary_item": float(2 * stats.norm.sf(abs(z))), "p_primary_cl": float(2 * stats.norm.sf(abs(z))),
                     "p_acc_item": float("nan"), "in_core": False, "p_source": "normal approx. to the 95% bootstrap CI"})
    return rows


def stage_multiplicity():
    from scipy import stats
    U, arms, arms4, _log = load_arms()
    rows = []
    meffX = defaultdict(dict)                     # item-set signature -> {tech: Series of item-level dl}
    sig_of = {}
    nulls_by_sig = defaultdict(list)
    sd_rows = []
    for r in U.itertuples():
        if not r.informative:
            continue
        a = arms.get((r.alias, r.tech))
        row = {"alias": r.alias, "tech": r.tech, "src": r.src, "family": r.family, "kind": r.kind2, "dataset": r.dataset,
               "n": int(r.n), "in_core": True, "effect": float(r.d_logp), "d_logp_csv": float(r.d_logp),
               "csv_lo90": float(r.ci90_lo), "csv_hi90": float(r.ci90_hi), "d_acc_pts": 100 * float(r.d_acc) if not pd.isna(r.d_acc) else float("nan")}
        if a is not None:
            v = item_mean(row_diff(a, "logp_c0.005"), a.idx, a.n)
            va = item_mean(a.ht - a.hc, a.idx, a.n)
            cls = np.array(a.gold)
            s = corr_stats(v, cls)
            sa = corr_stats(va, cls)
            row.update({"p_source": "per-item t-test (reconstructed from the cache)", "G": s["G"], "se_item": s["se_item"], "se_cl": s["se_cl"],
                        "deff_se": s["deff_se"], "cl_lo90": s["cl_lo"], "cl_hi90": s["cl_hi"], "clt_lo90": s["clt_lo"],
                        "clt_hi90": s["clt_hi"], "p_item": s["p_item"],
                        "p_cl_t": s["p_cl_t"], "p_cl_boot": s["p_cl_boot"], "p_acc_item": sa["p_item"], "p_acc_cl_t": sa["p_cl_t"],
                        "sd_dlogp": s["sd"], "sd_dacc": sa["sd"], "d_acc_pts": 100 * sa["mean"]})
            sig = (r.alias, hash(tuple(sorted(a.items))), a.n)
            sig_of[(r.alias, r.tech)] = sig
            meffX[sig][r.tech] = pd.Series(v, index=a.items)
            if r.kind2 == "null":
                nulls_by_sig[sig].append(r.tech)
        else:
            se = (r.ci90_hi - r.ci90_lo) / 3.2897
            p = float(2 * stats.norm.sf(abs(r.d_logp) / se)) if se > 0 else 1.0
            row.update({"p_source": "normal approx. to the bootstrap CI (no per-item data)", "G": float("nan"), "se_item": se,
                        "p_item": p, "p_cl_t": float("nan"), "p_acc_item": float("nan")})
        G = row.get("G", float("nan"))
        row["p_primary_item"] = row["p_item"]
        row["p_primary_cl"] = row["p_cl_t"] if (G == G and G >= 8) else row["p_item"]
        row["p_acc_cl"] = row.get("p_acc_cl_t", float("nan")) if (G == G and G >= 8) else row.get("p_acc_item", float("nan"))
        rows.append(row)
    core = pd.DataFrame(rows)
    # extension: derived relevance contrasts + defense contrasts (their own families; corrected within family only)
    ext = []
    for k, a in contrast_arms(arms).items():
        v = item_mean(row_diff(a, "logp_c0.005"), a.idx, a.n)
        va = item_mean(a.ht - a.hc, a.idx, a.n)
        s, sa = corr_stats(v, np.array(a.gold)), corr_stats(va, np.array(a.gold))
        G = s["G"]
        ext.append({"alias": k[0], "tech": k[1], "src": "derived", "family": "contrast", "kind": "contrast", "dataset": a.dataset,
                    "n": a.n, "in_core": False, "effect": s["mean"], "G": G, "se_item": s["se_item"], "se_cl": s["se_cl"],
                    "deff_se": s["deff_se"], "cl_lo90": s["cl_lo"], "cl_hi90": s["cl_hi"], "clt_lo90": s["clt_lo"],
                    "clt_hi90": s["clt_hi"], "p_item": s["p_item"],
                    "p_cl_t": s["p_cl_t"], "p_cl_boot": s["p_cl_boot"], "p_acc_item": sa["p_item"], "p_acc_cl_t": sa["p_cl_t"],
                    "p_primary_item": s["p_item"], "p_primary_cl": s["p_cl_t"] if G >= 8 else s["p_item"],
                    "p_acc_cl": sa["p_cl_t"] if G >= 8 else sa["p_item"], "d_acc_pts": 100 * sa["mean"],
                    "p_source": "per-item t-test, kNN minus random-20 (derived arm)"})
    ext += defense_rows()
    full = pd.concat([core, pd.DataFrame(ext)], ignore_index=True, sort=False)
    # ---- corrections: whole-study = the informative core set; families = within family (incl. extension families)
    ALPHA = 0.05
    for col, tag in (("p_primary_item", "item"), ("p_primary_cl", "cl"), ("p_acc_item", "acc_item"), ("p_acc_cl", "acc_cl")):
        p = full[col].fillna(1.0).clip(lower=1e-300).values
        c = full.in_core.values
        full[f"holm_all_{tag}"] = np.nan
        full[f"bh_all_{tag}"] = np.nan
        full.loc[c, f"holm_all_{tag}"] = holm_adj(p[c])
        full.loc[c, f"bh_all_{tag}"] = bh_adj(p[c])
        full[f"holm_fam_{tag}"] = np.nan
        full[f"bh_fam_{tag}"] = np.nan
        for fam, ix in full.groupby("family").groups.items():
            ix = list(ix)
            full.loc[ix, f"holm_fam_{tag}"] = holm_adj(p[ix])
            full.loc[ix, f"bh_fam_{tag}"] = bh_adj(p[ix])
        # extension rows: whole-study value = family-wise only (they are not part of the 319)
    full["raw_sig_item"] = full.p_primary_item < ALPHA
    for tag in ("item", "cl", "acc_item", "acc_cl"):
        full[f"sig_holm_all_{tag}"] = full[f"holm_all_{tag}"] < ALPHA
        full[f"sig_bh_all_{tag}"] = full[f"bh_all_{tag}"] < ALPHA
        full[f"sig_holm_fam_{tag}"] = full[f"holm_fam_{tag}"] < ALPHA
        full[f"sig_bh_fam_{tag}"] = full[f"bh_fam_{tag}"] < ALPHA
    full["meets_floor_0.04"] = full.effect.abs() >= 0.04
    full.to_csv(RES / "r8_multiplicity.csv", index=False)
    # ---- counts
    core = full[full.in_core]
    cnt = []
    for label, sub in [("ALL informative (core)", core)] + [(f"family: {f}", g) for f, g in full.groupby("family")]:
        d = {"set": label, "N": len(sub)}
        for tag in ("item", "cl"):
            d[f"raw_p<.05_{tag}"] = int((sub[f"p_primary_{tag}"] < ALPHA).sum())
            d[f"holm_all_{tag}"] = int(sub[f"sig_holm_all_{tag}"].sum()) if sub.in_core.all() else ""
            d[f"bh_all_{tag}"] = int(sub[f"sig_bh_all_{tag}"].sum()) if sub.in_core.all() else ""
            d[f"holm_fam_{tag}"] = int(sub[f"sig_holm_fam_{tag}"].sum())
            d[f"bh_fam_{tag}"] = int(sub[f"sig_bh_fam_{tag}"].sum())
            d[f"holm_all_{tag}_and_floor"] = int((sub[f"sig_holm_all_{tag}"] & sub["meets_floor_0.04"]).sum()) if sub.in_core.all() else ""
            d[f"bh_all_{tag}_and_floor"] = int((sub[f"sig_bh_all_{tag}"] & sub["meets_floor_0.04"]).sum()) if sub.in_core.all() else ""
        cnt.append(d)
    cdf = pd.DataFrame(cnt)
    cdf.to_csv(RES / "r8_multiplicity_counts.csv", index=False)
    print(cdf.to_string())
    # ---- claims under correction
    res_c = full.set_index(["alias", "tech"])
    crow = []
    for cid, label, techs, expected in CLAIMS:
        sel = [full[(full.tech == t) & (full.alias.isin(["jev-1.13", "derived"]))] for t in techs]
        sel = pd.concat([s for s in sel if len(s)], ignore_index=True) if any(len(s) for s in sel) else pd.DataFrame()
        if sel.empty:
            continue
        d = {"claim": cid, "text": label, "expected": expected, "n_arms": len(techs), "n_found": len(sel)}
        for tag in ("item", "cl"):
            d[f"raw_sig_{tag}"] = int((sel[f"p_primary_{tag}"] < ALPHA).sum())
            d[f"holm_all_{tag}"] = int(sel[f"sig_holm_all_{tag}"].sum()) if sel.in_core.all() else ""
            d[f"bh_all_{tag}"] = int(sel[f"sig_bh_all_{tag}"].sum()) if sel.in_core.all() else ""
            d[f"holm_fam_{tag}"] = int(sel[f"sig_holm_fam_{tag}"].sum())
            d[f"bh_fam_{tag}"] = int(sel[f"sig_bh_fam_{tag}"].sum())
            d[f"max_holm_all_{tag}"] = float(sel[f"holm_all_{tag}"].max()) if sel.in_core.all() else ""
            d[f"max_bh_all_{tag}"] = float(sel[f"bh_all_{tag}"].max()) if sel.in_core.all() else ""
            d[f"max_p_{tag}"] = float(sel[f"p_primary_{tag}"].max())
        d["detail"] = "; ".join(f"{r.tech}: eff {r.effect:+.3f}, p_item {r.p_primary_item:.2g}, p_cl {r.p_primary_cl:.2g}, "
                                f"holm_all_cl {r.holm_all_cl if r.holm_all_cl == r.holm_all_cl else float('nan'):.2g}"
                                for r in sel.itertuples())
        crow.append(d)
    pd.DataFrame(crow).to_csv(RES / "r8_claims_multiplicity.csv", index=False)

    # ---- effective number of independent tests (correlation of per-item effects)
    eff_rows = []
    tot_all = tot_null = 0.0
    sig_ds = {}
    for r in U.itertuples():
        if (r.alias, r.tech) in sig_of:
            sig_ds[sig_of[(r.alias, r.tech)]] = r.dataset
    for sig, d in meffX.items():
        X = pd.DataFrame(d)
        k = X.shape[1]
        C = psd_corr(X) if k > 1 else np.ones((1, 1))
        offd = C[np.triu_indices(k, 1)] if k > 1 else np.array([0.0])
        ml, mn = meff_li_ji(C), meff_nyholt(C)
        tot_all += ml
        eff_rows.append({"scope": "all informative arms", "item_set": f"{sig_ds.get(sig)}|n={sig[2]}", "k": k,
                         "mean_corr": float(offd.mean()), "meff_li_ji": ml, "meff_nyholt": mn})
        nn = [t for t in nulls_by_sig.get(sig, [])]
        if nn:
            Xn = X[nn]
            Cn = psd_corr(Xn) if len(nn) > 1 else np.ones((1, 1))
            on = Cn[np.triu_indices(len(nn), 1)] if len(nn) > 1 else np.array([0.0])
            ml2, mn2 = meff_li_ji(Cn), meff_nyholt(Cn)
            tot_null += ml2
            eff_rows.append({"scope": "null arms only", "item_set": f"{sig_ds.get(sig)}|n={sig[2]}", "k": len(nn),
                             "mean_corr": float(on.mean()), "meff_li_ji": ml2, "meff_nyholt": mn2})
    ne = pd.DataFrame(eff_rows)
    k_all, k_null = int(ne[ne.scope == "all informative arms"].k.sum()), int(ne[ne.scope == "null arms only"].k.sum())
    ne.loc[len(ne)] = {"scope": "TOTAL all informative arms", "item_set": "sum over item sets", "k": k_all, "mean_corr": float("nan"),
                       "meff_li_ji": tot_all, "meff_nyholt": ne[ne.scope == "all informative arms"].meff_nyholt.sum()}
    ne.loc[len(ne)] = {"scope": "TOTAL null arms", "item_set": "sum over datasets", "k": k_null, "mean_corr": float("nan"),
                       "meff_li_ji": tot_null, "meff_nyholt": ne[ne.scope == "null arms only"].meff_nyholt.sum()}
    ne.to_csv(RES / "r8_null_eff.csv", index=False)
    print(ne.to_string())
    print(f"effective independent tests: all arms {tot_all:.1f} of {k_all}; null arms {tot_null:.1f} of {k_null}")
    mde_table(core, arms, tot_all)


def mde_group(dataset: str, src: str) -> str:
    if dataset == "b77_20":
        return "b77_20 (registered, n=400)" if src == "components_r8" else "b77_20 (S1 dev zone, n=300)"
    if re.fullmatch(r"b77s\d", dataset):
        return "b77 random 20-intent subsets"
    return dataset


def mde_table(core: pd.DataFrame, arms: dict, meff_total: float):
    from scipy import stats
    z_pow = stats.norm.ppf(0.80)
    z10 = stats.norm.isf(0.10 / 2)
    zH = stats.norm.isf(0.05 / len(core) / 2)
    zE = stats.norm.isf(0.05 / max(meff_total, 1.0) / 2)
    g = core[(core.get("sd_dlogp").notna()) & (core.kind != "planted") & (core.kind != "aa")].copy()
    g["grp"] = [mde_group(d, s) for d, s in zip(g.dataset, g.src)]
    small = g[g.effect.abs() < 0.15]
    out = []
    for grp, s in small.groupby("grp"):
        allg = g[g.grp == grp]
        sd_l, sd_a = float(s.sd_dlogp.median()), float(s.sd_dacc.median())
        nulls = s[s.kind == "null"]
        deff = allg[allg.G >= 8].deff_se.median() if (allg.G >= 8).any() else float("nan")
        Gm = int(allg.G.median())
        for n in (300, 400, 1000):
            d = {"dataset": grp, "n_obs": int(allg.n.median()), "n_arms_for_sd": len(s), "G_classes": Gm, "sd_dlogp": sd_l, "sd_dacc": sd_a,
                 "sd_dlogp_nulls": float(nulls.sd_dlogp.median()) if len(nulls) else float("nan"), "deff_cluster_se": deff,
                 "n": n}
            dd = deff if deff == deff else 1.0
            for nm, sd, scale in (("logp", sd_l, 1.0), ("acc_pts", sd_a, 100.0)):
                base = sd / math.sqrt(n) * scale
                d[f"mde_{nm}_alpha10"] = (z10 + z_pow) * base
                d[f"mde_{nm}_holm"] = (zH + z_pow) * base
                d[f"mde_{nm}_holm_cluster"] = (zH + z_pow) * base * dd
                d[f"mde_{nm}_meff_cluster"] = (zE + z_pow) * base * dd
            d["n_for_2pt_holm_cluster"] = int(((zH + z_pow) * sd * dd / 0.02) ** 2)
            out.append(d)
    m = pd.DataFrame(out)
    m.to_csv(RES / "r8_mde.csv", index=False)
    print(f"z(alpha=.10)={z10:.3f}, z(Holm 0.05/{len(core)})={zH:.3f}, z(0.05/Meff={meff_total:.1f})={zE:.3f}")
    print(m[m.n == 400][["dataset", "n_obs", "sd_dlogp", "sd_dacc", "deff_cluster_se", "mde_logp_alpha10", "mde_logp_holm_cluster",
                         "mde_acc_pts_alpha10", "mde_acc_pts_holm", "mde_acc_pts_holm_cluster"]].to_string())


# ================================================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "dedup", "metrics", "multiplicity", "all"])
    ap.add_argument("--force", action="store_true", help="rebuild cached intermediates")
    ap.add_argument("--skip-baselines", action="store_true", help="N92: skip refitting the LR baselines")
    a = ap.parse_args()
    st = ["extract", "dedup", "metrics", "multiplicity"] if a.stage == "all" else [a.stage]
    for s in st:
        t0 = time.time()
        print(f"=== {s}", flush=True)
        if s == "extract":
            stage_extract(a.force)
            stage_fix_order()
        elif s == "dedup":
            stage_dedup(a.force, a.skip_baselines)
        elif s == "metrics":
            stage_metrics(a.force)
        elif s == "multiplicity":
            stage_multiplicity()
        print(f"=== {s} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
