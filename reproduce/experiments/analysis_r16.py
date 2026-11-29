"""Round 16: FREE, EXPLORATORY (post hoc) re-analyses requested by the v9 reviews (E3a and the free half of E1).

NO API CALL, EVER.  The response cache is opened read-only (SQLite URI mode=ro, through stages.gate.ROCache or a plain mode=ro
connection); a miss is skipped, never fetched; no API key is loaded (config.load_env is never called); and a socket guard
installed before any project import refuses every outbound network connection (HF datasets and models are read offline).

    python experiments/analysis_r16.py extract   # verify the freeze chains, read Run 4 X3 / Run 5 dose / Run 6 drift rows and
                                                 # every identical-resend (rep >= 1) pair in the observation log -> work pickle
    python experiments/analysis_r16.py e3a       # wrong-label dose in accuracy, gold log-probability, gold log-odds and margin;
                                                 # strata by bare top-1 probability; normalised sensitivity per model; d1-ultra
    python experiments/analysis_r16.py e1        # A/A: observed re-send contrasts, permutation size of the confirmatory
                                                 # bootstrap rule (class and item clusters), other A/A sets, a sign-flip stress test
    python experiments/analysis_r16.py all       # extract + e3a + e1

E3a (wrong-label dose).
  Run 4 X3 (Jev 1.13; MASSIVE, LEDGAR, MetaTool; the 1,057 items with exactly 3 gold-labelled examples shown; paraphrases 0, 1):
    bare = the Run 4 X1 bare call (dense5 control), k0 = clean display (a0), relabel to distinct rivals R1-R3, to one rival
    (R1, S2, S3) and delete D1-D3, all from stages.run4's own builders.
  Run 5 (MASSIVE, MetaTool; the 498 feasible items of the first 300 per dataset; Run 3's dose rule): Jev 1.13 (the cached
    reference), Jev 1.14 (minimal tier: k = 3 only, the first 150 feasible items per dataset, paraphrase 0) and the six standard-
    tier vendor models (k = 1, 2, 3; paraphrases 0, 1). bare = the R2a cell's control (the bare call on the same items).
  Metrics per item (paraphrase-averaged): accuracy (the frozen first-max hit rule), mean log p_gold with p floored at 1e-6, gold
    log-odds log(p/(1-p)) with p clipped to [1e-6, 1-1e-6], and the decision margin log p_gold - log max_{other} p (floor 1e-6;
    > 0 exactly when the item is right). Curvature c12 = (k1-k2) - (k0-k1), c23 = (k2-k3) - (k1-k2): > 0 = losses accelerate
    (convex dose curve). Strata: the bare call's top-1 probability (mean over paraphrases), fixed bins (< 0.5, 0.5-0.8, > 0.8)
    and terciles within dataset. Normalised sensitivity: (clean - k3) / (clean - bare), a ratio of dataset-equal means, in
    accuracy, log p_gold and margin units; Jev 1.13 minus model on the same items with the same bootstrap draws.
  Intervals: 90%, gold-class clusters resampled within dataset (10,000 draws), pooled = dataset-equal mean of the datasets' draws.

E1 (A/A).
  Run 6's drift arm: on the first 150 Run 6 items per dataset, the five placement-A requests (clean, dist 2, dist 3, same 2,
    same 3) Run 4 sent (rep 0, cached) were re-sent by Run 6 (rep 1): 450 items x 2 paraphrases x 5 request types. Observed
    A/A contrasts use the paper's rule (paired paraphrase-averaged item accuracy, cluster bootstrap within dataset, dataset-equal
    pooling, p = (1 + #draws on the wrong side) / (B + 1), two-sided = 2 min). Empirical size: random relabelling of which copy is
    'control' (independent sign flips of each item x paraphrase difference; 2,000 replicates per test, 10,000 bootstrap draws,
    the same draws for every replicate), rejection rate at alpha = 0.05 with a Clopper-Pearson 95% interval; Holm over the five
    request types.
  Every other identical-resend pair in the observation log (tags with rep >= 1, paired with the rep-0 observation of the same
    alias, request hash and item): counted, and each set tested as its own A/A test (observed p; permutation size, 1,000
    replicates x 2,000 draws).
  Stress test (not A/A): random sign flips of real paired contrasts (gate_items.csv, run6_items.csv) at the item or the class
    level, to show how the class- and item-cluster bootstraps behave when the null carries real between-class heterogeneity.

Writes experiments/results/r16_*.csv and the work pickle ~/.jev-prompt-lab/r16_work/r16_extract.pkl. No existing, frozen or
src/ file is edited: the project's stages are imported, never modified.
"""
from __future__ import annotations

import os
import socket

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "4") or 4), 4))
for _v in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_v] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# ---- offline guard: refuse every non-loopback connection (installed before any project or library import)
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex


def _host(addr) -> str:
    return str(addr[0]) if isinstance(addr, tuple) else str(addr)


def _guard(self, addr):
    if _host(addr) not in _LOOPBACK:
        raise ConnectionRefusedError(f"analysis_r16.py is offline-only: connection to {_host(addr)} refused")
    return _connect(self, addr)


def _guard_ex(self, addr):
    if _host(addr) not in _LOOPBACK:
        raise ConnectionRefusedError(f"analysis_r16.py is offline-only: connection to {_host(addr)} refused")
    return _connect_ex(self, addr)


socket.socket.connect = _guard
socket.socket.connect_ex = _guard_ex

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import random  # noqa: E402
import sqlite3  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r16.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "experiments" / "results"
WORK = Path(os.environ.get("R16_WORK", Path.home() / ".jev-prompt-lab" / "r16_work"))
PKL = WORK / "r16_extract.pkl"
TAG = "EXPLORATORY (post hoc, round 16)"
FLOOR = 1e-6
B = 10000
ALPHA = 0.05
SEED = 20261116
R5_PLAN = (("jev-1.13", "standard"), ("jev-1.14", "minimal"), ("d1-ultra", "standard"), ("decider", "standard"),
           ("decider-flash", "standard"), ("kev-4b", "standard"), ("luna-decisions", "standard"), ("ms-decision-1", "standard"))
REF = "jev-1.13"
UNITS = {"acc": "accuracy points", "lp": "nats: mean log p_gold (floor 1e-6)", "logodds": "nats: gold log-odds (clip 1e-6)",
         "margin": "nats: log p_gold - log max other p (floor 1e-6)"}
RUN4_CURVES = {"relabel to distinct rivals": ("bare", "a0", "R1", "R2", "R3"),
               "relabel to one rival": ("bare", "a0", "R1", "S2", "S3"),
               "delete": ("bare", "a0", "D1", "D2", "D3")}
RUN5_CURVE = ("bare", "k0", "k1", "k2", "k3")
DRIFT_TYPES = ("clean", "dist2", "dist3", "same2", "same3")


# ================================================================================================ small helpers

def log(*a):
    print(*a, flush=True)


def write_csv(name: str, rows: list[dict]) -> Path:
    path = RES / name
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else
                            json.dumps(v, default=float) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})
    log("wrote", path.relative_to(ROOT).as_posix(), len(rows), "rows")
    return path


def seed_of(*parts) -> int:
    return SEED + zlib.crc32("/".join(map(str, parts)).encode()) % 1000003


def wmat(clusters, draws: int, seed: int):
    """Cluster-bootstrap weights: W[b, g] = times cluster g is drawn (multinomial(G, 1/G)), the resampling of
    stages.gate.boot_means. Returns (cluster -> column, W)."""
    uniq = sorted(set(map(str, clusters)))
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=draws).astype(float)
    return {c: j for j, c in enumerate(uniq)}, W


def boot(V, clusters, cidx, W) -> np.ndarray:
    """Statistic of the paper's rule: sum of resampled item values / number of resampled items. V: (n,) or (n, m)."""
    V = np.asarray(V, float)
    if V.ndim == 1:
        V = V[:, None]
    inv = np.array([cidx[str(c)] for c in clusters], int)
    G = W.shape[1]
    S = np.zeros((G, V.shape[1]))
    np.add.at(S, inv, V)
    N = np.bincount(inv, minlength=G).astype(float)
    den = W @ N
    return (W @ S) / np.where(den > 0, den, np.nan)[:, None]


def q90(d) -> tuple[float, float]:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return float("nan"), float("nan")
    lo, hi = np.quantile(d, [0.05, 0.95])
    return float(lo), float(hi)


def p_gt0(d) -> float:
    """One-sided bootstrap p for H0: theta <= 0 (the paper's 'sup' rule)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return (1 + int((d <= 0).sum())) / (len(d) + 1) if len(d) else float("nan")


def p_two(d) -> float:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    return min(1.0, 2 * min((1 + int((d <= 0).sum())) / (n + 1), (1 + int((d >= 0).sum())) / (n + 1))) if n else float("nan")


def cp95(x: int, n: int) -> tuple[float, float]:
    """Clopper-Pearson 95% interval for x successes in n trials."""
    from scipy.stats import beta
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return lo, hi


def holm_any(ps: list[float], alpha: float = ALPHA) -> bool:
    """Holm step-down at FWER alpha: True if at least one hypothesis is rejected (= the smallest p <= alpha / m)."""
    return bool(min(ps) <= alpha / len(ps))


def first_max(p: dict) -> str:
    return max(p, key=p.get)          # the frozen hit rule (stages.gate._hit): first key among ties


def feats(entries: list[dict], side: str, paras: int) -> dict:
    """Per item x paraphrase: p_gold, top-1 p, max p over the non-gold options, hit (the frozen rule) and the argmax label."""
    n = len(entries)
    out = {"pg": np.zeros((n, paras)), "ptop": np.zeros((n, paras)), "pmo": np.zeros((n, paras)), "hit": np.zeros((n, paras)),
           "pred": np.empty((n, paras), dtype=object), "p": [[None] * paras for _ in range(n)]}
    for j, r in enumerate(entries):
        g = r["gold"]
        for q in range(paras):
            d = r["p" + side][q]
            top = first_max(d)
            out["pg"][j, q] = float(d.get(g, 0.0))
            out["ptop"][j, q] = float(d[top])
            out["pmo"][j, q] = max((float(v) for o, v in d.items() if o != g), default=0.0)
            out["hit"][j, q] = float(r["h" + side][q])
            out["pred"][j, q] = top
            out["p"][j][q] = {o: float(v) for o, v in d.items()}
    return out


def imet(F: dict, metric: str, para: int | None = None, floor: float = FLOOR) -> np.ndarray:
    sl = slice(None) if para is None else slice(para, para + 1)
    pg = F["pg"][:, sl]
    if metric == "acc":
        x = 100.0 * F["hit"][:, sl]
    elif metric == "lp":
        x = np.log(np.maximum(pg, floor))
    elif metric == "logodds":
        q = np.clip(pg, floor, 1 - floor)
        x = np.log(q) - np.log1p(-q)
    elif metric == "margin":
        x = np.log(np.maximum(pg, floor)) - np.log(np.maximum(F["pmo"][:, sl], floor))
    else:
        raise ValueError(metric)
    return x.mean(1)


# ================================================================================================ extract (cache reads only)

def extract_run4() -> list[dict]:
    from threadpoolctl import threadpool_limits
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.datasets import run3 as D3
    from jev_prompt_lab.datasets import run4 as D4
    from jev_prompt_lab.screen import Technique
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import run4 as R4
    from jev_prompt_lab.stages.r8_retrieval import default_embedder, make_ns

    st = R4.freeze_status(None)
    log("Run 4 manifest:", "OK" if st["run4"][0] else "NOT VERIFIED", "| Run 3:", "OK" if st["run3"][0] else "NOT VERIFIED",
        "| Gate 2:", "OK" if st["gate2"][0] else "NOT VERIFIED", "| Gate:", "unchanged" if st["gate"][0] else "CHANGED")
    if not all(v[0] for v in st.values()):
        raise SystemExit("REFUSED: a freeze manifest does not verify; Run 4 labels stay sealed")
    frozen = R4.frozen_items()
    emb = default_embedder()
    bd = R4.Bundle()
    with threadpool_limits(4):
        for k in R4.KEYS:
            fz = frozen["datasets"][k]
            sealed = D3.build_gate_key(k, unseal=False)
            s4 = D4.build_fresh(k, frozen_ids=fz["fresh_ids"], unseal=True, manifest_ok=True, sealed=sealed)
            s4.items = s4.items[: R4.N_X3]
            bd.sets[k] = s4
            nt = make_ns(s4.dev, "tfidf")
            nt.items = list(s4.items)
            bd.ns[k] = nt
            emb.embed([t for o in s4.dev["opts"] for t in s4.dev["pool"][o]] + [str(it.request.state) for it in s4.items])
            nd = make_ns(s4.dev, "dense", emb)
            nd.items = list(s4.items)
            bd.nsd[k] = nd
            for v, kk in R4.X3_VARIANTS:
                aid = R4.x3_arm(k, v, kk)
                bd.techs[aid] = R4.build_arm(bd, R4.ARM[aid])
            a5 = R4.ARM[R4.arm_of(k, "dense5")]
            t5 = R4.build_arm(bd, a5)
            bd.techs[a5.id] = Technique(t5.id, k, t5.make, t5.hypothesis, paras=a5.paras, n=R4.N_X3)
        ro = GS.ROCache(data_dir() / "cache.sqlite")
        rows = R4.rows_from_cache(bd, ro)
        ro.close()
    tabs = R4.tables(rows)
    out = []
    for k in R4.KEYS:
        A, ids = R4.x3_table(bd, tabs, k)
        bare = tabs[R4.arm_of(k, "dense5")]
        ids2 = [i for i in ids if i in bare]
        d1 = tabs[R4.x3_arm(k, "del", 1)]
        src = {"bare": (bare, "c"), "a0": (d1, "c")}
        for code, v, ks in (("D", "del", (1, 2, 3)), ("R", "dist", (1, 2, 3)), ("S", "same", (2, 3))):
            for kk in ks:
                src[f"{code}{kk}"] = (tabs[R4.x3_arm(k, v, kk)], "t")
        items = {it.id: it for it in bd.sets[k].items}
        arms = {nm: feats([t[i] for i in ids2], side, R4.PARAS) for nm, (t, side) in src.items()}
        mine = np.stack([arms[c]["hit"].mean(1) for c in R4.X3_SET], 1)
        sel = [ids.index(i) for i in ids2]
        meta = bd.meta.get(R4.x3_arm(k, "del", 3), {}).get("x3", {})
        gs = Counter(meta.get(it.id, {}).get("gold_shown") for it in bd.sets[k].items)
        out.append({"run": "Run 4 X3", "model": REF, "dataset": k, "ids": ids2, "gold": [items[i].gold for i in ids2],
                    "cls": [f"{k}:class:{items[i].gold}" for i in ids2], "grp": [f"{k}:{items[i].meta.get('cluster', i)}" for i in ids2],
                    "paras": R4.PARAS, "arms": arms, "n_x3_items": len(bd.sets[k].items), "n_feasible": len(ids),
                    "gold_shown_counts": {str(g): c for g, c in sorted(gs.items(), key=lambda x: str(x[0]))},
                    "hit_mismatch_vs_x3_table": float(np.abs(mine - A[sel]).max()) if len(sel) else float("nan")})
        log(f"[Run 4 {k}] feasible X3 items {len(ids)} (with a cached bare call {len(ids2)}); gold shown among the {len(bd.sets[k].items)} "
            f"X3 items {dict(out[-1]['gold_shown_counts'])}; hit mismatch vs x3_table {out[-1]['hit_mismatch_vs_x3_table']}")
    return out


def dose_plan(ns, item) -> dict:
    """stages/run3.dose_arm re-derived (the frozen rule): gold-labelled shown ranks in a seeded order; dose k relabels the first
    k of them with r8_mechanism.wrong_label(..., 'uniform') (nested)."""
    from jev_prompt_lab.stages import r8_mechanism as RM
    pool = ns.pool(RM.P100)
    shown = RM.shown_indices(ns, item, pool, RM.M)
    true = [pool[0][i] for i in shown]
    gr = [r for r in range(len(shown)) if true[r] == item.gold]
    perm = list(gr)
    random.Random(f"run3dose/{ns.name}/{item.id}").shuffle(perm)
    order = perm[:3]
    wl = [RM.wrong_label(ns, item.id, shown[r], true[r], "uniform", RM.P100) for r in order]
    return {"S": len(shown), "gold_shown": len(gr), "order": order, "wrong_by_order": wl,
            "ranks": {k: sorted(order[:k]) for k in (1, 2, 3)}, "shown_labels": true}


def extract_run5() -> tuple[list[dict], list[dict], dict]:
    from jev_prompt_lab import model_registry as MR
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import run5_crossmodel as R5

    bd = R5.assemble("analyze", log=log)
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    info = {"plans": {}, "bare_identity": {}, "meta_rank_mismatch": 0}
    for k in R5.R2B_KEYS:
        items = {it.id: it for it in bd.sets[k].items}
        info["plans"][k] = {i: dose_plan(bd.ns[k], items[i]) for i in bd.feasible[k]}
        same = tot = 0
        for it in bd.sets[k].items[:40]:
            for p in range(2):
                tot += 1
                same += cache_key("x", bd.ns[k].base(it, p)) == cache_key("x", bd.nsd[k].base(it, p))
        info["bare_identity"][k] = (same, tot)
        log(f"[Run 5 {k}] bare request from the TF-IDF namespace == bare request of the R2a cell (dense namespace): {same}/{tot}")
    sets, recs = [], []
    for alias, tier in R5_PLAN:
        if alias == REF:
            cid, entry = "jev-1.13.0", None
        else:
            entry = MR.get(alias)
            cid = entry.cache_id
        t0 = time.time()
        tabs = R5.model_tabs(cid, bd, tier, ro, entry)
        doses = R5.TIER[tier]["wrong"][3]
        paras = R5.TIER[tier]["wrong"][2]
        for k in R5.R2B_KEYS:
            items = {it.id: it for it in bd.sets[k].items}
            cells = {d: tabs.get(f"R5_{k}_wrong_k{d}", {}) for d in doses}
            ret = tabs.get(f"R5_{k}_ret", {})
            expected = [it.id for it in bd.items_of[tier][f"R5_{k}_wrong_k{doses[0]}"]]
            ids = [i for i in expected if all(i in c for c in cells.values()) and i in ret]
            arms = {"bare": feats([ret[i] for i in ids], "c", paras), "k0": feats([cells[doses[0]][i] for i in ids], "c", paras)}
            k0_same = all(cells[d][i]["pc"] == cells[doses[0]][i]["pc"] for d in doses for i in ids)
            for d in doses:
                arms[f"k{d}"] = feats([cells[d][i] for i in ids], "t", paras)
            for d in doses:
                meta = bd.meta.get(f"R3_{k}_dose_k{d}", {}).get("dose", {})
                info["meta_rank_mismatch"] += sum(meta[i]["ranks"] != info["plans"][k][i]["ranks"][d] for i in ids if i in meta)
            sets.append({"run": "Run 5", "model": alias, "tier": tier, "dataset": k, "ids": ids, "gold": [items[i].gold for i in ids],
                         "cls": [f"{k}:class:{items[i].gold}" for i in ids], "grp": [f"{k}:{items[i].meta.get('cluster', i)}" for i in ids],
                         "paras": paras, "doses": doses, "arms": arms, "n_expected": len(expected), "k0_identical_across_cells": k0_same})
            log(f"[Run 5 {alias} {k}] {len(ids)}/{len(expected)} complete items, doses {doses}, paraphrases {paras}, "
                f"control identical across dose cells: {k0_same}")
        # record-level metadata of the dose cells (completeness, option coverage, returned model id, time stamps)
        for c in R5.CELLS[tier]:
            if c.lever != "wrong" or (entry is not None and not R5.eligible(entry, bd, c)):
                continue
            tasks, _ = R5.cell_tasks(bd, tier, c)
            for tk in tasks:
                rec = ro.get(cache_key(cid, tk.request, tk.rep))
                opts = set(tk.request.criteria) if isinstance(tk.request.criteria, dict) else set()
                row = {"model": alias, "cell": c.id, "dataset": c.dataset, "dose": c.extra[0], "item": tk.tag["item_id"],
                       "para": tk.tag["para"], "arm": tk.tag["arm"], "present": rec is not None}
                if rec is not None:
                    vals = sorted(rec.probs.values(), reverse=True)
                    row.update({"n_opts_req": len(opts), "n_opts_ret": len(rec.probs), "opts_match": set(rec.probs) == opts,
                                "sum_p": float(sum(vals)), "n_zero": int(sum(v == 0.0 for v in vals)),
                                "top_tie": bool(len(vals) > 1 and vals[0] == vals[1]), "model_ret": rec.model_returned,
                                "ts": rec.ts, "latency_s": rec.latency_s, "in_tok": rec.input_tokens})
                recs.append(row)
        log(f"[Run 5 {alias}] tables read ({time.time() - t0:.0f}s)")
    ro.close()
    log(f"Run 5 dose ranks re-derived vs builder meta: {info['meta_rank_mismatch']} mismatches")
    return sets, recs, info


def extract_run6() -> list[dict]:
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.config import data_dir, models
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import run6 as R6

    ch = R6.chain_ok(log)
    if not ch["ok"]:
        raise SystemExit("REFUSED: " + "; ".join(ch["problems"]))
    bd = R6.assemble(log=log)
    mid = models()["jev-1.13"].model_id
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    out = []
    for k in R6.KEYS:
        ns = bd.ns[k]
        for it in bd.items[k][: R6.N_DRIFT]:
            pl = bd.plans[k][it.id]
            for para in range(R6.PARAS):
                b = ns.base(it, para)
                for v, kk in (("clean", 0),) + R6.DRIFT_VARIANTS:
                    req = R6.place_a(b, R6.x3_examples(pl, v, kk))
                    r0, r1 = ro.get(cache_key(mid, req, 0)), ro.get(cache_key(mid, req, 1))
                    out.append({"dataset": k, "item": it.id, "gold": it.gold, "grp": f"{k}:{it.meta.get('cluster', it.id)}",
                                "para": para, "type": f"{v}{kk or ''}", "p0": r0.probs if r0 else None, "p1": r1.probs if r1 else None,
                                "ts0": r0.ts if r0 else None, "ts1": r1.ts if r1 else None,
                                "m0": r0.model_returned if r0 else None, "m1": r1.model_returned if r1 else None})
    ro.close()
    miss = sum(r["p0"] is None or r["p1"] is None for r in out)
    log(f"[Run 6 drift] {len(out)} request pairs (cached rep 0, re-sent rep 1); incomplete pairs {miss}")
    return out


def extract_aa() -> dict:
    """Every identical-resend pair in the observation log: an observation tagged rep >= 1, paired with the rep-0 observation of the
    same alias, request hash (tag 'req', model-independent) and item. Records read from the responses table (read-only)."""
    from jev_prompt_lab.config import data_dir
    p = data_dir() / "cache.sqlite"
    db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=30)
    t0 = time.time()
    hi = db.execute("SELECT stage, alias, key, tag FROM obs WHERE json_extract(tag,'$.rep') >= 1").fetchall()
    log(f"[A/A] {len(hi):,} observations tagged rep >= 1 ({time.time() - t0:.0f}s)")
    lo = db.execute("SELECT alias, key, tag FROM obs WHERE json_extract(tag,'$.rep') = 0 AND json_extract(tag,'$.req') IN "
                    "(SELECT DISTINCT json_extract(tag,'$.req') FROM obs WHERE json_extract(tag,'$.rep') >= 1)").fetchall()
    log(f"[A/A] {len(lo):,} rep-0 observations share a request hash with them ({time.time() - t0:.0f}s)")
    # S0 smoke tags written before the 'req' field existed: paired by (alias, dataset, arm, item)
    lo += db.execute("SELECT alias, key, tag FROM obs WHERE stage = 'S0' AND json_extract(tag,'$.rep') = 0 AND "
                     "json_extract(tag,'$.req') IS NULL").fetchall()

    def pkey(al, t):
        return (al, t["req"], t.get("item_id")) if "req" in t else (al, f"S0/{t.get('dataset')}/{t.get('arm')}", t.get("item_id"))
    zero = defaultdict(set)
    for al, key, tag in lo:
        t = json.loads(tag)
        zero[pkey(al, t)].add(key)
    pairs = {}
    unpaired = 0
    for st, al, key, tag in hi:
        t = json.loads(tag)
        t.setdefault("req", pkey(al, t)[1])
        z = zero.get(pkey(al, t), set())
        if len(z) != 1:
            unpaired += 1
            continue
        k0 = next(iter(z))
        tech = t.get("tech") or f"S0_{t.get('dataset', '?')}"
        pr = pairs.setdefault((k0, key), {"stage": st, "alias": al, "rep": int(t["rep"]), "item": t.get("item_id"),
                                          "para": int(t.get("para", 0)), "gold": t.get("gold"), "req": t["req"], "techs": set()})
        pr["techs"].add((tech, t.get("arm")))
    keys = sorted({k for kk in pairs for k in kk})
    recs = {}
    for s in range(0, len(keys), 900):
        ch = keys[s: s + 900]
        for key, rec in db.execute(f"SELECT key, record FROM responses WHERE key IN ({','.join('?' * len(ch))})", ch):
            recs[key] = json.loads(rec)
    # identical requests that were NOT re-sent (cache hits) and cross-version request overlaps: counts only
    counts = {}
    counts["run5_jev114_obs_by_first_stage"] = dict(db.execute(
        "SELECT r.stage, COUNT(*) FROM obs o JOIN responses r ON o.key = r.key WHERE o.stage = 'RUN5' AND o.alias = 'jev-1.14' "
        "GROUP BY r.stage").fetchall())
    counts["run5_jev114_unique_keys_by_first_stage"] = dict(db.execute(
        "SELECT r.stage, COUNT(DISTINCT o.key) FROM obs o JOIN responses r ON o.key = r.key WHERE o.stage = 'RUN5' AND "
        "o.alias = 'jev-1.14' GROUP BY r.stage").fetchall())
    counts["responses_by_alias"] = dict(db.execute("SELECT alias, COUNT(*) FROM responses GROUP BY alias").fetchall())
    req_by_alias = defaultdict(set)
    for al, tag in db.execute("SELECT alias, tag FROM obs WHERE alias IN ('jev-1.13', 'jev-1.14') AND json_extract(tag,'$.rep') = 0"):
        t = json.loads(tag)
        req_by_alias[al].add((t.get("req"), t.get("item_id")))
    counts["jev113_jev114_same_request_rep0"] = len(req_by_alias["jev-1.13"] & req_by_alias["jev-1.14"])
    counts["unpaired_rep_ge1_observations"] = unpaired
    db.close()
    out = []
    for (k0, k1), pr in pairs.items():
        r0, r1 = recs.get(k0), recs.get(k1)
        if r0 is None or r1 is None:
            continue
        techs = sorted(pr["techs"])
        r6 = [t for t in techs if t[0].startswith("R6_")]
        if r6:   # Run 6 A2 arms: the clean re-send is the control of the dist / same arms
            tt = [t for t in r6 if t[1] == "t"]
            group = tt[0][0] if tt else r6[0][0].rsplit("_", 1)[0] + "_clean"
        else:
            group = techs[0][0]
        out.append({"group": group, "stage": pr["stage"], "alias": pr["alias"], "rep": pr["rep"], "item": pr["item"],
                    "para": pr["para"], "gold": pr["gold"], "p0": r0["probs"], "p1": r1["probs"], "ts0": r0.get("ts"), "ts1": r1.get("ts")})
    log(f"[A/A] {len(out):,} identical-resend pairs with both records ({time.time() - t0:.0f}s); unpaired rep>=1 observations {unpaired}")
    return {"pairs": out, "counts": counts}


def cmd_extract(a):
    from threadpoolctl import threadpool_limits
    threadpool_limits(4)
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)

    def part(name, fn):
        """Each part is kept in its own work pickle, so a failed later part does not redo the earlier reads (--fresh redoes all)."""
        pp = WORK / f"part_{name}.pkl"
        if pp.exists() and not a.fresh:
            log(f"[{name}] reusing {pp}")
            with open(pp, "rb") as f:
                return pickle.load(f)
        obj = fn()
        with open(pp, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        return obj
    data = {"created": _dt.datetime.now().isoformat(timespec="seconds")}
    data["run4"] = part("run4", extract_run4)
    data["run5"], data["run5_recs"], data["run5_info"] = part("run5", extract_run5)
    data["run6_drift"] = part("run6", extract_run6)
    data["aa"] = part("aa", extract_aa)
    tmp = PKL.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=4)
    tmp.replace(PKL)
    log(f"wrote {PKL} ({time.time() - t0:.0f}s)")


def load() -> dict:
    if not PKL.exists():
        raise SystemExit(f"{PKL} is missing: run 'python experiments/analysis_r16.py extract' first")
    with open(PKL, "rb") as f:
        return pickle.load(f)


# ================================================================================================ E3a: dose curves

QUANTS = ("bare", "k0 (clean)", "k1", "k2", "k3", "gain: clean - bare", "loss: clean - k1", "loss: clean - k2", "loss: clean - k3",
          "step 1->2: k1 - k2", "step 2->3: k2 - k3", "curvature c12 = (k1-k2) - (k0-k1)", "curvature c23 = (k2-k3) - (k1-k2)")


def quants(m: np.ndarray) -> dict:
    b, k0, k1, k2, k3 = (m[..., j] for j in range(5))
    return dict(zip(QUANTS, (b, k0, k1, k2, k3, k0 - b, k0 - k1, k0 - k2, k0 - k3, k1 - k2, k2 - k3,
                             (k1 - k2) - (k0 - k1), (k2 - k3) - (k1 - k2))))


def curve(sets_m: list[dict], arm_names, metric: str, tag: str, sel: dict | None = None, min_n: int = 1,
          para: int | None = None, draws: int = B, floor: float = FLOOR) -> dict:
    """Column means [bare, k0, k1, k2, k3] per dataset and pooled (dataset-equal), with class-cluster bootstrap draws."""
    per = {}
    for s in sets_m:
        idx = np.arange(len(s["ids"])) if sel is None else np.asarray(sel.get(s["dataset"], []), int)
        if len(idx) < min_n:
            continue
        cols = []
        for a in arm_names:
            if a is not None and a in s["arms"]:
                cols.append(imet(s["arms"][a], metric, para, floor)[idx])
            else:
                cols.append(np.full(len(idx), np.nan))
        M = np.column_stack(cols)
        cls = [s["cls"][j] for j in idx]
        cidx, W = wmat(cls, draws, seed_of(tag, s["run"], s["dataset"]))
        per[s["dataset"]] = {"est": M.mean(0), "draws": boot(M, cls, cidx, W), "n": len(idx), "G": len(cidx)}
    if not per:
        return {}
    pooled = {"est": np.mean([v["est"] for v in per.values()], 0), "draws": np.mean([v["draws"] for v in per.values()], 0),
              "n": sum(v["n"] for v in per.values()), "G": sum(v["G"] for v in per.values())}
    return {"pooled": pooled, **per}


def curve_rows(res: dict, base: dict, keep=QUANTS) -> list[dict]:
    out = []
    for ds, r in res.items():
        qe, qd = quants(r["est"]), quants(r["draws"])
        for nm in keep:
            e = float(qe[nm])
            if not np.isfinite(e):
                continue
            lo, hi = q90(qd[nm])
            out.append({**base, "dataset": "pooled (dataset-equal)" if ds == "pooled" else ds, "quantity": nm, "estimate": e,
                        "ci90_lo": lo, "ci90_hi": hi, "p_one_sided_gt0": p_gt0(qd[nm]), "n_items": r["n"], "n_clusters": r["G"]})
    return out


def model_sets(D: dict) -> dict:
    out = defaultdict(list)
    for s in D["run4"] + D["run5"]:
        out[(s["run"], s["model"])].append(s)
    return out


def curves_of(run: str) -> dict:
    return RUN4_CURVES if run == "Run 4 X3" else {"relabel (Run 3 dose rule)": RUN5_CURVE}


def e3a_dose(D: dict) -> list[dict]:
    rows = []
    for (run, model), ss in model_sets(D).items():
        for cname, arms in curves_of(run).items():
            for metric in ("acc", "lp", "logodds", "margin"):
                res = curve(ss, arms, metric, f"dose/{metric}")
                rows += curve_rows(res, {"analysis": TAG, "table": "dose curve (feasible items)", "run": run, "model": model,
                                         "curve": cname, "metric": metric, "units": UNITS[metric],
                                         "paraphrases": ss[0]["paras"]})
    # clip sensitivity: the log-odds and margin curves depend on the clip when p_gold is returned as (numerically) 1 or 0
    for (run, model), ss in model_sets(D).items():
        for cname, arms in curves_of(run).items():
            if cname == "delete":
                continue
            for metric in ("logodds", "margin", "lp"):
                for fl in (1e-3, 1e-4, 1e-9, 1e-12):
                    res = curve(ss, arms, metric, f"dose/{metric}", floor=fl)
                    rows += curve_rows({"pooled": res["pooled"]}, {
                        "analysis": TAG, "table": "clip sensitivity (pooled)", "run": run, "model": model, "curve": cname,
                        "metric": metric, "units": UNITS[metric].replace("1e-6", f"{fl:g}"), "clip": fl, "paraphrases": ss[0]["paras"]},
                        ("k0 (clean)", "k1", "k2", "k3", "loss: clean - k3", "curvature c12 = (k1-k2) - (k0-k1)",
                         "curvature c23 = (k2-k3) - (k1-k2)"))
    # censoring diagnostics: share of item x paraphrase responses at the clip (p_gold >= 1 - 1e-6, p_gold < 1e-6)
    for (run, model), ss in model_sets(D).items():
        for s in ss:
            for a, F in s["arms"].items():
                for nm, v in ((f"share with p_gold >= 1 - 1e-6 (upper clip), arm {a}", (F["pg"] >= 1 - FLOOR).mean()),
                              (f"share with p_gold < 1e-6 (lower floor), arm {a}", (F["pg"] < FLOOR).mean()),
                              (f"share with p_gold exactly 1.0, arm {a}", (F["pg"] == 1.0).mean())):
                    rows.append({"analysis": TAG, "table": "censoring diagnostics", "run": run, "model": model, "dataset": s["dataset"],
                                 "quantity": nm, "estimate": float(v), "n_items": len(s["ids"])})
    return rows


def strata_sel(s: dict, scheme: str) -> dict:
    top = s["arms"]["bare"]["ptop"].mean(1)
    if scheme == "bins":
        return {"bare top-1 < 0.5": np.where(top < 0.5)[0], "bare top-1 0.5-0.8": np.where((top >= 0.5) & (top <= 0.8))[0],
                "bare top-1 > 0.8": np.where(top > 0.8)[0]}
    q1, q2 = np.quantile(top, [1 / 3, 2 / 3])
    return {"tercile 1 (lowest bare top-1)": np.where(top <= q1)[0], "tercile 2": np.where((top > q1) & (top <= q2))[0],
            "tercile 3 (highest bare top-1)": np.where(top > q2)[0]}


def e3a_strata(D: dict) -> list[dict]:
    rows = []
    keep = ("bare", "k0 (clean)", "k1", "k2", "k3", "gain: clean - bare", "loss: clean - k3", "step 1->2: k1 - k2",
            "step 2->3: k2 - k3", "curvature c12 = (k1-k2) - (k0-k1)", "curvature c23 = (k2-k3) - (k1-k2)")
    for (run, model), ss in model_sets(D).items():
        for scheme in ("bins", "terciles"):
            sels = {s["dataset"]: strata_sel(s, scheme) for s in ss}
            names = list(next(iter(sels.values())))
            for st in names:
                sel = {k: v[st] for k, v in sels.items()}
                for cname, arms in curves_of(run).items():
                    if run == "Run 4 X3" and cname == "delete":
                        continue
                    for metric in ("acc", "lp", "margin"):
                        res = curve(ss, arms, metric, f"strata/{scheme}/{st}/{metric}", sel=sel, min_n=10)
                        if not res:
                            continue
                        ranges = {}
                        for s in ss:
                            top = s["arms"]["bare"]["ptop"].mean(1)[sel[s["dataset"]]]
                            if len(top):
                                ranges[s["dataset"]] = [round(float(top.min()), 3), round(float(top.max()), 3)]
                        rows += curve_rows(res, {"analysis": TAG, "table": "dose by bare-margin stratum", "run": run, "model": model,
                                                 "curve": cname, "strata": scheme, "stratum": st, "metric": metric, "units": UNITS[metric],
                                                 "datasets_pooled": "+".join(d for d in res if d != "pooled"),
                                                 "bare_top1_range": ranges}, keep)
                        # per-dataset stratum sizes below the pooling minimum
                        for s in ss:
                            n = len(sel[s["dataset"]])
                            if 0 < n < 10:
                                rows.append({"analysis": TAG, "table": "dose by bare-margin stratum", "run": run, "model": model,
                                             "curve": cname, "strata": scheme, "stratum": st, "metric": metric, "dataset": s["dataset"],
                                             "quantity": "n items (below 10: not estimated, not pooled)", "n_items": n})
    return rows


def norm_pair(ssA: list[dict], ssB: list[dict] | None, arms_k3: str, metric: str, tag: str, para: int | None, draws: int = B) -> dict:
    """Normalised sensitivity (k0 - k3) / (k0 - bare) of model A (and of B on the same items, same draws), dataset-equal ratio."""
    per = {}
    for sA in ssA:
        sB = next((x for x in ssB if x["dataset"] == sA["dataset"]), None) if ssB else None
        common = [i for i in sA["ids"] if sB is None or i in set(sB["ids"])]
        ia = [sA["ids"].index(i) for i in common]
        cols = []
        for s, idx in ((sA, ia),) + (((sB, [sB["ids"].index(i) for i in common]),) if sB else ()):
            k0 = imet(s["arms"]["k0" if "k0" in s["arms"] else "a0"], metric, para)[idx]
            k3 = imet(s["arms"][arms_k3], metric, para)[idx]
            ba = imet(s["arms"]["bare"], metric, para)[idx]
            cols += [k0 - k3, k0 - ba, k0, ba, k3]
        M = np.column_stack(cols)
        cls = [sA["cls"][j] for j in ia]
        cidx, W = wmat(cls, draws, seed_of(tag, sA["dataset"]))
        per[sA["dataset"]] = {"est": M.mean(0), "draws": boot(M, cls, cidx, W), "n": len(common), "G": len(cidx)}
    pooled = {"est": np.mean([v["est"] for v in per.values()], 0), "draws": np.mean([v["draws"] for v in per.values()], 0),
              "n": sum(v["n"] for v in per.values()), "G": sum(v["G"] for v in per.values())}
    return {"pooled": pooled, **per}


def ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0), np.nan)


def e3a_normalised(D: dict) -> list[dict]:
    rows = []
    ms = model_sets(D)
    # Run 4 X3, Jev 1.13 alone
    for arm, nm in (("R3", "relabel 3 to distinct rivals"), ("S3", "relabel 3 to one rival"), ("D3", "delete 3")):
        for metric in ("acc", "lp", "margin"):
            res = norm_pair(ms[("Run 4 X3", REF)], None, arm, metric, f"norm4/{arm}/{metric}", None)
            for ds, r in res.items():
                e, d = r["est"], r["draws"]
                rr = ratio(d[:, 0], d[:, 1])
                lo, hi = q90(rr)
                rows.append({"analysis": TAG, "table": "normalised sensitivity", "run": "Run 4 X3", "model": REF, "comparison": nm,
                             "dataset": "pooled (dataset-equal)" if ds == "pooled" else ds, "metric": metric, "units": UNITS[metric],
                             "paraphrases": 2, "n_items": r["n"], "n_clusters": r["G"], "clean": e[2], "bare": e[3], "k3": e[4],
                             "gain_clean_minus_bare": e[1], "loss_clean_minus_k3": e[0], "ratio_loss_over_gain": float(ratio(e[0], e[1])),
                             "ratio_ci90_lo": lo, "ratio_ci90_hi": hi, "share_draws_gain_le0": float((d[:, 1] <= 0).mean())})
    # Run 5: each model, and Jev 1.13 minus the model on the same items, same draws
    ref = ms[("Run 5", REF)]
    for alias, tier in R5_PLAN:
        ss = ms[("Run 5", alias)]
        para = 0 if tier == "minimal" else None
        for metric in ("acc", "lp", "margin"):
            res = norm_pair(ss, None if alias == REF else ref, "k3", metric, f"norm5/{metric}/{tier}", para)
            for ds, r in res.items():
                e, d = r["est"], r["draws"]
                rm = ratio(d[:, 0], d[:, 1])
                lo, hi = q90(rm)
                row = {"analysis": TAG, "table": "normalised sensitivity", "run": "Run 5", "model": alias, "tier": tier,
                       "comparison": "relabel 3 (Run 3 dose rule)", "dataset": "pooled (dataset-equal)" if ds == "pooled" else ds,
                       "metric": metric, "units": UNITS[metric], "paraphrases": "0 only" if para == 0 else "0, 1",
                       "n_items": r["n"], "n_clusters": r["G"], "clean": e[2], "bare": e[3], "k3": e[4],
                       "gain_clean_minus_bare": e[1], "loss_clean_minus_k3": e[0], "ratio_loss_over_gain": float(ratio(e[0], e[1])),
                       "ratio_ci90_lo": lo, "ratio_ci90_hi": hi, "share_draws_gain_le0": float((d[:, 1] <= 0).mean())}
                if alias != REF:
                    rj = ratio(d[:, 5], d[:, 6])
                    diff = rj - rm
                    dl = d[:, 5] - d[:, 0]
                    row.update({"jev113_clean": e[7], "jev113_bare": e[8], "jev113_k3": e[9], "jev113_gain": e[6], "jev113_loss": e[5],
                                "jev113_ratio": float(ratio(e[5], e[6])), "jev113_ratio_ci90": list(q90(rj)),
                                "diff_ratio_jev113_minus_model": float(ratio(e[5], e[6]) - ratio(e[0], e[1])),
                                "diff_ratio_ci90_lo": q90(diff)[0], "diff_ratio_ci90_hi": q90(diff)[1],
                                "p_one_sided_jev113_ratio_larger": p_gt0(diff),
                                "diff_loss_jev113_minus_model": float(e[5] - e[0]), "diff_loss_ci90": list(q90(dl)),
                                "diff_gain_jev113_minus_model": float(e[6] - e[1]), "diff_gain_ci90": list(q90(d[:, 6] - d[:, 1]))})
                rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ E3a: the d1-ultra curve

def e3a_d1ultra(D: dict) -> list[dict]:
    rows = []
    plans = D["run5_info"]["plans"]
    ms = model_sets(D)
    base = {"analysis": TAG, "table": "", "run": "Run 5"}
    # (1) accuracy by dataset x paraphrase x dose, every model; prediction categories and probability mass
    for alias, tier in R5_PLAN:
        for s in ms[("Run 5", alias)]:
            k = s["dataset"]
            for para in range(s["paras"]):
                for d in (0,) + tuple(s["doses"]):
                    F = s["arms"][f"k{d}"]
                    cat = Counter()
                    mass_r = mass_g = 0.0
                    n = len(s["ids"])
                    for j, i in enumerate(s["ids"]):
                        pl = plans[k][i]
                        wl = set(pl["wrong_by_order"][:d]) if d else set()
                        wl3 = set(pl["wrong_by_order"])
                        pr = F["pred"][j, para]
                        cat["gold" if pr == s["gold"][j] else "a relabelled rival (this dose)" if pr in wl else
                            "a rival used at a higher dose" if pr in wl3 else "another option"] += 1
                        pd = F["p"][j][para]
                        mass_g += pd.get(s["gold"][j], 0.0)
                        mass_r += sum(pd.get(o, 0.0) for o in wl)
                    rows.append({**base, "table": "accuracy and answers by dose, dataset and paraphrase", "model": alias, "dataset": k,
                                 "para": para, "dose_k": d, "n_items": n, "acc_pts": 100 * F["hit"][:, para].mean(),
                                 "mean_p_gold": mass_g / n, "mean_p_on_relabelled_rivals": mass_r / n,
                                 **{f"share_answer_{c}": v / n for c, v in cat.items()}})
    # (2) dose step k2 -> k3 per dataset (and per paraphrase), every model, with class-cluster intervals
    for alias, tier in R5_PLAN:
        ss = ms[("Run 5", alias)]
        if 2 not in ss[0]["doses"]:
            continue
        for para in (None,) + tuple(range(ss[0]["paras"])):
            res = curve(ss, RUN5_CURVE, "acc", f"d1/step/{para}", para=para)
            for ds, r in res.items():
                qe, qd = quants(r["est"]), quants(r["draws"])
                for nm in ("loss: clean - k2", "loss: clean - k3", "step 2->3: k2 - k3", "curvature c23 = (k2-k3) - (k1-k2)"):
                    lo, hi = q90(qd[nm])
                    rows.append({**base, "table": "k2 vs k3 per dataset / paraphrase", "model": alias,
                                 "dataset": "pooled (dataset-equal)" if ds == "pooled" else ds,
                                 "para": "both (averaged)" if para is None else para, "quantity": nm, "estimate": float(qe[nm]),
                                 "ci90_lo": lo, "ci90_hi": hi, "n_items": r["n"], "n_clusters": r["G"]})
    # (3) item x paraphrase transitions k2 -> k3, and the k3 rival structure
    for alias, tier in R5_PLAN:
        for s in ms[("Run 5", alias)]:
            if 2 not in s["doses"]:
                continue
            k = s["dataset"]
            h2, h3 = s["arms"]["k2"]["hit"], s["arms"]["k3"]["hit"]
            rows.append({**base, "table": "item x paraphrase transitions k2 -> k3", "model": alias, "dataset": k,
                         "n_item_paras": int(h2.size), "right_k2_wrong_k3": int(((h2 == 1) & (h3 == 0)).sum()),
                         "wrong_k2_right_k3": int(((h2 == 0) & (h3 == 1)).sum()),
                         "items_wrong_k2_right_k3_both_paras": int(((h2 == 0) & (h3 == 1)).all(1).sum()),
                         "paraphrase_agreement_k2": float((h2[:, 0] == h2[:, -1]).mean()),
                         "paraphrase_agreement_k3": float((h3[:, 0] == h3[:, -1]).mean())})
            # by structure of the third relabel: does it join a rival already holding a relabelled example?
            groups = defaultdict(list)
            for j, i in enumerate(s["ids"]):
                wl = plans[k][i]["wrong_by_order"]
                nd = len(set(wl))
                third_new = wl[2] not in set(wl[:2])
                groups[(f"{nd} distinct wrong labels at k3", "third relabel = a new rival" if third_new else "third relabel joins a rival")].append(j)
            for (g1, g2), js in sorted(groups.items()):
                js = np.asarray(js)
                rows.append({**base, "table": "k2 vs k3 by rival structure", "model": alias, "dataset": k, "structure": f"{g1}; {g2}",
                             "n_items": len(js), "acc_k2_pts": 100 * h2[js].mean(), "acc_k3_pts": 100 * h3[js].mean(),
                             "k3_minus_k2_pts": 100 * (h3[js].mean() - h2[js].mean())})
            # which gold classes carry the k3 - k2 difference
            byc = defaultdict(list)
            for j, g in enumerate(s["gold"]):
                byc[g].append(h3[j].mean() - h2[j].mean())
            tot = sum(sum(v) for v in byc.values())
            top = sorted(byc.items(), key=lambda kv: -sum(kv[1]))[:5]
            rows.append({**base, "table": "classes carrying k3 - k2", "model": alias, "dataset": k, "n_classes": len(byc),
                         "k3_minus_k2_pts": 100 * tot / len(s["ids"]),
                         "top5_classes": [(c, len(v), round(100 * float(np.mean(v)), 1), round(float(sum(v) / tot), 3) if tot else None)
                                          for c, v in top],
                         "note": "(class, items, mean k3 - k2 in points, share of the total k3 - k2 item sum)"})
    # (4) response-level checks of the dose cells (refusals = missing records, option coverage, returned id, timing)
    by = defaultdict(list)
    for r in D["run5_recs"]:
        by[(r["model"], r["dataset"], r["dose"], r["arm"])].append(r)
    for (m, k, d, arm), rs in sorted(by.items()):
        pres = [r for r in rs if r["present"]]
        ts = [r["ts"] for r in pres if r.get("ts")]
        rows.append({**base, "table": "response checks, dose cells", "model": m, "dataset": k, "dose_k": d,
                     "side": "clean control" if arm == "c" else f"relabel k={d}", "n_requests": len(rs), "n_missing": len(rs) - len(pres),
                     "n_options_mismatch": sum(not r["opts_match"] for r in pres),
                     "n_sum_off": sum(abs(r["sum_p"] - 1) > 1e-3 for r in pres), "n_top_ties": sum(r["top_tie"] for r in pres),
                     "mean_zero_options": float(np.mean([r["n_zero"] for r in pres])) if pres else float("nan"),
                     "returned_model_ids": dict(Counter(r["model_ret"] for r in pres)),
                     "first_ts_utc": _dt.datetime.fromtimestamp(min(ts), _dt.timezone.utc).isoformat(timespec="minutes") if ts else "",
                     "last_ts_utc": _dt.datetime.fromtimestamp(max(ts), _dt.timezone.utc).isoformat(timespec="minutes") if ts else "",
                     "mean_latency_s": float(np.mean([r["latency_s"] for r in pres])) if pres else float("nan"),
                     "mean_input_tokens": float(np.mean([r["in_tok"] for r in pres])) if pres else float("nan")})
    return rows


def e3a_checks(D: dict) -> list[dict]:
    """Reproduce frozen numbers: Run 5 R2b / S_wrong per model (run5_primary / run5_secondary), Run 4 X3 arm accuracies."""
    rows = []
    prim = {(r["model"], r["test"]): r for r in csv.DictReader(open(RES / "run5_primary.csv", encoding="utf-8"))}
    sec = {(r["model"], r["test"]): r for r in csv.DictReader(open(RES / "run5_secondary.csv", encoding="utf-8"))}
    ms = model_sets(D)
    for alias, tier in R5_PLAN:
        ss = ms[("Run 5", alias)]
        for d in ss[0]["doses"]:
            est = np.mean([np.mean(s["arms"][f"k{d}"]["hit"].mean(1) - s["arms"]["k0"]["hit"].mean(1)) for s in ss])
            if alias == REF:
                fr = prim.get(("d1-ultra", "R2b")) if d == 3 else None
                frozen = float(fr["ref_jev113_estimate"]) if fr else float("nan")
                src = "run5_primary.csv ref_jev113_estimate (d1-ultra row)" if fr else ""
            else:
                fr = prim.get((alias, "R2b")) if d == 3 else sec.get((alias, f"S_wrong_k{d}"))
                frozen = float(fr["estimate"]) if fr else float("nan")
                src = "run5_primary.csv R2b" if d == 3 else f"run5_secondary.csv S_wrong_k{d}"
            rows.append({"analysis": TAG, "table": "reproduction check", "model": alias, "quantity": f"Run 5 dose k={d} - clean (acc)",
                         "this_script": float(est), "frozen": frozen, "source": src,
                         "match": bool(abs(est - frozen) < 1e-9) if np.isfinite(frozen) else ""})
    for s in ms[("Run 4 X3", REF)]:
        rows.append({"analysis": TAG, "table": "reproduction check", "model": REF, "quantity": f"Run 4 X3 {s['dataset']}: hits vs stages.run4.x3_table",
                     "this_script": s["hit_mismatch_vs_x3_table"], "frozen": 0.0, "source": "max abs difference over items x 9 arms",
                     "match": s["hit_mismatch_vs_x3_table"] == 0.0})
        rows.append({"analysis": TAG, "table": "feasibility", "model": REF, "quantity": f"Run 4 X3 {s['dataset']}: gold shown among the first 400",
                     "this_script": json.dumps(s["gold_shown_counts"]), "frozen": "", "source": "stages.run4 x3 meta"})
    inf = D["run5_info"]
    rows.append({"analysis": TAG, "table": "reproduction check", "model": "-", "quantity": "Run 5 dose ranks re-derived vs builder meta (mismatches)",
                 "this_script": inf["meta_rank_mismatch"], "frozen": 0, "match": inf["meta_rank_mismatch"] == 0})
    for k, (a, b) in inf["bare_identity"].items():
        rows.append({"analysis": TAG, "table": "reproduction check", "model": "-", "quantity": f"Run 5 {k}: bare request TF-IDF ns == dense ns",
                     "this_script": f"{a}/{b}", "frozen": "", "match": a == b})
    return rows


def cmd_e3a(a):
    D = load()
    t0 = time.time()
    write_csv("r16_e3a_checks.csv", e3a_checks(D))
    write_csv("r16_e3a_dose.csv", e3a_dose(D))
    log(f"dose done ({time.time() - t0:.0f}s)")
    write_csv("r16_e3a_strata.csv", e3a_strata(D))
    log(f"strata done ({time.time() - t0:.0f}s)")
    write_csv("r16_e3a_normalised.csv", e3a_normalised(D))
    write_csv("r16_e3a_d1ultra.csv", e3a_d1ultra(D))
    log(f"E3a done ({time.time() - t0:.0f}s)")


# ================================================================================================ E1: A/A size

def aa_hit_lp(p: dict, g: str) -> tuple[float, float]:
    return float(first_max(p) == g), math.log(max(float(p.get(g, 0.0)), FLOOR))


def drift_arrays(D: dict) -> dict:
    """(dataset, type) -> {'ids', 'cls', 'grp', 'acc' [n, 2] diffs, 'lp' [n, 2] diffs, agreement stats}."""
    by = defaultdict(list)
    for r in D["run6_drift"]:
        if r["p0"] is not None and r["p1"] is not None:
            by[(r["dataset"], r["type"])].append(r)
    out = {}
    for (k, t), rs in by.items():
        ids = sorted({r["item"] for r in rs}, key=lambda i: [x["item"] for x in rs].index(i))
        pos = {i: j for j, i in enumerate(ids)}
        acc, lp = np.zeros((len(ids), 2)), np.zeros((len(ids), 2))
        h0s, agree, ident, dpg, ts0, ts1, m01 = [], [], [], [], [], [], Counter()
        gold, grp = {}, {}
        for r in rs:
            j, q = pos[r["item"]], r["para"]
            h0, l0 = aa_hit_lp(r["p0"], r["gold"])
            h1, l1 = aa_hit_lp(r["p1"], r["gold"])
            acc[j, q], lp[j, q] = h1 - h0, l1 - l0
            h0s.append(h0)
            agree.append(first_max(r["p0"]) == first_max(r["p1"]))
            ident.append(all(abs(r["p0"].get(o, 0) - r["p1"].get(o, 0)) < 1e-12 for o in set(r["p0"]) | set(r["p1"])))
            dpg.append(abs(r["p1"].get(r["gold"], 0) - r["p0"].get(r["gold"], 0)))
            ts0.append(r["ts0"]); ts1.append(r["ts1"])
            m01[(r["m0"], r["m1"])] += 1
            gold[r["item"]], grp[r["item"]] = r["gold"], r["grp"]
        out[(k, t)] = {"ids": ids, "cls": [f"{k}:class:{gold[i]}" for i in ids], "grp": [grp[i] for i in ids], "acc": acc, "lp": lp,
                       "acc0": float(np.mean(h0s)), "agree": float(np.mean(agree)), "identical": float(np.mean(ident)),
                       "mean_abs_dpg": float(np.mean(dpg)), "n_hit_differs": int((acc != 0).sum()), "n_pairs": int(acc.size),
                       "ts0": (min(ts0), max(ts0)), "ts1": (min(ts1), max(ts1)), "models": dict(m01)}
    return out


def pooled_test(blocks: list[tuple], scheme: str, draws: int, tag: str, flips: np.ndarray | None = None) -> dict:
    """blocks: [(dataset, values [n] or [n, R], cls, grp)]. Paper's rule: per-dataset cluster bootstrap, dataset-equal mean.
    With R columns, every column is a separate replicate tested with the same bootstrap draws."""
    per_draws, ests = [], []
    for k, V, cls, grp in blocks:
        cl = cls if scheme == "class" else grp
        cidx, W = wmat(cl, draws, seed_of(tag, k, scheme))
        per_draws.append(boot(V, cl, cidx, W))
        ests.append(np.asarray(V, float).reshape(len(cl), -1).mean(0))
    return {"est": np.mean(ests, 0), "draws": np.mean(per_draws, 0)}


def p_cols(Dr: np.ndarray) -> dict:
    """Column-wise bootstrap p-values (one-sided lower / upper, two-sided) and the 90%-interval-excludes-0 flag."""
    n = Dr.shape[0]
    lo = (1 + (Dr <= 0).sum(0)) / (n + 1)       # H0: theta <= 0
    hi = (1 + (Dr >= 0).sum(0)) / (n + 1)       # H0: theta >= 0
    q5, q95 = np.quantile(Dr, [0.05, 0.95], axis=0)
    return {"p_sup": lo, "p_harm": hi, "p_two": np.minimum(1.0, 2 * np.minimum(lo, hi)), "ci_excl0": (q5 > 0) | (q95 < 0)}


def size_rows(pc: dict, base: dict) -> list[dict]:
    out = []
    R = len(pc["p_two"])
    for nm, rej in (("two-sided p <= 0.05", pc["p_two"] <= ALPHA), ("one-sided 'sup' p <= 0.05 (positive)", pc["p_sup"] <= ALPHA),
                    ("one-sided 'harm' p <= 0.05 (negative)", pc["p_harm"] <= ALPHA), ("90% interval excludes 0", pc["ci_excl0"])):
        x = int(np.sum(rej))
        lo, hi = cp95(x, R)
        out.append({**base, "rule": nm, "replicates": R, "rejections": x, "size": x / R, "cp95_lo": lo, "cp95_hi": hi,
                    "nominal": 0.10 if nm.startswith("90%") else ALPHA})
    return out


def e1_drift(D: dict, R: int, draws: int) -> tuple[list[dict], list[dict]]:
    arr = drift_arrays(D)
    keys = sorted({k for k, _ in arr})
    obs, size = [], []
    # observed A/A contrasts
    for t in DRIFT_TYPES:
        for metric in ("acc", "lp"):
            for scheme in ("class", "group"):
                blocks = [(k, arr[(k, t)][metric].mean(1), arr[(k, t)]["cls"], arr[(k, t)]["grp"]) for k in keys]
                res = pooled_test(blocks, scheme, B, f"drift/obs/{t}/{metric}")
                d = res["draws"][:, 0]
                lo, hi = q90(d)
                scale = 100.0 if metric == "acc" else 1.0
                obs.append({"analysis": TAG, "table": "Run 6 drift: observed A/A (re-sent - cached)", "request_type": t, "metric": metric,
                            "units": "accuracy points" if metric == "acc" else "nats (log p_gold)",
                            "scheme": "class clusters" if scheme == "class" else "item level (near-duplicate groups)",
                            "estimate": scale * float(res["est"][0]), "ci90_lo": scale * lo, "ci90_hi": scale * hi, "p_two": p_two(d),
                            "n_items": sum(len(arr[(k, t)]["ids"]) for k in keys),
                            "n_clusters": sum(len(set(arr[(k, t)]["cls" if scheme == "class" else "grp"])) for k in keys),
                            "per_dataset": {k: round(scale * float(arr[(k, t)][metric].mean()), 4) for k in keys}})
        for k in keys:
            a = arr[(k, t)]
            obs.append({"analysis": TAG, "table": "Run 6 drift: agreement of the two copies", "request_type": t, "dataset": k,
                        "n_pairs": a["n_pairs"], "acc_cached_pts": 100 * a["acc0"], "share_same_argmax": a["agree"],
                        "share_identical_vector": a["identical"], "n_item_paras_hit_differs": a["n_hit_differs"],
                        "mean_abs_delta_p_gold": a["mean_abs_dpg"],
                        "cached_ts_utc": [_dt.datetime.fromtimestamp(x, _dt.timezone.utc).isoformat(timespec="minutes") for x in a["ts0"]],
                        "resent_ts_utc": [_dt.datetime.fromtimestamp(x, _dt.timezone.utc).isoformat(timespec="minutes") for x in a["ts1"]],
                        "returned_model_ids": {f"{x}->{y}": c for (x, y), c in a["models"].items()}})
    # permutation size: independent sign flips of each item x paraphrase difference (which copy is 'control'), R replicates
    rng = np.random.default_rng(seed_of("drift/perm"))
    pv = defaultdict(dict)
    for t in DRIFT_TYPES:
        for metric in ("acc", "lp"):
            flipped = {}
            for k in keys:
                X = arr[(k, t)][metric]
                S = rng.choice([-1.0, 1.0], size=(X.shape[0], X.shape[1], R))
                flipped[k] = (X[:, :, None] * S).mean(1)        # [n, R]
            for scheme in ("class", "group"):
                nz = sum(int(np.abs(arr[(k, t)][metric]).sum() > 0) for k in keys)
                if nz == 0:
                    pc = {"p_two": np.ones(R), "p_sup": np.ones(R), "p_harm": np.ones(R), "ci_excl0": np.zeros(R, bool)}
                else:
                    blocks = [(k, flipped[k], arr[(k, t)]["cls"], arr[(k, t)]["grp"]) for k in keys]
                    res = pooled_test(blocks, scheme, draws, f"drift/perm/{t}/{metric}")
                    pc = p_cols(res["draws"])
                pv[(metric, scheme)][t] = pc["p_two"]
                size += size_rows(pc, {"analysis": TAG, "table": "Run 6 drift: permutation size", "test_set": "Run 6 drift A/A",
                                       "request_type": t, "metric": metric,
                                       "scheme": "class clusters" if scheme == "class" else "item level (near-duplicate groups)",
                                       "bootstrap_draws": draws, "item_paras_with_nonzero_difference":
                                       sum(int((arr[(k, t)][metric] != 0).sum()) for k in keys)})
    for (metric, scheme), d in pv.items():
        Pm = np.stack([d[t] for t in DRIFT_TYPES], 1)
        rej = (Pm.min(1) <= ALPHA / len(DRIFT_TYPES))
        x = int(rej.sum())
        lo, hi = cp95(x, R)
        size.append({"analysis": TAG, "table": "Run 6 drift: permutation size", "test_set": "Run 6 drift A/A, Holm family of 5 types",
                     "request_type": "any of 5 (Holm, FWER)", "metric": metric,
                     "scheme": "class clusters" if scheme == "class" else "item level (near-duplicate groups)", "rule": "Holm FWER at 0.05",
                     "replicates": R, "rejections": x, "size": x / R, "cp95_lo": lo, "cp95_hi": hi, "nominal": ALPHA, "bootstrap_draws": draws})
    return obs, size


def aa_sets(D: dict) -> dict:
    """group -> per item arrays of (hit_rep - hit_0) and (lp_rep - lp_0), paraphrase-averaged; gold classes."""
    by = defaultdict(list)
    for r in D["aa"]["pairs"]:
        by[(r["group"], r["alias"], r["rep"], r["stage"])].append(r)
    out = {}
    for key, rs in by.items():
        it = defaultdict(lambda: {"acc": [], "lp": [], "agree": [], "ident": [], "h0": []})
        gold = {}
        for r in rs:
            if r["gold"] in (None, "", "?"):
                continue
            h0, l0 = aa_hit_lp(r["p0"], r["gold"])
            h1, l1 = aa_hit_lp(r["p1"], r["gold"])
            x = it[r["item"]]
            x["acc"].append(h1 - h0); x["lp"].append(l1 - l0); x["h0"].append(h0)
            x["agree"].append(first_max(r["p0"]) == first_max(r["p1"]))
            x["ident"].append(all(abs(r["p0"].get(o, 0) - r["p1"].get(o, 0)) < 1e-12 for o in set(r["p0"]) | set(r["p1"])))
            gold[r["item"]] = r["gold"]
        ids = sorted(it)
        if not ids:
            continue
        ts0 = [r["ts0"] for r in rs if r.get("ts0")]
        ts1 = [r["ts1"] for r in rs if r.get("ts1")]
        out[key] = {"ids": ids, "cls": [f"class:{gold[i]}" for i in ids], "grp": ids,
                    "acc": np.array([np.mean(it[i]["acc"]) for i in ids]), "lp": np.array([np.mean(it[i]["lp"]) for i in ids]),
                    "acc_pairs": [np.array(it[i]["acc"]) for i in ids], "n_pairs": sum(len(it[i]["acc"]) for i in ids),
                    "agree": float(np.mean([a for i in ids for a in it[i]["agree"]])),
                    "ident": float(np.mean([a for i in ids for a in it[i]["ident"]])),
                    "acc0": float(np.mean([a for i in ids for a in it[i]["h0"]])),
                    "n_hit_differs": int(sum(np.sum(np.array(it[i]["acc"]) != 0) for i in ids)),
                    "gap_hours": (np.median(ts1) - np.median(ts0)) / 3600 if ts0 and ts1 else float("nan")}
    return out


def e1_aa_sets(D: dict, R: int, draws: int) -> tuple[list[dict], list[dict], list[dict]]:
    sets = aa_sets(D)
    inv, obs, size = [], [], []
    rng = np.random.default_rng(seed_of("aa/perm"))
    tot_rej = defaultdict(lambda: [0, 0])
    real = defaultdict(lambda: [0, 0])
    for (g, alias, rep, stage), s in sorted(sets.items()):
        n_cls = len(set(s["cls"]))
        inv.append({"analysis": TAG, "table": "identical-resend (A/A) inventory", "group": g, "alias": alias, "stage": stage,
                    "rep_vs_0": rep, "n_items": len(s["ids"]), "n_pairs": s["n_pairs"], "n_classes": n_cls,
                    "acc_rep0_pts": 100 * s["acc0"], "share_same_argmax": s["agree"], "share_identical_vector": s["ident"],
                    "n_pairs_hit_differs": s["n_hit_differs"], "median_gap_hours": s["gap_hours"]})
        for metric in ("acc", "lp"):
            for scheme in ("class", "group"):
                cl = s["cls"] if scheme == "class" else s["grp"]
                cidx, W = wmat(cl, B, seed_of("aa/obs", g, alias, rep, metric, scheme))
                d = boot(s[metric], cl, cidx, W)[:, 0]
                pt = p_two(d)
                scale = 100.0 if metric == "acc" else 1.0
                obs.append({"analysis": TAG, "table": "A/A sets: observed contrast (rep - rep 0)", "group": g, "alias": alias,
                            "stage": stage, "rep_vs_0": rep, "metric": metric, "scheme": "class clusters" if scheme == "class" else "item level",
                            "estimate": scale * float(s[metric].mean()), "ci90_lo": scale * q90(d)[0], "ci90_hi": scale * q90(d)[1],
                            "p_two": pt, "reject_two_sided_0.05": bool(pt <= ALPHA), "n_items": len(s["ids"]), "n_clusters": len(cidx)})
                for bucket in ("all sets", ">= 8 classes" if n_cls >= 8 else "< 8 classes"):
                    real[(metric, scheme, bucket)][0] += int(pt <= ALPHA)
                    real[(metric, scheme, bucket)][1] += 1
        # permutation size (accuracy endpoint): sign flips of each item x paraphrase pair difference
        for scheme in ("class", "group"):
            cl = s["cls"] if scheme == "class" else s["grp"]
            if s["n_hit_differs"] == 0:
                pc = {"p_two": np.ones(R), "p_sup": np.ones(R), "p_harm": np.ones(R), "ci_excl0": np.zeros(R, bool)}
            else:
                V = np.stack([(x[:, None] * rng.choice([-1.0, 1.0], size=(len(x), R))).mean(0) for x in s["acc_pairs"]], 0)
                cidx, W = wmat(cl, draws, seed_of("aa/perm", g, alias, rep, scheme))
                pc = p_cols(boot(V, cl, cidx, W))
            rows = size_rows(pc, {"analysis": TAG, "table": "A/A sets: permutation size", "test_set": g, "alias": alias,
                                  "rep_vs_0": rep, "metric": "acc", "scheme": "class clusters" if scheme == "class" else "item level",
                                  "n_classes": n_cls, "bootstrap_draws": draws, "pairs_with_nonzero_difference": s["n_hit_differs"]})
            size += rows
            for bucket in ("all sets", ">= 8 classes" if n_cls >= 8 else "< 8 classes"):
                tot_rej[(scheme, bucket)][0] += rows[0]["rejections"]
                tot_rej[(scheme, bucket)][1] += rows[0]["replicates"]
    for (metric, scheme, bucket), (x, n) in sorted(real.items()):
        lo, hi = cp95(x, n)
        size.append({"analysis": TAG, "table": "A/A sets: observed tests (each set = one A/A test)", "test_set": bucket,
                     "metric": metric, "scheme": "class clusters" if scheme == "class" else "item level", "rule": "two-sided p <= 0.05",
                     "replicates": n, "rejections": x, "size": x / n if n else float("nan"), "cp95_lo": lo, "cp95_hi": hi, "nominal": ALPHA})
    for (scheme, bucket), (x, n) in sorted(tot_rej.items()):
        lo, hi = cp95(x, n)
        size.append({"analysis": TAG, "table": "A/A sets: permutation size, sets pooled", "test_set": bucket,
                     "metric": "acc", "scheme": "class clusters" if scheme == "class" else "item level", "rule": "two-sided p <= 0.05",
                     "replicates": n, "rejections": x, "size": x / n if n else float("nan"), "cp95_lo": lo, "cp95_hi": hi, "nominal": ALPHA,
                     "note": "replicates within a set share bootstrap draws; the CP interval treats them as independent"})
    c = D["aa"]["counts"]
    inv.append({"analysis": TAG, "table": "other request overlaps (not A/A)", "group": "Run 5 Jev 1.14 observations by the stage that first stored the response",
                "n_pairs": json.dumps(c["run5_jev114_obs_by_first_stage"]),
                "note": "a Run 5 request already in the cache was served from it, not re-sent: no second response exists"})
    inv.append({"analysis": TAG, "table": "other request overlaps (not A/A)", "group": "Run 5 Jev 1.14 unique keys by first stage",
                "n_pairs": json.dumps(c["run5_jev114_unique_keys_by_first_stage"])})
    inv.append({"analysis": TAG, "table": "other request overlaps (not A/A)", "group": "same request (hash, item, rep 0) answered by Jev 1.13 and Jev 1.14",
                "n_pairs": c["jev113_jev114_same_request_rep0"], "note": "a version contrast, not an A/A pair"})
    inv.append({"analysis": TAG, "table": "other request overlaps (not A/A)", "group": "rep >= 1 observations without a unique rep-0 partner",
                "n_pairs": c["unpaired_rep_ge1_observations"]})
    inv.append({"analysis": TAG, "table": "other request overlaps (not A/A)", "group": "responses by alias", "n_pairs": json.dumps(c["responses_by_alias"])})
    return inv, obs, size


def e1_stress(R: int, draws: int) -> list[dict]:
    """Not A/A. Sign-flip nulls built from real paired contrasts: v_i = s * d_i with s = +-1 drawn per item ('item flips') or per
    gold class ('class flips': mean-zero class effects of the real between-class spread). Tested with the paper's class-cluster
    and item-level bootstraps."""
    rows = []
    rng = np.random.default_rng(seed_of("stress"))
    tests = []
    for r in csv.DictReader(open(RES / "gate_items.csv", encoding="utf-8")):
        tests.append((r["arm"], r["dataset"], r["item"], r["gold"], float(r["acc_t"]) - float(r["acc_c"])))
    by = defaultdict(list)
    for arm, k, i, g, d in tests:
        by[(f"Gate {arm}", ((k,),))].append((k, i, g, d))
    r6 = list(csv.DictReader(open(RES / "run6_items.csv", encoding="utf-8")))
    for nm, f in (("Run 6 B clean - bare (P1 values)", lambda x: float(x["B_a0"]) - float(x["bare"])),
                  ("Run 6 one-rival B (P2 values)", lambda x: 0.5 * (float(x["B_S2"]) - float(x["B_R2"]) + float(x["B_S3"]) - float(x["B_R3"]))),
                  ("Run 6 A clean - delete 3", lambda x: float(x["A_a0"]) - float(x["A_D3"]))):
        by[(nm, (("massive", "ledgar", "metatool"),))] = [(x["dataset"], x["item"], x["gold"], f(x)) for x in r6]
    for (nm, _), its in sorted(by.items()):
        dss = sorted({x[0] for x in its})
        dat = {k: [x for x in its if x[0] == k] for k in dss}
        for flip in ("item", "class"):
            blocks = {}
            for k in dss:
                d = np.array([x[3] for x in dat[k]])
                cls = [f"{k}:class:{x[2]}" for x in dat[k]]
                if flip == "item":
                    S = rng.choice([-1.0, 1.0], size=(len(d), R))
                else:
                    uc = sorted(set(cls))
                    sc = rng.choice([-1.0, 1.0], size=(len(uc), R))
                    ix = {c: j for j, c in enumerate(uc)}
                    S = sc[[ix[c] for c in cls]]
                blocks[k] = (d[:, None] * S, cls, [f"{k}:{x[1]}" for x in dat[k]])
            for scheme in ("class", "group"):
                res = pooled_test([(k, *blocks[k]) for k in dss], scheme, draws, f"stress/{nm}/{flip}")
                pc = p_cols(res["draws"])
                rows += size_rows(pc, {"analysis": TAG + " - stress test, not A/A", "table": "sign-flip null on real contrasts",
                                       "contrast": nm, "datasets": "+".join(dss), "null": f"{flip}-level sign flips",
                                       "scheme": "class clusters" if scheme == "class" else "item level",
                                       "n_items": sum(len(dat[k]) for k in dss),
                                       "n_classes": sum(len({x[2] for x in dat[k]}) for k in dss),
                                       "min_classes_per_dataset": min(len({x[2] for x in dat[k]}) for k in dss),
                                       "observed_estimate_pts": 100 * float(np.mean([np.mean([x[3] for x in dat[k]]) for k in dss])),
                                       "bootstrap_draws": draws})
    # aggregate over contrasts by the smallest number of classes per dataset (two-sided rule)
    agg = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r["rule"] == "two-sided p <= 0.05":
            m = r["min_classes_per_dataset"]
            b = "2 classes" if m <= 2 else "8 classes" if m <= 8 else "20 classes" if m <= 20 else "25 classes" if m <= 25 else ">= 49 classes"
            a = agg[(b, r["null"], r["scheme"])]
            a[0] += r["rejections"]; a[1] += r["replicates"]; a[2] += 1
    for (b, nl, sc), (x, n, c) in sorted(agg.items()):
        lo, hi = cp95(x, n)
        rows.append({"analysis": TAG + " - stress test, not A/A", "table": "sign-flip null: aggregate by classes per dataset",
                     "contrast": f"{c} contrasts", "null": nl, "scheme": sc, "min_classes_per_dataset": b, "rule": "two-sided p <= 0.05",
                     "replicates": n, "rejections": x, "size": x / n, "cp95_lo": lo, "cp95_hi": hi, "nominal": ALPHA,
                     "note": "Run 6 contrasts pool three datasets (smallest 20 classes); replicates share bootstrap draws within a contrast"})
    return rows


def e1_checks(D: dict, obs: list[dict]) -> list[dict]:
    rows = []
    sec = {r["test"]: r for r in csv.DictReader(open(RES / "run6_secondary.csv", encoding="utf-8"))}
    fr = sec.get("drift: clean A re-sent - cached")
    mine = next(r for r in obs if r.get("request_type") == "clean" and r.get("metric") == "acc" and r.get("scheme") == "class clusters"
                and r["table"].startswith("Run 6 drift: observed"))
    rows.append({"analysis": TAG, "table": "reproduction check", "quantity": "Run 6 drift: clean A re-sent - cached (acc)",
                 "this_script": mine["estimate"] / 100, "frozen": float(fr["estimate"]) if fr else float("nan"),
                 "source": "run6_secondary.csv", "match": bool(fr and abs(mine["estimate"] / 100 - float(fr["estimate"])) < 1e-9)})
    return rows


def cmd_e1(a):
    D = load()
    t0 = time.time()
    obs, size = e1_drift(D, a.perm, B)
    log(f"Run 6 drift done ({time.time() - t0:.0f}s)")
    inv, obs2, size2 = e1_aa_sets(D, a.perm_sets, a.draws_sets)
    log(f"A/A sets done ({time.time() - t0:.0f}s)")
    stress = e1_stress(a.perm_sets, a.draws_sets)
    log(f"stress test done ({time.time() - t0:.0f}s)")
    write_csv("r16_e1_checks.csv", e1_checks(D, obs))
    write_csv("r16_e1_aa_observed.csv", obs + obs2)
    write_csv("r16_e1_aa_inventory.csv", inv)
    write_csv("r16_e1_aa_size.csv", size + size2)
    write_csv("r16_e1_stress_null.csv", stress)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("extract", "e3a", "e1", "all"))
    ap.add_argument("--fresh", action="store_true", help="extract: redo every part instead of reusing the work pickles")
    ap.add_argument("--perm", type=int, default=2000, help="E1: sign-flip replicates per Run 6 drift test")
    ap.add_argument("--perm-sets", type=int, default=1000, help="E1: replicates per other A/A set and per stress-test contrast")
    ap.add_argument("--draws-sets", type=int, default=2000, help="E1: bootstrap draws per replicate for the other sets / stress test")
    a = ap.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(4)
    except Exception:  # noqa: BLE001
        pass
    if a.cmd in ("extract", "all"):
        cmd_extract(a)
    if a.cmd in ("e3a", "all"):
        cmd_e3a(a)
    if a.cmd in ("e1", "all"):
        cmd_e1(a)


if __name__ == "__main__":
    main()
