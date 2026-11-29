"""Round 8c, FREE analyses answering the third mock review (N126-N130, optional N125).  NO API CALLS, EVER.

Reuses analysis_r8b.py (cells pickle r8b_cells.pkl: Jev probability vectors, neighbours, dense LR) and analysis_r8_value.py (read-only
cache, request rebuilding with the project's own technique code; cache misses are counted and skipped, never fetched).  Writes only
NEW files: experiments/results/r8c_*.csv, experiments/figures/fig21_*.png; intermediate pickles go to ~/.jev-prompt-lab/r8c_work
(outside the project tree, like analysis_r8_rigor's R8_WORK).

    python experiments/analysis_r8c.py extract_new   # light-battery arms of the new datasets (prod_ext) from the cache -> r8c_work/new_ds.pkl
    python experiments/analysis_r8c.py n126          # nested selection of the retriever-only vote (cross-fitted, leave-pool-out), TOST
    python experiments/analysis_r8c.py n127          # zero-token ensembles: bare x vote^a, bare + dense LR, bare x vote x LR (cross-fitted)
    python experiments/analysis_r8c.py n128          # kNN vote and dense LR under the N102 / N110 label corruptions vs Jev
    python experiments/analysis_r8c.py n129          # headroom predictors (share of errors removed vs K, bare accuracy, length, names, ...)
    python experiments/analysis_r8c.py n130          # Holm / BH with near-duplicate groups as clusters (few-class sets)
    python experiments/analysis_r8c.py n125          # post-hoc priors vs in-prompt priors on the new datasets
    python experiments/analysis_r8c.py fig           # fig21_r8c_controls.png
    python experiments/analysis_r8c.py all

Conventions as analysis_r8b: probabilities = mean over the two paraphrases, prediction = argmax of the mean; intervals = paired item
bootstrap, 90% (5th/95th percentiles), the same resampling matrix for every system of a cell; pooled = dataset-equal weights, mean of
the per-cell bootstrap draws.  Environment: HF_HUB_DISABLE_SYMLINKS_WARNING=1, PYTHONIOENCODING=utf-8, project venv, project root.
Threads are capped at 2 (the machine is shared).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r8c.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_r8b as RB  # noqa: E402

V = RB.V
ROOT, RES, FIG = V.ROOT, V.RES, V.FIG
WORK = Path(os.environ.get("R8C_WORK", Path.home() / ".jev-prompt-lab" / "r8c_work"))
OKABE = V.OKABE
EPS = 0.005
CANDS = ("vote5", "vote10", "vote20", "vote20s", "vote5d", "vote20d", "vote5_pc", "vote10_pc", "vote20_pc", "vote5d_pc", "vote20d_pc")
NEW_KEYS = ["w2c", "bfclgate", "metatool", "metatool_c", "fomc", "unfairtos", "nvdsev", "fpb50", "fpbdial", "nlbse", "oaimod_v", "pubmedqa"]
NEW_LABEL = {"w2c": "When2Call", "bfclgate": "BFCL gate", "metatool": "MetaTool (readable)", "metatool_c": "MetaTool (cryptic ids)", "fomc": "FOMC",
             "unfairtos": "UNFAIR-ToS", "nvdsev": "NVD severity", "fpb50": "PhraseBank 50Agree", "fpbdial": "PhraseBank AllAgree dev (dial)",
             "nlbse": "NLBSE issues", "oaimod_v": "OpenAI moderation (violence)", "pubmedqa": "PubMedQA"}
MARGINS = (0.02, 0.01)


def lab(ds: str) -> str:
    return NEW_LABEL.get(ds, RB.lab(ds))


def rnd(x, k=4):
    return RB.rnd(x, k)


def q90(x):
    return RB.q90(np.asarray(x, float))


def write(name: str, rows: list[dict]):
    V.write_csv(RES / name, rows)
    print("wrote", (RES / name).relative_to(ROOT), f"({len(rows)} rows)", flush=True)


def tost(draws: np.ndarray, m: float):
    """Bootstrap TOST at the 5% level per side: equivalent iff the 90% percentile interval lies inside (-m, +m)."""
    lo, hi = q90(draws)
    p = max(float((draws <= -m).mean()), float((draws >= m).mean()))
    return {"equiv": bool(lo > -m and hi < m), "p_tost": p}


# ================================================================================================ shared machinery
def crossfit(H: np.ndarray, R: int = 20, folds: int = 5, seed: int = 0):
    """H [C, n]: per-item hits of C candidate configurations.  For each of R random 5-fold partitions, the candidate with the best
    accuracy on the other four folds (first in order on ties) is applied to the held-out fold.  Returns the per-item hit averaged over
    the R partitions (a bagged cross-fit) and how often each candidate was selected."""
    C, n = H.shape
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    cnt = np.zeros(C)
    tot = H.sum(1)
    for _ in range(R):
        f = rng.permutation(n) % folds
        for k in range(folds):
            te = f == k
            j = int(np.argmax((tot - H[:, te].sum(1)) / max((~te).sum(), 1)))
            out[te] += H[j, te]
            cnt[j] += 1
    return out / R, cnt


def boot_draws(W: np.ndarray, d: np.ndarray) -> np.ndarray:
    return (W @ d.astype(np.float32)) / len(d)


def cell_groups(D: dict):
    g = RB.pooled_groups(D)
    return {"tfidf_banking_clinc": g["tfidf_banking_clinc"], "tfidf_other": g["tfidf_other"], "dense_main": g["dense_main"]}


def is_bc(ds: str) -> bool:
    return ds.startswith("b77") or ds == "clinc"


_EMB = None


def emb():
    global _EMB
    if _EMB is None:
        _EMB = RB.ROEmbedder()
    return _EMB


_TF: dict = {}


def tfidf_for(D: dict, ds: str):
    """The TF-IDF vectorizer the cell's neighbours were built with (prodtransfer NS for the production sets, pool-only for S1)."""
    if ds not in _TF:
        if ds in RB.S1_DS:
            from sklearn.feature_extraction.text import TfidfVectorizer
            pl = D["pool"][ds]
            _TF[ds] = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(pl["texts"])
        else:
            from jev_prompt_lab.stages import prodtransfer as PT
            _TF[ds] = PT.NS(RB.get_dataset(ds)).tf
    return _TF[ds]


def parse_cand(nm: str, retr: str, K: int):
    pc = nm.endswith("_pc")
    base = nm[:-3] if pc else nm
    cap = None
    if base.endswith("s"):
        cap = 10 if K == 2 else 3
        base = base[:-1]
    r = retr
    if base.endswith("d"):
        r = "dense"
        base = base[:-1]
    return r, int(base[4:]), cap, pc


# ================================================================================================ N126 nested vote selection
def topk_excl_self(Q, Xp, keep_global: np.ndarray, m: int = 20, chunk: int = 800, sparse: bool = True):
    """Top-m neighbours of each pool row among the OTHER pool rows (leave-one-out), indices in the full-pool index space."""
    n = Q.shape[0]
    I = np.zeros((n, m), np.int32)
    S = np.zeros((n, m), np.float32)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        s = (Q[a:b] @ Xp.T)
        s = s.toarray() if sparse else np.asarray(s)
        s = s.astype(np.float32)
        s[np.arange(b - a), np.arange(a, b)] = -1e9
        part = np.argpartition(-s, m - 1, axis=1)[:, :m]
        ps = np.take_along_axis(s, part, 1)
        o = np.argsort(-ps, axis=1, kind="stable")
        I[a:b] = keep_global[np.take_along_axis(part, o, 1)]
        S[a:b] = np.take_along_axis(ps, o, 1)
    return I, S


def lpo_select(D: dict, c, cands: list) -> tuple[str, dict]:
    """Choose the vote variant on the labelled POOL alone (each pool item voted on by the other pool items), weighting pool items by
    deployment prior / pool share where a non-dev prior exists (the target of the prior-corrected variants).  No dev item is used."""
    ds, P, K = c.ds, c.P, c.K
    pool = D["pool"][ds]
    keep = np.where(pool["rank"] < P)[0]
    texts = [pool["texts"][i] for i in keep]
    yl = pool["labels"][keep]
    nb = {}
    need = {parse_cand(nm, c.retr, K)[0] for nm in cands}
    if "tfidf" in need:
        X = tfidf_for(D, ds).transform(texts)
        nb["tfidf"] = topk_excl_self(X, X, keep, sparse=True)
    if "dense" in need:
        E = emb().embed(texts)
        nb["dense"] = topk_excl_self(E, E, keep, sparse=False)
    prior = RB.rest_prior(ds, c.classes)
    psh = np.bincount(yl, minlength=K).astype(float)
    psh = psh / psh.sum()
    w = (prior[yl] / np.maximum(psh[yl], 1e-9)) if prior is not None else np.ones(len(yl))
    accs = {}
    for nm in cands:
        r, k, cap, pc = parse_cand(nm, c.retr, K)
        p = RB.vote_probs(nb[r][0], nb[r][1], pool["labels"], K, k, cap=cap)
        if pc:
            if prior is None:
                continue
            p = RB.prior_correct(p, psh, prior)
        accs[nm] = float(((p.argmax(1) == yl) * w).sum() / w.sum())
    best = max([nm for nm in cands if nm in accs], key=lambda nm: (accs[nm], -cands.index(nm)))
    return best, accs


def cmd_n126(args):
    D = RB.load()
    rows, pooled = [], []
    groups = cell_groups(D)
    store = {}
    for gname, keys in groups.items():
        for key in keys:
            c = RB.build_cell(D, *key)
            cands = [nm for nm in CANDS if nm in c.S]
            H = np.stack([c.S[nm].hit for nm in cands])
            hcf, cnt = crossfit(H, R=20, folds=5, seed=0)
            lpo_name, lpo_acc = lpo_select(D, c, cands)
            di, dsim = D["nb"][(c.ds, "dense", c.P)]
            v10d = RB.vote_probs(di[c.ix], dsim[c.ix], c.pool_labels, c.K, 10)
            h10d = (v10d.argmax(1) == c.y).astype(float)
            sysh = {"jev": c.S["jev"].hit, "vote_insample_best": c.S["votebest"].hit, "vote_crossfit": hcf,
                    "vote_leave_pool_out": c.S[lpo_name].hit, "vote_dense_k10_fixed": h10d, "lr": c.S["lr"].hit if "lr" in c.S else None,
                    "bare": c.S["bare"].hit}
            store[key] = sysh
            r = {"group": gname, "dataset": c.ds, "label": lab(c.ds), "retriever": c.retr, "P": c.P, "n": c.n,
                 "insample_best": c.votebest_name, "leave_pool_out_choice": lpo_name,
                 "crossfit_choices": "; ".join(f"{cands[j]}:{int(v)}" for j, v in sorted(enumerate(cnt), key=lambda t: -t[1]) if v > 0)}
            for nm, h in sysh.items():
                if h is not None:
                    r["acc_" + nm] = rnd(h.mean())
            for b in ("vote_insample_best", "vote_crossfit", "vote_leave_pool_out", "vote_dense_k10_fixed", "lr"):
                if sysh[b] is None:
                    continue
                d = sysh["jev"] - sysh[b]
                dr = boot_draws(c.W, d)
                lo, hi = q90(dr)
                r[f"jev_minus_{b}"] = rnd(d.mean()); r[f"jev_minus_{b}_lo"] = rnd(lo); r[f"jev_minus_{b}_hi"] = rnd(hi)
            r["optimism_insample_minus_crossfit"] = rnd(c.S["votebest"].hit.mean() - hcf.mean())
            r["optimism_insample_minus_lpo"] = rnd(c.S["votebest"].hit.mean() - c.S[lpo_name].hit.mean())
            r["lpo_pool_acc_of_choice"] = rnd(lpo_acc[lpo_name])
            rows.append(r)
            print(f"{c.ds:<12} {c.retr:<6} P={c.P:<4} jev {c.S['jev'].point('acc'):.3f} best-in-sample {c.S['votebest'].point('acc'):.3f} ({c.votebest_name}) "
                  f"cross-fit {hcf.mean():.3f}  leave-pool-out {c.S[lpo_name].hit.mean():.3f} ({lpo_name})  dense-k10 {h10d.mean():.3f}", flush=True)
    write("r8c_n126_cells.csv", rows)
    # ---- pooled (dataset-equal weights) and TOST
    variants = {"tfidf_banking_clinc": groups["tfidf_banking_clinc"], "tfidf_other": groups["tfidf_other"], "dense_main": groups["dense_main"],
                "dense_banking_clinc": [k for k in groups["dense_main"] if is_bc(k[0])], "dense_other": [k for k in groups["dense_main"] if not is_bc(k[0])],
                "bc_3_distinct_itemsets (b77_20, b77full, clinc)": [k for k in groups["tfidf_banking_clinc"] if k[0] in ("b77_20", "b77full", "clinc")],
                "bc_no_selected_subset (drop b77_20s1)": [k for k in groups["tfidf_banking_clinc"] if k[0] != "b77_20s1"]}
    for gname, keys in variants.items():
        if not keys:
            continue
        for b in ("vote_insample_best", "vote_crossfit", "vote_leave_pool_out", "vote_dense_k10_fixed", "lr"):
            use = [k for k in keys if store[k][b] is not None]
            draws = np.mean([boot_draws(RB.build_cell(D, *k).W, store[k]["jev"] - store[k][b]) for k in use], axis=0)
            pt = float(np.mean([(store[k]["jev"] - store[k][b]).mean() for k in use]))
            lo, hi = q90(draws)
            r = {"group": gname, "comparison": f"jev - {b}", "n_cells": len(use), "cells": " ".join(f"{k[0]}/{k[1]}" for k in use),
                 "mean": rnd(pt), "lo": rnd(lo), "hi": rnd(hi)}
            for m in MARGINS:
                t = tost(draws, m)
                r[f"equiv_pm{int(m * 100)}pt"] = t["equiv"]; r[f"p_tost_pm{int(m * 100)}pt"] = rnd(t["p_tost"])
            pooled.append(r)
    write("r8c_n126_pooled.csv", pooled)
    for r in pooled:
        if r["group"] in ("tfidf_banking_clinc", "tfidf_other", "dense_banking_clinc", "dense_other"):
            print(f"{r['group']:<22} {r['comparison']:<30} {100 * r['mean']:+.2f} [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}]  "
                  f"TOST+-2: {r['equiv_pm2pt']} (p {r['p_tost_pm2pt']})  +-1: {r['equiv_pm1pt']}")


# ================================================================================================ N127 zero-token ensembles
A_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0)
W_GRID = tuple(np.round(np.linspace(0, 1, 11), 2))
AB_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)


def hits_of(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (logits.argmax(1) == y).astype(np.float32)


def ensemble_hits(c, cands):
    y = c.y
    lb = np.log(V.norm(c.S["bare"].p + EPS))
    lv = {nm: np.log(np.maximum(c.S[nm].p, 1e-6)) for nm in cands}
    out = {}
    # bare x vote^a
    H, cfg = [], []
    for nm in cands:
        for a in A_GRID:
            H.append(hits_of(lb + a * lv[nm], y)); cfg.append(f"{nm}^{a:g}")
    out["bare_x_vote"] = (np.stack(H), cfg)
    if "lr" in c.S:
        ll = np.log(np.maximum(c.S["lr"].p, 1e-6))
        H, cfg = [], []
        for a in A_GRID:
            H.append(hits_of(lb + a * ll, y)); cfg.append(f"geo lr^{a:g}")
        for w in W_GRID:
            H.append(hits_of(w * c.S["bare"].p + (1 - w) * c.S["lr"].p, y)); cfg.append(f"arith w_bare={w:g}")
        out["bare_plus_lr"] = (np.stack(H), cfg)
        H, cfg = [], []
        for nm in cands:
            for a in AB_GRID:
                for b in AB_GRID:
                    H.append(hits_of(lb + a * lv[nm] + b * ll, y)); cfg.append(f"{nm}^{a:g} lr^{b:g}")
        out["bare_x_vote_x_lr"] = (np.stack(H), cfg)
    H = np.stack([c.S[nm].hit for nm in cands])
    out["vote_alone"] = (H, list(cands))
    return out


def cmd_n127(args):
    D = RB.load()
    rows, pooled = [], []
    groups = cell_groups(D)
    store = {}
    for gname, keys in groups.items():
        for key in keys:
            c = RB.build_cell(D, *key)
            cands = [nm for nm in CANDS if nm in c.S]
            E = ensemble_hits(c, cands)
            sysh = {"jev": c.S["jev"].hit, "bare": c.S["bare"].hit, "lr": c.S["lr"].hit if "lr" in c.S else None}
            r = {"group": gname, "dataset": c.ds, "label": lab(c.ds), "retriever": c.retr, "P": c.P, "n": c.n,
                 "tok_bare": rnd(c.tok_c, 1), "tok_jev": rnd(c.tok_t, 1)}
            for nm, (H, cfg) in E.items():
                hcf, cnt = crossfit(H, R=10, folds=5, seed=1)
                sysh[nm] = hcf
                r[f"acc_{nm}_insample"] = rnd(H.mean(1).max())
                top = sorted(enumerate(cnt), key=lambda t: -t[1])[:3]
                r[f"{nm}_top_configs"] = "; ".join(f"{cfg[j]}:{int(v)}" for j, v in top if v > 0)
            for nm, h in sysh.items():
                if h is not None:
                    r["acc_" + nm] = rnd(h.mean())
            for a_, b_ in (("jev", "bare_x_vote"), ("jev", "bare_plus_lr"), ("jev", "bare_x_vote_x_lr"), ("jev", "vote_alone"),
                           ("bare_x_vote", "vote_alone"), ("bare_x_vote", "bare"), ("bare_plus_lr", "lr")):
                if sysh.get(a_) is None or sysh.get(b_) is None:
                    continue
                d = sysh[a_] - sysh[b_]
                lo, hi = q90(boot_draws(c.W, d))
                r[f"{a_}_minus_{b_}"] = rnd(d.mean()); r[f"{a_}_minus_{b_}_lo"] = rnd(lo); r[f"{a_}_minus_{b_}_hi"] = rnd(hi)
            store[key] = sysh
            rows.append(r)
            print(f"{c.ds:<12} {c.retr:<6} jev {sysh['jev'].mean():.3f} bare {sysh['bare'].mean():.3f} vote(cf) {sysh['vote_alone'].mean():.3f} "
                  f"bare x vote(cf) {sysh['bare_x_vote'].mean():.3f}" + (f" bare+LR(cf) {sysh['bare_plus_lr'].mean():.3f} 3-way {sysh['bare_x_vote_x_lr'].mean():.3f}"
                                                                         if 'bare_plus_lr' in sysh else ""), flush=True)
    write("r8c_n127_cells.csv", rows)
    variants = {"tfidf_banking_clinc": groups["tfidf_banking_clinc"], "tfidf_other": groups["tfidf_other"],
                "dense_banking_clinc": [k for k in groups["dense_main"] if is_bc(k[0])], "dense_other": [k for k in groups["dense_main"] if not is_bc(k[0])]}
    for gname, keys in variants.items():
        for nm in ("jev", "bare", "vote_alone", "bare_x_vote", "bare_plus_lr", "bare_x_vote_x_lr", "lr"):
            use = [k for k in keys if store[k].get(nm) is not None]
            if not use:
                continue
            pooled.append({"group": gname, "comparison": nm, "n_cells": len(use), "mean": rnd(np.mean([store[k][nm].mean() for k in use])),
                           "lo": None, "hi": None})
        for a_, b_ in (("jev", "bare_x_vote"), ("jev", "bare_plus_lr"), ("jev", "bare_x_vote_x_lr"), ("jev", "vote_alone"), ("bare_x_vote", "vote_alone"),
                       ("bare_x_vote", "bare")):
            use = [k for k in keys if store[k].get(a_) is not None and store[k].get(b_) is not None]
            if not use:
                continue
            draws = np.mean([boot_draws(RB.build_cell(D, *k).W, store[k][a_] - store[k][b_]) for k in use], axis=0)
            lo, hi = q90(draws)
            r = {"group": gname, "comparison": f"{a_} - {b_}", "n_cells": len(use), "mean": rnd(np.mean([(store[k][a_] - store[k][b_]).mean() for k in use])),
                 "lo": rnd(lo), "hi": rnd(hi)}
            t = tost(draws, 0.02)
            r["equiv_pm2pt"], r["p_tost_pm2pt"] = t["equiv"], rnd(t["p_tost"])
            pooled.append(r)
    write("r8c_n127_pooled.csv", pooled)
    for r in pooled:
        if r["lo"] is not None:
            print(f"{r['group']:<22} {r['comparison']:<28} {100 * r['mean']:+.2f} [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}]")


# ================================================================================================ N128 corruption of the baselines
N128_DS = ["b77_20", "tweetfin", "cfpb"]
LR_CONDS = ("top1", "top3", "rand1", "rand3", "uniform_40", "confusable_40")


def _vote_one(labels_idx: np.ndarray, sims: np.ndarray, K: int, eps: float = 1e-3) -> np.ndarray:
    out = np.full(K, eps)
    for r, (l, s) in enumerate(zip(labels_idx, sims)):
        out[l] += max(float(s), 0.0) + 1e-6 / (r + 1)
    return out / out.sum()


def cmd_n128(args):
    V._patch_cache()
    RO = V.ROCache()
    from sklearn.linear_model import LogisticRegression
    from jev_prompt_lab.stages import prodtransfer as PT
    from jev_prompt_lab.stages import r8_mechanism as M
    rows, cmp_rows = [], []
    lr_items = None if args.lr_items <= 0 else args.lr_items
    for ds in N128_DS:
        t0 = time.time()
        d = RB.get_dataset(ds)
        ns = PT.NS(d)
        assert ns.name == ds, (ns.name, ds)
        items = ns.items
        classes = list(ns.opts)
        ci = {o: i for i, o in enumerate(classes)}
        K = len(classes)
        y = np.array([ci[i.gold] for i in items])
        n = len(items)
        pool = ns.pool(M.P100)
        plab = np.array([ci[l] for l in pool[0]])
        # ---- Jev under every corruption, from the cache (the N102 / N110 techniques rebuilt offline)
        techs = [t for t in M.n102_techs(ns, n, 2) + M.n110_techs(ns, n, 2) if t.kind == "pair"]
        jev = {}
        clean_jev = None
        for t in techs:
            cond = t.params["comparison"]
            got, miss = V.rows_for(RO, t, {}, items, list(classes))
            Pc, Pt = got["c"][0], got["t"][0]
            ok = V.usable(Pc) & V.usable(Pt)
            pc = V.norm(V.avg_probs(np.nan_to_num(Pc))); pt = V.norm(V.avg_probs(np.nan_to_num(Pt)))
            jev[cond] = {"ok": ok, "hc": (pc.argmax(1) == y).astype(float), "ht": (pt.argmax(1) == y).astype(float), "pred_t": pt.argmax(1),
                         "miss_c": miss, "miss_t": int((~V.usable(Pt)).sum()),
                         "row_acc_c": float((np.nan_to_num(Pc).argmax(2) == y[:, None])[ok].mean()), "row_acc_t": float((np.nan_to_num(Pt).argmax(2) == y[:, None])[ok].mean())}
            if clean_jev is None:
                clean_jev = jev[cond]["hc"]
            print(f"  {ds} {cond:<14} Jev acc {jev[cond]['hc'][ok].mean():.4f} -> {jev[cond]['ht'][ok].mean():.4f} (row-avg {jev[cond]['row_acc_c']:.4f} -> {jev[cond]['row_acc_t']:.4f}); "
                  f"misses c {miss} t {jev[cond]['miss_t']}", flush=True)
        # ---- neighbours: the shown set (TF-IDF, cap per label), TF-IDF top-20 and dense top-20 (own ranks, no cap)
        Xp = pool[2]
        E = emb()
        Ep = E.embed(pool[1])
        Eq = E.embed([i.request.state for i in items])
        sim_d = Eq @ Ep.T
        conds = {}
        for t in techs:
            cond = t.params["comparison"]
            kind = t.params["noise"]
            if t.exp == "n102":
                k = t.params["k_wrong"]
                pick = M.pick_top(k) if t.params["rank_mode"] == "top" else M.pick_random(k)
            else:
                pick = M.pick_frac(t.params["shown_wrong_target"])
            conds[cond] = (pick, kind)
        sysP = defaultdict(dict)        # cond -> system -> probs [n, K]; cond "clean" included
        corrupted_pool = {}             # cond -> list of (pool idx list, new label idx list) per item (Jev's shown set), for the LR
        wrong_sets = {}                 # cond -> per item set of wrong label idx shown to Jev
        for cond in ["clean"] + list(conds):
            P_sh, P_sh5, P_t5, P_t20, P_d5, P_d20 = (np.zeros((n, K)) for _ in range(6))
            cp, ws = [], []
            for i, it in enumerate(items):
                shown = M.shown_indices(ns, it, pool, M.M)
                sims_t = (Xp @ M._qvec(ns, it).T).toarray().ravel()
                if cond == "clean":
                    new_sh = [pool[0][j] for j in shown]
                    ranks = []
                else:
                    pick, kind = conds[cond]
                    ranks = pick(ns, it, len(shown))
                    new_sh = M.corrupt_labels(ns, it, pool, shown, ranks, kind, M.P100)
                li = np.array([ci[l] for l in new_sh])
                P_sh[i] = _vote_one(li, sims_t[shown], K)
                P_sh5[i] = _vote_one(li[:5], sims_t[shown][:5], K)
                cp.append(([shown[r] for r in ranks], [ci[new_sh[r]] for r in ranks]))
                ws.append({ci[new_sh[r]] for r in ranks})
                for tag, sims, store5, store20 in (("t", sims_t, P_t5, P_t20), ("d", sim_d[i], P_d5, P_d20)):
                    order = np.argsort(-sims, kind="stable")[:20]
                    labs = [pool[0][j] for j in order]
                    if cond != "clean":
                        pick, kind = conds[cond]
                        for r in pick(ns, it, len(order)):
                            labs[r] = M.wrong_label(ns, it.id, int(order[r]), labs[r], kind, M.P100)
                    lj = np.array([ci[l] for l in labs])
                    store5[i] = _vote_one(lj[:5], sims[order][:5], K)
                    store20[i] = _vote_one(lj, sims[order], K)
            sysP[cond] = {"vote_shown_set (Jev's exact labels)": P_sh, "vote_shown_first5": P_sh5, "tfidf_vote5 (own ranks)": P_t5,
                          "tfidf_vote20 (own ranks)": P_t20, "dense_vote5 (own ranks)": P_d5, "dense_vote20 (own ranks)": P_d20}
            corrupted_pool[cond] = cp
            wrong_sets[cond] = ws
        # ---- dense LR: clean fit, then one warm-started refit per item with that item's corrupted training labels (Jev's shown set)
        clf0 = LogisticRegression(max_iter=3000, C=10.0).fit(Ep, plab)
        p_lr0 = np.zeros((n, K)); p_lr0[:, clf0.classes_] = clf0.predict_proba(Eq)
        sysP["clean"]["dense_LR (item-specific corrupted pool)"] = p_lr0
        sel = np.arange(n) if lr_items is None else np.sort(np.random.default_rng(0).choice(n, min(lr_items, n), replace=False))
        for cond in LR_CONDS:
            if cond not in conds:
                continue
            P_lr = np.full((n, K), np.nan)
            t1 = time.time()
            for i in sel:
                idx, newl = corrupted_pool[cond][i]
                if not idx:
                    P_lr[i] = p_lr0[i]; continue
                yy = plab.copy(); yy[idx] = newl
                c2 = LogisticRegression(max_iter=3000, C=10.0, warm_start=True)
                c2.coef_ = clf0.coef_.copy(); c2.intercept_ = clf0.intercept_.copy()
                c2.fit(Ep, yy)
                pr = np.zeros(K); pr[c2.classes_] = c2.predict_proba(Eq[i:i + 1])[0]
                P_lr[i] = pr
            sysP[cond]["dense_LR (item-specific corrupted pool)"] = P_lr
            print(f"  {ds} LR {cond}: {len(sel)} refits in {time.time() - t1:.0f}s", flush=True)
        # ---- tables
        W = RB.boot_w(n)
        for cond in conds:
            ok = jev[cond]["ok"]
            base = {"dataset": ds, "condition": cond, "exp": "N102" if cond[:3] in ("top", "ran") else "N110"}
            hj_c, hj_t = jev[cond]["hc"], jev[cond]["ht"]
            for sysn, Pt in [("Jev gk20 (cache)", None)] + list(sysP[cond].items()):
                if sysn == "Jev gk20 (cache)":
                    m = ok
                    hc, ht, pred = hj_c, hj_t, jev[cond]["pred_t"]
                else:
                    m = ok & ~np.isnan(Pt[:, 0])
                    Pc = sysP["clean"][sysn]
                    hc, ht, pred = (Pc.argmax(1) == y).astype(float), (np.nan_to_num(Pt).argmax(1) == y).astype(float), np.nan_to_num(Pt).argmax(1)
                mi = np.where(m)[0]
                Wm = RB.boot_w(len(mi), seed=0)
                dd = (ht - hc)[mi]
                lo, hi = q90(boot_draws(Wm, dd))
                copy = np.mean([(pred[i] in wrong_sets[cond][i]) and pred[i] != y[i] for i in mi])
                r = {**base, "system": sysn, "n": len(mi), "acc_clean": rnd(hc[mi].mean()), "acc_corrupt": rnd(ht[mi].mean()), "drop": rnd(dd.mean()),
                     "drop_lo": rnd(lo), "drop_hi": rnd(hi), "copy_rate_of_shown_wrong_label": rnd(copy)}
                if sysn != "Jev gk20 (cache)":
                    dj = (hj_t - hj_c)[mi] - dd
                    lo2, hi2 = q90(boot_draws(Wm, dj))
                    r["jev_drop_minus_this_drop"] = rnd(dj.mean()); r["jev_drop_minus_this_drop_lo"] = rnd(lo2); r["jev_drop_minus_this_drop_hi"] = rnd(hi2)
                else:
                    r["csv_row_avg_acc_clean"] = rnd(jev[cond]["row_acc_c"]); r["csv_row_avg_acc_corrupt"] = rnd(jev[cond]["row_acc_t"])
                rows.append(r)
        print(f"== {ds} done in {time.time() - t0:.0f}s", flush=True)
    write("r8c_n128_corruption.csv", rows)
    for r in rows:
        if r["system"] in ("Jev gk20 (cache)", "vote_shown_set (Jev's exact labels)", "dense_vote5 (own ranks)", "dense_LR (item-specific corrupted pool)"):
            print(f"{r['dataset']:<9} {r['condition']:<14} {r['system']:<42} {100 * r['acc_clean']:.1f} -> {100 * r['acc_corrupt']:.1f} drop {100 * r['drop']:+.1f} "
                  f"[{100 * r['drop_lo']:+.1f},{100 * r['drop_hi']:+.1f}] copy {r['copy_rate_of_shown_wrong_label']:.3f}"
                  + (f" | Jev-this {100 * r['jev_drop_minus_this_drop']:+.1f} [{100 * r['jev_drop_minus_this_drop_lo']:+.1f},{100 * r['jev_drop_minus_this_drop_hi']:+.1f}]"
                     if "jev_drop_minus_this_drop" in r else ""))


# ================================================================================================ new datasets (prod_ext) from the cache
def cmd_extract_new(args):
    V._patch_cache()
    RO = V.ROCache()
    from jev_prompt_lab.datasets import prod_ext
    from jev_prompt_lab.stages import newdata as ND
    from jev_prompt_lab.stages.prodtransfer import NS
    WORK.mkdir(parents=True, exist_ok=True)
    out = {}
    f = WORK / "new_ds.pkl"
    if f.exists():
        out = pickle.load(open(f, "rb"))
    for k in NEW_KEYS:
        if k in out:
            continue
        t0 = time.time()
        d = prod_ext.EXT_BUILDERS[k](n_test=prod_ext.default_n(prod_ext.PARENT[k], None))
        ns = NS(d)
        classes = list(ns.opts)
        rec = {"classes": classes, "items": [i.id for i in ns.items], "texts": [i.request.state for i in ns.items],
               "gold_names": [i.gold for i in ns.items], "cluster": [i.meta.get("cluster") for i in ns.items], "priors": dict(d.get("priors") or {}),
               "arms": {}, "miss": {}}
        for t in ND.battery(ns, len(ns.items)):
            got, miss = V.rows_for(RO, t, {}, ns.items, classes)
            rec["arms"][t.id] = {"c": got["c"][0], "t": got["t"][0], "sig_c": got["c"][2], "tok_c": got["c"][1], "tok_t": got["t"][1]}
            rec["miss"][t.id] = (miss, int((~V.usable(got["t"][0])).sum()))
        rec["classes"] = classes
        ci = {c: i for i, c in enumerate(classes)}
        rec["gold"] = np.array([ci.get(g, -1) for g in rec["gold_names"]])
        # retrieval geometry at P=100 (TF-IDF, the prompt's retriever) for the headroom predictors and the cluster schemes
        labels, texts, mat = ns.pool(100)
        Q = ns.tf.transform(rec["texts"])
        S = (Q @ mat.T).toarray()
        top = S.argmax(1)
        rec["top1_pool_idx"] = top; rec["top1_sim"] = S.max(1)
        rec["top1_label_ok"] = np.array([labels[j] == g for j, g in zip(top, rec["gold_names"])])
        o20 = np.argsort(-S, axis=1)[:, :20]
        lab_idx = np.array([[ci[labels[j]] for j in row] for row in o20])
        cnt = np.stack([(lab_idx == kk).sum(1) for kk in range(len(classes))], 1)
        rec["agree20"] = cnt.max(1) / 20.0
        rec["pool_labels"] = labels; rec["pool_texts"] = texts
        Xd = ns.tf.transform(rec["texts"])
        rec["dev_dev_sim_rows"] = None
        rec["tf"] = ns.tf
        out[k] = rec
        pickle.dump(out, open(f, "wb"), protocol=4)
        print(f"{k:<11} n={len(ns.items)} K={len(classes)} arms={list(rec['arms'])} misses={rec['miss']} ({time.time() - t0:.0f}s)", flush=True)
    print("ledger delta: this script has no backend; RO cache only")


def load_new() -> dict:
    return pickle.load(open(WORK / "new_ds.pkl", "rb"))


def new_sys(rec, arm: str, side: str):
    P = rec["arms"][arm][side]
    return P


def new_cell(rec, arm: str):
    """(ok mask, bare probs, arm probs) on items with both sides cached and a gold label."""
    a = rec["arms"][arm]
    y = rec["gold"]
    ok = V.usable(a["c"]) & V.usable(a["t"]) & (y >= 0)
    pb = V.norm(V.avg_probs(np.nan_to_num(a["c"])))
    pt = V.norm(V.avg_probs(np.nan_to_num(a["t"])))
    return ok, pb, pt


# ================================================================================================ N129 headroom predictors
CRYPTIC = {"b77_20": 1, "b77rand": 1, "b77full": 1, "clinc": 1, "b77_20s1": 1, "metatool_c": 1}


def prod_row(D, ds: str, label: str | None = None) -> dict | None:
    key100 = (ds, "tfidf", max(p for (d_, r_, p) in D["jev"] if d_ == ds and r_ == "tfidf"))
    c = RB.build_cell(D, *key100)
    r = {"dataset": ds, "label": label or lab(ds), "K": c.K, "n": c.n, "Pmax": key100[2], "bare_acc": c.S["bare"].point("acc"),
         "acc_Pmax": c.S["jev"].point("acc"), "vote20_acc_Pmax": c.S["vote20"].point("acc")}
    if (ds, "tfidf", 5) in D["jev"]:
        c5 = RB.build_cell(D, ds, "tfidf", 5)
        r["acc_P5"] = c5.S["jev"].point("acc"); r["bare_acc_P5items"] = c5.S["bare"].point("acc")
    texts = [D["meta"][ds]["texts"][i] for i in c.ix]
    r["median_words"] = float(np.median([len(str(t).split()) for t in texts]))
    r["majority_share"] = float(np.bincount(c.y, minlength=c.K).max() / c.n)
    r["neardup_share"] = float((c.tf_top1 >= 0.9).mean())
    r["top1_sim_mean"] = float(np.mean(c.tf_top1))
    r["agree20_mean"] = float(c.agree.mean())
    r["cryptic"] = CRYPTIC.get(ds, 0)
    return r


def new_row(rec, k: str) -> dict:
    ok, pb, p100 = new_cell(rec, f"ND_{k}_gk20_P100")
    ok5, pb5, p5 = new_cell(rec, f"ND_{k}_gk20_P5")
    y = rec["gold"]
    m = ok & ok5
    K = len(rec["classes"])
    r = {"dataset": k, "label": lab(k), "K": K, "n": int(m.sum()), "Pmax": 100, "bare_acc": float((pb.argmax(1) == y)[m].mean()),
         "acc_Pmax": float((p100.argmax(1) == y)[m].mean()), "acc_P5": float((p5.argmax(1) == y)[m].mean()), "bare_acc_P5items": float((pb.argmax(1) == y)[m].mean())}
    r["median_words"] = float(np.median([len(str(t).split()) for t, mm in zip(rec["texts"], m) if mm]))
    r["majority_share"] = float(np.bincount(y[m], minlength=K).max() / m.sum())
    r["neardup_share"] = float((rec["top1_sim"][m] >= 0.9).mean())
    r["top1_sim_mean"] = float(rec["top1_sim"][m].mean())
    r["agree20_mean"] = float(rec["agree20"][m].mean())
    r["cryptic"] = CRYPTIC.get(k, 0)
    return r


PRED_VARS = ["log2_K", "bare_acc", "median_words", "cryptic", "majority_share", "neardup_share", "top1_sim_mean", "agree20_mean"]


def cmd_n129(args):
    from scipy.stats import spearmanr
    D = RB.load()
    NEW = load_new()
    rows = []
    for ds in ["b77_20", "b77full", "clinc", "b77_20s1", "tweetfin", "ledgar", "tickq", "cfpb", "toxicchat", "enron05", "enron20",
               "tweetfin_nd", "ledgar_nd", "cfpb_nd", "tickq_nd", "toxicchat_nd"]:
        rows.append(prod_row(D, ds))
    rs = [prod_row(D, f"b77s{i}") for i in range(1, 6)]
    avg = {k: (float(np.mean([r[k] for r in rs])) if isinstance(rs[0][k], (int, float)) else rs[0][k]) for k in rs[0]}
    avg.update({"dataset": "b77rand", "label": "B77 random-20 (mean of 5)", "cryptic": 1})
    rows.append(avg)
    for k in NEW_KEYS:
        if k in NEW:
            rows.append(new_row(NEW[k], k))
    for r in rows:
        r["log2_K"] = math.log2(r["K"])
        h = 1 - r["bare_acc"]
        r["gain_Pmax_pts"] = 100 * (r["acc_Pmax"] - r["bare_acc"])
        r["share_errors_removed_Pmax"] = (r["acc_Pmax"] - r["bare_acc"]) / h if h > 0 else None
        if r.get("acc_P5") is not None:
            h5 = 1 - r["bare_acc_P5items"]
            r["gain_P5_pts"] = 100 * (r["acc_P5"] - r["bare_acc_P5items"])
            r["share_errors_removed_P5"] = (r["acc_P5"] - r["bare_acc_P5items"]) / h5 if h5 > 0 else None
        r["vote_minus_bare_pts"] = 100 * (r["vote20_acc_Pmax"] - r["bare_acc"]) if r.get("vote20_acc_Pmax") is not None else None
    # enron: one unit (mean of the two prevalences, same texts)
    e = [r for r in rows if r["dataset"] in ("enron05", "enron20")]
    eu = {k: (float(np.mean([x[k] for x in e])) if isinstance(e[0][k], (int, float)) and e[0][k] is not None else e[0][k]) for k in e[0]}
    eu.update({"dataset": "enron", "label": "Enron spam (mean of 5% / 20%)"})
    rows.append(eu)
    write("r8c_n129_datasets.csv", [{k: (rnd(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    by = {r["dataset"]: r for r in rows}
    sets = {"primary (20 units)": ["b77_20", "b77rand", "b77full", "clinc", "tweetfin", "ledgar", "tickq", "cfpb", "toxicchat", "enron",
                                   "w2c", "bfclgate", "metatool", "fomc", "unfairtos", "nvdsev", "fpb50", "nlbse", "oaimod_v", "pubmedqa"],
            "de-duplicated splits where available": ["b77_20", "b77rand", "b77full", "clinc", "tweetfin_nd", "ledgar_nd", "tickq_nd", "cfpb_nd", "toxicchat_nd", "enron",
                                                     "w2c", "bfclgate", "metatool", "fomc", "unfairtos", "nvdsev", "fpb50", "nlbse", "oaimod_v", "pubmedqa"],
            "primary + metatool_c + b77_20s1 (selected)": None,
            "without Banking77/CLINC (12 units)": ["tweetfin", "ledgar", "tickq", "cfpb", "toxicchat", "enron", "w2c", "bfclgate", "metatool", "fomc",
                                                   "unfairtos", "nvdsev", "fpb50", "nlbse", "oaimod_v", "pubmedqa"]}
    sets["primary + metatool_c + b77_20s1 (selected)"] = sets["primary (20 units)"] + ["metatool_c", "b77_20s1"]
    out = []
    rng = np.random.default_rng(0)
    for sname, dss in sets.items():
        dss = [d for d in dss if d in by]
        for target in ("share_errors_removed_Pmax", "share_errors_removed_P5", "gain_Pmax_pts"):
            sub = [by[d] for d in dss if by[d].get(target) is not None]
            yv = np.array([r[target] for r in sub], float)
            for var in PRED_VARS:
                xv = np.array([r[var] for r in sub], float)
                if np.std(xv) == 0:
                    continue
                rho = float(spearmanr(xv, yv).correlation)
                bs = []
                for _ in range(2000):
                    ii = rng.integers(0, len(sub), len(sub))
                    if np.std(xv[ii]) > 0 and np.std(yv[ii]) > 0:
                        bs.append(spearmanr(xv[ii], yv[ii]).correlation)
                perm = np.array([spearmanr(xv, rng.permutation(yv)).correlation for _ in range(2000)])
                # leave-one-dataset-out prediction of the target from a univariate linear fit on ranks
                from scipy.stats import rankdata
                rx = rankdata(xv)
                err_m, err_0 = [], []
                for j in range(len(sub)):
                    tr = np.arange(len(sub)) != j
                    A = np.c_[np.ones(tr.sum()), rx[tr]]
                    coef = np.linalg.lstsq(A, yv[tr], rcond=None)[0]
                    err_m.append(abs(coef[0] + coef[1] * rx[j] - yv[j])); err_0.append(abs(yv[tr].mean() - yv[j]))
                out.append({"set": sname, "target": target, "predictor": var, "n_datasets": len(sub), "spearman": rnd(rho, 3),
                            "lo90": rnd(np.quantile(bs, 0.05), 3), "hi90": rnd(np.quantile(bs, 0.95), 3),
                            "p_perm": rnd(float((np.abs(perm) >= abs(rho) - 1e-12).mean()), 4),
                            "loo_mae_rank_fit": rnd(np.mean(err_m), 4), "loo_mae_intercept_only": rnd(np.mean(err_0), 4),
                            "loo_mae_ratio": rnd(np.mean(err_m) / max(np.mean(err_0), 1e-9), 3)})
    write("r8c_n129_predictors.csv", out)
    for o in out:
        if o["set"].startswith("primary (") and o["target"] != "gain_Pmax_pts":
            print(f"{o['target']:<26} {o['predictor']:<15} rho {o['spearman']:+.2f} [{o['lo90']:+.2f},{o['hi90']:+.2f}] p {o['p_perm']:.3f} LOO MAE ratio {o['loo_mae_ratio']}")


# ================================================================================================ N130 near-duplicate clusters
def uf_groups(n_nodes: int, edges) -> np.ndarray:
    par = np.arange(n_nodes)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n_nodes)])


def neardup_edges(X, thr: float, texts: list[str], chunk: int = 1000):
    norm_t = [" ".join(str(t).lower().split()) for t in texts]
    first = {}
    for i, t in enumerate(norm_t):
        if t in first:
            yield first[t], i
        else:
            first[t] = i
    n = X.shape[0]
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        S = (X[a:b] @ X.T).tocoo()
        m = (S.data >= thr) & (S.row + a < S.col)
        for i, j in zip(S.row[m] + a, S.col[m]):
            yield int(i), int(j)


def cluster_schemes(dev_texts, pool_texts, tf, top1_pool_idx) -> dict:
    """Group ids of the dev items under three dependence units: near-duplicate components (TF-IDF cos >= 0.9 or identical normalised
    text, single linkage over dev AND pool texts, so two dev items sharing a near-duplicate pool text are one group), the same at 0.8,
    and 0.9-components joined through a shared top-1 retrieved pool neighbour (any similarity)."""
    nd, npool = len(dev_texts), len(pool_texts)
    X = tf.transform(list(dev_texts) + list(pool_texts))
    out = {}
    for thr in (0.9, 0.8):
        e = list(neardup_edges(X, thr, list(dev_texts) + list(pool_texts)))
        g = uf_groups(nd + npool, e)
        out[f"neardup_{thr:g}"] = g[:nd]
        if thr == 0.9:
            e2 = e + [(i, nd + int(j)) for i, j in enumerate(top1_pool_idx)]
            out["neardup_0.9+shared_top1"] = uf_groups(nd + npool, e2)[:nd]
    return out


def p_from(v: np.ndarray, groups: np.ndarray) -> dict:
    import analysis_r8_rigor as RG
    s = RG.corr_stats(v, groups)
    p = s["p_cl_t"] if s["G"] >= 8 else s["p_item"]
    return {"G": s["G"], "p": p, "p_boot": s["p_cl_boot"], "se": s["se_cl"], "deff": s["deff_se"], "p_item": s["p_item"]}


def _load_rigor_arms():
    import __main__
    import analysis_r8_rigor as RG
    for nm in ("Arm",):
        if not hasattr(__main__, nm):
            setattr(__main__, nm, getattr(RG, nm))
    return RG, RG.load_arms()


def cmd_n130(args):
    import pandas as pd
    D = RB.load()
    RG, (U, arms, arms4, _log) = _load_rigor_arms()
    full = pd.read_csv(RES / "r8_multiplicity.csv")
    PROD_FEW = ["toxicchat", "enron05", "enron20"]
    schemes = {}
    for ds in PROD_FEW:
        meta = D["meta"][ds]
        pool = D["pool"][ds]
        keep = np.where(pool["rank"] < 100)[0]
        tf = tfidf_for(D, ds)
        top1 = D["nb"][(ds, "tfidf", 100)][0][:, 0]
        pos = {g: k for k, g in enumerate(keep)}
        sc = cluster_schemes(meta["texts"], [pool["texts"][i] for i in keep], tf, np.array([pos.get(int(j), 0) for j in top1]))
        schemes[ds] = {"ids": meta["item_ids"], "gold": meta["gold"], **sc}
        print(f"{ds}: n={len(meta['texts'])} groups " + ", ".join(f"{k} G={len(np.unique(v))} (largest {Counter(v).most_common(1)[0][1]})" for k, v in sc.items()), flush=True)
    NEW = load_new()
    NEW_FEW = ["oaimod_v", "bfclgate", "pubmedqa", "fomc"]
    for k in NEW_FEW + [x for x in NEW_KEYS if x not in NEW_FEW]:
        rec = NEW[k]
        sc = cluster_schemes(rec["texts"], rec["pool_texts"], rec["tf"], rec["top1_pool_idx"])
        cl = rec["cluster"]
        u = {c: i for i, c in enumerate(dict.fromkeys(cl))}
        sc["builder_cluster"] = np.array([u[c] for c in cl])
        schemes[k] = {"ids": rec["items"], "gold": rec["gold"], **sc}
        print(f"{k}: n={len(rec['texts'])} groups " + ", ".join(f"{kk} G={len(np.unique(v))}" for kk, v in sc.items()), flush=True)
    SCH = ["gold_class", "neardup_0.9", "neardup_0.8", "neardup_0.9+shared_top1"]
    # ---- (1) the 319-comparison core: replace the few-class rows' clustered p-values by near-duplicate-group p-values, redo Holm/BH
    rows = []
    core = full[full.in_core == True].copy()  # noqa: E712
    upd = {s: {} for s in SCH}
    upd_acc = {s: {} for s in SCH}
    detail = []
    for i, r in full.iterrows():
        if r.dataset not in PROD_FEW:
            continue
        a = arms.get((r.alias, r.tech))
        if a is None and r.family == "contrast":
            ca = RG.contrast_arms(arms)
            a = ca.get((r.alias, r.tech))
        if a is None:
            detail.append({"tech": r.tech, "dataset": r.dataset, "note": "no per-item data"})
            continue
        v = RG.item_mean(RG.row_diff(a, "logp_c0.005"), a.idx, a.n)
        va = RG.item_mean(a.ht - a.hc, a.idx, a.n)
        sc = schemes[r.dataset]
        pos = {iid: j for j, iid in enumerate(sc["ids"])}
        jj = np.array([pos[it] for it in a.items])
        dd = {"tech": r.tech, "dataset": r.dataset, "family": r.family, "in_core": bool(r.in_core), "n": a.n, "effect_dlogp": rnd(v.mean()),
              "d_acc_pts": rnd(100 * va.mean(), 2)}
        for s in SCH:
            g = np.array(a.gold) if s == "gold_class" else sc[s][jj]
            if s == "gold_class":
                st = RG.corr_stats(v, g); sta = RG.corr_stats(va, g)
                p = {"G": st["G"], "p": st["p_cl_t"], "p_boot": st["p_cl_boot"], "deff": st["deff_se"], "p_item": st["p_item"]}
                pa = sta["p_cl_t"]
            else:
                p = p_from(v, g); pa = p_from(va, g)["p"]
            dd[f"G_{s}"] = p["G"]; dd[f"p_{s}"] = p["p"]; dd[f"deff_se_{s}"] = rnd(p["deff"], 3); dd[f"p_acc_{s}"] = pa
            if s == "gold_class":
                dd["p_item"] = p["p_item"]; dd["p_gold_class_boot"] = p["p_boot"]
            upd[s][i] = p["p"]; upd_acc[s][i] = pa
        dd["p_used_as_clustered_in_r8"] = r.p_primary_cl
        detail.append(dd)
    # Holm / BH over the 319 core with the few-class rows' clustered p replaced (other rows unchanged)
    alpha = 0.05
    summ = []
    for s in ["r8 as published (class clusters; G<8 falls back to item level)"] + SCH[1:]:
        pc = full.p_primary_cl.copy(); pa = full.p_acc_cl.copy()
        if not s.startswith("r8"):
            for i, p in upd[s].items():
                pc.loc[i] = p
            for i, p in upd_acc[s].items():
                pa.loc[i] = p
        c = full.in_core.values.astype(bool)
        h = np.full(len(full), np.nan); b = np.full(len(full), np.nan); ha = np.full(len(full), np.nan)
        h[c] = RG.holm_adj(pc.fillna(1.0).clip(lower=1e-300).values[c]); b[c] = RG.bh_adj(pc.fillna(1.0).clip(lower=1e-300).values[c])
        ha[c] = RG.holm_adj(pa.fillna(1.0).clip(lower=1e-300).values[c])
        famh = np.full(len(full), np.nan)
        for fam, ix in full.groupby("family").groups.items():
            ix = list(ix)
            famh[ix] = RG.holm_adj(pc.fillna(1.0).clip(lower=1e-300).values[ix])
        few = full.dataset.isin(PROD_FEW).values
        for d in detail:
            if "effect_dlogp" not in d:
                continue
            idx = full.index[(full.tech == d["tech"]) & (full.dataset == d["dataset"])][0]
            tag = "r8" if s.startswith("r8") else s
            d[f"holm_all_{tag}"] = bool(h[idx] < alpha) if not np.isnan(h[idx]) else None
            d[f"bh_all_{tag}"] = bool(b[idx] < alpha) if not np.isnan(b[idx]) else None
            d[f"holm_family_{tag}"] = bool(famh[idx] < alpha)
            d[f"holm_all_acc_{tag}"] = bool(ha[idx] < alpha) if not np.isnan(ha[idx]) else None
        summ.append({"scheme": s, "core_rows_total": int(c.sum()), "core_holm_survivors_all": int((h[c] < alpha).sum()), "core_bh_survivors_all": int((b[c] < alpha).sum()),
                     "few_class_core_rows": int((c & few).sum()), "few_class_holm": int((h[c & few] < alpha).sum()), "few_class_bh": int((b[c & few] < alpha).sum()),
                     "few_class_holm_acc": int((ha[c & few] < alpha).sum()),
                     "few_class_retrieval_rows": int((c & few & (full.family == "retrieval").values).sum()),
                     "few_class_retrieval_holm": int((h[c & few & (full.family == "retrieval").values] < alpha).sum())})
    write("r8c_n130_core_rows.csv", [{k: (rnd(v, 6) if isinstance(v, float) else v) for k, v in d.items()} for d in detail])
    # ---- (2) the new datasets (outside the 319): light-battery arms, Holm/BH within the new-dataset family and appended to the 319
    nrows = []
    for k in NEW_KEYS:
        rec = NEW[k]
        sc = schemes[k]
        y = rec["gold"]
        for arm, a in rec["arms"].items():
            if arm.startswith("AA_"):
                continue
            ok = V.usable(a["c"]) & V.usable(a["t"]) & (y >= 0)
            ix = np.where(ok)[0]
            Pc, Pt = np.nan_to_num(a["c"][ix]), np.nan_to_num(a["t"][ix])
            yy = y[ix]
            pgc = np.take_along_axis(Pc, yy[:, None, None].repeat(Pc.shape[1], 1), 2)[:, :, 0]
            pgt = np.take_along_axis(Pt, yy[:, None, None].repeat(Pt.shape[1], 1), 2)[:, :, 0]
            v = (np.log(np.maximum(pgt, EPS)) - np.log(np.maximum(pgc, EPS))).mean(1)
            va = ((Pt.argmax(2) == yy[:, None]).astype(float) - (Pc.argmax(2) == yy[:, None]).astype(float)).mean(1)
            r = {"dataset": k, "label": lab(k), "arm": arm.replace(f"ND_{k}_", ""), "K": len(rec["classes"]), "n": len(ix), "effect_dlogp": rnd(v.mean()),
                 "d_acc_pts": rnd(100 * va.mean(), 2), "meets_floor_0.04": bool(abs(v.mean()) >= 0.04)}
            for s in SCH + ["builder_cluster"]:
                g = yy if s == "gold_class" else sc[s][ix]
                p = p_from(v, g)
                r[f"G_{s}"] = p["G"]; r[f"p_{s}"] = p["p"]
                if s == "gold_class":
                    r["p_item"] = p["p_item"]
                r[f"p_acc_{s}"] = p_from(va, g)["p"]
            nrows.append(r)
    nd = pd.DataFrame(nrows)
    core_pc = full[full.in_core == True].p_primary_cl.fillna(1.0).values  # noqa: E712
    for s in ["item"] + SCH[1:] + ["builder_cluster"]:
        col = "p_item" if s == "item" else f"p_{s}"
        p = nd[col].fillna(1.0).clip(lower=1e-300).values
        nd[f"holm_newfamily_{s}"] = RG.holm_adj(p) < alpha
        nd[f"bh_newfamily_{s}"] = RG.bh_adj(p) < alpha
        allp = np.r_[core_pc, p]
        nd[f"holm_with319_{s}"] = RG.holm_adj(allp)[len(core_pc):] < alpha
        nd[f"bh_with319_{s}"] = RG.bh_adj(allp)[len(core_pc):] < alpha
        summ.append({"scheme": f"NEW DATASETS family ({len(nd)} arms), p = {col}", "core_rows_total": len(nd),
                     "core_holm_survivors_all": int(nd[f"holm_newfamily_{s}"].sum()), "core_bh_survivors_all": int(nd[f"bh_newfamily_{s}"].sum()),
                     "few_class_core_rows": int(nd.dataset.isin(NEW_FEW).sum()),
                     "few_class_holm": int(nd[f"holm_newfamily_{s}"][nd.dataset.isin(NEW_FEW)].sum()),
                     "few_class_bh": int(nd[f"bh_newfamily_{s}"][nd.dataset.isin(NEW_FEW)].sum()),
                     "few_class_holm_acc": None, "few_class_retrieval_rows": None,
                     "few_class_retrieval_holm": int(nd[f"holm_with319_{s}"][nd.dataset.isin(NEW_FEW)].sum())})
    out_rows = nd.to_dict("records")
    write("r8c_n130_new_datasets.csv", [{k: (rnd(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in out_rows])
    write("r8c_n130_summary.csv", summ)
    for s in summ:
        print(s)
    for d in detail:
        if "effect_dlogp" in d:
            print(f"{d['dataset']:<9} {d['tech']:<32} eff {d['effect_dlogp']:+.4f} p_item {d['p_item']:.2g} | G nd0.9 {d['G_neardup_0.9']} p {d['p_neardup_0.9']:.2g} | "
                  f"top1 G {d['G_neardup_0.9+shared_top1']} p {d['p_neardup_0.9+shared_top1']:.2g} | Holm r8 {d.get('holm_all_r8')} nd0.9 {d.get('holm_all_neardup_0.9')} top1 {d.get('holm_all_neardup_0.9+shared_top1')}")
    for r in out_rows:
        if r["dataset"] in NEW_FEW:
            print(f"{r['dataset']:<9} {r['arm']:<12} eff {r['effect_dlogp']:+.4f} dacc {r['d_acc_pts']:+.2f} p_item {r['p_item']:.2g} p_nd {r['p_neardup_0.9']:.2g} "
                  f"G_top1 {r['G_neardup_0.9+shared_top1']} p_top1 {r['p_neardup_0.9+shared_top1']:.2g} Holm(new fam, nd0.9) {r['holm_newfamily_neardup_0.9']} with319 {r['holm_with319_neardup_0.9']}")


# ================================================================================================ N125 post-hoc priors on the new datasets
def cmd_n125(args):
    NEW = load_new()
    rows = []
    for k in NEW_KEYS:
        rec = NEW[k]
        arm = f"ND_{k}_priors"
        if arm not in rec["arms"] or not rec["priors"]:
            continue
        a = rec["arms"][arm]
        y = rec["gold"]
        ok = V.usable(a["c"]) & V.usable(a["t"]) & (y >= 0)
        ix = np.where(ok)[0]
        P0, Pp, yy = np.nan_to_num(a["c"][ix]), np.nan_to_num(a["t"][ix]), y[ix]
        K = len(rec["classes"])
        pi = np.array([rec["priors"].get(c_, 0.0) for c_ in rec["classes"]], float)
        pi = pi / pi.sum()
        pbar = V.norm(V.avg_probs(P0)).mean(0)
        methods = {"bare": P0, "in-prompt priors": Pp, "posthoc x prior (a=1)": V.reweight(P0, pi, 1.0),
                   "posthoc x prior / mean bare prob (model-implied, a=1)": V.reweight(P0, np.maximum(pi, 1e-6) / np.maximum(pbar, 1e-6), 1.0),
                   "posthoc x prior (a=0.5)": V.reweight(P0, pi, 0.5)}
        its = {m: V.item_stats(P3, yy) for m, P3 in methods.items()}
        bi = np.random.default_rng(1).integers(0, len(ix), size=(1000, len(ix)))
        for m, P3 in methods.items():
            st = V.agg_stats(P3, yy)
            r = {"dataset": k, "label": lab(k), "K": K, "n": len(ix), "method": m, "acc": rnd(st["acc"]), "macro_f1": rnd(st["macro_f1"]),
                 "brier": rnd(st["brier"]), "logp005": rnd(st["logp005"])}
            if m != "in-prompt priors":
                for key, nm in (("hit", "acc"), ("lp005", "logp005")):
                    d = its["in-prompt priors"][key] - its[m][key]
                    lo, hi = np.quantile(d[bi].mean(1), [0.05, 0.95])
                    r[f"prompt_minus_this_{nm}"] = rnd(d.mean()); r[f"prompt_minus_this_{nm}_lo"] = rnd(lo); r[f"prompt_minus_this_{nm}_hi"] = rnd(hi)
            rows.append(r)
        print(f"{k:<11} " + " | ".join(f"{r['method'][:22]} {100 * r['acc']:.1f} mF1 {r['macro_f1']:.3f}" for r in rows[-len(methods):]), flush=True)
    write("r8c_n125_priors_new.csv", rows)


# ================================================================================================ figure
def cmd_fig(args):
    import pandas as pd
    plt = RB._plt()
    c126 = pd.read_csv(RES / "r8c_n126_cells.csv")
    c127 = pd.read_csv(RES / "r8c_n127_cells.csv")
    c128 = pd.read_csv(RES / "r8c_n128_corruption.csv") if (RES / "r8c_n128_corruption.csv").exists() else None
    c129 = pd.read_csv(RES / "r8c_n129_datasets.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    # (a) N126
    ax = axes[0, 0]
    sub = c126[c126.retriever == "tfidf"].reset_index(drop=True)
    yp = np.arange(len(sub))[::-1]
    for off, (col, nm, lb_) in zip((-0.25, 0, 0.25), ((OKABE["grey"], "vote_insample_best", "vote picked on the scored items (r8b)"),
                                                     (OKABE["orange"], "vote_crossfit", "vote picked by 5-fold cross-fitting"),
                                                     (OKABE["blue"], "vote_leave_pool_out", "vote picked on the labelled pool only"))):
        x = sub[f"jev_minus_{nm}"] * 100
        ax.errorbar(x, yp + off, xerr=[x - sub[f"jev_minus_{nm}_lo"] * 100, sub[f"jev_minus_{nm}_hi"] * 100 - x], fmt="o", color=col, ms=4, lw=0.9, label=lb_)
    ax.axvspan(-2, 2, color=OKABE["green"], alpha=0.12, label="+-2-point equivalence margin")
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(yp); ax.set_yticklabels([lab(d) for d in sub.dataset], fontsize=7)
    ax.set_xlabel("prompt (Jev + TF-IDF kNN-20) minus retriever-only vote, accuracy points (90% interval)")
    ax.set_title("N126: prompt minus vote with the vote chosen without the scored items"); ax.legend(fontsize=7, loc="lower right")
    # (b) N127
    ax = axes[0, 1]
    sub = c127[c127.retriever == "tfidf"].reset_index(drop=True)
    yp = np.arange(len(sub))[::-1]
    for off, (col, nm, lb_) in zip((-0.25, 0, 0.25), ((OKABE["sky"], "vote_alone", "vote alone (cross-fitted)"),
                                                     (OKABE["verm"], "bare_x_vote", "bare Jev x vote^a (cross-fitted)"),
                                                     (OKABE["purple"], "bare_x_vote_x_lr", "bare x vote x dense LR (cross-fitted)"))):
        if f"jev_minus_{nm}" not in sub:
            continue
        x = sub[f"jev_minus_{nm}"] * 100
        ax.errorbar(x, yp + off, xerr=[x - sub[f"jev_minus_{nm}_lo"] * 100, sub[f"jev_minus_{nm}_hi"] * 100 - x], fmt="o", color=col, ms=4, lw=0.9, label=lb_)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(yp); ax.set_yticklabels([lab(d) for d in sub.dataset], fontsize=7)
    ax.set_xlabel("prompt minus zero-token ensemble, accuracy points (90% interval)")
    ax.set_title("N127: what the example texts add beyond the neighbours' labels"); ax.legend(fontsize=7, loc="lower right")
    # (c) N128
    ax = axes[1, 0]
    if c128 is not None:
        systems = [("Jev gk20 (cache)", OKABE["orange"], "Jev + kNN-20 (prompt)"), ("vote_shown_set (Jev's exact labels)", OKABE["grey"], "vote over the shown set (same labels)"),
                   ("dense_vote5 (own ranks)", OKABE["green"], "dense 5-NN vote"), ("dense_LR (item-specific corrupted pool)", OKABE["blue"], "dense LR, corrupted pool")]
        conds = ["top1", "top3", "rand1", "rand3", "uniform_10", "uniform_20", "uniform_40", "confusable_10", "confusable_20", "confusable_40"]
        dsl = ["b77_20", "tweetfin", "cfpb"]
        xt, xl = [], []
        w = 0.2
        for gi, ds in enumerate(dsl):
            for ci_, cond in enumerate(["top1", "top3", "rand3", "confusable_40"]):
                x0 = gi * 5 + ci_
                xt.append(x0); xl.append(f"{ds.replace('tweetfin', 'tweets')}\n{cond.replace('confusable_', 'conf ')}")
                for si, (sysn, col, lb_) in enumerate(systems):
                    r = c128[(c128.dataset == ds) & (c128.condition == cond) & (c128.system == sysn)]
                    if len(r):
                        r = r.iloc[0]
                        dv = float(r["drop"]) * 100
                        ax.bar(x0 + (si - 1.5) * w, dv, w, color=col, label=lb_ if (gi == 0 and ci_ == 0) else None,
                               yerr=[[dv - float(r["drop_lo"]) * 100], [float(r["drop_hi"]) * 100 - dv]], error_kw={"lw": 0.7})
        ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=6.5); ax.axhline(0, color="black", lw=0.6)
        ax.set_ylabel("accuracy change under corruption, points"); ax.legend(fontsize=7, loc="lower left")
        ax.set_title("N128: the same label corruption applied to the prompt, the votes and the dense LR")
    # (d) N129
    ax = axes[1, 1]
    prim = ["b77_20", "b77rand", "b77full", "clinc", "tweetfin", "ledgar", "tickq", "cfpb", "toxicchat", "enron", "w2c", "bfclgate", "metatool", "fomc",
            "unfairtos", "nvdsev", "fpb50", "nlbse", "oaimod_v", "pubmedqa"]
    s = c129[c129.dataset.isin(prim)]
    pred = pd.read_csv(RES / "r8c_n129_predictors.csv")
    pp = pred[(pred.set == "primary (20 units)") & (pred.target == "share_errors_removed_Pmax")].copy()
    pc = pp[pp.predictor != "cryptic"]                     # binary coding: shown by colour instead
    best = pc.loc[pc.spearman.abs().idxmax(), "predictor"]
    if best in ("median_words",):
        ax.set_xscale("log")
    cols = [OKABE["orange"] if c_ else OKABE["blue"] for c_ in s.cryptic]
    ax.scatter(s[best], s.share_errors_removed_Pmax * 100, c=cols, s=30)
    for _, r in s.iterrows():
        ax.annotate(lab(r.dataset).split(" (")[0][:16], (r[best], r.share_errors_removed_Pmax * 100), fontsize=6, xytext=(3, 2), textcoords="offset points")
    rho = pp.loc[pp.predictor == best].iloc[0]
    ax.set_xlabel(f"{best} (best continuous predictor; Spearman {rho.spearman:+.2f} [{rho.lo90:+.2f}, {rho.hi90:+.2f}], 20 datasets)")
    ax.set_ylabel("share of bare errors removed by kNN-20 at the largest pool, %")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("N129: what predicts the retrieval gain (orange = Banking77/CLINC intent ids)")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig21_r8c_controls.png"); plt.close(fig)
    print("wrote", (FIG / "fig21_r8c_controls.png").relative_to(ROOT))


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract_new", "n126", "n127", "n128", "n129", "n130", "n125", "fig", "all"])
    ap.add_argument("--lr-items", type=int, default=0, help="N128: refit the corrupted-pool LR for this many random items (0 = all)")
    a = ap.parse_args()
    cmds = {"extract_new": cmd_extract_new, "n126": cmd_n126, "n127": cmd_n127, "n128": cmd_n128, "n129": cmd_n129, "n130": cmd_n130, "n125": cmd_n125,
            "fig": cmd_fig}
    if a.cmd == "all":
        for k in ("extract_new", "n126", "n127", "n129", "n130", "n125", "n128", "fig"):
            print(f"\n===== {k} =====", flush=True)
            cmds[k](a)
    else:
        cmds[a.cmd](a)


if __name__ == "__main__":
    main()
