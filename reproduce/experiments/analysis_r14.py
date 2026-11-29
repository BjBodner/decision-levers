"""Round 14: FREE, EXPLORATORY (post hoc) analyses of Run 4.  NO API CALL, EVER (the response cache is opened read-only).

    python experiments/analysis_r14.py x3pred   # round 13's fitted prior x evidence model (NO refit) applied to Run 4's X3 arms
    python experiments/analysis_r14.py holm29   # one Holm correction over all 29 confirmatory tests of Runs 1 to 4

x3pred.  The fit is read from ~/.jev-prompt-lab/r13_work/mech_fit.pkl (analysis_r13.py a1): M-log (primary), fitted on all four
Run 1 / Run 2 datasets; the four leave-one-dataset-out fits give a range.  No parameter is re-estimated and no Run 4 response is
used in any fit.  For each feasible X3 item (exactly 3 gold examples shown; the 1,057 items of run4_primary.csv) the display is
re-derived with stages.run4.x3_plan (the frozen rule) and checked against the builder's meta; the evidence term uses the
bge-small cosine between the query and each shown example (as round 13 did for H2), and the prior term the item's own cached
bare call (paraphrases 0 and 1).  Arms: clean (a0), delete k (D1-D3), relabel to distinct rivals (R1-R3), relabel to one rival
(S2, S3).  Observed accuracies use the frozen hit rule (stages.run4.x3_table); predicted accuracies use argmax.  Intervals: 90%,
gold-class clusters within each dataset, pooled = dataset-equal mean of the datasets' draws.

holm29.  Raw p from gate_primary.csv, gate2_primary.csv, run3_primary.csv and run4_primary.csv; Holm at FWER 0.05 over m = 29.
This is a sensitivity re-analysis, not a pre-registered method; each run's own family stands.

Writes experiments/results/r14_x3_mechanism_prediction.csv and r14_holm29.csv.  No frozen or existing file is edited.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "4") or 4), 4))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r14.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_r10_confirmatory as R10  # noqa: E402  (puts src/ on sys.path)
import analysis_r13 as R13  # noqa: E402

ROOT, RES = R10.ROOT, R10.RES
TAG = "EXPLORATORY (post hoc, round 14)"
PRIM = "M-log (primary)"
ARMS9 = ("a0", "D1", "D2", "D3", "R1", "R2", "R3", "S2", "S3")
CONTRASTS = {   # the pre-registered X3 estimands (stages.run4.X3_W), applied to observed and to predicted accuracies
    "X3a: mean_k (D_k - R_k)": {"D1": 1 / 3, "D2": 1 / 3, "D3": 1 / 3, "R1": -1 / 3, "R2": -1 / 3, "R3": -1 / 3},
    "X3b: mean_k=2,3 (S_k - R_k)": {"S2": 0.5, "S3": 0.5, "R2": -0.5, "R3": -0.5},
    "X3c: (D2 - D3) - (D1 - D2)": {"D1": -1.0, "D2": 2.0, "D3": -1.0},
    "del-rel k1": {"D1": 1, "R1": -1}, "del-rel k2": {"D2": 1, "R2": -1}, "del-rel k3": {"D3": 1, "R3": -1},
    "same-dist k2": {"S2": 1, "R2": -1}, "same-dist k3": {"S3": 1, "R3": -1},
    "dist curvature (R2-R3)-(R1-R2)": {"R1": -1, "R2": 2, "R3": -1},
    "del 3 - clean": {"D3": 1, "a0": -1}, "dist 3 - clean": {"R3": 1, "a0": -1}, "same 3 - clean": {"S3": 1, "a0": -1},
}
LABEL = {"massive": "MASSIVE", "ledgar": "LEDGAR", "metatool": "MetaTool"}


def labels_for(arm: str, true_idx: list[int], order: list[int], rivals_idx: list[int]):
    """(kept shown positions, their labels) of one X3 arm (stages.run4.x3_arm_make, re-expressed on option indices)."""
    S = len(true_idx)
    if arm == "a0":
        return list(range(S)), list(true_idx)
    v, kk = arm[0], int(arm[1])
    ranks = order[: min(kk, len(order))]
    if v == "D":
        keep = [r for r in range(S) if r not in set(ranks)]
        return keep, [true_idx[r] for r in keep]
    new = list(true_idx)
    for j, r in enumerate(ranks):
        new[r] = rivals_idx[j] if v == "R" else rivals_idx[0]
    return list(range(S)), new


def cmd_x3pred(a):
    R13.limit()
    t0 = time.time()
    from threadpoolctl import threadpool_limits
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.datasets import run3 as D3
    from jev_prompt_lab.datasets import run4 as D4
    from jev_prompt_lab.screen import Technique
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import r8_mechanism as RM
    from jev_prompt_lab.stages import run4 as R4
    from jev_prompt_lab.stages.r8_retrieval import default_embedder, make_ns

    st = R4.freeze_status(None)
    print("Run 4 manifest:", "OK" if st["run4"][0] else "NOT VERIFIED", "| Run 3:", "OK" if st["run3"][0] else "NOT VERIFIED",
          "| Gate 2:", "OK" if st["gate2"][0] else "NOT VERIFIED", "| Gate:", "unchanged" if st["gate"][0] else "CHANGED", flush=True)
    if not all(v[0] for v in st.values()):
        raise SystemExit("REFUSED: a freeze manifest does not verify; labels stay sealed")
    fits = R10.rpkl(R13.FIT_PKL)["fits"]
    print("fit (all four):", {k: round(v, 4) for k, v in fits[PRIM, "all"]["theta"].items()}, flush=True)
    frozen = R4.frozen_items()
    emb = default_embedder()
    bd = R4.Bundle()
    rows_out = []
    per = {}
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
            bd.techs[a5.id] = Technique(t5.id, k, t5.make, t5.hypothesis, paras=a5.paras, n=R4.N_X3)   # bare calls of the 400 X3 items
            print(f"[{k}] {len(s4.items)} items, arms built ({time.time() - t0:.0f}s)", flush=True)
        ro = GS.ROCache(data_dir() / "cache.sqlite")
        rows = R4.rows_from_cache(bd, ro)
        ro.close()
        tabs = R4.tables(rows)
        for k in R4.KEYS:
            ns, nd = bd.ns[k], bd.nsd[k]
            opts = list(ns.opts)
            oi = {o: j for j, o in enumerate(opts)}
            K = len(opts)
            A_obs, ids = R4.x3_table(bd, tabs, k)
            bare = tabs[R4.arm_of(k, "dense5")]
            pool_t = ns.pool(RM.P100)
            lab_d, tx_d, m_d = nd.pool(R4.P)
            assert list(pool_t[0]) == list(lab_d) and list(pool_t[1]) == list(tx_d), f"{k}: TF-IDF and dense pools differ"
            m_d = np.asarray(m_d, np.float32)
            items = {it.id: it for it in bd.sets[k].items}
            Eq = np.asarray(nd.embed([str(items[i].request.state) for i in ids]), np.float32)
            meta3 = bd.meta[R4.x3_arm(k, "del", 3)]["x3"]
            metaR = bd.meta[R4.x3_arm(k, "dist", 3)]["x3"]
            bad = 0
            blocks = {arm: {"LB": [], "PJ": [], "gold": [], "ev": ([], [], [], []), "item": []} for arm in ARMS9}
            arm_aid = {"D1": ("del", 1), "D2": ("del", 2), "D3": ("del", 3), "R1": ("dist", 1), "R2": ("dist", 2),
                       "R3": ("dist", 3), "S2": ("same", 2), "S3": ("same", 3)}
            for n, i in enumerate(ids):
                it = items[i]
                pl = R4.x3_plan(ns, it, opts)
                if pl["gold_shown"] != 3 or meta3[i]["ranks"] != sorted(pl["order"][:3]) or metaR[i]["rivals"] != pl["rivals"][:3]:
                    bad += 1
                true_idx = [oi[x] for x in pl["true"]]
                riv = [oi[x] for x in pl["rivals"]]
                sd = (m_d[pl["shown"]] @ Eq[n]).astype(np.float64)
                g = oi[it.gold]
                for arm in ARMS9:
                    keep, labs = labels_for(arm, true_idx, pl["order"], riv)
                    B_ = blocks[arm]
                    for p in range(R4.PARAS):
                        r = len(B_["LB"])
                        B_["LB"].append(R13.lognorm(R13.vec(bare[i]["pc"][p], opts)))
                        if arm == "a0":
                            src = tabs[R4.x3_arm(k, "del", 1)][i]["pc"][p]
                        else:
                            src = tabs[R4.x3_arm(k, *arm_aid[arm])][i]["pt"][p]
                        B_["PJ"].append(R13.vec(src, opts))
                        B_["gold"].append(g)
                        B_["item"].append(i)
                        R13.ev_append(B_["ev"], r, labs, sd[keep], None)
            print(f"[{k}] {len(ids)} feasible X3 items; display / rival re-derivation mismatches vs builder meta: {bad}", flush=True)
            fits_used = [("all", fits[PRIM, "all"])] + [(h, fits[PRIM, h]) for h in R13.FIT_KEYS]
            A_pred = {h: np.zeros((len(ids), 9)) for h, _ in fits_used}
            A_agree = np.zeros((len(ids), 9))
            pos = {i: n for n, i in enumerate(ids)}
            for c, arm in enumerate(ARMS9):
                B_ = blocks[arm]
                blk = R13.Block(f"{k} {arm}", K, B_["LB"], B_["PJ"], B_["gold"], B_["ev"])
                for h, f in fits_used:
                    lq = R13.predict(f, blk)
                    hit = (lq.argmax(1) == blk.gold).astype(float)
                    agree = (lq.argmax(1) == blk.PJ.argmax(1)).astype(float)
                    acc = defaultdict(list)
                    agr = defaultdict(list)
                    for i, x, y in zip(B_["item"], hit, agree):
                        acc[i].append(x)
                        agr[i].append(y)
                    for i in ids:
                        A_pred[h][pos[i], c] = np.mean(acc[i])
                        if h == "all":
                            A_agree[pos[i], c] = np.mean(agr[i])
            cl = R4.clusters_of(bd, k, ids, "class")
            per[k] = {"ids": ids, "cl": cl, "obs": A_obs, "pred": A_pred, "agree": A_agree, "mismatch": bad}
    # ---------------------------------------------------------------------------------------------- bootstrap and rows
    Bn = a.boot
    draws = {}
    for j, k in enumerate(R4.KEYS):
        V = np.concatenate([per[k]["obs"], per[k]["pred"]["all"]], 1)
        draws[k] = R10.boot_cols(V, per[k]["cl"], Bn, seed=1401 + 7 * j)
    def summ(k, w):
        """observed, predicted, predicted - observed (estimate and 90% draws) for weight vector w over ARMS9."""
        if k == "pooled":
            o = np.mean([per[x]["obs"].mean(0) @ w for x in R4.KEYS])
            pr = np.mean([per[x]["pred"]["all"].mean(0) @ w for x in R4.KEYS])
            do = np.mean([draws[x][:, :9] @ w for x in R4.KEYS], 0)
            dp = np.mean([draws[x][:, 9:] @ w for x in R4.KEYS], 0)
            lodo = [np.mean([per[x]["pred"][h].mean(0) @ w for x in R4.KEYS]) for h in R13.FIT_KEYS]
            n = sum(len(per[x]["ids"]) for x in R4.KEYS)
            ag = np.mean([per[x]["agree"].mean(0) @ np.abs(w) / max(np.abs(w).sum(), 1e-9) for x in R4.KEYS])
        else:
            o = per[k]["obs"].mean(0) @ w
            pr = per[k]["pred"]["all"].mean(0) @ w
            do, dp = draws[k][:, :9] @ w, draws[k][:, 9:] @ w
            lodo = [per[k]["pred"][h].mean(0) @ w for h in R13.FIT_KEYS]
            n = len(per[k]["ids"])
            ag = per[k]["agree"].mean(0) @ np.abs(w) / max(np.abs(w).sum(), 1e-9)
        return n, o, pr, do, dp, lodo, ag
    pts, q90 = R10.pts, R10.q90
    for k in ("pooled",) + R4.KEYS:
        name = "pooled (dataset-equal)" if k == "pooled" else LABEL[k]
        for c, arm in enumerate(ARMS9):
            w = np.zeros(9); w[c] = 1.0
            n, o, pr, do, dp, lodo, ag = summ(k, w)
            rows_out.append({"analysis": TAG, "table": "X3 arm accuracy (feasible items)", "dataset": name, "quantity": arm, "n_items": n,
                             "obs_pts": pts(o), "obs_ci90": f"[{pts(q90(do)[0])}, {pts(q90(do)[1])}]",
                             "pred_pts": pts(pr), "pred_ci90": f"[{pts(q90(dp)[0])}, {pts(q90(dp)[1])}]",
                             "pred_minus_obs_pts": pts(pr - o), "pred_minus_obs_ci90": f"[{pts(q90(dp - do)[0])}, {pts(q90(dp - do)[1])}]",
                             "pred_lodo_range_pts": f"[{pts(min(lodo))}, {pts(max(lodo))}]", "argmax_agree_with_jev": round(float(ag), 4)})
        for cname, wd in CONTRASTS.items():
            w = np.array([wd.get(x, 0.0) for x in ARMS9])
            n, o, pr, do, dp, lodo, ag = summ(k, w)
            rows_out.append({"analysis": TAG, "table": "X3 contrast (pre-registered estimand)", "dataset": name, "quantity": cname,
                             "n_items": n, "obs_pts": pts(o), "obs_ci90": f"[{pts(q90(do)[0])}, {pts(q90(do)[1])}]",
                             "pred_pts": pts(pr), "pred_ci90": f"[{pts(q90(dp)[0])}, {pts(q90(dp)[1])}]",
                             "pred_minus_obs_pts": pts(pr - o), "pred_minus_obs_ci90": f"[{pts(q90(dp - do)[0])}, {pts(q90(dp - do)[1])}]",
                             "pred_lodo_range_pts": f"[{pts(min(lodo))}, {pts(max(lodo))}]",
                             "pred_sign_matches_obs": bool(np.sign(round(pr, 6)) == np.sign(round(o, 6)))})
    rows_out.append({"analysis": TAG, "table": "checks", "dataset": "all", "quantity": "display / rival re-derivation mismatches vs builder meta",
                     "n_items": sum(len(per[x]["ids"]) for x in R4.KEYS), "obs_pts": sum(per[x]["mismatch"] for x in R4.KEYS)})
    rows_out.append({"analysis": TAG, "table": "checks", "dataset": "all", "quantity": "fit used (no refit): " + PRIM + ", all four Run 1/2 datasets",
                     "obs_pts": "; ".join(f"{kk} {v:.4f}" for kk, v in fits[PRIM, "all"]["theta"].items()),
                     "pred_pts": f"bootstrap draws {Bn}, gold-class clusters within dataset"})
    p = R10.write_csv("r14_x3_mechanism_prediction.csv", rows_out)
    print("wrote", p, f"({time.time() - t0:.0f}s)")
    for r in rows_out:
        if r["dataset"] == "pooled (dataset-equal)":
            print(f"{r['quantity']:<34} obs {r['obs_pts']:>7} {r['obs_ci90']:<18} pred {r['pred_pts']:>7} {r['pred_ci90']:<18} "
                  f"pred-obs {r['pred_minus_obs_pts']:>7} {r['pred_minus_obs_ci90']:<18} LODO {r['pred_lodo_range_pts']}")


def cmd_holm29(a):
    import pandas as pd
    src = {"Run 1": "gate_primary.csv", "Run 2": "gate2_primary.csv", "Run 3": "run3_primary.csv", "Run 4": "run4_primary.csv"}
    rows = []
    for run, f in src.items():
        d = pd.read_csv(RES / f)
        for _, r in d.iterrows():
            rows.append({"run": run, "test": r["test"], "p_raw": float(r["p_raw"]), "p_holm_own_family": float(r["p_holm"]),
                         "decision_own_family": r["decision"], "reject_own_family": bool(r["reject"])})
    m = len(rows)
    order = sorted(range(m), key=lambda j: (rows[j]["p_raw"], rows[j]["test"]))
    run_max, still = 0.0, True
    for rank, j in enumerate(order, 1):
        adj = min(1.0, (m - rank + 1) * rows[j]["p_raw"])
        run_max = max(run_max, adj)
        rej = still and rows[j]["p_raw"] <= 0.05 / (m - rank + 1)
        still = rej
        rows[j].update({"rank_joint": rank, "threshold_joint": 0.05 / (m - rank + 1), "p_holm_joint": run_max, "reject_joint": rej,
                        "p_bonferroni_joint": min(1.0, m * rows[j]["p_raw"]),
                        "decision_changes": rej != rows[j]["reject_own_family"], "m": m, "analysis": "EXPLORATORY (sensitivity, round 14)"})
    rows = [rows[j] for j in order]
    p = R10.write_csv("r14_holm29.csv", rows)
    print("wrote", p)
    for r in rows:
        print(f"{r['run']:<6} {r['test']:<4} raw {r['p_raw']:.6f} own {r['p_holm_own_family']:.5f} joint {r['p_holm_joint']:.5f} "
              f"reject own {r['reject_own_family']!s:<5} joint {r['reject_joint']!s:<5}" + ("  CHANGES" if r["decision_changes"] else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("x3pred", "holm29"))
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    {"x3pred": cmd_x3pred, "holm29": cmd_holm29}[a.cmd](a)


if __name__ == "__main__":
    main()
