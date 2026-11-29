"""Analyse open-LLM option-logprob scores against Jev 1.13 on IDENTICAL requests (venv_llm or main venv; numpy/pandas).

Inputs : export/<ds>.json (requests, arms, cached Jev probs), export/<ds>_votes.json, scores/<model>__<ds>.jsonl
Outputs: results_arms.csv          per model x scoring x dataset x arm: acc, macro-F1, d_logp with item-bootstrap 90% CIs,
                                   the same metrics for Jev on the same items, and the Jev full-run CSV row
         results_calibration.csv   bare-arm accuracy and calibration (Brier, ECE, NLL, confidence)
         results_votes.csv         kNN-20 prompt vs the retriever's own vote (TF-IDF, P=100)
         results_copy.csv          top-3 / random-3 corruption: share of predictions that copy a corrupted label
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "experiments" / "results"
CLIP = 0.005
B = 4000
DATASETS = ["b77_20", "tweetfin", "cfpb", "metatool_c", "metatool"]
MODELS = ["q0.5b", "q1.5b"]
BARE_CTRL = ("knn20_P100", "knn20_P5", "rand20_P100", "labelmatched_P100", "prior_true_all", "prior_shuffled", "def_what",
             "role_expert", "phr_persona", "phr_polite", "defs", "gk20_P100")


# ------------------------------------------------------------------ Jev full-run reference rows (file, tech id)
def jev_ref(ds: str, arm: str):
    key = {
        "knn20_P5": ("r8_retrieval_dense.csv", f"{ds}_gk20_tfidf_P5") if ds == "b77_20" else ("prodtransfer_r6_text.csv", f"{ds}_gk20_P5"),
        "knn20_P100": ("r8_n110.csv", "R8M_REF_b77_20_gk20_P100") if ds == "b77_20" else ("prodtransfer_r6_text.csv", f"{ds}_gk20_P100"),
        "rand20_P100": None if ds == "b77_20" else ("prodtransfer_r6_text.csv", f"{ds}_rg20_P100"),
        "labelmatched_P100": ("r8_retrieval_dense.csv", f"{ds}_rg20_labelmatched_tfidf_P100"),
        "lm_vs_knn": ("r8_retrieval_dense.csv", f"{ds}_lm_vs_gk20_tfidf_P100"),
        "top3_wrong": ("r8_n102.csv", f"R8M_{ds}_N102_top3_uniform"),
        "rand3_wrong": ("r8_n102.csv", f"R8M_{ds}_N102_rand3_uniform"),
        "top1_wrong": ("r8_n102.csv", f"R8M_{ds}_N102_top1_uniform"),
        "prior_true_all": ("r8_retrieval_priors.csv", f"{ds}_prior_true_all"),
        "prior_shuffled": ("r8_retrieval_priors.csv", f"{ds}_prior_shuffled"),
        "prior_true_all_vs_shuffled": ("r8_retrieval_priors.csv", f"{ds}_prior_true_all_vs_shuffled"),
        "def_what": ("components_r8.csv", f"R8_{ds}_A_add_what"),
        "role_expert": ("components_r8.csv", f"R8_{ds}_B_add_role"),
        "N101_abs_bare_vs_names_bare": ("r8_n101.csv", f"R8M_{ds}_N101_abs_bare_vs_names_bare"),
        "N101_abs_gk_vs_abs_bare": ("r8_n101.csv", f"R8M_{ds}_N101_abs_gk_vs_abs_bare"),
        "N101_abs_gk_vs_names_gk": ("r8_n101.csv", f"R8M_{ds}_N101_abs_gk_vs_names_gk"),
        "phr_persona": None if ds == "b77_20" else ("round7.csv", f"R7E_{ds}_persona"),
        "phr_polite": None if ds == "b77_20" else ("round7.csv", f"R7E_{ds}_polite"),
    }.get(arm)
    if ds.startswith("metatool"):
        key = ("round8_batch2.log", f"ND_{ds}_{arm}")
    if not key:
        return {}
    f, tech = key
    p = RES / f
    if f.endswith(".log"):
        for ln, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.startswith(tech + " "):
                return {"jev_full_src": f"{f}:{ln} ({tech})", "jev_full_line": line.split(None, 1)[1].strip()}
        return {}
    with p.open(encoding="utf-8") as fh:
        for ln, r in enumerate(csv.DictReader(fh), 2):
            if r["tech"] == tech:
                g = lambda k: float(r[k]) if r.get(k) not in (None, "") else float("nan")
                return {"jev_full_src": f"{f}:{ln} ({tech})", "jev_full_n": int(float(r["n"])), "jev_full_acc_c": g("acc_c"),
                        "jev_full_acc_t": g("acc_t"), "jev_full_f1_c": g("macro_f1_c"), "jev_full_f1_t": g("macro_f1_t"),
                        "jev_full_dlogp": g("d_logp"), "jev_full_lo": g("ci90_lo"), "jev_full_hi": g("ci90_hi")}
    return {}


# ------------------------------------------------------------------ helpers
def softmax(v):
    v = np.asarray(v, float)
    e = np.exp(v - v.max())
    return e / e.sum()


def load_scores(model: str, ds: str) -> dict:
    p = HERE / "scores" / f"{model}__{ds}.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            out[r["h"]] = r
    return out


def probs_llm(rec, mode):
    lp = rec["lp_sum"] if mode == "sum" else rec["lp_mean"]
    return dict(zip(rec["names"], softmax(lp)))


def to_orig(p_shown: dict, orig_to_shown: dict) -> dict:
    return {o: float(p_shown.get(s, 0.0)) for o, s in orig_to_shown.items()}


def macro_f1_boot(pred_idx, gold_idx, K, draws):
    """pred/gold: int arrays (n,), draws: (B, n) index matrix. Macro-F1 over the classes present in gold of each draw
    (same convention as prodtransfer.macro_f1, which averages over sorted(set(gold)))."""
    P, G = pred_idx[draws], gold_idx[draws]
    f1s = np.zeros((draws.shape[0], K)); present = np.zeros((draws.shape[0], K), bool)
    for c in range(K):
        tp = ((P == c) & (G == c)).sum(1); fp = ((P == c) & (G != c)).sum(1); fn = ((P != c) & (G == c)).sum(1)
        present[:, c] = (G == c).any(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            f1s[:, c] = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return (f1s * present).sum(1) / present.sum(1)


def macro_f1(pred, gold):
    f = []
    for c in sorted(set(gold)):
        tp = sum(p == c and g == c for p, g in zip(pred, gold)); fp = sum(p == c and g != c for p, g in zip(pred, gold))
        fn = sum(p != c and g == c for p, g in zip(pred, gold))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def ci(x):
    lo, hi = np.quantile(x, [0.05, 0.95])
    return float(lo), float(hi)


def arm_stats(rows, opts, getp, rng_seed=0):
    """rows: list of (gold, pc, pt) with probability dicts keyed by TRUE class. Paired item bootstrap."""
    n = len(rows)
    cls = {c: i for i, c in enumerate(opts)}
    gold = np.array([cls[g] for g, _, _ in rows])
    am = lambda p: max(p, key=p.get)
    pc = np.array([cls[am(c)] for _, c, _ in rows]); pt = np.array([cls[am(t)] for _, _, t in rows])
    lc = np.array([math.log(max(c.get(g, 0.0), CLIP)) for g, c, _ in rows])
    lt = np.array([math.log(max(t.get(g, 0.0), CLIP)) for g, _, t in rows])
    rc = np.array([math.log(max(c.get(g, 0.0), 1e-12)) for g, c, _ in rows])
    rt = np.array([math.log(max(t.get(g, 0.0), 1e-12)) for g, _, t in rows])
    ac, at = (pc == gold).astype(float), (pt == gold).astype(float)
    rng = np.random.default_rng(rng_seed)
    D = rng.integers(0, n, size=(B, n))
    dl, dacc = lt - lc, at - ac
    f1c, f1t = macro_f1([opts[i] for i in pc], [opts[i] for i in gold]), macro_f1([opts[i] for i in pt], [opts[i] for i in gold])
    df1 = macro_f1_boot(pt, gold, len(opts), D) - macro_f1_boot(pc, gold, len(opts), D)
    lo, hi = ci(dl[D].mean(1)); alo, ahi = ci(dacc[D].mean(1)); flo, fhi = ci(df1)
    return {"n": n, "acc_c": ac.mean(), "acc_t": at.mean(), "d_acc": dacc.mean(), "d_acc_lo": alo, "d_acc_hi": ahi,
            "f1_c": f1c, "f1_t": f1t, "d_f1": f1t - f1c, "d_f1_lo": flo, "d_f1_hi": fhi,
            "d_logp": dl.mean(), "d_logp_lo": lo, "d_logp_hi": hi, "d_logp_raw": (rt - rc).mean(),
            "flip": float((pc != pt).mean()),
            "equiv03": bool(-0.03 < lo and hi < 0.03)}


def calib(rows_c, opts):
    """rows_c: list of (gold, p). Brier (sum over options), ECE (15 equal-width bins on top-1 confidence), NLL (clip 1e-12)."""
    conf = np.array([max(p.values()) for _, p in rows_c])
    ok = np.array([max(p, key=p.get) == g for g, p in rows_c], float)
    brier = np.mean([sum((p.get(o, 0.0) - (o == g)) ** 2 for o in opts) for g, p in rows_c])
    nll = np.mean([-math.log(max(p.get(g, 0.0), 1e-12)) for g, p in rows_c])
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(ok[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean() for b in range(15) if (bins == b).any())
    return {"n": len(rows_c), "acc": ok.mean(), "macro_f1": macro_f1([max(p, key=p.get) for _, p in rows_c], [g for g, _ in rows_c]),
            "brier": brier, "ece15": ece, "nll": nll, "conf_mean": conf.mean(), "overconf": conf.mean() - ok.mean(),
            "gold_p_zero_share": float(np.mean([p.get(g, 0.0) < 0.005 for g, p in rows_c])),
            "most_common_pred_share": float(max(np.unique([max(p, key=p.get) for _, p in rows_c], return_counts=True)[1]) / len(rows_c))}


# ------------------------------------------------------------------ main
def main():
    arm_rows, cal_rows, vote_rows, copy_rows = [], [], [], []
    for ds in DATASETS:
        ep = HERE / "export" / f"{ds}.json"
        if not ep.exists():
            continue
        ex = json.loads(ep.read_text(encoding="utf-8"))
        opts, jev = ex["opts"], ex["jev"]
        votes = json.loads((HERE / "export" / f"{ds}_votes.json").read_text()) if (HERE / "export" / f"{ds}_votes.json").exists() else {}
        for model in MODELS:
            sc = load_scores(model, ds)
            if not sc:
                continue
            for mode in ("sum", "mean"):
                getp = lambda h, m, mode=mode: to_orig(probs_llm(sc[h], mode), m)
                bare_done = None
                for arm, v in ex["arms"].items():
                    rr = [r for r in v["rows"] if r["c"] in sc and r["t"] in sc]
                    if len(rr) < 20:
                        continue
                    rows = [(r["gold"], getp(r["c"], r["mc"]), getp(r["t"], r["mt"])) for r in rr]
                    s = arm_stats(rows, opts, None)
                    jr = [r for r in rr if r["c"] in jev and r["t"] in jev]
                    js = {}
                    if len(jr) == len(rr):
                        jrows = [(r["gold"], to_orig(jev[r["c"]], r["mc"]), to_orig(jev[r["t"]], r["mt"])) for r in jr]
                        js = {f"jev_{k}": val for k, val in arm_stats(jrows, opts, None).items()}
                    row = {"model": model, "scoring": mode, "dataset": ds, "arm": arm, "src": v["src"], **s, **js, **jev_ref(ds, arm)}
                    arm_rows.append(row)
                    # calibration of the bare (control) request: the bare-controlled arm with the most scored items
                    if arm in BARE_CTRL and (bare_done is None or len(rr) > len(bare_done[1])):
                        bare_done = (rows, rr)
                    # prompt vs the retriever's own vote
                    if arm == "knn20_P100" and votes:
                        for who, P in (("llm", [t for _, _, t in rows]),
                                       ("jev", [to_orig(jev[r["t"]], r["mt"]) for r in rr] if all(r["t"] in jev for r in rr) else None)):
                            if P is None or (who == "jev" and (mode != "sum" or model != "q0.5b")):
                                continue
                            g = np.array([r["gold"] for r in rr]); pr = np.array([max(p, key=p.get) for p in P])
                            shown = [{k for k, dsc in ex["requests"][r["t"]]["criteria"] if dsc} for r in rr]
                            in_shown = float(np.mean([p in s for p, s in zip(pr, shown)]))
                            gold_shown = float(np.mean([gg in s for gg, s in zip(g, shown)]))
                            top_pred_share = float(max(np.unique(pr, return_counts=True)[1]) / len(pr))
                            vkeys = [k for k in votes[rr[0]["item"]] if not k.endswith(("_sim", "agree20"))]
                            accs = {vk: float(np.mean([votes[r["item"]][vk] == r["gold"] for r in rr])) for vk in vkeys}
                            best = max(accs, key=accs.get)        # best of the variants ON THESE ITEMS (favours the vote)
                            for vk in vkeys + ["best:" + best]:
                                vv = np.array([votes[r["item"]][vk.split(":")[-1]] for r in rr])
                                d = (pr == g).astype(float) - (vv == g).astype(float)
                                D = np.random.default_rng(1).integers(0, len(d), size=(B, len(d)))
                                lo, hi = ci(d[D].mean(1))
                                vote_rows.append({"model": model if who == "llm" else "jev-1.13", "scoring": mode if who == "llm" else "-",
                                                  "dataset": ds, "vote": vk, "n": len(d), "acc_prompt": float((pr == g).mean()),
                                                  "acc_vote": float((vv == g).mean()), "prompt_minus_vote": float(d.mean()),
                                                  "lo": lo, "hi": hi, "agree_with_vote": float((pr == vv).mean()),
                                                  "pred_has_shown_examples": in_shown, "gold_has_shown_examples": gold_shown,
                                                  "most_common_pred_share": top_pred_share})
                    # copying of corrupted labels
                    if arm in ("top3_wrong", "rand3_wrong", "top1_wrong"):
                        for who in ("llm", "jev"):
                            if who == "jev" and (len(jr) != len(rr) or mode != "sum" or model != "q0.5b"):
                                continue
                            cp_t, cp_c = [], []
                            exs = lambda d: set(d[len("Examples: "):].strip('"').split('"; "')) if isinstance(d, str) and d.startswith("Examples: ") else set()
                            for r in rr:
                                C = {x[0]: exs(x[1]) for x in ex["requests"][r["c"]]["criteria"]}
                                T = {x[0]: exs(x[1]) for x in ex["requests"][r["t"]]["criteria"]}
                                wl = {k for k in T if T[k] - C.get(k, set())}
                                if not wl:
                                    continue
                                pc = getp(r["c"], r["mc"]) if who == "llm" else to_orig(jev[r["c"]], r["mc"])
                                pt = getp(r["t"], r["mt"]) if who == "llm" else to_orig(jev[r["t"]], r["mt"])
                                cp_c.append(max(pc, key=pc.get) in wl); cp_t.append(max(pt, key=pt.get) in wl)
                            copy_rows.append({"model": model if who == "llm" else "jev-1.13", "scoring": mode if who == "llm" else "-",
                                              "dataset": ds, "arm": arm, "n": len(cp_t), "copy_c": float(np.mean(cp_c)),
                                              "copy_t": float(np.mean(cp_t)), "copy_excess": float(np.mean(cp_t) - np.mean(cp_c))})
                if bare_done is not None:
                    rows, rr = bare_done
                    cal_rows.append({"model": model, "scoring": mode, "dataset": ds, **calib([(g, c) for g, c, _ in rows], opts)})
                    if mode == "sum" and all(r["c"] in jev for r in rr) and model == "q0.5b":
                        cal_rows.append({"model": "jev-1.13", "scoring": "-", "dataset": ds,
                                         **calib([(r["gold"], to_orig(jev[r["c"]], r["mc"])) for r in rr], opts)})
    for name, rows in (("results_arms.csv", arm_rows), ("results_calibration.csv", cal_rows),
                       ("results_votes.csv", vote_rows), ("results_copy.csv", copy_rows)):
        if not rows:
            continue
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with (HERE / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"wrote {name}: {len(rows)} rows")
    # dedupe Jev calibration rows (written once per LLM model)
    return arm_rows


def size_contrast(arms=("knn20_P100", "top3_wrong")):
    """Does the arm effect grow from Qwen2.5-0.5B to 1.5B? Paired over the items both sizes scored: per item, (Δ at 1.5B)
    minus (Δ at 0.5B) for accuracy and clipped gold log-prob, item bootstrap (4,000 draws, 90%). Writes results_size.csv."""
    out = []
    for ds in DATASETS:
        ep = HERE / "export" / f"{ds}.json"
        if not ep.exists():
            continue
        ex = json.loads(ep.read_text(encoding="utf-8"))
        s0, s1 = load_scores("q0.5b", ds), load_scores("q1.5b", ds)
        if not s1:
            continue
        for arm in arms:
            if arm not in ex["arms"]:
                continue
            rr = [r for r in ex["arms"][arm]["rows"] if all(r[k] in s0 and r[k] in s1 for k in ("c", "t"))]
            if len(rr) < 20:
                continue
            for mode in ("sum", "mean"):
                def per_item(sc):
                    da, dl = [], []
                    for r in rr:
                        pc, pt = to_orig(probs_llm(sc[r["c"]], mode), r["mc"]), to_orig(probs_llm(sc[r["t"]], mode), r["mt"])
                        g = r["gold"]
                        da.append(float(max(pt, key=pt.get) == g) - float(max(pc, key=pc.get) == g))
                        dl.append(math.log(max(pt.get(g, 0), CLIP)) - math.log(max(pc.get(g, 0), CLIP)))
                    return np.array(da), np.array(dl)
                a0, l0 = per_item(s0)
                a1, l1 = per_item(s1)
                D = np.random.default_rng(2).integers(0, len(rr), size=(B, len(rr)))
                da, dl = a1 - a0, l1 - l0
                alo, ahi = ci(da[D].mean(1)); llo, lhi = ci(dl[D].mean(1))
                out.append({"dataset": ds, "arm": arm, "scoring": mode, "n": len(rr), "d_acc_0.5b": a0.mean(), "d_acc_1.5b": a1.mean(),
                            "growth_acc": da.mean(), "growth_acc_lo": alo, "growth_acc_hi": ahi,
                            "d_logp_0.5b": l0.mean(), "d_logp_1.5b": l1.mean(), "growth_logp": dl.mean(),
                            "growth_logp_lo": llo, "growth_logp_hi": lhi})
    if out:
        with (HERE / "results_size.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            for r in out:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"wrote results_size.csv: {len(out)} rows")


if __name__ == "__main__":
    main()
    size_contrast()
