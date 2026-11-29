"""Analyse the open-clone pilot against Jev 1.13 (cached, same requests) and Qwen2.5-0.5B/1.5B (same requests).

Pre-registration: experiments/clones/prereg.json (written before any clone output existed).
Statistics reuse experiments/llm_replication/analyse.py unchanged: arm_stats (paired item bootstrap, 4,000 draws,
90% interval, seed 0; gold log-prob clipped at 0.005), calib (Brier, 15-bin ECE, NLL).

Outputs (experiments/clones/):
  results_arms.csv        model x dataset x arm: clone effect, Jev and Qwen effects on the same items, clone - Jev
                          paired difference, Laya token-identity share, verdict under the pre-registered transfer rule
  results_bare.csv        bare-request accuracy, macro-F1 and calibration per model and dataset (shipped T and raw)
  results_speed.csv       CPU and wall seconds per request, tokens per request
  results_laya_truncation.csv  what Laya's shipped token budget cut, per arm side

    C:/Users/user/.jev-prompt-lab/venv_llm/Scripts/python.exe experiments/clones/analyse_clones.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "llm_replication"))
import common as CM  # noqa: E402
import analyse as LA  # noqa: E402  (experiments/llm_replication/analyse.py: definitions only, no side effects)

CLONES = ["kev-0.8b", "laya", "laya-ext", "openjev-1.7b"]
QWEN = ["q0.5b", "q1.5b"]
TOL = 0.05


def load_clone(model: str, ds: str) -> dict:
    p = CM.SCORES / f"{model}__{ds}.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "z" in r:
                out[r["h"]] = r
    return out


def probs_clone(rec: dict, raw: bool = False) -> dict:
    T = 1.0 if raw else rec["T"]
    return dict(zip(rec["names"], LA.softmax(np.asarray(rec["z"]) / T)))


def per_item(rows):
    """rows: (gold, pc, pt) -> per-item d_acc array."""
    am = lambda p: max(p, key=p.get)
    return np.array([float(am(t) == g) - float(am(c) == g) for g, c, t in rows])


def boot_ci(x, seed=3):
    D = np.random.default_rng(seed).integers(0, len(x), size=(LA.B, len(x)))
    return LA.ci(x[D].mean(1))


def verdict(clone_lo, clone_hi, clone_d, jev, arm=""):
    if jev is None:                       # judged against the pre-registered directional prediction only
        if arm == "abs_def_vs_abs_bare":  # prereg: d_acc >= +0.10 (definitions rescue cryptic ids)
            if clone_lo > 0 and clone_d >= 0.10:
                return "matches prereg (rescue >= +10 pts; no Jev ref)"
            return "fails prereg (no Jev ref)" if clone_hi < 0.10 else "inconclusive (no Jev ref)"
        if -TOL <= clone_lo and clone_hi <= TOL:   # wrapper arms: prereg inert
            return "matches prereg (inert; no Jev ref)"
        return "fails prereg (moves; no Jev ref)" if (clone_lo > 0 or clone_hi < 0) else "inconclusive (no Jev ref)"
    jlo, jhi, jd = jev
    if jlo > 0 or jhi < 0:
        s = 1 if jd > 0 else -1
        if (s > 0 and clone_lo > 0) or (s < 0 and clone_hi < 0):
            return "TRANSFERS"
        if (s > 0 and clone_hi < 0) or (s < 0 and clone_lo > 0):
            return "OPPOSITE"
        return "inconclusive (same sign)" if np.sign(clone_d) == s else "inconclusive (other sign)"
    if -TOL <= clone_lo and clone_hi <= TOL:
        return "TRANSFERS (null)"
    if clone_lo > 0 or clone_hi < 0:
        return "DOES NOT TRANSFER (clone moves, Jev null)"
    return "inconclusive (Jev null)"


def _exs(desc):
    return set(desc[len("Examples: "):].strip('"').split('"; "')) if isinstance(desc, str) and desc.startswith("Examples: ") else set()


def diag(d, getp, who):
    """Post hoc diagnostics (not pre-registered) for arms that show examples in option descriptions:
    pred_on_described = share of treatment predictions on an option that carries a description (examples), against the
    same share for gold; top_pred_share = share of the most common treatment prediction; for top3_wrong the share of
    predictions that land on a corrupted (newly wrong-labelled) option, control vs treatment (as llm_replication)."""
    out = []
    for arm in ("knn20_P100", "top3_wrong", "N101_abs_gk_vs_abs_bare", "def_what"):
        rr = [r for r in d["arms"][arm]["rows"] if getp(r["c"], r["mc"]) is not None and getp(r["t"], r["mt"]) is not None]
        if len(rr) < 20:
            continue
        R = d["requests"]
        inv = lambda m: {v: k for k, v in m.items()}
        pt = [getp(r["t"], r["mt"]) for r in rr]
        pred = [max(p, key=p.get) for p in pt]
        described = [{inv(r["mt"])[k] for k, v in R[r["t"]]["criteria"] if v} for r in rr]
        row = {"who": who, "dataset": d["dataset"], "arm": arm, "n": len(rr),
               "pred_on_described": float(np.mean([p in s for p, s in zip(pred, described)])),
               "gold_on_described": float(np.mean([r["gold"] in s for r, s in zip(rr, described)])),
               "top_pred_share": float(max(np.unique(pred, return_counts=True)[1]) / len(pred)),
               "top_pred": max(set(pred), key=pred.count)}
        if arm == "top3_wrong":
            cc, ct = [], []
            for r in rr:
                C = {inv(r["mc"])[k]: _exs(v) for k, v in R[r["c"]]["criteria"]}
                T = {inv(r["mt"])[k]: _exs(v) for k, v in R[r["t"]]["criteria"]}
                wl = {k for k in T if T[k] - C.get(k, set())}
                if not wl:
                    continue
                pc_, pt_ = getp(r["c"], r["mc"]), getp(r["t"], r["mt"])
                cc.append(max(pc_, key=pc_.get) in wl); ct.append(max(pt_, key=pt_.get) in wl)
            row.update({"copy_n": len(ct), "copy_c": float(np.mean(cc)), "copy_t": float(np.mean(ct))})
        out.append(row)
    return out


def main():
    arm_rows, bare_rows, speed_rows, trunc_rows, diag_rows = [], [], [], [], []
    for ds in CM.DATASETS:
        d = CM.load(ds)
        opts, jev = d["opts"], d["jev"]
        qs = {q: LA.load_scores(q, ds) for q in QWEN}
        for model in CLONES:
            sc = load_clone(model, ds)
            if not sc:
                continue
            need = CM.needed(d)
            recs = [sc[h] for h in need if h in sc]
            speed_rows.append({"model": model, "dataset": ds, "n_requests": len(recs), "of_needed": len(need),
                               "cpu_s_mean": np.mean([r["cpu_s"] for r in recs]), "cpu_s_median": np.median([r["cpu_s"] for r in recs]),
                               "wall_s_mean": np.mean([r["wall_s"] for r in recs]), "wall_s_median": np.median([r["wall_s"] for r in recs]),
                               "ntok_mean": np.mean([r["ntok"] for r in recs]), "ntok_max": max(r["ntok"] for r in recs),
                               "cpu_s_total": sum(r["cpu_s"] for r in recs)})
            for arm in CM.ARMS:
                rr = [r for r in d["arms"][arm]["rows"] if r["c"] in sc and r["t"] in sc]
                if len(rr) < 20:
                    continue
                rows = [(r["gold"], LA.to_orig(probs_clone(sc[r["c"]]), r["mc"]), LA.to_orig(probs_clone(sc[r["t"]]), r["mt"])) for r in rr]
                rows_raw = [(r["gold"], LA.to_orig(probs_clone(sc[r["c"]], True), r["mc"]), LA.to_orig(probs_clone(sc[r["t"]], True), r["mt"])) for r in rr]
                s = LA.arm_stats(rows, opts, None)
                s_raw = LA.arm_stats(rows_raw, opts, None)
                row = {"model": model, "dataset": ds, "arm": arm, "src": d["arms"][arm]["src"], "n": s["n"],
                       "acc_c": s["acc_c"], "acc_t": s["acc_t"], "d_acc": s["d_acc"], "d_acc_lo": s["d_acc_lo"], "d_acc_hi": s["d_acc_hi"],
                       "d_f1": s["d_f1"], "d_logp": s["d_logp"], "d_logp_lo": s["d_logp_lo"], "d_logp_hi": s["d_logp_hi"],
                       "d_logp_rawT": s_raw["d_logp"], "d_logp_rawT_lo": s_raw["d_logp_lo"], "d_logp_rawT_hi": s_raw["d_logp_hi"],
                       "flip": s["flip"]}
                if model.startswith("laya"):
                    row["identical_tokens"] = float(np.mean([sc[r["c"]].get("tok_sha1") == sc[r["t"]].get("tok_sha1") for r in rr]))
                jref = None
                if all(r["c"] in jev and r["t"] in jev for r in rr):
                    jrows = [(r["gold"], LA.to_orig(jev[r["c"]], r["mc"]), LA.to_orig(jev[r["t"]], r["mt"])) for r in rr]
                    js = LA.arm_stats(jrows, opts, None)
                    row.update({"jev_acc_c": js["acc_c"], "jev_d_acc": js["d_acc"], "jev_d_acc_lo": js["d_acc_lo"],
                                "jev_d_acc_hi": js["d_acc_hi"], "jev_d_logp": js["d_logp"]})
                    jref = (js["d_acc_lo"], js["d_acc_hi"], js["d_acc"])
                    diff = per_item(rows) - per_item(jrows)
                    lo, hi = boot_ci(diff)
                    row.update({"clone_minus_jev": diff.mean(), "cmj_lo": lo, "cmj_hi": hi})
                for q in QWEN:
                    qr = [r for r in rr if r["c"] in qs[q] and r["t"] in qs[q]]
                    if len(qr) >= 20:
                        qrows = [(r["gold"], LA.to_orig(LA.probs_llm(qs[q][r["c"]], "sum"), r["mc"]),
                                  LA.to_orig(LA.probs_llm(qs[q][r["t"]], "sum"), r["mt"])) for r in qr]
                        qs_ = LA.arm_stats(qrows, opts, None)
                        row.update({f"{q}_n": qs_["n"], f"{q}_d_acc": qs_["d_acc"], f"{q}_lo": qs_["d_acc_lo"], f"{q}_hi": qs_["d_acc_hi"]})
                row["verdict"] = verdict(s["d_acc_lo"], s["d_acc_hi"], s["d_acc"], jref, arm)
                arm_rows.append(row)
                if model == "laya":
                    for side in ("c", "t"):
                        L = [sc[r[side]] for r in rr]
                        trunc_rows.append({"dataset": ds, "arm": arm, "side": side, "n": len(L),
                                           "shrunk_share": np.mean([x["shrunk"] for x in L]),
                                           "opts_cut_mean": np.mean([x["opts_cut"] for x in L]),
                                           "opt_tok_full_mean": np.mean([x["opt_tok_full"] for x in L]),
                                           "opt_tok_kept_mean": np.mean([x["opt_tok_kept"] for x in L]),
                                           "ins_tok_full_mean": np.mean([x["ins_tok_full"] for x in L]),
                                           "ins_tok_kept_mean": np.mean([x["ins_tok_kept"] for x in L]),
                                           "state_cut_share": np.mean([x["state_tok_kept"] < x["state_tok_full"] for x in L])})
            diag_rows += diag(d, lambda h, m, sc=sc: LA.to_orig(probs_clone(sc[h]), m) if h in sc else None, model)
            # bare request = control side of role_expert (names, no descriptions, plain instruction)
            rr = [r for r in d["arms"]["role_expert"]["rows"] if r["c"] in sc]
            if len(rr) >= 20:
                for raw in (False, True):
                    cal = LA.calib([(r["gold"], LA.to_orig(probs_clone(sc[r["c"]], raw), r["mc"])) for r in rr], opts)
                    bare_rows.append({"model": model, "temperature": "raw" if raw else "shipped", "dataset": ds, **cal})
        diag_rows += diag(d, lambda h, m: LA.to_orig(jev[h], m) if h in jev else None, "jev-1.13")
        for q in QWEN:
            diag_rows += diag(d, lambda h, m, q=q: LA.to_orig(LA.probs_llm(qs[q][h], "sum"), m) if h in qs[q] else None, q)
        # references on the same bare items
        rr = d["arms"]["role_expert"]["rows"]
        if all(r["c"] in jev for r in rr):
            bare_rows.append({"model": "jev-1.13", "temperature": "-", "dataset": ds,
                              **LA.calib([(r["gold"], LA.to_orig(jev[r["c"]], r["mc"])) for r in rr], opts)})
        for q in QWEN:
            qr = [r for r in rr if r["c"] in qs[q]]
            if len(qr) >= 20:
                bare_rows.append({"model": q, "temperature": "sum", "dataset": ds,
                                  **LA.calib([(r["gold"], LA.to_orig(LA.probs_llm(qs[q][r["c"]], "sum"), r["mc"])) for r in qr], opts)})
    for name, rows in (("results_arms.csv", arm_rows), ("results_bare.csv", bare_rows), ("results_speed.csv", speed_rows),
                       ("results_laya_truncation.csv", trunc_rows), ("results_diag.csv", diag_rows)):
        if not rows:
            continue
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with (HERE / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
        print(f"wrote {name}: {len(rows)} rows")
    return arm_rows


if __name__ == "__main__":
    main()
