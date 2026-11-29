"""Print the pilot's Markdown tables from results_*.csv (stdlib only). Every number in the round-14 note comes from here.

    C:/Users/user/.jev-prompt-lab/venv_llm/Scripts/python.exe experiments/clones/tables.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = {"knn20_P100": "kNN-20 vs bare", "top3_wrong": "top-3 wrong vs clean kNN", "phr_persona": "persona vs bare",
         "role_expert": "'expert classifier' vs bare", "prior_true_all_vs_shuffled": "true vs shuffled shares",
         "N101_abs_bare_vs_names_bare": "abstract ids vs names", "N101_abs_gk_vs_abs_bare": "ids + kNN-20 vs ids",
         "def_what": "names + definitions vs names", "abs_def_vs_abs_bare": "ids + definitions vs ids (derived)"}


def rd(name):
    p = HERE / name
    return list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []


def pts(r, k, lo, hi):
    if not r.get(k):
        return "n/a"
    f = lambda x: f"{100 * float(x):+.1f}"
    return f"{f(r[k])} [{f(r[lo])}, {f(r[hi])}]"


def main(models=None):
    arms = rd("results_arms.csv")
    models = models or sorted({r["model"] for r in arms}, key=["kev-0.8b", "laya", "laya-ext", "openjev-1.7b"].index)
    for m in models:
        rows = [r for r in arms if r["model"] == m]
        if not rows:
            continue
        print(f"\n### {m}: change in accuracy, points [90% CI], n items\n")
        extra = " identical tokens |" if m.startswith("laya") else ""
        print(f"| Dataset | Arm | n | {m} | Jev 1.13 | {m} - Jev | Qwen 0.5B | Qwen 1.5B |{extra} Verdict |")
        print("|---|---|---|---|---|---|---|---|" + ("---|" if extra else "") + "---|")
        for r in rows:
            q5 = pts(r, "q0.5b_d_acc", "q0.5b_lo", "q0.5b_hi") + (f" (n={r['q0.5b_n']})" if r.get("q0.5b_n") and r["q0.5b_n"] != r["n"] else "")
            q15 = pts(r, "q1.5b_d_acc", "q1.5b_lo", "q1.5b_hi") + (f" (n={r['q1.5b_n']})" if r.get("q1.5b_n") and r["q1.5b_n"] != r["n"] else "")
            it = f" {100 * float(r['identical_tokens']):.0f}% |" if extra else ""
            print(f"| {r['dataset']} | {LABEL[r['arm']]} | {r['n']} | {pts(r, 'd_acc', 'd_acc_lo', 'd_acc_hi')} | "
                  f"{pts(r, 'jev_d_acc', 'jev_d_acc_lo', 'jev_d_acc_hi')} | {pts(r, 'clone_minus_jev', 'cmj_lo', 'cmj_hi')} | "
                  f"{q5} | {q15} |{it} {r['verdict']} |")
        print(f"\n{m}: accuracy control -> treatment, d log p(gold) at shipped T [90% CI] (raw T=1), flip rate\n")
        print("| Dataset | Arm | acc control | acc treatment | d log p (shipped T) | d log p (T=1) | flip |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['dataset']} | {LABEL[r['arm']]} | {float(r['acc_c']):.3f} | {float(r['acc_t']):.3f} | "
                  f"{float(r['d_logp']):+.3f} [{float(r['d_logp_lo']):+.3f}, {float(r['d_logp_hi']):+.3f}] | "
                  f"{float(r['d_logp_rawT']):+.3f} | {float(r['flip']):.3f} |")
    bare = rd("results_bare.csv")
    if bare:
        print("\n### Bare request (names, plain instruction): accuracy and calibration\n")
        print("| Model | T | Dataset | n | acc | macro-F1 | Brier | ECE-15 | NLL | mean conf | top pred share |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in bare:
            print(f"| {r['model']} | {r['temperature']} | {r['dataset']} | {r['n']} | {float(r['acc']):.3f} | {float(r['macro_f1']):.3f} | "
                  f"{float(r['brier']):.3f} | {float(r['ece15']):.3f} | {float(r['nll']):.3f} | {float(r['conf_mean']):.3f} | "
                  f"{float(r['most_common_pred_share']):.3f} |")
    sp = rd("results_speed.csv")
    if sp:
        print("\n### CPU cost per request (4 threads, i7-10870H, shared with the Qwen queue)\n")
        print("| Model | Dataset | requests | CPU-s mean | CPU-s median | wall-s mean | wall-s median | tokens mean | tokens max | CPU-h total |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in sp:
            print(f"| {r['model']} | {r['dataset']} | {r['n_requests']}/{r['of_needed']} | {float(r['cpu_s_mean']):.2f} | {float(r['cpu_s_median']):.2f} | "
                  f"{float(r['wall_s_mean']):.2f} | {float(r['wall_s_median']):.2f} | {float(r['ntok_mean']):.0f} | {r['ntok_max']} | "
                  f"{float(r['cpu_s_total']) / 3600:.2f} |")
    tr = rd("results_laya_truncation.csv")
    if tr:
        print("\n### Laya shipped budget: what was cut (means per request)\n")
        print("| Dataset | Arm | side | options shrunk | options cut | option tokens full -> kept | instruction tokens full -> kept | state cut |")
        print("|---|---|---|---|---|---|---|---|")
        for r in tr:
            print(f"| {r['dataset']} | {LABEL[r['arm']]} | {r['side']} | {100 * float(r['shrunk_share']):.0f}% | {float(r['opts_cut_mean']):.1f} | "
                  f"{float(r['opt_tok_full_mean']):.0f} -> {float(r['opt_tok_kept_mean']):.0f} | {float(r['ins_tok_full_mean']):.0f} -> "
                  f"{float(r['ins_tok_kept_mean']):.0f} | {100 * float(r['state_cut_share']):.0f}% |")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
