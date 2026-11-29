"""Print Markdown tables from results_*.csv for the report (sum scoring = primary; mean = length-normalised)."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ORDER = ["knn20_P100", "knn20_P5", "rand20_P100", "labelmatched_P100", "lm_vs_knn", "top3_wrong", "rand3_wrong",
         "prior_true_all", "prior_shuffled", "prior_true_all_vs_shuffled", "def_what", "defs", "role_expert",
         "N101_abs_bare_vs_names_bare", "N101_abs_gk_vs_abs_bare", "N101_abs_gk_vs_names_gk", "phr_persona", "phr_polite"]


def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def iv(m, lo, hi, scale=100, d=1):
    if pd.isna(m):
        return "n/a"
    return f"{scale * m:+.{d}f} [{scale * lo:+.{d}f}, {scale * hi:+.{d}f}]"


def arms(scoring="sum"):
    df = pd.read_csv(HERE / "results_arms.csv")
    df = df[df.scoring == scoring]
    df["o"] = df.arm.map({a: i for i, a in enumerate(ORDER)}).fillna(99)
    print("| Dataset | Arm | Model | n | Acc c -> t | d acc, pts [90%] | macro-F1 c -> t | d macro-F1 [90%] | d logp [90%] | Jev same items: acc c -> t, d acc, d logp [90%] | Jev full run (file:row) acc c -> t, d logp |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in df.sort_values(["dataset", "o", "model"]).iterrows():
        jev = (f"{pct(r.jev_acc_c)} -> {pct(r.jev_acc_t)}, {iv(r.jev_d_acc, r.jev_d_acc_lo, r.jev_d_acc_hi)}, "
               f"{iv(r.jev_d_logp, r.jev_d_logp_lo, r.jev_d_logp_hi, 1, 3)}") if "jev_acc_c" in r and pd.notna(r.get("jev_acc_c")) else "not cached"
        full = ""
        if isinstance(r.get("jev_full_src"), str):
            if pd.notna(r.get("jev_full_acc_c")):
                full = f"`{r.jev_full_src}`: {pct(r.jev_full_acc_c)} -> {pct(r.jev_full_acc_t)}, {r.jev_full_dlogp:+.3f}"
            else:
                full = f"`{r.jev_full_src}`: {r.get('jev_full_line', '')}"
        print(f"| {r.dataset} | {r.arm} | {r.model} | {int(r.n)} | {pct(r.acc_c)} -> {pct(r.acc_t)} | {iv(r.d_acc, r.d_acc_lo, r.d_acc_hi)} | "
              f"{r.f1_c:.3f} -> {r.f1_t:.3f} | {iv(r.d_f1, r.d_f1_lo, r.d_f1_hi, 1, 3)} | {iv(r.d_logp, r.d_logp_lo, r.d_logp_hi, 1, 3)} | {jev} | {full} |")


def size(arms=("knn20_P100", "top3_wrong"), common=True):
    """Model-size comparison: sum and mean scoring side by side, Jev on the same items. Each cell reports its own n; the
    item sets are the first n dev items of the export, so equal n means identical items."""
    df = pd.read_csv(HERE / "results_arms.csv")
    df = df[df.arm.isin(arms)]
    print("| Dataset | Arm | n | Jev acc c -> t, Δacc | 0.5B sum: acc c -> t, Δacc | 0.5B mean | 1.5B sum | 1.5B mean | Δlogp 0.5B sum / mean | Δlogp 1.5B sum / mean | Jev Δlogp |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (ds, arm), g in df.groupby(["dataset", "arm"], sort=False):
        cell = {}
        for _, r in g.iterrows():
            cell[(r.model, r.scoring)] = r
        def a(key):
            r = cell.get(key)
            return "not run" if r is None else f"{pct(r.acc_c)} -> {pct(r.acc_t)}, {iv(r.d_acc, r.d_acc_lo, r.d_acc_hi)} (n={int(r.n)})"
        def l(m):
            s, mn = cell.get((m, "sum")), cell.get((m, "mean"))
            if s is None:
                return "not run"
            return f"{iv(s.d_logp, s.d_logp_lo, s.d_logp_hi, 1, 3)} / {iv(mn.d_logp, mn.d_logp_lo, mn.d_logp_hi, 1, 3)}"
        ref = cell.get(("q1.5b", "sum"), cell.get(("q0.5b", "sum")))
        jev = f"{pct(ref.jev_acc_c)} -> {pct(ref.jev_acc_t)}, {iv(ref.jev_d_acc, ref.jev_d_acc_lo, ref.jev_d_acc_hi)}" if pd.notna(ref.get("jev_acc_c")) else "not cached"
        jl = iv(ref.jev_d_logp, ref.jev_d_logp_lo, ref.jev_d_logp_hi, 1, 3) if pd.notna(ref.get("jev_d_logp")) else ""
        print(f"| {ds} | {arm} | {int(ref.n)} | {jev} | {a(('q0.5b', 'sum'))} | {a(('q0.5b', 'mean'))} | {a(('q1.5b', 'sum'))} | "
              f"{a(('q1.5b', 'mean'))} | {l('q0.5b')} | {l('q1.5b')} | {jl} |")


def sidebyside(model="q0.5b"):
    """One row per dataset x arm: sum and mean scoring side by side, and Jev on the same items."""
    df = pd.read_csv(HERE / "results_arms.csv")
    df = df[df.model == model]
    df["o"] = df.arm.map({a: i for i, a in enumerate(ORDER)}).fillna(99)
    print(f"| Dataset | Arm | n | {model} sum: acc c -> t; Δacc | Δlogp (sum) | {model} mean: acc c -> t; Δacc | Δlogp (mean) | Jev same items: acc c -> t; Δacc; Δlogp |")
    print("|---|---|---|---|---|---|---|---|")
    for (ds, arm), g in sorted(df.groupby(["dataset", "arm"]), key=lambda kv: (kv[0][0], kv[1].o.iloc[0])):
        s, m = g[g.scoring == "sum"].iloc[0], g[g.scoring == "mean"].iloc[0]
        jev = (f"{pct(s.jev_acc_c)} -> {pct(s.jev_acc_t)}; {iv(s.jev_d_acc, s.jev_d_acc_lo, s.jev_d_acc_hi)}; "
               f"{iv(s.jev_d_logp, s.jev_d_logp_lo, s.jev_d_logp_hi, 1, 3)}") if pd.notna(s.get("jev_acc_c")) else "not cached"
        print(f"| {ds} | {arm} | {int(s.n)} | {pct(s.acc_c)} -> {pct(s.acc_t)}; {iv(s.d_acc, s.d_acc_lo, s.d_acc_hi)} | "
              f"{iv(s.d_logp, s.d_logp_lo, s.d_logp_hi, 1, 3)} | {pct(m.acc_c)} -> {pct(m.acc_t)}; {iv(m.d_acc, m.d_acc_lo, m.d_acc_hi)} | "
              f"{iv(m.d_logp, m.d_logp_lo, m.d_logp_hi, 1, 3)} | {jev} |")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "arms"
    if which == "size":
        size()
    elif which == "side":
        sidebyside(sys.argv[2] if len(sys.argv) > 2 else "q0.5b")
    elif which == "arms":
        arms(sys.argv[2] if len(sys.argv) > 2 else "sum")
    else:
        d = pd.read_csv(HERE / f"results_{which}.csv").round(3)
        print("| " + " | ".join(d.columns) + " |")
        print("|" + "---|" * len(d.columns))
        for _, r in d.iterrows():
            print("| " + " | ".join(str(v) for v in r.values) + " |")
