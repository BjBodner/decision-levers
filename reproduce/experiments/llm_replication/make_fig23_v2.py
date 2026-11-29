"""Figure 5 (paper v6), corrected copy of make_fig23.py (the original fig23_llm_replication_dacc.png is kept).

Fixes against the original:
* Only complete arms are drawn: Qwen2.5-0.5B with n >= 100 on Banking77-20 and tweets. The partial CFPB arms (n < 40) and
  the partial Qwen2.5-1.5B arms (n of about 20) are left out, so no small-n row appears without being stated.
* The x-axis label is short and the figure is saved with bbox_inches="tight", so it is not clipped.
* Jev's series is computed on the identical requests and items (from results_arms.csv, `jev_*` columns).

Reads results_arms.csv (regenerate with analyse.py first). Writes experiments/figures/fig23_llm_replication_dacc_v2.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[0] / "figures" / "fig23_llm_replication_dacc_v2.png"
LABEL = {"knn20_P100": "kNN-20 at 100/class vs bare", "knn20_P5": "kNN-20 at 5/class vs bare",
         "labelmatched_P100": "label-matched random examples vs bare", "lm_vs_knn": "retrieved vs label-matched examples",
         "top3_wrong": "top-3 shown labels wrong vs clean kNN-20", "rand3_wrong": "random-3 shown labels wrong vs clean kNN-20",
         "prior_true_all_vs_shuffled": "true vs shuffled class shares", "prior_true_all": "true class shares vs bare",
         "N101_abs_bare_vs_names_bare": "neutral ids vs names, bare", "N101_abs_gk_vs_abs_bare": "neutral ids + kNN-20 vs neutral ids",
         "def_what": "one-line definitions vs bare", "phr_persona": "persona prefix vs bare"}
DS = [("b77_20", "Banking77-20 (development items)"), ("tweetfin", "Financial tweets (development items)")]
SERIES = [("jev", None, "Jev 1.13 (same requests)", "#0072B2", "o", True),
          ("q0.5b", "sum", "Qwen2.5-0.5B, summed log-prob (pre-specified)", "#E69F00", "s", True),
          ("q0.5b", "mean", "Qwen2.5-0.5B, length-normalised", "#E69F00", "s", False)]


def main():
    df = pd.read_csv(HERE / "results_arms.csv")
    df = df[(df.model == "q0.5b") & (df.n >= 100) & df.arm.isin(LABEL)]
    panels = [(ds, t) for ds, t in DS if (df.dataset == ds).any()]
    rows_per = [df[df.dataset == ds].arm.nunique() for ds, _ in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 1.4 + 0.5 * sum(rows_per) + 0.6 * len(panels)), squeeze=False,
                             gridspec_kw={"height_ratios": rows_per})
    for ax, (ds, ttl) in zip(axes[:, 0], panels):
        d = df[df.dataset == ds]
        arms = [a for a in LABEL if a in set(d.arm)]
        labels = []
        for y, arm in enumerate(arms[::-1]):
            g = d[d.arm == arm]
            ref = g[g.scoring == "sum"].iloc[0]
            labels.append(f"{LABEL[arm]} (n = {int(ref.n)})")
            for k, (model, sc, name, col, mk, filled) in enumerate(SERIES):
                off = 0.22 - 0.22 * k
                if model == "jev":
                    if pd.isna(ref.get("jev_d_acc")):
                        continue
                    m, lo, hi = ref.jev_d_acc, ref.jev_d_acc_lo, ref.jev_d_acc_hi
                else:
                    r = g[g.scoring == sc].iloc[0]
                    m, lo, hi = r.d_acc, r.d_acc_lo, r.d_acc_hi
                ax.errorbar(100 * m, y + off, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt=mk, color=col, ms=5, capsize=2,
                            mfc=col if filled else "white", label=name)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.axvline(0, color="0.4", lw=0.8)
        ax.set_title(ttl, loc="left", fontsize=10)
        ax.grid(axis="x", color="0.9")
    axes[-1, 0].set_xlabel("change in accuracy, points (90% item-bootstrap interval)")
    h, l = [], []
    for ax in axes[:, 0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
