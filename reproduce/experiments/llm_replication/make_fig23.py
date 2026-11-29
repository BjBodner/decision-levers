"""Figure 23: change in accuracy per arm. Jev 1.13 (cached responses) vs open-weight Qwen2.5-0.5B / 1.5B-Instruct scored by
option log-probabilities, both with sum and length-normalised (mean) scoring, on identical requests and items. The bars
are 90% item-bootstrap intervals. Only arms that were scored are drawn, and n is given per arm. Okabe-Ito colours.

Writes experiments/figures/fig23_llm_replication_dacc.png (all scored arms) and
experiments/figures/fig23_llm_size_headline.png (headline arms by model size).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[0] / "figures"
LABEL = {"knn20_P100": "kNN-20, P=100 (vs bare)", "knn20_P5": "kNN-20, P=5 (vs bare)", "rand20_P100": "20 random examples",
         "labelmatched_P100": "label-matched random", "lm_vs_knn": "retrieved vs label-matched",
         "top3_wrong": "top-3 labels wrong (vs clean kNN)",
         "rand3_wrong": "random-3 labels wrong (vs clean kNN)", "prior_true_all": "true priors (vs bare)",
         "prior_shuffled": "shuffled priors (vs bare)", "prior_true_all_vs_shuffled": "true vs shuffled priors",
         "def_what": "one-line definitions", "defs": "option definitions", "role_expert": "role line",
         "N101_abs_bare_vs_names_bare": "abstract ids, bare (vs names)",
         "N101_abs_gk_vs_abs_bare": "abstract ids + kNN (vs ids)", "phr_persona": "persona prefix", "phr_polite": "politeness prefix"}
DS = [("b77_20", "Banking77-20"), ("tweetfin", "Financial tweets"), ("cfpb", "CFPB"), ("metatool_c", "MetaTool, cryptic ids"),
      ("metatool", "MetaTool, readable names")]
SERIES = [("jev", None, "Jev 1.13", "#0072B2", "o", True),
          ("q0.5b", "sum", "Qwen2.5-0.5B, sum", "#E69F00", "s", True),
          ("q0.5b", "mean", "Qwen2.5-0.5B, mean", "#E69F00", "s", False),
          ("q1.5b", "sum", "Qwen2.5-1.5B, sum", "#D55E00", "^", True),
          ("q1.5b", "mean", "Qwen2.5-1.5B, mean", "#D55E00", "^", False)]


def draw(df, arms_filter, out, title):
    df = df[df.arm.isin(arms_filter)]
    panels = [(ds, t) for ds, t in DS if (df.dataset == ds).any()]
    rows_per = [df[df.dataset == ds].arm.nunique() for ds, _ in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 1.2 + 0.62 * sum(rows_per) + 0.5 * len(panels)), squeeze=False,
                             gridspec_kw={"height_ratios": rows_per})
    for ax, (ds, ttl) in zip(axes[:, 0], panels):
        d = df[df.dataset == ds]
        arms = [a for a in LABEL if a in set(d.arm)]
        labels = []
        for y, arm in enumerate(arms[::-1]):
            g = d[d.arm == arm]
            ref = g[(g.model == "q0.5b") & (g.scoring == "sum")]
            ref = ref.iloc[0] if not ref.empty else g.iloc[0]
            labels.append(f"{LABEL[arm]}, n={int(ref.n)}")
            for k, (model, sc, name, col, mk, filled) in enumerate(SERIES):
                off = 0.3 - 0.15 * k
                if model == "jev":
                    if pd.isna(ref.get("jev_d_acc")):
                        continue
                    m, lo, hi = ref.jev_d_acc, ref.jev_d_acc_lo, ref.jev_d_acc_hi
                else:
                    r = g[(g.model == model) & (g.scoring == sc)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    m, lo, hi = r.d_acc, r.d_acc_lo, r.d_acc_hi
                ax.errorbar(100 * m, y + off, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt=mk, color=col, ms=5, capsize=2,
                            mfc=col if filled else "white", label=name)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.axvline(0, color="0.4", lw=0.8)
        ax.set_title(ttl, loc="left", fontsize=10)
        ax.grid(axis="x", color="0.9")
    axes[-1, 0].set_xlabel("change in accuracy, points (treatment minus control; 90% item-bootstrap intervals)")
    h, l = [], []
    for ax in axes[:, 0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    order = [s[2] for s in SERIES]
    hl = sorted(zip(h, l), key=lambda x: order.index(x[1]))
    h, l = [x[0] for x in hl], [x[1] for x in hl]
    fig.legend(h, l, loc="lower center", ncol=min(5, len(l)), frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)


def main():
    df = pd.read_csv(HERE / "results_arms.csv")
    draw(df, set(LABEL), FIG / "fig23_llm_replication_dacc.png",
         "Identical requests and dev items: Jev 1.13 vs open-weight Qwen2.5 scored by option log-probabilities")
    draw(df, {"knn20_P100", "top3_wrong"}, FIG / "fig23_llm_size_headline.png",
         "Retrieval gain and top-3 harm by model size (sum and length-normalised scoring)")


if __name__ == "__main__":
    main()
