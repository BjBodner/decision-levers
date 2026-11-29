"""fig9: label-budget sweep on production-style datasets (N69). Jev + global kNN vs bare vs TF-IDF logistic regression."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
BLUE, ORANGE, GREEN, VERM, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7a7a7a"
TITLES = {"tweetfin": "Financial news topic (20 options)", "ledgar": "Contract clause type (25)",
          "tickq": "Helpdesk queue (10, synthetic)", "cfpb": "CFPB complaint product (8, long text)"}


def main() -> None:
    jev = list(csv.DictReader((RES / "prodtransfer_r6_text.csv").open(encoding="utf-8")))
    lr = list(csv.DictReader((RES / "prodtransfer_r6_text_baselines.csv").open(encoding="utf-8")))
    dense = list(csv.DictReader((RES / "baselines_r6.csv").open(encoding="utf-8")))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=False)
    for ax, ds in zip(axes, TITLES):
        rows = {r["tech"]: r for r in jev if r["dataset"] == ds}
        bare = float(rows[f"{ds}_gk20_P100"]["acc_c"]) * 100
        pools = [1, 5, 20, 100]
        gk = [float(rows[f"{ds}_gk20_P{p}"]["acc_t"]) * 100 for p in pools]
        l = [float(r["acc"]) * 100 for r in lr if r["dataset"] == ds]
        rg = float(rows[f"{ds}_rg20_P100"]["acc_t"]) * 100
        w30 = float(rows[f"{ds}_gk20_P100_wr30"]["acc_t"]) * 100
        ax.axhline(bare, color=GREY, ls="--", lw=1, label="bare names")
        ax.plot(pools, gk, "o-", color=BLUE, label="Jev + global kNN (20)")
        ax.plot(pools, l, "s--", color=ORANGE, alpha=0.6, lw=1, label="TF-IDF logistic regression")
        dl = [float(r["acc"]) * 100 for r in dense if r["dataset"] == ds and r["model"] == "lr_dense"
              for _ in [0]]
        ax.plot(pools, dl, "D-", color="#CC79A7", label="dense-embedding logistic regression")
        ax.plot([100], [rg], "^", color=GREEN, label="20 random examples")
        ax.plot([100], [w30], "v", color=VERM, label="kNN, 30% wrong pool labels")
        ax.set_xscale("log"); ax.set_xticks(pools); ax.set_xticklabels(pools)
        ax.set_xlabel("labelled examples per class in the pool"); ax.set_title(TITLES[ds], fontsize=9)
        ax.set_ylim(0, 100 if ds != "tickq" else 60)
    axes[0].set_ylabel("dev accuracy (%), n=400 x 2 paraphrases")
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    out = ROOT / "experiments" / "figures" / "fig9_label_budget.png"
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
