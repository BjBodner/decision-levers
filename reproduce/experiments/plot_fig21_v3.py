"""Figure 3 (paper v6), corrected copy of analysis_r8c.cmd_fig (the original fig21_r8c_controls.png is kept).

Fixes against the original:
* Panel titles describe the content instead of internal analysis codes; "registered" (which meant the Jev-selected subset)
  is renamed "Jev-selected"; the x-axis of panel (d) names the predictor in words.
* Panel (c) adds the similarity-weighted 20-NN votes (dense and TF-IDF), which the paper's corruption comparison needs
  (audit_v5 M2), and its legend sits above the bars instead of covering the Banking77-20 top-3 bar (-76.2).
* Dataset labels in panel (d) are not truncated ("OpenAI moderatio" in the original).

Reads experiments/results/r8c_n126_cells.csv, r8c_n127_cells.csv, r8c_n128_corruption.csv, r8c_n129_datasets.csv,
r8c_n129_predictors.csv. No API calls. Writes experiments/figures/fig21_r8c_controls_v3.png.
Run from the project root:  python experiments/plot_fig21_v3.py

v3 (paper_v7; audit_v6 L3, raw_v6_R4 I29 / I31), changes from v2 only:
* panel (a) is retitled so it no longer claims every vote was chosen without the scored items (the grey series is
  the in-sample vote);
* panel (b) names the vote-alone series in its title;
* a figure-level note says every panel uses the two-call ensemble accuracy (dagger), not only panel (c);
* panel (c) drops the empty positive y-range and moves its legend below the axes, off the first group label.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "experiments" / "figures" / "fig21_r8c_controls_v3.png"
OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})

LABEL = {"b77_20": "Banking77-20 (Jev-selected)", "b77_20s1": "Banking77-20 (screen items, 200/class)",
         "b77s1": "Banking77 random 20 #1", "b77s2": "Banking77 random 20 #2", "b77s3": "Banking77 random 20 #3",
         "b77s4": "Banking77 random 20 #4", "b77s5": "Banking77 random 20 #5", "b77rand": "Banking77 random 20",
         "b77full": "Banking77, all 77", "clinc": "CLINC150", "tweetfin": "Financial tweets", "ledgar": "LEDGAR",
         "tickq": "Helpdesk", "cfpb": "CFPB", "toxicchat": "ToxicChat", "enron": "Enron spam", "enron05": "Enron 5% spam",
         "enron20": "Enron 20% spam", "w2c": "When2Call", "bfclgate": "BFCL gate", "metatool": "MetaTool",
         "metatool_c": "MetaTool ids", "fomc": "FOMC", "unfairtos": "UNFAIR-ToS", "nvdsev": "NVD severity",
         "fpb50": "PhraseBank", "nlbse": "NLBSE issues", "oaimod_v": "Moderation (violence)", "pubmedqa": "PubMedQA"}
PRED = {"median_words": "median words per text (log scale)", "log2_K": "log2 number of classes", "bare_acc": "bare accuracy",
        "majority_share": "majority-class share", "neardup_share": "near-duplicate share", "top1_sim_mean": "mean top-1 similarity",
        "agree20_mean": "mean neighbour agreement"}


def lab(ds: str) -> str:
    return LABEL.get(ds, ds)


def forest(ax, sub, specs, xlabel, title, margin=False):
    yp = np.arange(len(sub))[::-1]
    for off, (col, nm, lb) in zip((-0.25, 0, 0.25), specs):
        if f"jev_minus_{nm}" not in sub:
            continue
        x = sub[f"jev_minus_{nm}"] * 100
        ax.errorbar(x, yp + off, xerr=[x - sub[f"jev_minus_{nm}_lo"] * 100, sub[f"jev_minus_{nm}_hi"] * 100 - x], fmt="o",
                    color=col, ms=4, lw=0.9, label=lb)
    if margin:
        ax.axvspan(-2, 2, color=OK["green"], alpha=0.12, label="±2-point equivalence margin")
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(yp); ax.set_yticklabels([lab(d) for d in sub.dataset], fontsize=7.5)
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=10); ax.legend(fontsize=7, loc="lower right")


def main() -> None:
    c126 = pd.read_csv(RES / "r8c_n126_cells.csv")
    c127 = pd.read_csv(RES / "r8c_n127_cells.csv")
    c128 = pd.read_csv(RES / "r8c_n128_corruption.csv")
    c129 = pd.read_csv(RES / "r8c_n129_datasets.csv")
    pred = pd.read_csv(RES / "r8c_n129_predictors.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))
    forest(axes[0, 0], c126[c126.retriever == "tfidf"].reset_index(drop=True),
           ((OK["grey"], "vote_insample_best", "vote chosen on the scored items"),
            (OK["orange"], "vote_crossfit", "vote chosen by 5-fold cross-fitting"),
            (OK["blue"], "vote_leave_pool_out", "vote chosen on the labelled pool only")),
           "prompt (Jev + TF-IDF kNN-20) minus retriever-only vote, accuracy points (90% interval)",
           "(a) Prompt minus vote, by how the vote was chosen", margin=True)
    forest(axes[0, 1], c127[c127.retriever == "tfidf"].reset_index(drop=True),
           ((OK["sky"], "vote_alone", "vote alone (cross-fitted)"),
            (OK["verm"], "bare_x_vote", "bare Jev × vote (cross-fitted exponent)"),
            (OK["purple"], "bare_x_vote_x_lr", "bare Jev × vote × dense LR (cross-fitted)")),
           "prompt minus combination with no added prompt tokens, accuracy points (90% interval)",
           "(b) Prompt minus the vote alone and two zero-token combinations")
    # (c) corruption
    ax = axes[1, 0]
    systems = [("Jev gk20 (cache)", OK["orange"], "Jev + kNN-20 (the prompt)"),
               ("vote_shown_set (Jev's exact labels)", OK["grey"], "vote over the shown examples"),
               ("dense_vote5 (own ranks)", OK["green"], "dense 5-NN vote"),
               ("dense_vote20 (own ranks)", OK["sky"], "dense 20-NN vote (similarity-weighted)"),
               ("tfidf_vote20 (own ranks)", OK["purple"], "TF-IDF 20-NN vote (similarity-weighted)"),
               ("dense_LR (item-specific corrupted pool)", OK["blue"], "dense LR refitted on the corrupted pool")]
    conds = [("top1", "top 1"), ("top3", "top 3"), ("rand3", "random 3"), ("confusable_40", "40% confusable")]
    dsl = [("b77_20", "Banking77-20"), ("tweetfin", "Tweets"), ("cfpb", "CFPB")]
    w = 0.13
    xt, xl = [], []
    for gi, (ds, dname) in enumerate(dsl):
        for ci_, (cond, cname) in enumerate(conds):
            x0 = gi * 5 + ci_
            xt.append(x0); xl.append(cname.replace(" ", "\n"))
            for si, (sysn, col, lb) in enumerate(systems):
                r = c128[(c128.dataset == ds) & (c128.condition == cond) & (c128.system == sysn)]
                if len(r):
                    r = r.iloc[0]
                    dv = float(r["drop"]) * 100
                    ax.bar(x0 + (si - 2.5) * w, dv, w, color=col, label=lb if (gi == 0 and ci_ == 0) else None,
                           yerr=[[dv - float(r["drop_lo"]) * 100], [float(r["drop_hi"]) * 100 - dv]], error_kw={"lw": 0.6})
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=7); ax.axhline(0, color="black", lw=0.6)
    ymax = 12.0
    for gi, (_, dname) in enumerate(dsl):
        ax.text(gi * 5 + 1.5, ymax - 4, dname, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("accuracy change under corruption, points")
    ax.set_ylim(-85, ymax)
    ax.legend(fontsize=7, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.10))
    ax.set_title("(c) The same label corruption applied to the prompt, the votes and a classifier", fontsize=10)
    # (d) gain predictors
    ax = axes[1, 1]
    prim = ["b77_20", "b77rand", "b77full", "clinc", "tweetfin", "ledgar", "tickq", "cfpb", "toxicchat", "enron", "w2c",
            "bfclgate", "metatool", "fomc", "unfairtos", "nvdsev", "fpb50", "nlbse", "oaimod_v", "pubmedqa"]
    s = c129[c129.dataset.isin(prim)]
    pp = pred[(pred.set == "primary (20 units)") & (pred.target == "share_errors_removed_Pmax")].copy()
    pc = pp[pp.predictor != "cryptic"]
    best = pc.loc[pc.spearman.abs().idxmax(), "predictor"]
    if best == "median_words":
        ax.set_xscale("log")
    cols = [OK["orange"] if c_ else OK["blue"] for c_ in s.cryptic]
    ax.scatter(s[best], s.share_errors_removed_Pmax * 100, c=cols, s=30)
    for _, r in s.iterrows():
        ax.annotate(lab(r.dataset), (r[best], r.share_errors_removed_Pmax * 100), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
    rho = pp.loc[pp.predictor == best].iloc[0]
    ax.set_xlabel(f"{PRED.get(best, best)}; Spearman {rho.spearman:+.2f} [{rho.lo90:+.2f}, {rho.hi90:+.2f}] over 20 dataset units")
    ax.set_ylabel("share of bare errors removed by kNN-20 at the largest pool, %")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("(d) What predicts the retrieval gain (orange: intent-style option names)", fontsize=10)
    fig.suptitle("Development data only; every panel uses the two-call ensemble accuracy "
                 "(argmax of the paraphrase-averaged probabilities)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT.relative_to(ROOT), "| panel (d) predictor:", best)


if __name__ == "__main__":
    main()
