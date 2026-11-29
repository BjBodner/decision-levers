"""Figure 5 of paper_v7: supervised peers against labelled examples per class (development data only).

    python experiments/plot_fig22_v2.py

Rebuilt from the CSVs that `analysis_r9_baselines.py report` already wrote, instead of re-running `report`, because
`report` rewrites every r9_baselines_*.csv the paper cites. Reads only:
  * experiments/results/r9_baselines_crossover.csv  Jev + kNN-20 accuracy per pool size (TF-IDF and dense arms; the
                                                    same item set as the original figure) and the seed-0 envelope
                                                    of the strongest baseline per pool size;
  * experiments/results/r9_baselines_summary.csv    baseline accuracy over pool draws (mean and SD);
  * experiments/results/r9_baselines_metrics.csv    bare Jev accuracy.
No API calls, no cache access. Writes experiments/figures/fig22_supervised_peers_v2.png; fig22_supervised_peers.png is
left untouched.

Changes from fig22_supervised_peers.png (audit_v6 L21, raw_v6_R4 W11 / I32):
  * the internal legend name "round-6 LR (C=10, uncorrected)" becomes "untuned logistic regression (C = 10, no prior
    correction)";
  * the Banking77-20 panel is titled "Jev-selected", not "registered";
  * accuracy is in percent, as in the text;
  * the legend says that the bars on the strongest-baseline points are +/-1 SD over three pool draws.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "experiments" / "figures" / "fig22_supervised_peers_v2.png"
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7f7f7f"}

# dataset order and labels as in analysis_r9_baselines.py (ALL_DS, LABEL), with "registered" -> "Jev-selected"
ALL_DS = ["b77_20", "b77full", "b77s1", "clinc", "tweetfin", "ledgar", "cfpb", "tickq", "toxicchat", "enron05",
          "tweetfin_nd", "ledgar_nd", "cfpb_nd", "tickq_nd", "toxicchat_nd", "metatool", "unfairtos", "nvdsev", "fpb50",
          "nlbse", "metatool_c"]
LABEL = {"b77_20": "Banking77-20 (Jev-selected)", "b77full": "Banking77 all 77", "b77s1": "Banking77 random-20 #1",
         "clinc": "CLINC150", "tweetfin": "Tweets (finance topics)", "ledgar": "LEDGAR", "cfpb": "CFPB",
         "tickq": "Helpdesk queues", "toxicchat": "ToxicChat", "enron05": "Enron 5% spam", "tweetfin_nd": "Tweets (de-dup)",
         "ledgar_nd": "LEDGAR (de-dup)", "cfpb_nd": "CFPB (de-dup)", "tickq_nd": "Helpdesk (de-dup)",
         "toxicchat_nd": "ToxicChat (de-dup)", "metatool": "MetaTool (readable)", "metatool_c": "MetaTool (cryptic ids)",
         "unfairtos": "UNFAIR-ToS", "nvdsev": "NVD severity", "fpb50": "PhraseBank 50Agree", "nlbse": "NLBSE issues"}
EXCLUDE_STRONGEST = {"lr_bge_c10"}
UNTUNED = "lr_bge_c10"


def main_plist(ds: str) -> tuple:
    return (1, 5, 20, 80) if ds == "clinc" else (1, 5, 20, 100)


def read(name: str) -> list[dict]:
    with open(RES / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x: str):
    return float(x) if x not in ("", None) else None


def main() -> None:
    cross = read("r9_baselines_crossover.csv")
    summ = read("r9_baselines_summary.csv")
    metr = read("r9_baselines_metrics.csv")

    jev, env = {}, {}
    for r in cross:
        retr = "tfidf" if r["jev_arm"] == "gk20_tfidf" else "dense"
        Ps = [int(p) for p in r["jev_P"].split(",")]
        accs = [float(a) for a in r["jev_acc"].split(",")]
        jev[(r["dataset"], retr)] = dict(zip(Ps, accs))
        if r["baseline"] == "envelope" and retr == "tfidf":
            pts = {}
            for part in r["curve"].split("; "):
                P, rest = part.split(":")
                pts[int(P)] = float(rest.split("(")[0])
            env[r["dataset"]] = pts
    bare = {r["dataset"]: float(r["acc"]) for r in metr if r["system"] == "jev_bare"}
    S = defaultdict(dict)
    for r in summ:
        S[(r["dataset"], r["system"])][int(r["P"])] = r

    dss = [d for d in ALL_DS if (d, "tfidf") in jev]
    nc = 5
    nr = math.ceil(len(dss) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.1 * nc, 2.55 * nr), squeeze=False)
    for ax, ds in zip(axes.ravel(), dss):
        if ds in bare:
            ax.axhline(100 * bare[ds], color=OKABE["grey"], ls=":", lw=1.2, label="Jev bare (no examples)")
        J = jev[(ds, "tfidf")]
        Pl = sorted(J)
        ax.plot(Pl, [100 * J[p] for p in Pl], "o-", color=OKABE["black"], lw=1.8, ms=4, label="Jev + kNN-20 (TF-IDF)")
        if (ds, "dense") in jev:
            Jd = jev[(ds, "dense")]
            Pd = sorted(Jd)
            ax.plot(Pd, [100 * Jd[p] for p in Pd], "s--", color=OKABE["blue"], lw=1.2, ms=3.5, label="Jev + kNN-20 (dense)")
        if ds in env:
            gp = sorted(env[ds])
            ax.plot(gp, [100 * env[ds][p] for p in gp], "-", color=OKABE["orange"], lw=1.0, alpha=0.7,
                    label="best baseline on Jev's pool (one draw)")
        pts = []
        for P in main_plist(ds):
            cand = [(float(S[k][P]["acc_mean"]), fnum(S[k][P]["acc_sd"]) or 0.0) for k in S
                    if k[0] == ds and P in S[k] and int(S[k][P]["n_seeds"]) == 3 and k[1] not in EXCLUDE_STRONGEST]
            if cand:
                pts.append((P,) + max(cand))
        if pts:
            ax.errorbar([p[0] for p in pts], [100 * p[1] for p in pts], yerr=[100 * p[2] for p in pts], fmt="D",
                        color=OKABE["verm"], ms=4, capsize=2, lw=1.0,
                        label="strongest baseline over three pool draws (mean; bars ±1 SD over draws)")
        if (ds, UNTUNED) in S:
            q = sorted(P for P in S[(ds, UNTUNED)] if P <= 100)
            ax.plot(q, [100 * float(S[(ds, UNTUNED)][P]["acc_mean"]) for P in q], "-", color=OKABE["sky"], lw=1.0,
                    label="untuned logistic regression (C = 10, no prior correction)")
        ax.set_xscale("log")
        ax.set_title(LABEL.get(ds, ds), fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(dss):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.supylabel("accuracy on the development items, %", fontsize=9)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.text(0.5, 0.068, "labelled examples per class (log scale)", ha="center", fontsize=9)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160)
    plt.close(fig)
    print("wrote", OUT.relative_to(ROOT), "| panels:", len(dss))


if __name__ == "__main__":
    main()
