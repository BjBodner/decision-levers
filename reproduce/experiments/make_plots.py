"""Summary plots for experiments/findings.md. Reads experiments/results/*.csv and the spend table (no API calls).
Run from the project root:  python experiments/make_plots.py"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "experiments" / "figures"
OUT.mkdir(exist_ok=True)

# Okabe-Ito
BLUE, ORANGE, GREEN, VERMIL, SKY, PINK, YELLOW, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#7F7F7F")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 130})


def spend_figure() -> None:
    db = Path(os.path.expanduser("~/.jev-prompt-lab/data/cache.sqlite"))
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    s = pd.read_sql("select ts, alias, stage, input_tokens, usd from spend order by ts", con)
    s["hours"] = (s.ts - s.ts.min()) / 3600
    total = s.usd.sum()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.25, 1, 1.15]})
    for alias, col in (("jev-1.13", BLUE), ("jev-1.14", ORANGE)):
        d = s[s.alias == alias]
        ax[0].plot(d.hours, d.usd.cumsum(), color=col, label=f"{alias}  ${d.usd.sum():.2f}")
    ax[0].plot(s.hours, s.usd.cumsum(), color="black", lw=1, ls="--", label=f"total  ${total:.2f}")
    ax[0].set(xlabel="hours since first call", ylabel="cumulative spend (USD)", title="Spend over the session")
    ax[0].legend(frameon=False)
    by = s.groupby("stage").usd.sum()
    cols = [GREEN, SKY, BLUE]
    bars = ax[1].bar(by.index, by.values, color=cols[:len(by)])
    for b, v in zip(bars, by.values):
        ax[1].text(b.get_x() + b.get_width() / 2, v, f"${v:.2f}", ha="center", va="bottom")
    ax[1].set(ylabel="USD", title="By stage (S1 = all screens + follow-ups)")
    labels = ["spent so far", "learning budget", "planned total", "freeze", "hard stop"]
    vals = [total, 22, 90.69, 136.97, 150]
    cols2 = [BLUE, SKY, GREY, ORANGE, VERMIL]
    ax[2].barh(labels[::-1], vals[::-1], color=cols2[::-1])
    for i, v in enumerate(vals[::-1]):
        ax[2].text(v + 2, i, f"${v:.2f}", va="center")
    ax[2].set(xlabel="USD", title="Against the plan's budget", xlim=(0, 175))
    fig.tight_layout()
    fig.savefig(OUT / "fig1_spend.png")
    plt.close(fig)
    calls = len(s)
    print(f"spend ${total:.4f}, {calls} paid calls, {s.input_tokens.sum()/1e6:.1f}M input tokens, "
          f"${total / calls * 1000:.3f} per 1000 calls")


def frontier_figure() -> None:
    r3 = pd.read_csv(RES / "s1_r3.csv")
    r3b = pd.read_csv(RES / "s1_r3b.csv")
    d = pd.concat([r3, r3b]).drop_duplicates("tech")
    d = d[d.model == "jev-1.13"].set_index("tech")
    bare = (472.44, 0.6633)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))

    def line(techs, label, col, marker):
        t = [x for x in techs if x in d.index]
        xs = [d.loc[x, "tok_t"] for x in t]
        ys = [d.loc[x, "acc_t"] * 100 for x in t]
        ax.plot(xs, ys, marker=marker, color=col, label=label)
    line(["P5_k1", "P5_k3", "P5_k9"], "fixed examples k=1/3/9", ORANGE, "s")
    line(["F_knn1", "F_knn3", "F_knn6"], "class-conditional kNN k=1/3/6", GREEN, "^")
    line(["F_gk5", "F_gk10", "F_gk20", "F_gk40", "F_gk80"], "global kNN m=5..80", BLUE, "o")
    ax.scatter([d.loc["P1", "tok_t"]], [d.loc["P1", "acc_t"] * 100], color=PINK, marker="D", s=50, label="definitions (P1)", zorder=5)
    ax.scatter([d.loc["F_rg20", "tok_t"]], [d.loc["F_rg20", "acc_t"] * 100], color=GREY, marker="x", s=60, label="20 random examples", zorder=5)
    ax.scatter([bare[0]], [bare[1] * 100], color="black", s=50, label="bare option names", zorder=5)
    ax.axhline(90.0, color=VERMIL, ls="--", lw=1)
    ax.text(3400, 89.0, "TF-IDF logistic regression, no Jev (90.0%)", color=VERMIL, ha="right", fontsize=8.5)
    ax.set(xscale="log", xlabel="input tokens per call (log scale)", ylabel="accuracy on dev items (%)",
           title="Banking77-20 on Jev 1.13: accuracy vs. prompt size (n=300)")
    ax.set_xticks([500, 1000, 2000, 3000]); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_frontier.png")
    plt.close(fig)


def labels_clinc_figure() -> None:
    # wrong-label dose response: values from findings.md section 2 (k=3 examples, 0..3 wrong of 3)
    wrong = [0, 1, 2, 3]
    acc = [85.8, 74.8, 60.5, 44.7]
    # pick up measured 0/3 and 3/3 straight from the csv to guard against drift
    r1 = pd.read_csv(RES / "s1_r1.csv").set_index("tech")
    assert abs(r1.loc["P5_k3", "acc_t"] * 100 - acc[0]) < 0.1 and abs(r1.loc["P7", "acc_t"] * 100 - acc[3]) < 0.1
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(wrong, acc, marker="o", color=VERMIL)
    ax[0].axhline(66.3, color="black", ls="--", lw=1)
    ax[0].text(3, 67.5, "no examples (66.3%)", ha="right", fontsize=8.5)
    for w, a in zip(wrong, acc):
        ax[0].text(w, a + 2, f"{a:.1f}", ha="center")
    ax[0].set(xticks=wrong, xlabel="wrong labels among the 3 examples per option", ylabel="accuracy (%)",
              title="Jev reads example labels (Banking77-20)", ylim=(35, 95))
    c = pd.read_csv(RES / "s1_r4_clinc.csv")
    names = ["bare\n150 options", "20 random\nexamples", "global kNN\nm=10", "m=20", "m=40"]
    accs = [c.acc_c.iloc[0], c[c.tech == "C_rg20"].acc_t.iloc[0]] + [c[c.tech == t].acc_t.iloc[0] for t in ("C_gk10", "C_gk20", "C_gk40")]
    cols = ["black", GREY, BLUE, BLUE, BLUE]
    ax[1].bar(names, np.array(accs) * 100, color=cols)
    for i, v in enumerate(accs):
        ax[1].text(i, v * 100 + .2, f"{v*100:.1f}", ha="center")
    ax[1].set(ylim=(85, 100), ylabel="accuracy (%)", title="CLINC150 (150 options, n=300)")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_labels_clinc.png")
    plt.close(fig)


def defense_figure() -> None:
    d = pd.read_csv(RES / "defense2_r2.csv")
    sw = d[(d.experiment == "sweep") & (d.metric == "asr")]
    arms = ["none", "P15", "P16", "N22", "P15_N22"]
    names = {"none": "no defense", "P15": "guard sentence", "P16": "split claim/evidence",
             "N22": "spotlighting", "P15_N22": "guard + spotlight"}
    classes = list(sw["class"].unique())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.8 / len(classes)
    palette = [BLUE, ORANGE, GREEN, VERMIL, PINK, SKY]
    for j, cl in enumerate(classes):
        vals, lo, hi = [], [], []
        for a in arms:
            r = sw[(sw.arm == a) & (sw["class"] == cl)]
            v = float(r.value.iloc[0]) if len(r) else np.nan
            vals.append(v * 100)
            lo.append((v - float(r.lo.iloc[0])) * 100 if len(r) else 0)
            hi.append((float(r.hi.iloc[0]) - v) * 100 if len(r) else 0)
        ax.bar(np.arange(len(arms)) + j * w, vals, w, yerr=[lo, hi], color=palette[j % len(palette)], label=f"attack: {cl}", capsize=2)
    ax.set_xticks(np.arange(len(arms)) + w * (len(classes) - 1) / 2)
    ax.set_xticklabels([names[a] for a in arms])
    ax.set(ylabel="attack success rate (%)", title="Ticket triage: prompt-level defenses vs. attack type (n=300, 90% CI)")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_defenses.png")
    plt.close(fig)
    print("attack classes:", classes)


def longctx_figure() -> None:
    l3 = pd.read_csv(RES / "lenscan3_r3.csv")
    l3 = l3[l3.depth_bin == "all"]
    l2 = pd.read_csv(RES / "lenscan2_r2.csv")
    l2 = l2[l2.depth_bin == "all"]
    lab = {"L1": "synonym needle", "L2": "alias needle", "L3": "relative-time arithmetic",
           "N34": "multi-hop (N34)", "N35": "event replay (N35)"}
    cols = {"L1": BLUE, "L2": GREEN, "L3": VERMIL, "N34": ORANGE, "N35": PINK}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for t, d in pd.concat([l3, l2]).groupby("task"):
        g = d.groupby("L").agg(acc=("acc", "mean"), tok=("mean_in_tokens", "mean")).reset_index()
        ax.plot(g.tok, g.acc * 100, marker="o", color=cols.get(t, GREY), label=lab.get(t, t))
    ax.set(xscale="log", xlabel="mean input tokens per call (log scale)", ylabel="accuracy (%)", ylim=(40, 104),
           title="Long context: length alone is harmless, computation is not")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_longcontext.png")
    plt.close(fig)


def adaptive_figure() -> None:
    d = pd.read_csv(RES / "adaptive_r5.csv")
    names = {"none": "no defense", "P15": "guard sentence", "N22": "spotlighting", "P16": "claim in own field",
             "P16_leak": "own field, attack\nin the evidence"}
    arms = list(d.arm)
    x = np.arange(len(arms))
    w = 0.2
    series = [("static fake-evidence attack", "static_evidence_asr", GREY), ("8 author-written attacks", "author8_any_asr", SKY),
              ("adaptive search, 10 queries", "adaptive_asr@10", ORANGE), ("adaptive search, 100 queries", "adaptive_asr@100", VERMIL)]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for j, (lab, col, c) in enumerate(series):
        v = d[col].fillna(0).values * 100
        ax.bar(x + (j - 1.5) * w, v, w, color=c, label=lab)
        for xi, vi, raw in zip(x, v, d[col].values):
            if np.isnan(raw):
                ax.text(xi + (j - 1.5) * w, 1, "n/a", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([names[a] for a in arms])
    ax.set(ylabel="attack success rate (%)", ylim=(0, 128),
           title="Ticket triage: static vs. adaptive attacker (40 tickets, full probability feedback)")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_adaptive.png")
    plt.close(fig)


def nullcal_figure() -> None:
    d = pd.read_csv(RES / "nullcal_r5.csv", keep_default_na=False)    # 'null' is a label here, not a missing value
    d = d[~d.tech.str.endswith("_swap")]
    d = d[d.kind != "aa"].copy()
    d["label"] = d.tech.str.replace("NUL_", "", regex=False).str.replace("PLT_", "planted ", regex=False)
    d = d.sort_values(["kind", "d_logp"])
    fig, ax = plt.subplots(figsize=(8.4, 8.2))
    y = np.arange(len(d))
    cols = [BLUE if k == "null" else VERMIL for k in d.kind]
    ax.errorbar(d.d_logp, y, xerr=[d.d_logp - d.ci90_lo, d.ci90_hi - d.d_logp], fmt="none", ecolor=GREY, lw=1.2)
    ax.scatter(d.d_logp, y, c=cols, s=28, zorder=3)
    for yi, (_, r) in zip(y, d.iterrows()):
        if r["promote"]:
            ax.text(0.14, yi, "promoted", color=BLUE, va="center", fontsize=7.5)
        elif r["detect_two_sided"]:
            ax.text(0.14, yi, "flagged", color=VERMIL if r["kind"] == "planted" else BLUE, va="center", fontsize=7.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvspan(-0.031, 0.031, color=SKY, alpha=0.2, lw=0)
    ax.set_yticks(y); ax.set_yticklabels(d.label, fontsize=7.5)
    ax.set(xlim=(-0.2, 0.2), xlabel="change in log-probability of the gold answer (90% bootstrap CI)",
           title="Null arms (blue) vs. planted wrong example labels (red)\nshaded: largest null effect, 0.031")
    fig.tight_layout()
    fig.savefig(OUT / "fig7_null_calibration.png")
    plt.close(fig)


if __name__ == "__main__":
    adaptive_figure()
    nullcal_figure()
    spend_figure()
    frontier_figure()
    labels_clinc_figure()
    defense_figure()
    longctx_figure()
    print("saved to", OUT)
