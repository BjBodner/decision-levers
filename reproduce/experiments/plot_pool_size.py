"""Pool-size figure (paper v27, Section 5): accuracy as the labelled pool grows from 5 to 20 to 100 per class, on Run 8's
fresh CLINC150 and LEDGAR items (Jev 1.13), for nearest examples in the prompt and the local alternatives.
Drawn at printed size (5.5 in wide).

    python experiments/plot_pool_size.py

Sources (experiments/results): run8_descriptive.csv (bare-call accuracy per dataset) and run8_secondary.csv ("curve <ds>:"
rows: prompt{P} - bare, lr{P} - prompt{P}, cen{P} - prompt{P}, bxlr{P} - prompt{P}, with 90% class-cluster intervals;
secondary analyses of Run 8). Absolute accuracies are rebuilt as bare + (prompt - bare), and prompt + (method - prompt).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

setup()
RES = ROOT / "experiments" / "results"
BLUE, PURPLE, ORANGE2 = "#0072B2", "#CC79A7", "#E69F00"
desc = {(r["dataset"], r["cond"]): float(r["accuracy"]) for r in csv.DictReader(open(RES / "run8_descriptive.csv", encoding="utf-8")) if r["accuracy"]
        if r["model"] == "jev-1.13"}
sec = {}
for r in csv.DictReader(open(RES / "run8_secondary.csv", encoding="utf-8")):
    t = r["test"]
    if t.startswith("curve "):
        ds, comp = t[6:].split(": ", 1)
        sec[(ds, comp)] = (float(r["estimate"]), float(r["ci90_lo"]), float(r["ci90_hi"]))
P = [5, 20, 100]
NAMES = {"clinc_v": "CLINC150 (150 intents, short requests)", "ledgar": "LEDGAR (25 clause types, long text)"}
rows_out = []
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.35), dpi=300)
for ax, ds in zip(axes, ("clinc_v", "ledgar")):
    bare = 100 * desc[(ds, "bare")]
    pr = [bare + 100 * sec[(ds, f"prompt{p} - bare")][0] for p in P]
    lo = [bare + 100 * sec[(ds, f"prompt{p} - bare")][1] for p in P]
    hi = [min(100.0, bare + 100 * sec[(ds, f"prompt{p} - bare")][2]) for p in P]
    lr = [pr[i] + 100 * sec[(ds, f"lr{p} - prompt{p}")][0] for i, p in enumerate(P)]
    cen = [pr[i] + 100 * sec[(ds, f"cen{p} - prompt{p}")][0] for i, p in enumerate(P)]
    bx = [pr[i] + 100 * sec[(ds, f"bxlr{p} - prompt{p}")][0] for i, p in enumerate(P)]
    ax.axhline(bare, color=GREY, ls="--", lw=0.9)
    ax.text(130 if ds == "clinc_v" else 13, bare - 0.25, "bare call", fontsize=6.8, color=GREY, va="top",
            ha="right" if ds == "clinc_v" else "center")
    ax.errorbar([x * 1.10 for x in P], pr, yerr=[[pr[i] - lo[i] for i in range(3)], [hi[i] - pr[i] for i in range(3)]], fmt="none",
                ecolor=BLUE, elinewidth=0.8, capsize=2, alpha=0.6)
    ax.plot(P, pr, "o-", color=BLUE, lw=1.8, ms=4.5, label="nearest examples in the prompt")
    ax.plot(P, bx, "D-", color=PURPLE, lw=1.2, ms=3.5, label="API call × classifier (no examples sent)")
    ax.plot(P, lr, "s--", color=ORANGE2, lw=1.1, ms=3.5, label="classifier trained on the pool (no API)")
    ax.plot(P, cen, "^:", color="#8a8a8a", lw=1.0, ms=3.5, label="nearest centroid (no API)")
    ax.set_xscale("log")
    ax.set_xlim(4.0, 135)
    ax.minorticks_off()
    ax.set_xticks(P)
    ax.set_xticklabels([str(p) for p in P], fontsize=7.5)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(NAMES[ds], fontsize=8, loc="left")
    ax.set_xlabel("labelled examples per class in the pool", fontsize=7.5)
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.annotate(f"+{pr[-1] - bare:.1f}", (100, pr[-1]), xytext=(11, 0), textcoords="offset points", fontsize=7.5,
                color=BLUE, weight="bold", va="center")
    ax.annotate(f"+{pr[0] - bare:.1f}", (5, pr[0]), xytext=(11, 8), textcoords="offset points", fontsize=7.5,
                color=BLUE, weight="bold", ha="left")
    rows_out.append((ds, bare, pr, lo, hi, lr, cen, bx))
axes[0].set_ylabel("accuracy (%)", fontsize=7.5)
axes[0].set_ylim(84, 100.5)
axes[0].set_yticks([85, 90, 95, 100])
axes[1].set_ylim(80, 98.5)
axes[0].legend(fontsize=6.6, frameon=False, loc="lower right")
axes[0].text(0.0, -0.33, "Run 8, Jev 1.13, fresh items; whiskers: 90% intervals of the gain over the bare call.", transform=axes[0].transAxes,
             fontsize=6.6, color="#555555") if False else None
fig.tight_layout(w_pad=1.2)
out = OUTDIR / "fig_pool_size_v1.png"
fig.savefig(out)
fig.savefig(OUTDIR / "fig_pool_size_v1.pdf")
with open(OUTDIR / "fig_pool_size_v1_values.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "labels_per_class", "bare", "prompt", "prompt_lo90", "prompt_hi90", "local_classifier", "nearest_centroid",
                "bare_x_classifier"])
    for ds, bare, pr, lo, hi, lr, cen, bx in rows_out:
        for i, p in enumerate(P):
            w.writerow([ds, p, round(bare, 2), round(pr[i], 2), round(lo[i], 2), round(hi[i], 2), round(lr[i], 2), round(cen[i], 2),
                        round(bx[i], 2)])
print(out)
