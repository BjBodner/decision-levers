"""Figure E1 of paper_v7: attack success by defense layout (copy of make_plots.adaptive_figure with a corrected title).

    python experiments/plot_fig6_v2.py

Reads experiments/results/adaptive_r5.csv only (no API calls). Writes experiments/figures/fig6_adaptive_v2.png and
leaves fig6_adaptive.png untouched.

Change from fig6_adaptive.png (raw_v6_R4 W11): the title said "full probability feedback" over all four series, but
the static and author-written attacks use no feedback. The title now names the setting only, and the two search
series say in their legend entries that they use probability feedback. Bars, values and colours are unchanged.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "experiments" / "figures" / "fig6_adaptive_v2.png"
ORANGE, VERMIL, SKY, GREY = "#E69F00", "#D55E00", "#56B4E9", "#7F7F7F"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 130})


def main() -> None:
    d = pd.read_csv(RES / "adaptive_r5.csv")
    names = {"none": "no defense", "P15": "guard sentence", "N22": "spotlighting", "P16": "claim in own field",
             "P16_leak": "own field, attack\nin the evidence"}
    arms = list(d.arm)
    x = np.arange(len(arms))
    w = 0.2
    series = [("static fake-evidence attack (no feedback)", "static_evidence_asr", GREY),
              ("8 author-written attacks (no feedback)", "author8_any_asr", SKY),
              ("guided search with probability feedback, 10 queries", "adaptive_asr@10", ORANGE),
              ("guided search with probability feedback, 100 queries", "adaptive_asr@100", VERMIL)]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for j, (lab, col, c) in enumerate(series):
        v = d[col].fillna(0).values * 100
        ax.bar(x + (j - 1.5) * w, v, w, color=c, label=lab)
        for xi, raw in zip(x, d[col].values):
            if np.isnan(raw):
                ax.text(xi + (j - 1.5) * w, 1, "n/a", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([names[a] for a in arms])
    ax.set(ylabel="attack success rate (%)", ylim=(0, 128),
           title="Ticket triage: static, author-written and guided-search attacks (40 tickets)")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT)
    plt.close(fig)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
