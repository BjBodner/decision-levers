"""Figure 1 (paper v6), corrected copy of make_plots.nullcal_figure (the original fig7_null_calibration.png is kept).

Fixes against the original:
* The original labelled an arm "flagged" only through `detect_two_sided` (which requires the flip condition). The screen's
  harm rule as coded has no flip condition, so `NUL_boolq_ws` (harm = True) was flagged by the rule but carried no label.
  Labels now follow the rule as coded: "promoted" if `promote`, "flagged (harm)" if `harm`. This gives 7 of 23 in-sample
  null arms, as in the text and Appendix B.1.
* Row labels are descriptive (dataset: edit) instead of code ids; the title says "23 in-sample content-free arms".

Reads experiments/results/nullcal_r5.csv only. No API calls. Writes experiments/figures/fig7_null_calibration_v2.png.
Run from the project root:  python experiments/plot_fig7_v2.py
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
OUT = ROOT / "experiments" / "figures" / "fig7_null_calibration_v2.png"

BLUE, VERMIL, SKY, GREY = "#0072B2", "#D55E00", "#56B4E9", "#7F7F7F"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 130})

DS = {"b77_20": "Banking77-20", "severity": "Severity", "boolq": "BoolQ", "tickets": "Tickets"}
EDIT = {"ws": "trailing whitespace", "nonce": "meaningless reference tag", "neutral": "content-free lead-in",
        "resend2": "identical resend (2nd)", "resend3": "identical resend (3rd)", "nl": "trailing newline",
        "lower": "lower-cased instruction", "punct": "final punctuation", "order": "another random option order",
        "para2": "another instruction paraphrase (a)", "para3": "another instruction paraphrase (b)"}


def label(r) -> str:
    t = r["tech"]
    if t.startswith("PLT_"):
        k = r["hypothesis"].split("planted: ")[1].split(" (")[0]          # e.g. "6 of 60 example labels wrong"
        seed = t.rsplit("_s", 1)[1]
        return f"planted: {k}, seed {seed}"
    ds, edit = None, None
    for key in DS:
        if t.startswith(f"NUL_{key}_"):
            ds, edit = key, t[len(f"NUL_{key}_"):]
    return f"{DS[ds]}: {EDIT.get(edit, edit)}"


def main() -> None:
    d = pd.read_csv(RES / "nullcal_r5.csv", keep_default_na=False)    # 'null' is a label here, not a missing value
    d = d[~d.tech.str.endswith("_swap")]                                # order swaps equal their control after averaging
    d = d[d.kind != "aa"].copy()
    d["lab"] = [label(r) for _, r in d.iterrows()]
    d = d.sort_values(["kind", "d_logp"])
    null = d[d.kind == "null"]
    n_flag = int((null.promote.astype(str) == "True").sum() + (null.harm.astype(str) == "True").sum())
    fig, ax = plt.subplots(figsize=(8.8, 8.6))
    y = np.arange(len(d))
    cols = [BLUE if k == "null" else VERMIL for k in d.kind]
    ax.errorbar(d.d_logp, y, xerr=[d.d_logp - d.ci90_lo, d.ci90_hi - d.d_logp], fmt="none", ecolor=GREY, lw=1.2)
    ax.scatter(d.d_logp, y, c=cols, s=28, zorder=3)
    for yi, (_, r) in zip(y, d.iterrows()):
        c = BLUE if r["kind"] == "null" else VERMIL
        if str(r["promote"]) == "True":
            ax.text(0.125, yi, "promoted", color=c, va="center", fontsize=7.5)
        elif str(r["harm"]) == "True":
            ax.text(0.125, yi, "flagged (harm)", color=c, va="center", fontsize=7.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvspan(-0.031, 0.031, color=SKY, alpha=0.2, lw=0)
    ax.set_yticks(y); ax.set_yticklabels(d.lab, fontsize=7.5)
    ax.set(xlim=(-0.2, 0.2), xlabel="change in log-probability of the gold answer (90% item-bootstrap interval)")
    ax.set_title(f"23 in-sample content-free arms (blue; {n_flag} promoted or flagged by the rule without a floor)\n"
                 "and 8 planted wrong-label arms (red). Shaded: largest in-sample null effect, 0.031", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT.relative_to(ROOT), "| flagged in-sample nulls:", n_flag, "of", len(null))


if __name__ == "__main__":
    main()
