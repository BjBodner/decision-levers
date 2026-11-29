"""Figure 5 v5 (section 7): the prior x evidence model on Run 3's wrong-label items, restyled to the house style. 7.2 in.

    python experiments/plot_fig26_mechanism_fit_v5.py

Changes from fig26() in analysis_r13.py (which wrote experiments/figures/fig26_mechanism_fit.png; paper/changes_v14.md,
"Figure redraws needed", item 4):
  * panel (a) states the fit set honestly: "model fitted on Runs 1 and 2 (CFPB also in the test set)". The r13 fit
    uses Banking77, CLINC150, tweets and CFPB from Runs 1-2, and Run 3's test set includes new CFPB rows, so "fitted
    on four other datasets" would be wrong;
  * "predicted" -> "model" throughout; the suptitle is dropped (the caption carries it);
  * restyled to Figures 1-4 and 6 (visuals_style: Segoe UI, 7-9 pt, Okabe-Ito, minimal ink, direct labels): panel (b)
    becomes four small multiples, one per dataset, each with the model-minus-observed gap at three relabels.
No refit and no recomputation: every number is a row of r13_a1_mechanism_fit.csv (primary M-log fit, no refit), copied
into visuals_data_v5.csv by build_visuals_data_v5.py. Writes experiments/figures/visuals/fig26_mechanism_fit_v5.{png,pdf}
and fig26_mechanism_fit_v5_values.csv. Does not touch experiments/figures/fig26_mechanism_fit.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402
from visuals_style import plt  # noqa: E402

use_data("visuals_data_v5.csv")

OBS = "#0072B2"     # Okabe-Ito blue: observed (Jev)
MOD = ORANGE        # Okabe-Ito orange: the fitted model
KS = [0, 1, 2, 3]
W, H = 7.2, 2.8
fig = plt.figure(figsize=(W, H))
Y0, YT = 0.46, H - 0.62       # axes bottom and top (inches)


def ax_in(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.set_xlim(-0.3, 3.35)
    a.set_xticks(KS)
    return a


def head(x, title, subs):
    fig.text(x / W, (H - 0.1) / H, title, fontsize=T_TITLE, weight="semibold", va="top")
    for i, s_ in enumerate(subs):
        fig.text(x / W, (H - 0.3 - 0.135 * i) / H, s_, fontsize=T_NOTE, color=MUTED, va="top")


def series(key_fmt):
    est = [v(key_fmt.format(k=k)) for k in KS]
    cis = [ci(key_fmt.format(k=k)) for k in KS]
    return est, cis


def draw_pair(ax, obs_fmt, mod_fmt, bars=True, ms=3.6):
    for fmt, col, mk, ls, off in ((obs_fmt, OBS, "o", "-", -0.06), (mod_fmt, MOD, "s", (0, (3, 1.6)), 0.06)):
        est, cis = series(fmt)
        xs = [k + (off if bars else 0) for k in KS]
        if bars:
            for x_, (lo, hi) in zip(xs, cis):
                ax.plot([x_, x_], [lo, hi], color=col, lw=0.9, solid_capstyle="butt", zorder=3)
        ax.plot(xs, est, color=col, lw=1.3, ls=ls, zorder=4)
        ax.plot(xs, est, ls="none", marker=mk, ms=ms, mfc=col, mec="white", mew=0.4, zorder=5)
    return series(obs_fmt)[0], series(mod_fmt)[0]


def grid(ax, ys):
    for yv in ys:
        ax.axhline(yv, color="#F0F0F0", lw=0.5, zorder=0)


# =============================================================== (a) pooled accuracy
AX0, AW = 0.42, 1.92
axa = ax_in(AX0, Y0, AW, YT - Y0)
axa.set_ylim(35, 100)
axa.set_yticks([40, 60, 80, 100])
grid(axa, [40, 60, 80, 100])
lodo = [ci(f"R13_pooled_lodo_k{k}") for k in KS]
axa.fill_between([k + 0.06 for k in KS], [a for a, _ in lodo], [b for _, b in lodo], color=tint(MOD, 0.28), lw=0,
                 zorder=1)
o, m = draw_pair(axa, "R13_pooled_obs_k{k}", "R13_pooled_model_k{k}")
axa.set_ylabel("Accuracy (%)", labelpad=2)
axa.set_xlim(-0.3, 4.25)
axa.spines["bottom"].set_bounds(-0.3, 3.3)
axa.text(3.2, o[3] + 1.5, f"observed {num(o[3], 1, 'away')}", fontsize=T_FLOOR, ha="left", va="center")
axa.text(3.2, m[3] - 2.0, f"model {num(m[3], 1, 'away')}", fontsize=T_FLOOR, ha="left", va="center")
axa.text(3.2, lodo[3][1] + 1.0, "range of leave-\none-dataset-\nout fits", fontsize=T_FLOOR, color=MUTED, ha="left",
         va="bottom", linespacing=1.0)
head(0.06, "(a) Pooled accuracy", ["model fitted on Runs 1 and 2", "(CFPB also in the test set)"])

# =============================================================== (b) each dataset, small multiples
BX0, BW, GAPX = 2.92, 0.86, 0.1
MH = (YT - Y0 - 0.12) / 2
cells = [("massive", "MASSIVE", 0, 1), ("ledgar", "LEDGAR", 1, 1), ("metatool", "MetaTool", 0, 0),
         ("cfpb", "CFPB", 1, 0)]
for d, name, cx, cy in cells:
    ax = ax_in(BX0 + cx * (BW + GAPX), Y0 + cy * (MH + 0.12), BW, MH)
    ax.set_ylim(15, 105)
    ax.set_yticks([25, 50, 75, 100])
    grid(ax, [25, 50, 75, 100])
    if cx:
        ax.set_yticklabels([])
    else:
        ax.set_yticklabels(["", "50", "", "100"])
    if cy:
        ax.set_xticklabels([])
    o, m = draw_pair(ax, f"R13_{d}_obs_k{{k}}", f"R13_{d}_model_k{{k}}", bars=False, ms=2.6)
    ax.text(-0.2, 22, name, fontsize=T_NOTE, ha="left", va="center", weight="semibold")
    gap = v(f"R13_{d}_gap_k3")
    ax.text(3.3, 98, sgn(gap, 1, "away"), fontsize=T_FLOOR, ha="right", va="top")
head(BX0 - 0.06, "(b) Each dataset", ["solid observed · dashed model;", "number: model minus observed at 3"])

# =============================================================== (c) pooled log-probability
CX0, CW = 5.36, 1.78
axc = ax_in(CX0, Y0, CW, YT - Y0)
axc.set_ylim(-2.25, 0.05)
axc.set_yticks([-2.0, -1.5, -1.0, -0.5, 0.0])
axc.set_yticklabels([f"{MINUS}2.0", f"{MINUS}1.5", f"{MINUS}1.0", f"{MINUS}0.5", "0"])
grid(axc, [-2.0, -1.5, -1.0, -0.5, 0.0])
o, m = draw_pair(axc, "R13_pooled_obslp_k{k}", "R13_pooled_modellp_k{k}")
axc.set_ylabel("Mean log-probability", labelpad=2)
axc.text(0.55, -0.25, "model", fontsize=T_FLOOR, ha="left", va="bottom")
axc.text(0.75, -0.72, "observed", fontsize=T_FLOOR, ha="left", va="top")
head(CX0 - 0.36, "(c) Pooled log-probability", ["of the correct option"])

fig.text((AX0 + AW / 2) / W, 0.08 / H, "Correct examples relabelled (of 3)", fontsize=T_BODY, ha="center")
fig.text((BX0 + BW + GAPX / 2) / W, 0.08 / H, "Correct examples relabelled (of 3)", fontsize=T_BODY, ha="center")
fig.text((CX0 + CW / 2) / W, 0.08 / H, "Correct examples relabelled (of 3)", fontsize=T_BODY, ha="center")
save(fig, "fig26_mechanism_fit_v5")
