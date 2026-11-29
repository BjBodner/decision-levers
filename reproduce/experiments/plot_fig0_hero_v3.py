"""Figure 1 (hero) v3: v2 plus Run 3 (pre-registered, publicly deposited), 7.2 x 4.4 in.

    python experiments/plot_fig0_hero_v3.py

Changes from plot_fig0_hero_v2.py (coordinator round 3; reviews v7 R4 W1, items 15, 16, 18):
  * panel (a) gains the Run 3 confirmatory rows, drawn as squares: H1 persona and politeness (pooled over 4 datasets,
    class clusters), H3(b) ids + definitions vs names + definitions (pooled over 3 datasets), and H2 shown as its k = 3
    point (all three correct examples relabelled: cumulative -38.2; the confirmed slope is -12.3 per example);
  * the phrasing band is headed "Within +-2 points: wording" (the definition of "nothing" in the text);
  * render review v3: Run 3 is NOT plotted in panel (b) (CFPB alone was selective); it is in the caption. The k = 3 row is
    hollow and labelled descriptive; one rounding rule (half-even) for the whole panel; "(non-inferior)" on H3(b).
Reads experiments/results/visuals_data_v3.csv. Writes experiments/figures/visuals/fig0_hero_v3.{png,pdf} and
fig0_hero_v3_values.csv. Does not touch the v2 files.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402
from visuals_style import plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402,F401

use_data("visuals_data_v3.csv")

W, H = 7.2, 4.4
fig = plt.figure(figsize=(W, H))


def ax_in(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


# =============================================================== panel (a)
rows = []  # (label, key, band, marker) ; key None = header
rows.append(("Within ±2 points: wording", None, "grey", None))
for lever, lab in (("persona", "Persona"), ("caps", "Capitals"), ("polite", "Politeness")):
    rows.append((f"{lab} · tweets", f"T6:GATE_tweetfin_{lever}", "grey", "o"))
for lever, lab in (("persona", "Persona"), ("caps", "Capitals"), ("polite", "Politeness")):
    rows.append((f"{lab} · CFPB", f"T6:GATE_cfpb_{lever}", "grey", "o"))
rows.append(("7 extra questions, asked after ours", "T8:GATE_tweetfin_fan_k8", "grey", "o"))  # probe first
rows.append(("7 extra questions, asked before ours", "T8:GATE_tweetfin_fan_k8_last", "grey", "o"))  # probe last
rows.append(("Persona · 4 datasets", "R3_H1_persona", "grey", "s"))
rows.append(("Politeness · 4 datasets", "R3_H1_polite", "grey", "s"))
rows.append(("Information added", None, "green", None))
rows.append(("Retrieved examples · Banking77", "T1a", "green", "o"))
rows.append(("Retrieved examples · CLINC150", "T1b", "green", "o"))
rows.append(("Retrieved examples · tweets", "T1c", "green", "o"))
rows.append(("Examples, 5 per class · tweets", "G4a:vs_bare5:tweetfin", "green", "D"))
rows.append(("Examples, 5 per class · CFPB", "G4b:vs_bare5:cfpb", "green", "D"))
rows.append(("True class shares · tweets + CFPB", "G2", "green", "D"))
rows.append(("Definitions · readable tool names", "T7a", "green", "o"))
rows.append(("Ids vs names, defined (non-inferior)", "R3_H3b", "green", "s"))
rows.append(("Definitions · cryptic tool ids", "hero_cryptic_ids_defs", "green", ">"))
rows.append(("Wrong information", None, "verm", None))
rows.append(("3 wrong example labels · Banking77", "T4a", "verm", "o"))
rows.append(("3 wrong example labels · tweets", "T4b", "verm", "o"))
rows.append(("Shuffled class shares · tweets", "hero_shuffled_tweets", "verm", "o"))
rows.append(("Shuffled class shares · CFPB", "hero_shuffled_CFPB", "verm", "o"))
rows.append(("All 3 correct relabelled (descriptive)", "R3_H2_step_0->3", "verm", "s-hollow"))

COL = {"grey": GREY, "green": GREEN, "verm": VERM}
XMIN, XMAX = -44, 20
# geometry (inches)
A_X0, A_W = 2.1, 1.6          # plot area of panel (a)
A_Y0, A_H = 0.8, 3.3
NUM_X = A_X0 + A_W + 0.06       # number column (left edge)
axa = ax_in(A_X0, A_Y0, A_W, A_H)
n = len(rows)
ys = list(range(n, 0, -1))
axa.set_ylim(0.4, n + 0.6)
axa.set_xlim(XMIN, XMAX)
axa.axvspan(-2, 2, color="#E4E4E4", lw=0, zorder=0)
axa.axvline(0, color=MUTED, lw=0.6, zorder=1)
for xv in (-40, -30, -20, -10, 10, 20):
    axa.axvline(xv, color="#F0F0F0", lw=0.5, zorder=0)
axa.set_yticks([])
axa.spines["left"].set_visible(False)
axa.set_xticks([-40, -30, -20, -10, 0, 10, 20])
axa.set_xticklabels([f"{MINUS}40", f"{MINUS}30", f"{MINUS}20", f"{MINUS}10", "0", "+10", "+20"])
axa.set_xlabel("Change in accuracy (points)", labelpad=2)
LBL_X = 0.06  # inches, left edge of row labels
for (lab, key, band, mk), y in zip(rows, ys):
    yfig = A_Y0 + (y - 0.4) / (n + 0.2) * A_H
    if key is None:
        fig.patches.append(Rectangle((LBL_X / W, (yfig - 0.035) / H), 0.07 / W, 0.07 / H, transform=fig.transFigure,
                                     fc=COL[band], ec="none"))
        fig.text((LBL_X + 0.11) / W, yfig / H, lab, fontsize=T_BODY, weight="semibold", color=INK, va="center")
        continue
    fig.text((A_X0 - 0.06) / W, yfig / H, lab, fontsize=T_BODY, color=INK, va="center", ha="right")
    c = COL[band]
    est = v(key)
    if mk == ">":
        lo, hi = ci(key)
        axa.plot([0, XMAX - 0.9], [y, y], color=c, lw=1.0, zorder=3)
        axa.plot([XMAX - 0.6], [y], marker=">", ms=5.5, mfc="white", mec=c, mew=1.1, zorder=4, clip_on=False)
        fig.text(NUM_X / W, yfig / H, f"+{num(est, 0)}", fontsize=T_BODY, color=INK, va="center", ha="left")
        lab_r = f"{num(v('GATE_metatool_c_defs:acc_c'))}% → {num(v('GATE_metatool_c_defs:acc_t'))}%"
        axa.text(2.6, y - 0.92, lab_r, fontsize=T_FLOOR, color=INK, ha="left", va="center", zorder=5, clip_on=False)
        continue
    lo, hi = ci(key)
    axa.plot([lo, hi], [y, y], color=c, lw=1.4, solid_capstyle="butt", zorder=3)
    if mk == "s-hollow":   # a descriptive step of a test, not itself a test
        axa.plot([est], [y], marker="s", ms=4.0, mfc="white", mec=c, mew=1.1, zorder=4)
    else:
        axa.plot([est], [y], marker=mk, ms={"o": 4.2, "D": 3.8, "s": 3.9}[mk], mfc=c, mec="white", mew=0.5, zorder=4)
    # one rule for the whole panel: half-even on the item-paired values (-0.25 -> -0.2, 6.25 -> 6.2, 11.25 -> 11.2)
    fig.text(NUM_X / W, yfig / H, sgn(est), fontsize=T_BODY, color=INK, va="center", ha="left")
# panel title and key
fig.text(0.06 / W, (H - 0.12) / H, "(a) What moves the model", fontsize=T_TITLE, weight="semibold", va="top")
yk = 0.27
fig.lines.append(Line2D([(0.08) / W], [yk / H], marker="o", ms=4, mfc=MUTED, mec="white", transform=fig.transFigure))
fig.text(0.16 / W, yk / H, "Run 1, held-out items", fontsize=T_NOTE, va="center")
fig.lines.append(Line2D([1.28 / W], [yk / H], marker="D", ms=3.6, mfc=MUTED, mec="white", transform=fig.transFigure))
fig.text(1.36 / W, yk / H, "Run 2, never-sent items", fontsize=T_NOTE, va="center")
yk1 = 0.1
fig.lines.append(Line2D([0.08 / W], [yk1 / H], marker="s", ms=3.8, mfc=MUTED, mec="white", transform=fig.transFigure))
fig.text(0.16 / W, yk1 / H, "Run 3, fresh items, publicly pre-registered", fontsize=T_NOTE, va="center")

# =============================================================== panel (b)
B_Y0, B_H = 0.8, 3.0
FW = 0.74
BX = 4.42
facets = [("tweetfin", "Tweets", BX), ("cfpb", "Complaints", BX + FW + 0.14)]
YLO, YHI = 50, 82
series = [  # name, colour, keys at (5, 100), filled flags, linestyle
    ("prompt", GREEN, ("hb_{ds}_prompt_5", "hb_{ds}_prompt_100"), (True, True)),
    ("combo", PURPLE, ("hb_{ds}_combo_5", "hb_{ds}_combo_100"), (False, True)),
    ("clf", ORANGE, ("hb_{ds}_clf_5", "hb_{ds}_clf_100"), (True, False)),
]
ends = {}
for i, (ds, title, x0) in enumerate(facets):
    ax = ax_in(x0, B_Y0, FW, B_H)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(YLO, YHI)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["5", "100"])
    for yv in (50, 60, 70, 80):
        ax.axhline(yv, color="#F0F0F0", lw=0.5, zorder=0)
    ax.set_yticks([50, 60, 70, 80])
    if i == 0:
        ax.set_ylabel("Accuracy (%)", labelpad=2)
    else:
        ax.set_yticklabels([])
    ax.set_title(title, fontsize=T_BODY, color=INK, pad=3)
    bare = v(f"hb_{ds}_bare")
    ax.plot([-0.15, 1.15], [bare, bare], color=BLACK, lw=1.0, ls=(0, (3, 1.6)), zorder=2)
    ends.setdefault("bare", []).append(bare)
    for name, c, keys, filled in series:
        yv = [v(k.format(ds=ds)) for k in keys]
        ax.plot([0, 1], yv, color=c, lw=1.4, zorder=3)
        for xx, yy, f in zip((0, 1), yv, filled):
            ax.plot([xx], [yy], marker="D", ms=4.2, mfc=c if f else "white", mec=c, mew=1.1, zorder=4)
        ends.setdefault(name, []).append(yv[1])
    if ds == "tweetfin":  # the purple / green pair crosses here: name both lines directly (colour-blind safe)
        ax.text(0.9, v("hb_tweetfin_combo_100") + 1.0, "combination", fontsize=T_FLOOR, color=INK, ha="right",
                va="bottom")
        ax.text(0.08, v("hb_tweetfin_prompt_5") + 2.6, "prompt", fontsize=T_FLOOR, color=INK, ha="center",
                va="bottom")
fig.text((facets[0][2] + FW + 0.07) / W, 0.48 / H, "Labelled examples per class", fontsize=T_BODY, ha="center",
         va="center")
fig.text(4.18 / W, (H - 0.12) / H, "(b) Where to combine, by label budget", fontsize=T_TITLE, weight="semibold",
         va="top")
# direct labels at the right of the CFPB facet, repelled to a minimum gap
LABELS = {"prompt": "Examples in prompt", "combo": "Local combination", "clf": "Trained classifier",
          "bare": "Bare call"}
xr = facets[1][2] + FW
items = sorted(((ends[k][1], k) for k in LABELS), key=lambda t: t[0])
GAP = 2.2  # accuracy points between label centres
placed = []
for yv, k in items:
    yy = max(yv, placed[-1][0] + GAP) if placed else yv
    placed.append((yy, k, yv))
shift = max(0, placed[-1][0] - (YHI - 1))
placed = [(p - shift, k, yv) for p, k, yv in placed]


def y2fig(yv):
    return (B_Y0 + (yv - YLO) / (YHI - YLO) * B_H) / H


for yy, k, yv in placed:
    fig.lines.append(Line2D([(xr - 0.02) / W, (xr + 0.08) / W], [y2fig(yv), y2fig(yy)], color=MUTED, lw=0.5,
                            transform=fig.transFigure))
    fig.text((xr + 0.1) / W, y2fig(yy), LABELS[k], fontsize=T_BODY, va="center", color=INK)
# filled / hollow key
yk2 = 0.27
fig.lines.append(Line2D([4.44 / W], [yk2 / H], marker="D", ms=4.0, mfc=INK, mec=INK, transform=fig.transFigure))
fig.text(4.52 / W, yk2 / H, "in a pre-registered test", fontsize=T_NOTE, va="center")
fig.lines.append(Line2D([5.82 / W], [yk2 / H], marker="D", ms=4.0, mfc="white", mec=INK, mew=1.0,
                        transform=fig.transFigure))
fig.text(5.90 / W, yk2 / H, "not itself a test", fontsize=T_NOTE, va="center")
fig.patches.append(Rectangle((4.38 / W, (yk1 - 0.045) / H), 0.12 / W, 0.09 / H, transform=fig.transFigure,
                             fc="#E4E4E4", ec="none"))
fig.text(4.56 / W, yk1 / H, "±2-point margin (a)  ·  bars: 90% CI", fontsize=T_NOTE, va="center")

save(fig, "fig0_hero_v3")
