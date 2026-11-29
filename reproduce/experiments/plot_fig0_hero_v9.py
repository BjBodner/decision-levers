# fig0_hero_v9 (Figure A.1, paper v20; audit_v12 L-8, L-9): the two planned fresh-item tests in panel (b) are drawn as
# hollow diamonds (both are "not shown"; the key reserves filled markers for confirmed results) with bold labels, and
# the R8_L1 status in the values trace reads "within ±1 not shown". Nothing else changes.
# fig0_hero_v8 (Figure A.1, paper v19; review v11 item 5): panel (b)'s bottom row no longer draws the post-hoc pooled
# diamond over the nine planned comparisons (-0.03, the most favourable of five pooled sets; kept in Appendix E.10).
# It now draws the two planned fresh-item tests as the headline: Run 4's X1b (pooled over its three datasets, -0.7
# [-1.6, +0.1]; visuals_data_v5.csv R4_X1b) and Run 8's L1 (-0.7 [-1.6, +0.1]; run8_primary.csv). Stale status
# columns of the values trace are corrected (audit_v11 L-12). Panel (a) is unchanged.
# v7: as v6, with "pre-registered" reworded to "planned" / "plan publicly archived" (paper/changes_v18.md).
"""Figure 1 (hero) v6: status labels of paper v16 (round 16). 7.2 x 4.4 in.

    python experiments/plot_fig0_hero_v6.py

Changes from plot_fig0_hero_v5.py (round 16, reports/audit_notes/round16/free_analyses.md; findings.md section 30):
tests that passed only with items resampled are now "observed, item-level only", not confirmed. Only status encoding
changes; every number, position and interval is as in v5.
  * panel (b): the Run 2 header reads "observed, item-level only" (was "confirmed, item-level"); Run 2's tweets and
    CFPB markers (G5) are hollow, since the shared key reserves filled markers for confirmed results;
  * panel (a): the markers of T6 (persona, capitals, politeness on tweets and CFPB), G4a-b (examples, 5 per class),
    G2 (true class shares) and T5a-b (shuffled class shares) are hollow for the same reason.
Writes experiments/figures/visuals/fig0_hero_v6.{png,pdf} and fig0_hero_v6_values.csv. v5 history follows.

v5: panel (b) becomes a forest of the 15 local-combination-minus-prompt comparisons.

Changes from plot_fig0_hero_v3.py (paper/changes_v14.md, "Figure redraws needed", item 1):
  * panel (b): the accuracy-at-5-and-100 lines (the withdrawn crossover) are replaced by a forest plot of the local
    combination minus the examples prompt at 100 labels per class: the 15 comparisons of r15_pool100.csv, grouped by run,
    with class-cluster 90% intervals (ToxicChat, two classes: item / near-duplicate-group intervals), the random-effects
    diamond over the nine pre-registered comparisons (-0.03 [-0.53, +0.47]) and a dashed -1.5 margin;
  * status words of paper v14: the -38.2 square is "secondary" (was "descriptive"); "(non-inferior)" is dropped from the
    ids-vs-names row (its label now reads "both defined"); one shared key: filled = confirmed, hollow = secondary,
    observed or not shown; marker shape = run.
Panel (a) numbers are unchanged. Reads experiments/results/visuals_data_v5.csv. Writes
experiments/figures/visuals/fig0_hero_v5.{png,pdf} and fig0_hero_v5_values.csv. Does not touch the v2 / v3 files.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402
from visuals_style import plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

use_data("visuals_data_v5.csv")

W, H = 7.2, 4.4
fig = plt.figure(figsize=(W, H))


def ax_in(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


A_Y0, A_H = 0.8, 3.3   # shared vertical extent of both panels' plot areas
BAND = "#E4E4E4"

# =============================================================== panel (a) (as v3; labels updated)
rows = []  # (label, key, band, marker) ; key None = header
rows.append(("Within ±2 points: wording", None, "grey", None))
for lever, lab in (("persona", "Persona"), ("caps", "Capitals"), ("polite", "Politeness")):
    rows.append((f"{lab} · tweets", f"T6:GATE_tweetfin_{lever}", "grey", "o-hollow"))
for lever, lab in (("persona", "Persona"), ("caps", "Capitals"), ("polite", "Politeness")):
    rows.append((f"{lab} · CFPB", f"T6:GATE_cfpb_{lever}", "grey", "o-hollow"))
rows.append(("7 extra questions, asked after ours", "T8:GATE_tweetfin_fan_k8", "grey", "o"))
rows.append(("7 extra questions, asked before ours", "T8:GATE_tweetfin_fan_k8_last", "grey", "o"))
rows.append(("Persona · 4 datasets", "R3_H1_persona", "grey", "s"))
rows.append(("Politeness · 4 datasets", "R3_H1_polite", "grey", "s"))
rows.append(("Information added", None, "green", None))
rows.append(("Retrieved examples · Banking77", "T1a", "green", "o"))
rows.append(("Retrieved examples · CLINC150", "T1b", "green", "o"))
rows.append(("Retrieved examples · tweets", "T1c", "green", "o"))
rows.append(("Examples, 5 per class · tweets", "G4a:vs_bare5:tweetfin", "green", "D-hollow"))
rows.append(("Examples, 5 per class · CFPB", "G4b:vs_bare5:cfpb", "green", "D-hollow"))
rows.append(("True class shares · tweets + CFPB", "G2", "green", "D-hollow"))
rows.append(("Definitions · readable tool names", "T7a", "green", "o"))
rows.append(("Ids vs names, both defined", "R3_H3b", "green", "s"))
rows.append(("Definitions · cryptic tool ids", "hero_cryptic_ids_defs", "green", ">"))
rows.append(("Wrong information", None, "verm", None))
rows.append(("3 wrong example labels · Banking77", "T4a", "verm", "o"))
rows.append(("3 wrong example labels · tweets", "T4b", "verm", "o"))
rows.append(("Shuffled class shares · tweets", "hero_shuffled_tweets", "verm", "o-hollow"))
rows.append(("Shuffled class shares · CFPB", "hero_shuffled_CFPB", "verm", "o-hollow"))
rows.append(("All 3 correct relabelled (secondary)", "R3_H2_step_0->3", "verm", "s-hollow"))

COL = {"grey": GREY, "green": GREEN, "verm": VERM}
XMIN, XMAX = -44, 20
A_X0, A_W = 2.1, 1.6
NUM_X = A_X0 + A_W + 0.06
axa = ax_in(A_X0, A_Y0, A_W, A_H)
n = len(rows)
ys = list(range(n, 0, -1))
axa.set_ylim(0.4, n + 0.6)
axa.set_xlim(XMIN, XMAX)
axa.axvspan(-2, 2, color=BAND, lw=0, zorder=0)
axa.axvline(0, color=MUTED, lw=0.6, zorder=1)
for xv in (-40, -30, -20, -10, 10, 20):
    axa.axvline(xv, color="#F0F0F0", lw=0.5, zorder=0)
axa.set_yticks([])
axa.spines["left"].set_visible(False)
axa.set_xticks([-40, -30, -20, -10, 0, 10, 20])
axa.set_xticklabels([f"{MINUS}40", f"{MINUS}30", f"{MINUS}20", f"{MINUS}10", "0", "+10", "+20"])
axa.set_xlabel("Change in accuracy (points)", labelpad=2)
LBL_X = 0.06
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
    if mk.endswith("-hollow"):  # hollow = not confirmed (secondary, observed incl. item-level only, not shown)
        base = mk.split("-")[0]
        axa.plot([est], [y], marker=base, ms={"o": 3.8, "D": 3.4, "s": 4.0}[base], mfc="white", mec=c, mew=1.1,
                 zorder=4)
    else:
        axa.plot([est], [y], marker=mk, ms={"o": 4.2, "D": 3.8, "s": 3.9}[mk], mfc=c, mec="white", mew=0.5, zorder=4)
    fig.text(NUM_X / W, yfig / H, sgn(est), fontsize=T_BODY, color=INK, va="center", ha="left")
fig.text(0.06 / W, (H - 0.12) / H, "(a) What moves the model", fontsize=T_TITLE, weight="semibold", va="top")

# =============================================================== panel (b): forest, 100 labels per class
groups = [
    ("Run 1", "observed", "o", [("Banking77", "R15_pool_Run1_b77full", False), ("CLINC150", "R15_pool_Run1_clinc", False),
                                ("tweets", "R15_pool_Run1_tweetfin", False), ("CFPB", "R15_pool_Run1_cfpb", False),
                                ("ToxicChat", "R15_pool_Run1_toxicchat", False)]),
    ("Run 2", "observed, item-level only", "D", [("tweets", "R15_pool_Run2_tweetfin", False),
                                             ("CFPB", "R15_pool_Run2_cfpb", False),
                                             ("ToxicChat · observed", "R15_pool_Run2_toxicchat", False)]),
    ("Run 3", "secondary", "s", [("MASSIVE", "R15_pool_Run3_massive", False), ("LEDGAR", "R15_pool_Run3_ledgar", False),
                                 ("MetaTool", "R15_pool_Run3_metatool", False), ("CFPB", "R15_pool_Run3_cfpb", False)]),
    ("Run 4", "not shown", "^", [("MASSIVE", "R15_pool_Run4_massive", False), ("LEDGAR", "R15_pool_Run4_ledgar", False),
                                 ("MetaTool", "R15_pool_Run4_metatool", False)]),
]
blines = []  # (kind, ...)
for run, st, mk, items in groups:
    blines.append(("head", run, st))
    for lab, key, filled in items:
        blines.append(("row", lab, key, filled, mk))
blines.append(("gap",))
blines.append(("fresh", "Run 4 test, 3 datasets", "R4_X1b"))
blines.append(("fresh", "Run 8 test", "R8_L1"))
import csv as _csv  # noqa: E402
with open(RES / "run8_primary.csv", newline="", encoding="utf-8") as _f:
    _l1 = next(r for r in _csv.DictReader(_f) if r["model"] == "jev-1.13" and r["test"] == "L1"
               and r["analysis"] == "primary")
_L1 = tuple(float(_l1[c]) * 100 for c in ("estimate", "ci90_lo", "ci90_hi"))


def fresh_val(key):
    if key == "R8_L1":
        used["R8_L1"] = dict(key="R8_L1", value=_L1[0], ci_lo=_L1[1], ci_hi=_L1[2], unit="accuracy points",
                             status="within ±1 not shown", source_file="experiments/results/run8_primary.csv",
                             source_locator="model=jev-1.13; test=L1; analysis=primary; x 100", formula="", note="")
        return _L1[0], (_L1[1], _L1[2])
    return v(key), ci(key)
nb = len(blines)
B_HEAD_X, B_LBL_R = 4.2, 5.16
B_X0, B_W = 5.22, 1.44
B_NUM = B_X0 + B_W + 0.06
BXMIN, BXMAX = -5.0, 6.4
axb = ax_in(B_X0, A_Y0, B_W, A_H)
axb.set_ylim(0.4, nb + 0.95)
axb.set_xlim(BXMIN, BXMAX)
axb.set_yticks([])
axb.spines["left"].set_visible(False)
for xv in (-4, -2, 2, 4, 6):
    axb.axvline(xv, color="#F0F0F0", lw=0.5, zorder=0)
margin = -v("margin_G5")
axb.axvline(0, color=MUTED, lw=0.6, zorder=1)
axb.plot([margin, margin], [0.4, nb + 0.45], color=INK, lw=0.7, ls=(0, (3, 1.6)), zorder=1)
axb.text(margin - 0.15, nb + 0.62, f"{MINUS}{num(-margin, 1)} margin", fontsize=T_FLOOR, color=MUTED, ha="right",
         va="center")
axb.set_xticks([-4, -2, 0, 2, 4, 6])
axb.set_xticklabels([f"{MINUS}4", f"{MINUS}2", "0", "+2", "+4", "+6"])
axb.set_xlabel("Difference in accuracy (points)", labelpad=2)


def yb2fig(y):
    return (A_Y0 + (y - 0.4) / (nb + 0.55) * A_H) / H


for i, bl in enumerate(blines):
    y = nb - i
    yf = yb2fig(y)
    if bl[0] == "head":
        _, run, st = bl
        t = fig.text(B_HEAD_X / W, yf, run, fontsize=T_BODY, weight="semibold", color=INK, va="center")
        bb = ext_fig = t.get_window_extent(renderer=fig.canvas.get_renderer())
        x1 = bb.x1 / fig.dpi
        fig.text((x1 + 0.04) / W, yf, f"· {st}", fontsize=T_BODY, color=INK, va="center",
                 bbox=dict(fc="white", ec="none", pad=0.6))
    elif bl[0] == "row":
        _, lab, key, filled, mk = bl
        fig.text(B_LBL_R / W, yf, lab, fontsize=T_BODY, color=INK, va="center", ha="right")
        est = v(key)
        lo, hi = ci(key)
        axb.plot([lo, hi], [y, y], color=PURPLE, lw=1.4, solid_capstyle="butt", zorder=3)
        ms = {"o": 4.2, "D": 3.8, "s": 3.9, "^": 4.4}[mk]
        if filled:
            axb.plot([est], [y], marker=mk, ms=ms, mfc=PURPLE, mec="white", mew=0.5, zorder=4)
        else:
            axb.plot([est], [y], marker=mk, ms=ms - 0.4, mfc="white", mec=PURPLE, mew=1.1, zorder=4)
        fig.text(B_NUM / W, yf, sgn(est, 1, mode="away"), fontsize=T_BODY, color=INK, va="center", ha="left")
    elif bl[0] == "fresh":
        _, lab, key = bl
        est, (lo, hi) = fresh_val(key)
        axb.plot([lo, hi], [y, y], color=PURPLE, lw=1.4, solid_capstyle="butt", zorder=3)
        axb.add_patch(Polygon([(est - 0.45, y), (est, y + 0.36), (est + 0.45, y), (est, y - 0.36)], closed=True,
                              fc="white", ec=PURPLE, lw=1.3, zorder=4))
        fig.text(B_HEAD_X / W, yf, lab, fontsize=T_BODY, weight="semibold", color=INK, va="center", ha="left")
        fig.text(B_NUM / W, yf, sgn(est, 1, mode="away"), fontsize=T_BODY, weight="semibold", color=INK, va="center",
                 ha="left")
        if key == "R4_X1b":
            axb.plot([BXMIN, BXMAX], [y + 1.5, y + 1.5], color=RULE, lw=0.5, zorder=1)
            fig.text(B_HEAD_X / W, yb2fig(y + 1.0), "Fresh-item tests · not shown", fontsize=T_BODY,
                     weight="semibold", color=INK, va="center", ha="left")
fig.text(B_HEAD_X / W, (H - 0.12) / H, "(b) Combination minus prompt, 100 per class", fontsize=T_TITLE,
         weight="semibold", va="top")

# =============================================================== shared key
yk, yk1 = 0.27, 0.1
x = 0.08
for mk, lab, ms in (("o", "Run 1, held-out items", 4.0), ("D", "Run 2, never-sent items", 3.6),
                    ("s", "Run 3, fresh items, plan publicly archived", 3.8)):
    fig.lines.append(Line2D([x / W], [yk / H], marker=mk, ms=ms, mfc=MUTED, mec="white", transform=fig.transFigure))
    t = fig.text((x + 0.08) / W, yk / H, lab, fontsize=T_NOTE, va="center")
    x = t.get_window_extent(renderer=fig.canvas.get_renderer()).x1 / fig.dpi + 0.18
fig.lines.append(Line2D([x / W], [yk / H], marker="^", ms=4.2, mfc=MUTED, mec="white", transform=fig.transFigure))
fig.text((x + 0.08) / W, yk / H, "Run 4, fresh items (b)", fontsize=T_NOTE, va="center")

x = 0.08
fig.lines.append(Line2D([x / W], [yk1 / H], marker="o", ms=4.0, mfc=INK, mec=INK, transform=fig.transFigure))
t = fig.text((x + 0.08) / W, yk1 / H, "confirmed", fontsize=T_NOTE, va="center")
x = t.get_window_extent(renderer=fig.canvas.get_renderer()).x1 / fig.dpi + 0.16
fig.lines.append(Line2D([x / W], [yk1 / H], marker="o", ms=3.8, mfc="white", mec=INK, mew=1.0, transform=fig.transFigure))
t = fig.text((x + 0.08) / W, yk1 / H, "secondary, observed or not shown", fontsize=T_NOTE, va="center")
x = t.get_window_extent(renderer=fig.canvas.get_renderer()).x1 / fig.dpi + 0.2
fig.patches.append(Rectangle((x / W, (yk1 - 0.045) / H), 0.12 / W, 0.09 / H, transform=fig.transFigure, fc=BAND,
                             ec="none"))
t = fig.text((x + 0.17) / W, yk1 / H, "±2-point band (a)", fontsize=T_NOTE, va="center")
x = t.get_window_extent(renderer=fig.canvas.get_renderer()).x1 / fig.dpi + 0.2
fig.text(x / W, yk1 / H, "bars: 90% CI", fontsize=T_NOTE, va="center")

# stale status columns (audit_v11 L-12): passes that hold only with items resampled are observed; T8 is fragile
_FIX = {"T6": "observed (item-level only)", "T5": "observed (item-level only)", "G2": "observed (item-level only)",
        "G4": "observed (item-level only)", "T8": "confirmed (Run 1), fragile: fails the 29-test correction",
        "R15_pool_Run2": "observed (item-level only)", "hero_shuffled": "observed (item-level only)"}
for _k, _r in list(used.items()):
    for _p, _s in _FIX.items():
        if _k.startswith(_p):
            used[_k] = dict(_r, status=_s)
save(fig, "fig0_hero_v9")

