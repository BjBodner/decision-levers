"""V4 v3 (Figure 5, section 5): "What leaves your machine", with Run 3 in the footnotes. 7.2 in wide.

    python experiments/plot_v4_pipelines_v3.py

Changes from plot_v4_pipelines.py (review v7 W1; coordinator round 3):
  * footnotes: the cascade stays "within 1.5 points" of the prompt's accuracy; the combination's trailing on
    Banking77, CLINC150 and ToxicChat (Runs 1-2, exploratory) is followed by Run 3's ties on 4 datasets
    (H5 topical, H5i intent / tool; secondary, too wide to confirm);
  * the combination's accuracy cell says "within 1.5, confirmed" instead of "as accurate";
  * the cascade lane keeps its chip "text + nearest labelled examples" on the forwarded branch.
The cost column gives vendor $ per 1,000 decisions from gate2_descriptive.csv (tweets | complaints), with the
relative index (prompt = 100) beneath; the combination is one bare call plus local compute (not counted).
Reads visuals_data_v3.csv. Writes experiments/figures/visuals/v4_pipelines_v3.{png,pdf} and v4_pipelines_v3_values.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

use_data("visuals_data_v3.csv")

W, H = 7.2, 4.2
fig, ax = canvas(W, H)

BX0, BX1 = 3.95, 4.85          # vendor band
JX0, JX1 = 4.12, 4.68          # Jev box
ANS0, ANS1 = 3.28, 3.82        # answer box (local side)
TXT0, TXT1 = 1.0, 1.42         # "text" box
TCOL = [5.16, 5.93, 6.82]      # table column centres
HEAD_Y = H - 0.2

# ---------------------------------------------------------------- frame
ax.add_patch(Rectangle((BX0, 0.87), BX1 - BX0, H - 0.87 - 0.42, fc=VENDOR_BAND, ec="none", zorder=0))
line(ax, [BX0, BX0], [0.87, H - 0.42], color=VENDOR_RULE, lw=0.9, dashed=True, z=1)
txt(ax, (TXT0 + ANS1) / 2, HEAD_Y, "Your machine", weight="semibold", ha="center")
txt(ax, (BX0 + BX1) / 2, HEAD_Y, "Vendor", weight="semibold", ha="center")
heads = ["Sends labelled\nexamples?", "Vendor $ per\n1,000 decisions", "Accuracy vs\nprompt (points)"]
for x, s in zip(TCOL, heads):
    txt(ax, x, HEAD_Y - 0.03, s, size=T_NOTE, ha="center", va="center", linespacing=1.1)
txt(ax, (TCOL[0] + TCOL[2]) / 2, HEAD_Y - 0.33, "each cell: tweets | complaints\n100 labelled examples per class",
    size=T_FLOOR, color=MUTED, ha="center", linespacing=1.05)

LH = [0.6, 0.6, 0.82, 0.64]
centres = []
y = H - 0.64
for h in LH:
    centres.append(y - h / 2)
    y -= h


def node(x0, x1, yc, s, ec=INK, dashed=False, h=0.24, size=T_NOTE, lw=0.9):
    rbox(ax, x0, yc - h / 2, x1 - x0, h, ec=ec, lw=lw, dashed=dashed, r=0.04)
    txt(ax, (x0 + x1) / 2, yc, s, size=size, ha="center", linespacing=1.0)


def jev(yc):
    rbox(ax, JX0, yc - 0.13, JX1 - JX0, 0.26, ec=BLACK, lw=1.2, r=0.04)
    txt(ax, (JX0 + JX1) / 2, yc, "Jev call", size=T_NOTE, ha="center", weight="semibold")


def ret_to(yc_from, y_to, x_to, label=None):
    """Probabilities return: from the Jev box down to y_to, then left to x_to (crosses the boundary)."""
    xr = JX1 - 0.12
    line(ax, [xr, xr], [yc_from - 0.13, y_to], lw=0.9)
    arrow(ax, xr, y_to, x_to, y_to, lw=0.9)
    if label:
        txt(ax, (BX0 + xr) / 2 + 0.02, y_to - 0.085, label, size=T_FLOOR, ha="center")


def send(x_from, yc, s, examples=False):
    """Request arrow to Jev with a chip ending just left of the boundary."""
    arrow(ax, x_from, yc, JX0, yc, lw=0.9)
    t, (cx0, cw) = chip(ax, 0, yc, s, ec=GREEN if examples else INK, fc=tint(GREEN, 0.15) if examples else WHITE,
                        size=T_FLOOR, h=0.16)
    # move chip so its right edge sits 0.05 in left of the boundary
    dx = (BX0 - 0.05) - (cx0 + cw)
    t.set_x(t.get_position()[0] + dx)
    ax.patches[-1].set_x(cx0 + dx)
    return cx0 + dx


def lane_label(yc, s):
    txt(ax, 0.06, yc, s, weight="semibold", linespacing=1.05)


# ---------------------------------------------------------------- lane 1: bare call
yc = centres[0]
yu, yl = yc + 0.11, yc - 0.15
lane_label(yc, "Bare call")
node(TXT0, TXT1, yu, "text")
send(TXT1, yu, "text only")
jev(yu)
node(ANS0, ANS1, yl, "answer")
ret_to(yu, yl, ANS1)

# ---------------------------------------------------------------- lane 2: examples prompt
yc = centres[1]
yu, yl = yc + 0.11, yc - 0.15
lane_label(yc, "Examples\nprompt")
node(TXT0, TXT1, yu, "text")
node(1.6, 2.2, yu, "find 20\nnearest", ec=GREEN, h=0.27)
arrow(ax, TXT1, yu, 1.6, yu)
cylinder(ax, 1.9, yl - 0.07, w=0.24, h=0.17)
arrow(ax, 1.9, yl + 0.015, 1.9, yu - 0.135)
txt(ax, 2.06, yl - 0.07, "labelled pool", size=T_FLOOR, color=MUTED)
send(2.2, yu, "text + nearest labelled examples", examples=True)
jev(yu)
node(ANS0, ANS1, yl, "answer")
ret_to(yu, yl, ANS1)

# ---------------------------------------------------------------- lane 3: local combination
yc = centres[2]
yu, ym, yb = yc + 0.27, yc + 0.0, yc - 0.27
lane_label(yc, "Local\ncombination")
node(TXT0, TXT1, yu, "text")
send(TXT1, yu, "text only")
jev(yu)
node(ANS0 - 0.1, ANS1, ym, "× → answer", ec=PURPLE, lw=1.3)
ret_to(yu, ym, ANS1, label="probabilities")
node(2.5, 2.95, ym, "vote", ec=GREEN, lw=1.1)
arrow(ax, 2.95, ym, ANS0 - 0.1, ym)
node(ANS0, ANS1, yb, "classifier", ec=ORANGE, lw=1.2)
arrow(ax, (ANS0 + ANS1) / 2, yb + 0.12, (ANS0 + ANS1) / 2, ym - 0.12)
# the text also goes to the vote and the classifier (both run on your machine)
XT = (TXT0 + TXT1) / 2
line(ax, [XT, XT], [yu - 0.12, yb - 0.05], lw=0.9)
arrow(ax, XT, ym + 0.04, 2.5, ym + 0.04)
arrow(ax, XT, yb - 0.05, ANS0, yb - 0.05)
# the labelled pool feeds the vote (neighbours) and the classifier (training)
ymid = (ym + yb) / 2
cylinder(ax, 2.05, ymid, w=0.24, h=0.15)
txt(ax, 1.9, ymid, "labelled pool", size=T_FLOOR, color=MUTED, ha="right")
line(ax, [2.17, 2.72], [ymid, ymid], lw=0.9)
arrow(ax, 2.72, ymid, 2.72, ym - 0.12)
arrow(ax, 2.72, ymid, ANS0, yb + 0.06)

# ---------------------------------------------------------------- lane 4: cascade
yc = centres[3]
yu, yl = yc + 0.1, yc - 0.19
lane_label(yc, "Classifier-\nfirst cascade")
CT0, CT1 = 0.93, 1.25                # narrower text box: this lane needs room for the wide chip
node(CT0, CT1, yu, "text")
DXC = 1.66
diamond(ax, DXC, yu, 0.6, 0.36, ec=ORANGE, lw=1.2)
txt(ax, DXC, yu, "classifier\nsure?", size=T_FLOOR, ha="center", linespacing=1.0)
arrow(ax, CT1, yu, DXC - 0.3, yu, head=4)
node(2.03, 2.41, yu, "find 20\nnearest", ec=GREEN, h=0.27, size=T_FLOOR)
arrow(ax, DXC + 0.3, yu, 2.03, yu, head=4)
share_t, share_c = v("v4_tweetfin_share_sent"), v("v4_cfpb_share_sent")
txt(ax, DXC + 0.26, yu + 0.12, "no", size=T_FLOOR, ha="center")
send(2.41, yu, "text + nearest labelled examples", examples=True)
jev(yu)
node(ANS0, ANS1, yl, "answer")
ret_to(yu, yl, ANS1)
line(ax, [DXC, DXC], [yu - 0.18, yl], lw=0.9)
arrow(ax, DXC, yl, ANS0, yl)
txt(ax, DXC + 0.06, (yu - 0.18 + yl) / 2 - 0.01, "yes", size=T_FLOOR)

# ---------------------------------------------------------------- table
def pair(x, yc, a, b, yoff=0.0):
    """'a | b' centred at x, with a vermillion tick left of any negative value."""
    y = yc + yoff
    ta = txt(ax, x - 0.09, y, a, ha="right")
    txt(ax, x, y, "|", ha="center", color=MUTED)
    tb = txt(ax, x + 0.13, y, b, ha="left")
    for t, s in ((ta, a), (tb, b)):
        if s.startswith(MINUS):
            bb = ext(t)
            bar3(ax, bb.x0 - 0.04, y - 0.055, y + 0.055, VERM)


def usd(k):
    return num(v(k), 3, mode="away")


def cost(k):
    return num(v(k), 0)


rows = [
    ("no", (cost("v4_tweetfin_cost_bare"), cost("v4_cfpb_cost_bare")),
     (sgn(v("v4_tweetfin_dacc_bare")), sgn(v("v4_cfpb_dacc_bare"))), None),
    ("yes", ("100", None), ("reference", None), None),
    ("no", (cost("v4_tweetfin_cost_combo"), cost("v4_cfpb_cost_combo")),
     (sgn(v("v4_tweetfin_dacc_combo")), sgn(v("v4_cfpb_dacc_combo"))), f"non-inferior,"+chr(10)+f"margin {num(v('margin_G5'), mode='away')},"+chr(10)+"confirmed"),
    (f"for {num(share_t, 0)}% | {num(share_c, 0)}%", (cost("v4_tweetfin_cost_cascade"), cost("v4_cfpb_cost_cascade")),
     (sgn(v("v4_tweetfin_dacc_cascade")), sgn(v("v4_cfpb_dacc_cascade"))), "exploratory"),
]
ABS = {
    "bare": (usd("G2_tweetfin_dense100:usd1k_bare"), usd("G2_cfpb_dense100:usd1k_bare")),
    "prompt": (usd("G2_tweetfin_dense100:usd1k_arm"), usd("G2_cfpb_dense100:usd1k_arm")),
    "combo": (usd("v4_tweetfin_usd1k_combo"), usd("v4_cfpb_usd1k_combo")),
    "cascade": (usd("cascade_tweetfin:usd_per_1k_cascade"), usd("cascade_cfpb:usd_per_1k_cascade")),
}
_lane = dict(zip(centres, ("bare", "prompt", "combo", "cascade")))


def sends_key(yc):
    return _lane[yc]


for yc, (sends, c, a, note) in zip(centres, rows):
    txt(ax, TCOL[0], yc, sends, ha="center", weight="semibold" if sends == "yes" else "normal")
    pair(TCOL[1], yc, *ABS[sends_key(yc)], yoff=0.07)
    idx_line = "index 100 (prompt)" if c[1] is None else f"index {c[0]} | {c[1]}"
    if sends_key(yc) == "combo":
        idx_line = "+ local compute"
    txt(ax, TCOL[1], yc - 0.09, idx_line, size=T_FLOOR, ha="center", color=MUTED)
    if a[1] is None:
        txt(ax, TCOL[2], yc, a[0], ha="center", color=MUTED)
    else:
        nl = note.count(chr(10)) + 1 if note else 0
        pair(TCOL[2], yc, *a, yoff=0.07 * nl if note else 0.0)
        if note:
            txt(ax, TCOL[2], yc - 0.07, note, size=T_FLOOR, ha="center", color=MUTED, linespacing=1.0)
# light row rules across the table
for i in range(1, len(centres)):
    yb = (centres[i - 1] - LH[i - 1] / 2)
    line(ax, [4.95, 7.15], [yb, yb], color="#E6E6E6", lw=0.6, z=0)

# ---------------------------------------------------------------- footnotes
g1 = v("G1c_share_sent")
prec = -v("tox2_G1c cascade (frozen threshold):precision:minus_knn20") * 100
trail = [v("G5x_Run1_b77full"), v("G5x_Run1_clinc"), v("G5x_Run1_toxicchat"), v("G5x_Run2_toxicchat")]
lo, hi = min(-t for t in trail), max(-t for t in trail)
m1 = num(v("margin_G1c"), mode="away")
h5, h5i = v("R3_H5"), v("R3_H5i")
h5c, h5ic = ci("R3_H5"), ci("R3_H5i")


def a(x):
    return sgn(x, mode="away")


txt(ax, 0.06, 0.69, f"ToxicChat: the cascade sends {num(g1, 0)}% of items and is no more than {m1} points worse on accuracy "
    f"(non-inferior, confirmed),", size=T_NOTE)
txt(ax, 0.06, 0.51, f"but toxic-class precision drops {num(prec)} points (exploratory).", size=T_NOTE)
txt(ax, 0.06, 0.32, f"Combination vs prompt: it trails by {num(lo)} to {num(hi)} points on Banking77, CLINC150 and ToxicChat "
    f"(Runs 1 and 2, exploratory).", size=T_NOTE)
txt(ax, 0.06, 0.13, f"Run 3 (secondary, 4 datasets): combination minus prompt {a(h5)} [{a(h5c[0])}, {a(h5c[1])}] on topical sets "
    f"and {a(h5i)} [{a(h5ic[0])}, {a(h5ic[1])}] on intent and tool sets. Inconclusive.", size=T_NOTE)

save(fig, "v4_pipelines_v3")
