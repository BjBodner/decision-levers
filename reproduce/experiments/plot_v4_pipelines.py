"""V4 (Figure 5, §5): "What leaves your machine". Four ways to call the model, 7.2 in wide.

    python experiments/plot_v4_pipelines.py

Lanes: bare call, examples prompt, local combination (bare call x vote x classifier, with the probabilities returning
across the boundary), classifier-first cascade (two branches). A chip on each request arrow says what crosses the
boundary. Aligned table, each cell "tweets | CFPB" (Run 2 fresh items, 100 labelled examples per class):
sends labelled examples? / vendor cost (prompt = 100) / accuracy vs the prompt. Two footnotes (ToxicChat cascade;
where the combination trails). Numbers: visuals_data_v2.csv keys v4_*, G1c_share_sent, tox2_*precision, G5x_*.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

W, H = 7.2, 3.8
fig, ax = canvas(W, H)

BX0, BX1 = 3.95, 4.85          # vendor band
JX0, JX1 = 4.12, 4.68          # Jev box
ANS0, ANS1 = 3.28, 3.82        # answer box (local side)
TXT0, TXT1 = 1.0, 1.42         # "text" box
TCOL = [5.2, 5.98, 6.76]      # table column centres
HEAD_Y = H - 0.2

# ---------------------------------------------------------------- frame
ax.add_patch(Rectangle((BX0, 0.47), BX1 - BX0, H - 0.47 - 0.42, fc=VENDOR_BAND, ec="none", zorder=0))
line(ax, [BX0, BX0], [0.47, H - 0.42], color=VENDOR_RULE, lw=0.9, dashed=True, z=1)
txt(ax, (TXT0 + ANS1) / 2, HEAD_Y, "Your machine", weight="semibold", ha="center")
txt(ax, (BX0 + BX1) / 2, HEAD_Y, "Vendor", weight="semibold", ha="center")
heads = ["Sends labelled\nexamples?", "Vendor cost\n(prompt = 100)", "Accuracy vs\nprompt (points)"]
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


def cost(k):
    return num(v(k), 0)


rows = [
    ("no", (cost("v4_tweetfin_cost_bare"), cost("v4_cfpb_cost_bare")),
     (sgn(v("v4_tweetfin_dacc_bare")), sgn(v("v4_cfpb_dacc_bare"))), None),
    ("yes", ("100", None), ("reference", None), None),
    ("no", (cost("v4_tweetfin_cost_combo"), cost("v4_cfpb_cost_combo")),
     (sgn(v("v4_tweetfin_dacc_combo")), sgn(v("v4_cfpb_dacc_combo"))), "as accurate,\nconfirmed"),
    (f"for {num(share_t, 0)}% | {num(share_c, 0)}%", (cost("v4_tweetfin_cost_cascade"), cost("v4_cfpb_cost_cascade")),
     (sgn(v("v4_tweetfin_dacc_cascade")), sgn(v("v4_cfpb_dacc_cascade"))), "exploratory"),
]
for yc, (sends, c, a, note) in zip(centres, rows):
    txt(ax, TCOL[0], yc, sends, ha="center", weight="semibold" if sends == "yes" else "normal")
    if c[1] is None:
        txt(ax, TCOL[1], yc, c[0], ha="center")
    else:
        pair(TCOL[1], yc, *c)
    if a[1] is None:
        txt(ax, TCOL[2], yc, a[0], ha="center", color=MUTED)
    else:
        pair(TCOL[2], yc, *a, yoff=0.1 if note else 0.0)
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
txt(ax, 0.06, 0.3, f"ToxicChat: the cascade sends {num(g1, 0)}% of items and keeps accuracy (confirmed), but toxic-class "
    f"precision drops {num(prec)} points (exploratory).", size=T_NOTE)
txt(ax, 0.06, 0.12, f"On Banking77, CLINC150 and ToxicChat the combination trails the prompt by {num(lo)} to {num(hi)} "
    f"points (exploratory).", size=T_NOTE)

save(fig, "v4_pipelines")
