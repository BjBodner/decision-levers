"""New Figure 1 (paper v27): how a decision-model call works (a) and what each single change did (b), drawn at its
printed size (5.5 in wide) so that text prints at 7-9 pt. Replaces the bar-chart Figure 1 and the old Figure 2.

    python experiments/plot_fig1_api_v1.py

Panel (b) rows are single changes, each compared with the bare call (nothing added); they do not stack. Numbers are
those of plot_v6_api_flow.py (sources in its header and in Appendix L):
  same example for every text +1.5 (= +4.67 - 3.21), random pool examples +3.1, nearest pool examples +4.7 (Run 8,
  Jev 1.13, CLINC150 + LEDGAR fresh items, 100 per class); one-line definition per option +10.7 (MetaTool) to +23.8
  (OpsDeck, invented names) (Run 9); persona or polite wording within +-2 on every model (Section 3); 30% wrong
  labels in the pool -12.6 against a clean pool, mean of six other APIs (Run 8).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

setup()
W, H = 5.5, 3.12
TOPY = 2.85                              # panel area top (the figure title sits above)
fig, ax = canvas(W, H)
BLUE = "#0072B2"
GREY2 = "#555555"
F_T, F_B, F_S = 8.5, 8.0, 7.0          # title, body, small (pt, printed size)

txt(ax, 0.02, H - 0.13, "Surprise! Examples make decision models better (or worse)", size=10.5, weight="bold")
# ============================================================ (a) one call
txt(ax, 0.02, TOPY - 0.11, "(a) One call", size=F_T, weight="bold")
# pool and picker (top row)
txt(ax, 0.98, TOPY - 0.11, "pool step optional, on your machine", size=F_S, color=GREY2, style="italic")
cylinder(ax, 0.30, 2.40, w=0.26, h=0.22, ec=INK, fc=WHITE)
txt(ax, 0.30, 2.205, "labelled pool", size=F_S, ha="center", color=GREY2)
rbox(ax, 0.62, 2.23, 1.02, 0.34, ec=BLUE, fc=WHITE, lw=0.9, r=0.03)
txt(ax, 1.13, 2.465, "pick examples", size=F_S, ha="center", weight="bold", color=BLUE)
txt(ax, 1.13, 2.32, "nearest (or random)", size=F_S, ha="center", color=INK)
arrow(ax, 0.44, 2.40, 0.62, 2.40, color=INK)

# request box
rx, ry, rw, rh = 0.02, 0.10, 2.20, 1.98
rbox(ax, rx, ry, rw, rh, ec=INK, fc=tint(INK, 0.04), lw=0.9, r=0.05)
txt(ax, rx + 0.08, ry + rh - 0.13, "The request you send", size=F_B, weight="bold")
txt(ax, rx + 0.08, 1.66, "text", size=F_S, color=GREY2)
txt(ax, rx + 0.50, 1.66, "“My card was declined.”", size=F_B)
txt(ax, rx + 0.08, 1.43, "question", size=F_S, color=GREY2)
txt(ax, rx + 0.50, 1.43, "“Which team handles this?”", size=F_B)
txt(ax, rx + 0.50, 1.28, "+ wording (persona, politeness)", size=F_S, color=GREY, style="italic")
txt(ax, rx + 0.08, 1.08, "options", size=F_S, color=GREY2)
ox, ow = rx + 0.48, rw - 0.62
rbox(ax, ox, 0.46, ow, 0.74, ec=RULE, fc=WHITE, lw=0.7, r=0.03)
txt(ax, ox + 0.06, 1.07, "name: Card Payments", size=F_B, weight="bold")
rbox(ax, ox + 0.04, 0.77, ow - 0.08, 0.19, ec="none", fc=tint(BLUE, 0.25), lw=0, r=0.02, z=3)
txt(ax, ox + 0.08, 0.865, "examples: “card refused …”", size=F_S, z=6)
rbox(ax, ox + 0.04, 0.53, ow - 0.08, 0.19, ec="none", fc=tint(GREEN, 0.25), lw=0, r=0.02, z=3)
txt(ax, ox + 0.08, 0.625, "description: “Failed payments.”", size=F_S, z=6)
txt(ax, ox + 0.06, 0.28, "Refunds, Fraud, … one box each", size=F_S, color=GREY2)
# examples route: from the picker's right side, down the request box's right margin, into the examples row
line(ax, [1.64, 2.13], [2.40, 2.40], color=BLUE)
line(ax, [2.13, 2.13], [2.40, 0.865], color=BLUE)
arrow(ax, 2.13, 0.865, ox + ow - 0.04, 0.865, color=BLUE)

# call and answer
ym = 1.30
arrow(ax, rx + rw, ym, rx + rw + 0.13, ym, color=INK, lw=1.1)
dx = rx + rw + 0.14
rbox(ax, dx, ym - 0.26, 0.64, 0.52, ec=INK, fc=INK, r=0.04)
txt(ax, dx + 0.32, ym + 0.08, "Decision", size=F_B, ha="center", color=WHITE, weight="bold")
txt(ax, dx + 0.32, ym - 0.09, "model", size=F_B, ha="center", color=WHITE, weight="bold")
arrow(ax, dx + 0.32, ym - 0.26, dx + 0.32, ym - 0.40, color=INK, lw=1.1)
txt(ax, dx - 0.02, 0.80, "returns a", size=F_S, color=GREY2)
txt(ax, dx - 0.02, 0.68, "probability each", size=F_S, color=GREY2)
for i, (lab, p) in enumerate((("Card Payments", 0.86), ("Refunds", 0.09))):
    y = 0.50 - i * 0.22
    txt(ax, dx - 0.02, y + 0.045, lab, size=F_S)
    ax.add_patch(Rectangle((dx - 0.02, y - 0.085), max(0.55 * p, 0.03), 0.06, fc=INK if i == 0 else MID, ec="none", zorder=4))
    txt(ax, dx - 0.02 + max(0.55 * p, 0.03) + 0.03, y - 0.055, f"{p:.2f}", size=F_S)

# ============================================================ (b) single changes
bx = 3.22
line(ax, [bx - 0.12, bx - 0.12], [0.08, TOPY - 0.05], color=RULE, lw=0.6)
txt(ax, bx, TOPY - 0.11, "(b) One change at a time", size=F_T, weight="bold")
txt(ax, bx, TOPY - 0.27, "accuracy points vs the bare call (nothing added)", size=F_S, color=GREY2)
rows = [
    ("Same example for every text", 1.5, None, tint(BLUE, 0.50), "+1.5"),
    ("Random examples from the pool", 3.1, None, tint(BLUE, 0.75), "+3.1"),
    ("Nearest examples from the pool", 4.7, None, BLUE, "+4.7"),
    ("One-line description per option", 10.7, 23.8, GREEN, "+11 to +24"),
    ("Persona or polite wording", 0.0, None, GREY, "≈ 0"),
]
x0, sc = bx + 0.62, 0.040             # zero line, inches per point
top, step = 2.30, 0.355
for i, (lab, v, v2, col, val) in enumerate(rows):
    yl = top - i * step
    yb = yl - 0.14
    txt(ax, bx, yl, lab, size=F_S)
    if v2 is not None:
        ax.add_patch(Rectangle((x0, yb - 0.055), sc * v, 0.11, fc=col, ec="none", zorder=4))
        ax.add_patch(Rectangle((x0 + sc * v, yb - 0.055), sc * (v2 - v), 0.11, fc=tint(col, 0.35), ec=col, lw=0.5,
                               ls=(0, (2, 1.2)), zorder=4))
        xe = x0 + sc * v2
    elif v:
        ax.add_patch(Rectangle((x0, yb - 0.055), sc * v, 0.11, fc=col, ec="none", zorder=4))
        xe = x0 + sc * v
    else:
        ax.plot([x0], [yb], "o", ms=3.5, color=col, zorder=5)
        xe = x0
    line(ax, [x0, x0], [yb - 0.09, yb + 0.09], color=INK, lw=0.7)
    txt(ax, xe + 0.05, yb, val, size=F_B, weight="bold", color=INK if col != GREY else GREY)
yr = top - len(rows) * step - 0.02
line(ax, [bx, W - 0.03], [yr + 0.10, yr + 0.10], color=RULE, lw=0.6)
txt(ax, bx, yr - 0.03, "Risk: 30% wrong labels in the pool", size=F_S)
yb = yr - 0.18
ax.add_patch(Rectangle((x0 - sc * 12.6, yb - 0.055), sc * 12.6, 0.11, fc=tint(VERM, 0.75), ec=VERM, lw=0.6, zorder=4))
txt(ax, x0 + 0.05, yb, "−13 vs a clean pool", size=F_B, weight="bold", color=VERM)
line(ax, [x0, x0], [yb - 0.09, yb + 0.09], color=INK, lw=0.7)

out = OUTDIR / "fig1_api_v1.png"
fig.savefig(out, dpi=300)
fig.savefig(OUTDIR / "fig1_api_v1.pdf")
print(out)
