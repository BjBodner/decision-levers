"""V6 (new Figure 2, paper v23): how a decision-model call works, for readers new to it, and what each way of filling it
adds. Author request 2026-11-11: a simple diagram of the API call, where examples and definitions go, how the labelled
pool is queried before the call (nearest neighbours or random), and a few numbers on how much each structure helps.
Revised after visual review rounds (scratchpad v6_round*.png).

    python experiments/plot_v6_api_flow.py

Numbers (all from the paper; no new estimates):
  * same / random / nearest examples: Run 8, Jev 1.13, CLINC150 + LEDGAR fresh items, 100 per class (Appendix U.2):
    nearest-neighbour prompt +4.67 over bare; label-matched random examples +3.10 over bare; fixed one-shot set
    = 4.67 - 3.21 = +1.46 over bare (the prompt beat it by +3.21).
  * definitions: names experiment (Run 9, Jev 1.13): two-word name + description vs two-word name, MetaTool +10.7,
    OpsDeck +23.8.
  * wording wrappers: within +-2 on every model (Section 3).
  * wrong labels: 30% confusable pool noise vs the clean pool, Run 8, mean of six other models -12.6.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

setup()
W, H = 7.0, 4.62
fig, ax = canvas(W, H)
ax.set_xlim(-0.05, W - 0.05)
BLUE = "#0072B2"
SOFTVERM = tint(VERM, 0.75)
MUTED = "#505050"
GREY = "#606060"

# ============================================================ panel (a): one call
txt(ax, 0.05, H - 0.13, "(a)  One call to a decision model", size=T_TITLE, weight="bold")

# --- the request (built on your side)
rx, ry, rw, rh = 2.12, 2.22, 2.50, 2.02
rbox(ax, rx, ry, rw, rh, ec=INK, fc=tint(INK, 0.04), lw=0.9, r=0.06)
txt(ax, rx + 0.1, ry + rh - 0.13, "The request you send", size=T_BODY, weight="bold")
YT, YQ = 3.88, 3.64
txt(ax, rx + 0.1, YT, "Text", size=T_NOTE, color=MUTED)
txt(ax, rx + 0.66, YT, "“My card was declined at the shop.”", size=T_NOTE)
txt(ax, rx + 0.1, YQ, "Question", size=T_NOTE, color=MUTED)
txt(ax, rx + 0.66, YQ, "“Which team should handle this?”", size=T_NOTE)
txt(ax, rx + 0.1, 3.38, "Options", size=T_NOTE, color=MUTED)
ox, ow = rx + 0.64, rw - 0.72
YN, YE, YD = 3.38, 3.15, 2.93
rbox(ax, ox, 2.80, ow, 0.70, ec=RULE, fc=WHITE, lw=0.7, r=0.03)
txt(ax, ox + 0.09, YN, "name: ", size=T_FLOOR, color=MUTED)
txt(ax, ox + 0.43, YN, "Card Payments", size=T_NOTE, weight="bold")
rbox(ax, ox + 0.05, YD - 0.09, ow - 0.10, 0.18, ec="none", fc=tint(GREEN, 0.22), lw=0, r=0.02, z=3)
txt(ax, ox + 0.09, YD, "description: “Failed card payments.”", size=T_FLOOR, z=6)
rbox(ax, ox + 0.05, YE - 0.09, ow - 0.10, 0.18, ec="none", fc=tint(BLUE, 0.22), lw=0, r=0.02, z=3)
txt(ax, ox + 0.09, YE, "examples: “card refused at till” …", size=T_FLOOR, z=6)
rbox(ax, ox, 2.34, ow, 0.36, ec=RULE, fc=WHITE, lw=0.7, r=0.03)
txt(ax, ox + 0.09, 2.585, "name: ", size=T_FLOOR, color=MUTED)
txt(ax, ox + 0.43, 2.585, "Refunds", size=T_NOTE, weight="bold")
txt(ax, ox + 0.09, 2.42, "… one box per option (Fraud, …)", size=T_FLOOR, color=MUTED)

# --- what you can add, with arrows into the request
# wording (grey), level with the question
txt(ax, 0.08, YQ + 0.075, "Reword the question", size=T_NOTE, color=GREY, weight="bold")
txt(ax, 0.08, YQ - 0.075, "(persona, politeness)", size=T_FLOOR, color=GREY)
arrow(ax, 1.40, YQ, rx + 0.06, YQ, color=GREY)
# pool and pick (blue), dashed group
rbox(ax, 0.03, 2.56, 1.80, 0.88, ec=MID, fc="none", lw=0.8, dashed=True, r=0.05, z=1)
txt(ax, 0.10, 3.345, "Optional pre-step, on your machine", size=T_FLOOR, color=MUTED, style="italic")
cylinder(ax, 0.44, 3.04, w=0.36, h=0.30, ec=INK, fc=WHITE)
txt(ax, 0.44, 2.78, "Labelled pool", size=T_NOTE, ha="center", weight="bold")
txt(ax, 0.44, 2.655, "texts + answers", size=T_FLOOR, ha="center", color=MUTED)
rbox(ax, 0.88, 2.76, 0.88, 0.52, ec=BLUE, fc=WHITE, lw=0.9, r=0.04)
txt(ax, 1.32, 3.15, "Pick examples", size=T_NOTE, ha="center", weight="bold", color=BLUE)
txt(ax, 1.32, 3.005, "nearest to the text", size=T_FLOOR, ha="center")
txt(ax, 1.32, 2.875, "(or at random)", size=T_FLOOR, ha="center", color=MUTED)
arrow(ax, 0.64, 3.02, 0.88, 3.02, color=INK)
line(ax, [1.76, 1.90], [3.02, 3.02], color=BLUE)
line(ax, [1.90, 1.90], [3.02, YE], color=BLUE)
arrow(ax, 1.90, YE, ox + 0.05, YE, color=BLUE)
# definition (green), below
txt(ax, 0.08, 2.40, "Write a one-line", size=T_NOTE, color=GREEN, weight="bold")
txt(ax, 0.08, 2.25, "definition per option", size=T_NOTE, color=GREEN, weight="bold")
line(ax, [1.42, 2.01], [2.33, 2.33], color=GREEN)
line(ax, [2.01, 2.01], [2.33, YD], color=GREEN)
arrow(ax, 2.01, YD, ox + 0.05, YD, color=GREEN)

# --- the call and the answer
ym = ry + rh / 2
arrow(ax, rx + rw, ym, rx + rw + 0.22, ym, color=INK, lw=1.1)
dx = rx + rw + 0.24
rbox(ax, dx, ym - 0.30, 0.70, 0.60, ec=INK, fc=INK, r=0.05)
txt(ax, dx + 0.35, ym + 0.08, "Decision", size=T_BODY, ha="center", color=WHITE, weight="bold")
txt(ax, dx + 0.35, ym - 0.08, "model API", size=T_BODY, ha="center", color=WHITE, weight="bold")
arrow(ax, dx + 0.70, ym, dx + 0.92, ym, color=INK, lw=1.1)
px = dx + 0.96
txt(ax, px, ym + 0.62, "Returned", size=T_BODY, weight="bold")
txt(ax, px, ym + 0.47, "a probability per option", size=T_FLOOR, color=MUTED)
for i, (lab, p) in enumerate((("Card Payments", 0.86), ("Refunds", 0.09), ("Fraud", 0.05))):
    y = ym + 0.22 - i * 0.28
    txt(ax, px, y + 0.06, lab, size=T_FLOOR)
    ax.add_patch(Rectangle((px, y - 0.10), max(0.72 * p, 0.03), 0.08, fc=INK if i == 0 else MID, ec="none", zorder=4))
    txt(ax, px + max(0.72 * p, 0.03) + 0.04, y - 0.06, f"{p:.2f}", size=T_FLOOR)

# ============================================================ panel (b): ways to fill it
txt(ax, 0.05, 2.03, "(b)  Change in accuracy against the bare call (percentage points)", size=T_TITLE, weight="bold")
txt(ax, 0.40, 1.87, "Colours match panel (a). Jev 1.13 unless noted; rows come from different runs (caption).", size=T_FLOOR, color=MUTED)
bars = [
    ("Bare call: text, question, option names", 0.0, None, INK, "baseline"),
    ("+ one fixed example per option (same for every text)", 1.5, None, tint(BLUE, 0.50), "+1.5"),
    ("+ random examples from the pool", 3.1, None, tint(BLUE, 0.75), "+3.1"),
    ("+ nearest examples from the pool", 4.7, None, BLUE, "+4.7"),
    ("+ a one-line definition per option", 10.7, 23.8, GREEN, "+11 (MetaTool) to +24 (invented names)"),
    ("+ persona or polite wording", 0.0, None, GREY, "≈ 0"),
]
x0, scale = 2.85, 0.075            # x of zero, inches per point
top, step = 1.60, 0.205
for i, (lab, v, v2, col, note) in enumerate(bars):
    y = top - i * step
    txt(ax, 0.10, y, lab, size=T_NOTE)
    if v2 is not None:
        ax.add_patch(Rectangle((x0, y - 0.07), scale * v, 0.14, fc=col, ec="none", zorder=4))
        ax.add_patch(Rectangle((x0 + scale * v, y - 0.07), scale * (v2 - v), 0.14, fc=tint(col, 0.35), ec=col,
                               lw=0.6, zorder=4, ls=(0, (2, 1.2))))
        xe = x0 + scale * v2
    elif v != 0:
        ax.add_patch(Rectangle((x0, y - 0.07), scale * v, 0.14, fc=col, ec="none", zorder=4))
        xe = x0 + scale * v
    else:
        ax.plot([x0], [y], "o", ms=4, color=col, zorder=5)
        xe = x0
    txt(ax, xe + 0.08, y, note, size=T_FLOOR, color=INK if col != GREY else GREY)
yb = top - len(bars) * step + 0.02
line(ax, [x0, x0], [yb + step - 0.12, top + 0.13], color=INK, lw=0.7)
line(ax, [0.10, W - 0.10], [yb + 0.10, yb + 0.10], color=RULE, lw=0.6)
yr = yb - 0.10
txt(ax, 0.10, yr, "Risk: 30% wrong labels in the pool", size=T_NOTE)
ax.add_patch(Rectangle((x0 - scale * 12.6, yr - 0.07), scale * 12.6, 0.14, fc=SOFTVERM, ec=VERM, lw=0.6, zorder=4))
line(ax, [x0, x0], [yr - 0.11, yr + 0.11], color=VERM, lw=0.9)
txt(ax, x0 + 0.08, yr, "−13: mean of six other APIs, against a clean pool (not the bare call)", size=T_FLOOR, color=VERM)

out = OUTDIR / "v6_api_flow.png"
fig.savefig(out, dpi=300)
fig.savefig(OUTDIR / "v6_api_flow.pdf")
print(out)
