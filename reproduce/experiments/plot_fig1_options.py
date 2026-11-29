"""New Figure 1 candidates (paper v27), drawn at printed size (5.5 in wide). Three layouts, same title and numbers:

  A  side by side: (a) one call | (b) one change at a time
  B  stacked: a compact left-to-right call strip on top, single-change bars below
  C  one panel: the request diagram with each change's effect written where the change goes

    python experiments/plot_fig1_options.py            # writes fig1_opt_A/B/C.png in experiments/figures/visuals/

Numbers (all in the paper; sources in plot_v6_api_flow.py and Appendix L): same example for every text +1.5
(= +4.67 - 3.21), random pool examples +3.1, nearest pool examples +4.7 (Run 8, Jev 1.13, CLINC150 + LEDGAR fresh
items, 100 per class); one-line description per option +10.7 (MetaTool) to +25.0 (OpsDeck) (Run 9); persona or
polite wording within +-2 on every model; nearest examples from a pool with 30% wrong labels -12.6 against a clean
pool, mean of six other APIs (Run 8). Each change is compared with the bare call (nothing added); they do not stack.

Paper v29 (2026-11-28): the OpsDeck description value is the complete Run 9 one, +25.0 (run9_names_experiment.csv,
opsdeck24 E2, 1,000 items; it was +23.8 on the partial data before the TypeSafe outage ended), so the row reads
"+11 to +25". fig1_api_v2.png / .pdf were regenerated from this script.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

setup()
BLUE = "#0072B2"
GREY2 = "#555555"
TITLE = "Surprise! Examples make decision models better (or worse)"
F_T, F_B, F_S = 8.5, 8.0, 7.0
ROWS = [("Same example for every text", 1.65, None, BLUE, "+1.7"),
        ("Random examples from the pool", 3.1, None, BLUE, "+3.1"),
        ("Nearest examples from the pool", 4.7, None, BLUE, "+4.7"),
        ("One-line description per option", 10.7, 25.0, GREEN, "+11 to +25"),
        ("Persona or polite wording", 0.0, None, GREY, "≈ 0")]


def bars_labels_left(ax, x_lab, x0, sc, top, step, bar_h=0.15, label_w=None):
    """Label left of a single zero axis, bar right of it."""
    for i, (lab, v, v2, col, val) in enumerate(ROWS):
        y = top - i * step
        txt(ax, x0 - 0.06, y, lab, size=F_S, ha="right")
        if v2 is not None:
            ax.add_patch(Rectangle((x0, y - bar_h / 2), sc * v, bar_h, fc=col, ec="none", zorder=4))
            ax.add_patch(Rectangle((x0 + sc * v, y - bar_h / 2), sc * (v2 - v), bar_h, fc=tint(col, 0.40), ec="none", zorder=4))
            xe = x0 + sc * v2
        elif v:
            ax.add_patch(Rectangle((x0, y - bar_h / 2), sc * v, bar_h, fc=col, ec="none", zorder=4))
            xe = x0 + sc * v
        else:
            ax.plot([x0], [y], "o", ms=4, color=col, zorder=5)
            xe = x0
        txt(ax, xe + 0.05, y, val, size=F_B, weight="bold", color=INK if col != GREY else GREY)
    line(ax, [x0, x0], [top - (len(ROWS) - 1) * step - 0.12, top + 0.12], color=INK, lw=0.8)


def request_box(ax, rx, ry, rw, rh, compact=False):
    rbox(ax, rx, ry, rw, rh, ec=INK, fc=tint(INK, 0.04), lw=0.9, r=0.05)
    txt(ax, rx + 0.08, ry + rh - 0.13, "The request you send", size=F_B, weight="bold")


# ============================================================================ A: side by side
def option_a():
    W, H = 5.5, 3.12
    TOPY = 2.85
    fig, ax = canvas(W, H)
    txt(ax, 0.02, H - 0.13, TITLE, size=10.5, weight="bold")
    txt(ax, 0.02, TOPY - 0.11, "(a) One call", size=F_T, weight="bold")
    rbox(ax, 0.0, 2.08, 1.88, 0.57, ec=MID, fc="none", lw=0.7, dashed=True, r=0.04, z=1)
    cylinder(ax, 0.36, 2.32, w=0.24, h=0.20, ec=INK, fc=WHITE)
    txt(ax, 0.36, 2.155, "labelled pool", size=F_S, ha="center", color=GREY2)
    rbox(ax, 0.66, 2.16, 1.16, 0.30, ec=BLUE, fc=WHITE, lw=0.9, r=0.03)
    txt(ax, 1.24, 2.37, "pick examples", size=F_S, ha="center", weight="bold", color=BLUE)
    txt(ax, 1.24, 2.235, "nearest (or random)", size=F_S, ha="center")
    arrow(ax, 0.49, 2.32, 0.66, 2.32, color=INK)
    rx, ry, rw, rh = 0.02, 0.10, 2.20, 1.90
    request_box(ax, rx, ry, rw, rh)
    txt(ax, rx + 0.08, 1.64, "wording", size=F_S, color=GREY2)
    txt(ax, rx + 0.50, 1.64, "optional persona or politeness", size=F_S, color=GREY, style="italic")
    txt(ax, rx + 0.08, 1.45, "text", size=F_S, color=GREY2)
    txt(ax, rx + 0.50, 1.45, "“My card was declined.”", size=F_B)
    txt(ax, rx + 0.08, 1.25, "question", size=F_S, color=GREY2)
    txt(ax, rx + 0.50, 1.25, "“Which team handles this?”", size=F_B)
    txt(ax, rx + 0.08, 1.06, "options", size=F_S, color=GREY2)
    ox, ow = rx + 0.48, rw - 0.62
    rbox(ax, ox, 0.44, ow, 0.74, ec=RULE, fc=WHITE, lw=0.7, r=0.03)
    txt(ax, ox + 0.06, 1.05, "name: Payments", size=F_B, weight="bold")
    rbox(ax, ox + 0.04, 0.75, ow - 0.08, 0.19, ec="none", fc=tint(BLUE, 0.25), lw=0, r=0.02, z=3)
    txt(ax, ox + 0.08, 0.845, "examples: “card refused …”", size=F_S, z=6)
    rbox(ax, ox + 0.04, 0.51, ow - 0.08, 0.19, ec="none", fc=tint(GREEN, 0.25), lw=0, r=0.02, z=3)
    txt(ax, ox + 0.08, 0.605, "description: “Failed payments.”", size=F_S, z=6)
    txt(ax, ox + 0.06, 0.27, "Refunds, Fraud, … one box each", size=F_S, color=GREY2)
    line(ax, [1.82, 2.13], [2.31, 2.31], color=BLUE)
    line(ax, [2.13, 2.13], [2.31, 0.845], color=BLUE)
    arrow(ax, 2.13, 0.845, ox + ow - 0.04, 0.845, color=BLUE)
    ym = 1.36
    arrow(ax, rx + rw, ym, rx + rw + 0.13, ym, color=INK, lw=1.1)
    dx = rx + rw + 0.14
    rbox(ax, dx, ym - 0.25, 0.64, 0.50, ec=INK, fc=INK, r=0.04)
    txt(ax, dx + 0.32, ym + 0.08, "Decision", size=F_B, ha="center", color=WHITE, weight="bold")
    txt(ax, dx + 0.32, ym - 0.09, "model", size=F_B, ha="center", color=WHITE, weight="bold")
    arrow(ax, dx + 0.32, ym - 0.25, dx + 0.32, ym - 0.40, color=INK, lw=1.1)
    txt(ax, dx - 0.02, 0.86, "Returned", size=F_B, weight="bold")
    for i, (lab, p) in enumerate((("Payments", 0.86), ("Refunds", 0.09), ("Fraud", 0.05))):
        y = 0.66 - i * 0.20
        txt(ax, dx - 0.02, y, lab, size=F_S)
        b0 = dx + 0.46
        ax.add_patch(Rectangle((b0, y - 0.045), max(0.11 * p, 0.012), 0.09, fc=INK if i == 0 else MID, ec="none", zorder=4))
        txt(ax, b0 + max(0.11 * p, 0.012) + 0.03, y, f"{p:.2f}", size=F_S)
    bx = 3.34
    line(ax, [bx - 0.12, bx - 0.12], [0.08, TOPY - 0.05], color=RULE, lw=0.6)
    txt(ax, bx, TOPY - 0.11, "(b) One change at a time", size=F_T, weight="bold")
    txt(ax, bx, TOPY - 0.28, "accuracy points vs the bare call", size=F_S)
    x0, sc, top, step = bx + 0.55, 0.038, 2.36, 0.34
    for i, (lab, v, v2, col, val) in enumerate(ROWS):
        yl = top - i * step
        yb = yl - 0.15
        txt(ax, bx, yl, lab, size=F_S)
        if v2 is not None:
            ax.add_patch(Rectangle((x0, yb - 0.07), sc * v, 0.14, fc=col, ec="none", zorder=4))
            ax.add_patch(Rectangle((x0 + sc * v, yb - 0.07), sc * (v2 - v), 0.14, fc=col, alpha=0.35, ec="none", zorder=4))
            xe = x0 + sc * v2
        elif v:
            ax.add_patch(Rectangle((x0, yb - 0.07), sc * v, 0.14, fc=col, ec="none", zorder=4))
            xe = x0 + sc * v
        else:
            ax.plot([x0], [yb], "o", ms=4, color=col, zorder=5)
            xe = x0
        txt(ax, xe + 0.05, yb, val, size=F_B, weight="bold", color=INK if col != GREY else GREY)
    for i in range(len(ROWS)):                       # zero tick per row, never through a label
        yb = top - i * step - 0.15
        line(ax, [x0, x0], [yb - 0.10, yb + 0.10], color=INK, lw=0.9)
    yr = top - len(ROWS) * step - 0.12
    line(ax, [bx, W - 0.03], [yr + 0.12, yr + 0.12], color=RULE, lw=0.6)
    txt(ax, bx, yr - 0.02, "30% wrong labels in pool", size=F_S)
    yb = yr - 0.19
    ax.add_patch(Rectangle((x0 - sc * 12.6, yb - 0.07), sc * 12.6, 0.14, fc=tint(VERM, 0.75), ec=VERM, lw=0.6, zorder=4))
    line(ax, [x0, x0], [yb - 0.11, yb + 0.11], color=INK, lw=0.8, dashed=True)
    txt(ax, x0 + 0.05, yb, "−13 vs a clean pool", size=F_B, weight="bold", color=VERM)
    return fig


# ============================================================================ B: stacked
def option_b():
    W, H = 5.5, 3.05
    fig, ax = canvas(W, H)
    txt(ax, 0.02, H - 0.13, TITLE, size=10.5, weight="bold")
    # (a) strip
    txt(ax, 0.02, 2.70, "(a) One call", size=F_T, weight="bold")
    cylinder(ax, 0.26, 2.22, w=0.24, h=0.22, ec=INK, fc=WHITE)
    txt(ax, 0.26, 2.02, "labelled", size=F_S, ha="center", color=GREY2)
    txt(ax, 0.26, 1.90, "pool", size=F_S, ha="center", color=GREY2)
    txt(ax, 0.26, 1.76, "(optional)", size=F_S, ha="center", color=GREY2, style="italic")
    line(ax, [0.40, 0.48], [2.22, 2.22], color=BLUE)
    line(ax, [0.48, 0.48], [2.22, 2.40], color=BLUE) if False else None
    txt(ax, 0.44, 2.33, "pick nearest", size=F_S, ha="center", color=BLUE) if False else None
    rx, ry, rw, rh = 0.50, 1.62, 3.36, 1.00
    rbox(ax, rx, ry, rw, rh, ec=INK, fc=tint(INK, 0.04), lw=0.9, r=0.05)
    txt(ax, rx + 0.07, ry + rh - 0.12, "The request you send", size=F_B, weight="bold")
    txt(ax, rx + 0.07, 2.27, "text: “My card was declined.”", size=F_S)
    txt(ax, rx + 0.07, 2.12, "question: “Which team handles this?”", size=F_S)
    txt(ax, rx + 0.07, 1.98, "+ wording (persona, politeness)", size=F_S, color=GREY, style="italic")
    ox = rx + 2.02
    rbox(ax, ox, 1.70, 1.22, 0.74, ec=RULE, fc=WHITE, lw=0.7, r=0.03)
    # pool → examples row (along the request box's bottom edge)
    line(ax, [0.48, 0.48], [2.22, 1.66], color=BLUE)
    line(ax, [0.48, ox - 0.06], [1.66, 1.66], color=BLUE)
    line(ax, [ox - 0.06, ox - 0.06], [1.66, 2.11], color=BLUE)
    arrow(ax, ox - 0.06, 2.11, ox + 0.04, 2.11, color=BLUE)
    txt(ax, ox + 0.05, 2.33, "option: Card Payments", size=F_S, weight="bold")
    rbox(ax, ox + 0.04, 2.02, 1.14, 0.18, ec="none", fc=tint(BLUE, 0.25), r=0.02, z=3)
    txt(ax, ox + 0.07, 2.11, "examples (from pool)", size=F_S, z=6)
    rbox(ax, ox + 0.04, 1.79, 1.14, 0.18, ec="none", fc=tint(GREEN, 0.25), r=0.02, z=3)
    txt(ax, ox + 0.07, 1.88, "one-line description", size=F_S, z=6)
    txt(ax, rx + 0.07, 1.76, "one box per option →", size=F_S, color=GREY2)
    line(ax, [0.44, 0.44], [2.20, 2.55], color=BLUE) if False else None
    # model + output
    ym = 2.12
    arrow(ax, rx + rw, ym, rx + rw + 0.12, ym, color=INK, lw=1.1)
    dx = rx + rw + 0.13
    rbox(ax, dx, ym - 0.22, 0.55, 0.44, ec=INK, fc=INK, r=0.04)
    txt(ax, dx + 0.275, ym + 0.07, "Decision", size=F_S, ha="center", color=WHITE, weight="bold")
    txt(ax, dx + 0.275, ym - 0.08, "model", size=F_S, ha="center", color=WHITE, weight="bold")
    arrow(ax, dx + 0.55, ym, dx + 0.66, ym, color=INK, lw=1.1)
    px = dx + 0.68
    txt(ax, px, 2.42, "Returned", size=F_S, weight="bold")
    for i, (lab, p) in enumerate((("Card", 0.86), ("Refunds", 0.09), ("Fraud", 0.05))):
        y = 2.24 - i * 0.17
        txt(ax, px, y, lab, size=F_S)
        ax.add_patch(Rectangle((px + 0.40, y - 0.04), max(0.18 * p, 0.012), 0.08, fc=INK if i == 0 else MID, ec="none", zorder=4))
        txt(ax, px + 0.40 + max(0.18 * p, 0.012) + 0.02, y, f"{p:.2f}", size=6.5 if False else 7.0)
    # (b) bars, labels left
    line(ax, [0.02, W - 0.02], [1.50, 1.50], color=RULE, lw=0.6)
    txt(ax, 0.02, 1.36, "(b) One change at a time: bare call + that ONE change (not cumulative), accuracy points", size=F_T - 0.5, weight="bold")
    x0, sc, top, step = 2.05, 0.060, 1.10, 0.20
    bars_labels_left(ax, 0.02, x0, sc, top, step, bar_h=0.13)
    yr = top - len(ROWS) * step - 0.03
    txt(ax, 0.10, yr, "Risk: 30% wrong labels", size=F_S)
    ax.add_patch(Rectangle((x0 - sc * 12.6 * 0.0 - 0.0, yr - 0.065), 0, 0.13, fc="none"))
    ax.add_patch(Rectangle((x0 + 2.4, yr - 0.065), -0.0, 0.13, fc="none"))
    xr = x0
    ax.add_patch(Rectangle((xr - 0.0, yr - 0.065), 0.0, 0.13, fc="none"))
    # draw the risk bar to the left of the axis, under the labels' right edge: use a separate small axis on the right
    xr2 = x0
    line(ax, [xr2, xr2], [yr - 0.1, yr + 0.1], color=INK, lw=0.8)
    ax.add_patch(Rectangle((xr2 - sc * 12.6, yr - 0.065), sc * 12.6, 0.13, fc=tint(VERM, 0.75), ec=VERM, lw=0.6, zorder=4))
    txt(ax, xr2 + 0.05, yr, "−13 vs a clean pool", size=F_B, weight="bold", color=VERM)
    line(ax, [0.4, W - 0.05], [yr + 0.11, yr + 0.11], color=RULE, lw=0.4)
    txt(ax, 3.95, 1.10, "¹ given the labels the nearest", size=F_S, color=GREY2)
    txt(ax, 3.95, 0.98, "   ones would show", size=F_S, color=GREY2)
    txt(ax, 3.95, 0.86, "² range across two tool lists", size=F_S, color=GREY2)
    return fig


# ============================================================================ C: one panel, effects where they go
def option_c():
    W, H = 5.5, 2.75
    fig, ax = canvas(W, H)
    txt(ax, 0.02, H - 0.13, TITLE, size=10.5, weight="bold")
    txt(ax, 0.02, H - 0.32, "Each number: accuracy points from that ONE change, vs the bare call (changes don't stack).",
        size=F_S, color=GREY2)
    # request box, centre-left
    rx, ry, rw, rh = 0.02, 0.10, 2.55, 2.05
    rbox(ax, rx, ry, rw, rh, ec=INK, fc=tint(INK, 0.04), lw=0.9, r=0.05)
    txt(ax, rx + 0.08, ry + rh - 0.13, "The request you send", size=F_B, weight="bold")
    txt(ax, rx + 0.08, 1.74, "text", size=F_S, color=GREY2)
    txt(ax, rx + 0.52, 1.74, "“My card was declined.”", size=F_B)
    txt(ax, rx + 0.08, 1.50, "question", size=F_S, color=GREY2)
    txt(ax, rx + 0.52, 1.50, "“Which team handles this?”", size=F_B)
    txt(ax, rx + 0.08, 1.26, "options", size=F_S, color=GREY2)
    ox, ow = rx + 0.50, rw - 0.58
    rbox(ax, ox, 0.40, ow, 0.98, ec=RULE, fc=WHITE, lw=0.7, r=0.03)
    txt(ax, ox + 0.06, 1.24, "name: Card Payments", size=F_B, weight="bold")
    rbox(ax, ox + 0.04, 0.80, ow - 0.08, 0.30, ec="none", fc=tint(BLUE, 0.25), r=0.02, z=3)
    txt(ax, ox + 0.08, 1.01, "examples from your labelled pool", size=F_S, z=6)
    txt(ax, ox + 0.08, 0.88, "“card refused at till” …", size=F_S, z=6, color=GREY2)
    rbox(ax, ox + 0.04, 0.50, ow - 0.08, 0.24, ec="none", fc=tint(GREEN, 0.25), r=0.02, z=3)
    txt(ax, ox + 0.08, 0.62, "description: “Failed payments.”", size=F_S, z=6)
    txt(ax, ox + 0.06, 0.24, "Refunds, Fraud, … one box each", size=F_S, color=GREY2)
    # model and output, right of the box
    ym = 1.80
    arrow(ax, rx + rw, ym, rx + rw + 0.12, ym, color=INK, lw=1.1)
    dx = rx + rw + 0.13
    rbox(ax, dx, ym - 0.23, 0.60, 0.46, ec=INK, fc=INK, r=0.04)
    txt(ax, dx + 0.30, ym + 0.07, "Decision", size=F_B, ha="center", color=WHITE, weight="bold")
    txt(ax, dx + 0.30, ym - 0.09, "model", size=F_B, ha="center", color=WHITE, weight="bold")
    arrow(ax, dx + 0.60, ym, dx + 0.72, ym, color=INK, lw=1.1)
    px = dx + 0.75
    txt(ax, px, 2.10, "Returned", size=F_B, weight="bold")
    for i, (lab, p) in enumerate((("Card Pay.", 0.86), ("Refunds", 0.09), ("Fraud", 0.05))):
        y = 1.92 - i * 0.18
        txt(ax, px, y, lab, size=F_S)
        ax.add_patch(Rectangle((px + 0.50, y - 0.045), max(0.30 * p, 0.015), 0.09, fc=INK if i == 0 else MID, ec="none", zorder=4))
        txt(ax, px + 0.50 + max(0.30 * p, 0.015) + 0.03, y, f"{p:.2f}", size=F_S)
    # effect callouts on the right, pointing back into the rows
    cx = 3.32
    def callout(y_from, y_to, lines, col):
        line(ax, [rx + rw - 0.05, cx - 0.05], [y_from, y_to], color=col, lw=0.7)
        for k, (s, w) in enumerate(lines):
            txt(ax, cx, y_to - k * 0.16, s, size=F_B if w else F_S, weight="bold" if w else "normal", color=col if w else INK)
    callout(1.50, 1.32, [("Wording (persona, politeness): ≈ 0", True)], GREY)
    callout(0.95, 1.04, [("Examples from the pool:", True), ("+4.7 nearest · +3.1 random¹", True)], BLUE)
    callout(0.62, 0.62, [("Description: +11 to +25", True), ("(range across two tool lists)", False)], GREEN)
    txt(ax, 2.68, 0.27, "Risk: 30% wrong labels in the pool, −13 vs a clean pool", size=F_S, weight="bold", color=VERM)
    txt(ax, 2.68, 0.11, "¹ random pool texts given the labels the nearest ones would show", size=F_S, color=GREY2)
    txt(ax, cx, 0.62 - 0.40, "¹ given the nearest ones' labels", size=F_S, color=GREY2) if False else None
    return fig


f = option_a()
f.savefig(OUTDIR / "fig1_api_v2.png", dpi=300)
f.savefig(OUTDIR / "fig1_api_v2.pdf")
for name, fn in (("A", option_a), ("B", option_b), ("C", option_c)):
    f = fn()
    out = OUTDIR / f"fig1_opt_{name}.png"
    f.savefig(out, dpi=300)
    print(out)
