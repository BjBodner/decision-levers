"""V5 (Figure 6, §6): "Five rules": the label-budget fork plus equal Always / Never rails, 7.2 in wide.

    python experiments/plot_v5_rules.py

Maps one-to-one onto the five rules of the narrative (§6): Rules 3 and 4 are the fork; Rule 1 and the second half of
Rule 2 are on the Never rail; the first half of Rule 2 and Rule 5 are on the Always rail. Status words are explicit:
the 5-label box uses the confirmatory G4 components (not the exploratory pooled +2.9 / +16.4); the 100-label box says
"as accurate as" (non-inferiority); the share correction after the call is exploratory (dashed bar).
Numbers: visuals_data_v2.csv keys G4a/G4b components, p5_prompt_minus_bare_x_centroid, G5x_*, G1c_share_sent,
tox2_*precision*, GATE_metatool_c_defs:*, G2, shares_*:stated_minus_posthoc, T4a, T4b.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

W, H = 7.2, 4.76
fig, ax = canvas(W, H)
boxes = []  # (x0, y0, w, h, [text artists]) for the containment check


def card(x0, y0, w, h, ec, dashed, lines, lw=1.2):
    rbox(ax, x0, y0, w, h, ec=ec, lw=lw, dashed=dashed, r=0.05)
    y = y0 + h - 0.13
    arts = []
    for s, size, weight, color in lines:
        arts.append(txt(ax, x0 + 0.1, y, s, size=size, weight=weight, color=color))
        y -= 0.165 if size >= T_BODY else 0.15
    boxes.append((x0, y0, w, h, arts))


def q(x, y, s):
    return txt(ax, x, y, s, weight="semibold", ha="center")


# ---------------------------------------------------------------- numbers
g4b_lo, g4b_hi = sorted([v("G4a:vs_bare5:tweetfin"), v("G4b:vs_bare5:cfpb")])
g4c_lo, g4c_hi = sorted([v("G4a:vs_lr5:tweetfin"), v("G4b:vs_lr5:cfpb")])
cent = -v("p5_prompt_minus_bare_x_centroid")
trail = [-v(k) for k in ("G5x_Run1_b77full", "G5x_Run1_clinc", "G5x_Run1_toxicchat", "G5x_Run2_toxicchat")]
g1 = v("G1c_share_sent")
prec = -v("tox2_G1c cascade (frozen threshold):precision:minus_knn20") * 100
ids_bare, ids_defs = v("GATE_metatool_c_defs:acc_c"), v("GATE_metatool_c_defs:acc_t")
g2 = v("G2")
post = sorted(-v(k) for k in ("shares_tweetfin:stated_minus_posthoc", "shares_cfpb:stated_minus_posthoc"))
harm = sorted(-v(k) for k in ("T4a", "T4b"))

# ---------------------------------------------------------------- the fork
q(W / 2, H - 0.16, "How many labelled examples per class do you have?")
LX0, LW = 0.08, 3.0
RX0, RW = 3.3, 3.82
arrow(ax, W / 2 - 0.4, H - 0.27, LX0 + LW / 2, H - 0.62)
arrow(ax, W / 2 + 0.4, H - 0.27, RX0 + RW / 2, H - 0.62)
txt(ax, (W / 2 - 0.4 + LX0 + LW / 2) / 2 - 0.12, H - 0.4, "about 5", size=T_NOTE, ha="right")
txt(ax, (W / 2 + 0.4 + RX0 + RW / 2) / 2 + 0.12, H - 0.4, "about 100", size=T_NOTE, ha="left")

card(LX0, H - 1.5, LW, 0.84, GREEN, False, [
    ("Rule 3 · Put the nearest labelled examples", T_BODY, "semibold", INK),
    ("in the prompt", T_BODY, "semibold", INK),
    (f"{sgn(g4b_lo, 0)} to {sgn(g4b_hi, 0)} points over the bare call and", T_NOTE, "normal", INK),
    (f"{sgn(g4c_lo, 0)} to {sgn(g4c_hi, 0)} over a trained classifier", T_NOTE, "normal", INK),
    ("confirmed on 2 datasets", T_FLOOR, "normal", MUTED),
])
line(ax, [LX0 + LW / 2, LX0 + LW / 2], [H - 1.5, H - 1.64], color=MUTED, dashed=True)
card(LX0, H - 2.06, LW, 0.42, MID, True, [
    (f"Bare call × nearest centroid did {num(cent)} points better", T_NOTE, "normal", INK),
    ("exploratory, not yet tested", T_FLOOR, "normal", MUTED),
], lw=0.9)

q(RX0 + RW / 2, H - 0.75, "Topical text, like tweets or complaints?")
BW = (RW - 0.14) / 2
arrow(ax, RX0 + RW / 2 - 0.3, H - 0.86, RX0 + BW / 2, H - 1.06)
arrow(ax, RX0 + RW / 2 + 0.3, H - 0.86, RX0 + BW + 0.14 + BW / 2, H - 1.06)
txt(ax, RX0 + BW / 2 + 0.3, H - 0.94, "yes", size=T_NOTE, ha="right")
txt(ax, RX0 + BW + 0.14 + BW / 2 - 0.3, H - 0.94, "no", size=T_NOTE, ha="left")
card(RX0, H - 1.93, BW, 0.87, PURPLE, False, [
    ("Rule 4 · One bare call × vote ×", T_BODY, "semibold", INK),
    ("classifier, on your machine", T_BODY, "semibold", INK),
    ("As accurate as the prompt; sends", T_NOTE, "normal", INK),
    ("no labelled examples", T_NOTE, "normal", INK),
    ("confirmed on 2 datasets", T_FLOOR, "normal", MUTED),
])
card(RX0 + BW + 0.14, H - 1.93, BW, 0.87, GREEN, True, [
    ("Keep the examples prompt", T_BODY, "semibold", INK),
    ("The combination trails it by", T_NOTE, "normal", INK),
    (f"{num(min(trail))} to {num(max(trail))} points on Banking77,", T_NOTE, "normal", INK),
    ("CLINC150 and ToxicChat", T_NOTE, "normal", INK),
    ("exploratory", T_FLOOR, "normal", MUTED),
])
q(RX0 + RW / 2, H - 2.2, "Either way: must you cut vendor calls?")
# connectors from both 100-label boxes into the question
for bx, qx in ((RX0 + BW / 2, RX0 + RW / 2 - 0.2), (RX0 + BW + 0.14 + BW / 2, RX0 + RW / 2 + 0.2)):
    line(ax, [bx, qx], [H - 1.93, H - 2.11], color=INK, lw=0.9)
arrow(ax, RX0 + RW / 2, H - 2.29, RX0 + RW / 2, H - 2.41)
card(RX0, H - 3.15, RW, 0.74, ORANGE, True, [
    ("Rule 4 · Classifier-first cascade: the classifier answers when it is sure", T_BODY, "semibold", INK),
    (f"On ToxicChat: {num(g1, 0)}% of items sent, as accurate as the prompt · confirmed", T_NOTE, "normal", INK),
    (f"But toxic-class precision fell {num(prec)} points (exploratory): choose the threshold", T_NOTE, "normal", INK),
    ("on precision and recall, not on accuracy", T_NOTE, "normal", INK),
])

# ---------------------------------------------------------------- rails
RY = H - 3.3
CW = (W - 0.16 - 0.24) / 2
cols = [(0.08, "Always", GREEN), (0.08 + CW + 0.24, "Never", VERM)]
always = [
    ("Rule 2 · Define cryptic option names in one line",
     f"Cryptic tool ids: {num(ids_bare)}% → {num(ids_defs)}%, and as good as readable names · confirmed", False),
    ("Rule 2 · State the true class shares",
     f"{sgn(g2)} points over none · confirmed", False),
    ("Rule 2 · …or apply them after the call",
     f"{num(post[0])} to {num(post[1])} points better than stating them · exploratory", True),
    ("Rule 5 · Confirm before you ship",
     "Held-out, de-duplicated items; content-free controls; freeze first", False),
]
never = [
    ("Rule 1 · Tune the wording",
     "Persona, politeness, capitals: all within ±2 points · confirmed", False),
    ("Rule 2 · Trust pool labels unchecked",
     f"3 wrong example labels cost {num(harm[0], 0)} to {num(harm[1], 0)} points · confirmed", False),
    ("Rule 4 · Judge rare classes by accuracy",
     "Measure precision and recall at your operating point", False),
]
for (x0, head, c), items in zip(cols, (always, never)):
    line(ax, [x0, x0 + CW], [RY + 0.02, RY + 0.02], color=RULE, lw=0.7)
    txt(ax, x0, RY - 0.11, head, weight="semibold")
    y = RY - 0.31
    for title, sub, dashed in items:
        bar3(ax, x0 + 0.02, y - 0.2, y + 0.07, c, dashed=dashed)
        txt(ax, x0 + 0.12, y, title, size=T_BODY)
        txt(ax, x0 + 0.12, y - 0.15, sub, size=T_NOTE, color=MUTED)
        y -= 0.285

# containment check: every text inside its card
for x0, y0, w, h, arts in boxes:
    for t in arts:
        bb = ext(t)
        if bb.x1 > x0 + w - 0.04 or bb.y0 < y0 + 0.02:
            raise SystemExit(f"text spills out of its box: {t.get_text()!r} ({bb.x1:.2f} > {x0 + w - 0.04:.2f} "
                             f"or {bb.y0:.2f} < {y0 + 0.02:.2f})")
save(fig, "v5_rules")
