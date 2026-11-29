"""V5 v3 (Figure 6, section 9): "Five rules", corrected for Run 3 and the v7 reviews. 7.2 in wide.

    python experiments/plot_v5_rules_v3.py

Changes from plot_v5_rules.py (review v7 items 4 and W1; coordinator round 3):
  * the 100-per-class branch is no longer split into topical / intent: Run 3 found ties on both kinds (H5, H5i), so the
    branch says "try the local combination or keep the prompt; compare on your own held-out data". G5 is tagged as
    confirmed on tweets and complaints only, with item-level clusters;
  * non-inferiority is worded "within 1.5 points of", never "as accurate as";
  * the cascade box says the forwarded items ARE sent with their nearest labelled examples;
  * class shares leave the unconditional Always rail: "use them only if live traffic matches them";
  * "Never: tune the wording" becomes "Never: expect persona, politeness or capitals to help";
  * the 5-per-class box gives Run 2 (G4, confirmed) and Run 3 (H4, secondary) separately;
  * the definitions item carries Run 3's LEDGAR qualifier.
Reads visuals_data_v3.csv. Writes experiments/figures/visuals/v5_rules_v3.{png,pdf} and v5_rules_v3_values.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

use_data("visuals_data_v3.csv")

W, H = 7.2, 4.86
fig, ax = canvas(W, H)
boxes = []  # (x0, y0, w, h, [text artists]) for the containment check
LINE_BIG, LINE_SMALL = 0.165, 0.15


def card(x0, y_top, w, ec, dashed, lines, lw=1.2):
    """A box whose height fits its lines; returns its bottom y."""
    h = 0.1 + sum(LINE_BIG if s_ >= T_BODY else LINE_SMALL for _, s_, _, _ in lines) + 0.04
    y0 = y_top - h
    rbox(ax, x0, y0, w, h, ec=ec, lw=lw, dashed=dashed, r=0.05)
    y = y_top - 0.13
    arts = []
    for s, size, weight, color in lines:
        arts.append(txt(ax, x0 + 0.1, y, s, size=size, weight=weight, color=color))
        y -= LINE_BIG if size >= T_BODY else LINE_SMALL
    boxes.append((x0, y0, w, h, arts))
    return y0


def q(x, y, s):
    return txt(ax, x, y, s, weight="semibold", ha="center")


# ---------------------------------------------------------------- numbers (all from visuals_data_v3.csv)
g4b = sorted([v("G4a:vs_bare5:tweetfin"), v("G4b:vs_bare5:cfpb")])
g4c = sorted([v("G4a:vs_lr5:tweetfin"), v("G4b:vs_lr5:cfpb")])
h4b, h4l = v("R3_H4_vs_bare5"), v("R3_H4_vs_lr5")
h4b_ci = ci("R3_H4_vs_bare5")
n4 = int(v("run3_h4_n_datasets"))
cent = -v("p5_prompt_minus_bare_x_centroid")
m_g5, m_g1 = v("margin_G5"), v("margin_G1c")
m_eq = v("margin_H1")
assert v("margin_T6") == m_eq
m_h3 = v("margin_H3")
n3 = int(v("run3_n_datasets"))
g1 = v("G1c_share_sent")
prec = -v("tox2_G1c cascade (frozen threshold):precision:minus_knn20") * 100
ledgar = -v("R3_H3b_ledgar")
g2 = v("G2")
harm_lo, harm_hi = -v("T4b"), -v("T4a")
v("R3_H2_slope")  # traced: the confirmed monotone decline the Never rail describes in words
v("R3_H5"), v("R3_H5i")  # traced: the inconclusive Run 3 contrasts the 100-label box summarises


def a(x, nd=1):
    return num(x, nd, mode="away")


# ---------------------------------------------------------------- the fork
q(W / 2, H - 0.16, "How many labelled examples per class do you have?")
LX0, LW = 0.08, 3.22
RX0, RW = 3.5, 3.62
arrow(ax, W / 2 - 0.4, H - 0.27, LX0 + LW / 2, H - 0.6)
arrow(ax, W / 2 + 0.4, H - 0.27, RX0 + RW / 2, H - 0.6)
txt(ax, (W / 2 - 0.4 + LX0 + LW / 2) / 2 - 0.12, H - 0.4, "about 5", size=T_NOTE, ha="right")
txt(ax, (W / 2 + 0.4 + RX0 + RW / 2) / 2 + 0.12, H - 0.4, "about 100", size=T_NOTE, ha="left")

yb = card(LX0, H - 0.6, LW, GREEN, False, [
    ("Rule 3 · Put the nearest labelled examples", T_BODY, "semibold", INK),
    ("in the prompt", T_BODY, "semibold", INK),
    (f"Run 2: +{a(g4b[0], 0)} to +{a(g4b[1], 0)} points over the bare call,", T_NOTE, "normal", INK),
    (f"+{a(g4c[0], 0)} to +{a(g4c[1], 0)} over a tuned classifier · confirmed", T_NOTE, "normal", INK),
    (f"Run 3: +{a(h4b)} [{a(h4b_ci[0])}, +{a(h4b_ci[1])}] over the bare call, +{a(h4l)} over a", T_NOTE, "normal", INK),
    (f"tuned classifier · secondary, {n4} datasets", T_NOTE, "normal", INK),
])
line(ax, [LX0 + LW / 2, LX0 + LW / 2], [yb, yb - 0.14], color=MUTED, dashed=True)
card(LX0, yb - 0.14, LW, MID, True, [
    (f"Bare call × nearest centroid did {a(cent)} points better", T_NOTE, "normal", INK),
    ("Run 2, exploratory, not yet tested", T_FLOOR, "normal", MUTED),
], lw=0.9)

yb2 = card(RX0, H - 0.6, RW, PURPLE, False, [
    ("Rule 4 · Try one bare call × vote × classifier on", T_BODY, "semibold", INK),
    ("your machine, or keep the prompt", T_BODY, "semibold", INK),
    ("Compare the two on your own held-out data.", T_NOTE, "normal", INK),
    (f"No more than {a(m_g5)} points below the prompt on tweets and complaints", T_NOTE, "normal", INK),
    ("(non-inferior): confirmed in Run 2, item-level clusters", T_NOTE, "normal", INK),
    (f"Run 3, fresh items of {n3} datasets: inconclusive · secondary", T_NOTE, "normal", INK),
    ("Sends the text only, never labelled examples", T_FLOOR, "normal", MUTED),
])
q(RX0 + RW / 2, yb2 - 0.17, "Must you cut vendor calls?")
arrow(ax, RX0 + RW / 2, yb2 - 0.01, RX0 + RW / 2, yb2 - 0.09, head=4)
arrow(ax, RX0 + RW / 2, yb2 - 0.26, RX0 + RW / 2, yb2 - 0.36, head=4)
yb3 = card(RX0, yb2 - 0.36, RW, ORANGE, True, [
    ("Rule 4 · Classifier-first cascade", T_BODY, "semibold", INK),
    ("The classifier answers when it is sure; the other items go to the", T_NOTE, "normal", INK),
    ("prompt and are sent with their nearest labelled examples.", T_NOTE, "normal", INK),
    (f"ToxicChat: {a(g1, 0)}% of items sent, no more than {a(m_g1)} points below the prompt", T_NOTE, "normal", INK),
    ("on accuracy (non-inferior) · confirmed. But toxic-class precision", T_NOTE, "normal", INK),
    (f"fell {a(prec)} points (exploratory): set the threshold on precision and recall.", T_NOTE, "normal", INK),
])

# ---------------------------------------------------------------- rails
RY = min(yb3, yb - 0.6) - 0.16
CW = (W - 0.16 - 0.24) / 2
cols = [(0.08, "Always", GREEN), (0.08 + CW + 0.24, "Never", VERM)]
always = [
    ("Rule 2 · Define cryptic option names in one line",
     [f"No more than {a(m_h3, 0)} points below names on average", f"(non-inferior; LEDGAR {a(ledgar)} below) · confirmed"], False),
    ("Rule 2 · Use class shares only if live traffic matches them",
     f"State them (+{a(g2)} points · confirmed) or correct post hoc (exploratory)", False),
    ("Rule 5 · Confirm before you ship",
     "Held-out, de-duplicated items; content-free controls; freeze first", False),
]
never = [
    ("Rule 1 · Expect persona, politeness or capitals to help",
     f"All within ±{a(m_eq, 0)} points in Runs 1 and 3 · confirmed", False),
    ("Rule 2 · Trust pool labels unchecked",
     [f"3 wrong labels cost {a(harm_lo, 0)} to {a(harm_hi, 0)} points (Run 1); harm grows with each",
      "correct example relabelled (Run 3) · confirmed"], False),
    ("Rule 4 · Judge rare classes by accuracy",
     "Measure precision and recall at your operating point", False),
]
for (x0, head, c), items in zip(cols, (always, never)):
    line(ax, [x0, x0 + CW], [RY + 0.02, RY + 0.02], color=RULE, lw=0.7)
    txt(ax, x0, RY - 0.11, head, weight="semibold")
    y = RY - 0.31
    for title, sub, dashed in items:
        subs = sub if isinstance(sub, list) else [sub]
        bar3(ax, x0 + 0.02, y - 0.05 - 0.15 * len(subs), y + 0.07, c, dashed=dashed)
        arts = [txt(ax, x0 + 0.12, y, title, size=T_BODY)]
        for j, s_ in enumerate(subs):
            arts.append(txt(ax, x0 + 0.12, y - 0.15 * (j + 1), s_, size=T_NOTE, color=MUTED))
        for tt in arts:
            if ext(tt).x1 > x0 + CW - 0.02:
                raise SystemExit(f"rail text leaves its column: {tt.get_text()!r}")
        y -= 0.15 + 0.15 * len(subs)
    print(f"{head} rail ends at {y + 0.1:.2f} in")

for x0, y0, w, h, arts in boxes:
    for t in arts:
        bb = ext(t)
        if bb.x1 > x0 + w - 0.04 or bb.y0 < y0 + 0.02:
            raise SystemExit(f"text spills out of its box: {t.get_text()!r} ({bb.x1:.2f} > {x0 + w - 0.04:.2f} "
                             f"or {bb.y0:.2f} < {y0 + 0.02:.2f})")
save(fig, "v5_rules_v3")
