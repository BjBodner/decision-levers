"""V5 v4 (Figure 7, section 9): "Five rules", updated for Run 4. 7.2 in wide.

    python experiments/plot_v5_rules_v4.py

Changes from plot_v5_rules_v3.py (findings section 26; paper/changes_v12.md "Figures to redraw"):
  * the dashed "bare call x nearest centroid did 2.1 points better" note under Rule 3 is dropped: it did not recur on
    fresh items in Run 4 (X1a_cent -0.5 [-1.9, +1.2]);
  * Rule 4 adds "Run 4, fresh items of 3 datasets: not shown non-inferior (X1b -0.7 [-1.6, +0.1])", and keeps
    "compare on your own held-out data";
  * Never rail, wrong labels: two sources, both confirmed in Run 4 (X3a-c) - a wrong label removes correct evidence
    (sharp loss at the last correct example) and adds evidence for a rival (worse when concentrated on one rival);
  * Always rail gains an exploratory caution from the CFPB time split (2025 pool -> 2026 items: prompt gain +0.1).
Reads visuals_data_v4.csv. Writes experiments/figures/visuals/v5_rules_v4.{png,pdf} and v5_rules_v4_values.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

use_data("visuals_data_v4.csv")

W, H = 7.2, 5.66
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
x1b, x1b_ci = v("R4_X1b"), ci("R4_X1b")
n_r4 = int(v("run4_n_datasets"))
ts, ts_ci = v("R4_TS_prompt_minus_bare"), ci("R4_TS_prompt_minus_bare")
for k_, n_ in (("R4_X1a_cent", "supports dropping the bare x centroid note; no number printed"),
               ("R4_X3a", "supports the Never-rail wording (adds evidence for a rival); no number printed"),
               ("R4_X3b", "supports the Never-rail wording (worse when concentrated on one rival); no number printed"),
               ("R4_X3c", "supports the Never-rail wording (sharp loss at the last correct example); no number printed")):
    trace_note(k_, n_)
p5b, p5b_ci, p5l = v("R4_p5_prompt_minus_bare"), ci("R4_p5_prompt_minus_bare"), v("R4_p5_prompt_minus_lr")
x2n, x2up = int(v("R4_X2_G5_n_draws")), int(v("R4_X2_G5_above_zero"))
tsp = -v("R4_TS_product_minus_prompt")
sm_lo, sm_hi = int(v("R4_TS_small_pool_min")), int(v("R4_TS_small_pool_max"))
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
    (f"Run 4: +{a(p5b)} [+{a(p5b_ci[0])}, +{a(p5b_ci[1])}] over the bare call, +{a(p5l)} over a", T_NOTE, "normal", INK),
    (f"tuned classifier · secondary, {n_r4} datasets", T_NOTE, "normal", INK),
])

yb2 = card(RX0, H - 0.6, RW, PURPLE, False, [
    ("Rule 4 · Try one bare call × vote × classifier on", T_BODY, "semibold", INK),
    ("your machine, or keep the prompt", T_BODY, "semibold", INK),
    ("Compare the two on your own held-out data.", T_NOTE, "normal", INK),
    (f"No more than {a(m_g5)} points below the prompt on tweets and complaints", T_NOTE, "normal", INK),
    ("(non-inferior): confirmed in Run 2, item-level clusters, one pool draw", T_NOTE, "normal", INK),
    (f"(sign unstable across {x2n} redraws: {x2up} above zero · secondary)", T_NOTE, "normal", INK),
    (f"Run 3, fresh items of {n3} datasets: inconclusive · secondary", T_NOTE, "normal", INK),
    (f"Run 4, fresh items of {n_r4} datasets: not shown non-inferior", T_NOTE, "normal", INK),
    (f"({sgn(x1b, mode='away')} [{sgn(x1b_ci[0], mode='away')}, {sgn(x1b_ci[1], mode='away')}]) · confirmatory test", T_NOTE, "normal", INK),
    (f"Time split, natural pool ({sm_lo}–{sm_hi} examples in small classes): the", T_NOTE, "normal", INK),
    (f"combination fell {a(tsp)} points below the prompt · secondary", T_NOTE, "normal", INK),
    ("Sends the text only, never labelled examples", T_FLOOR, "normal", MUTED),
])
q(RX0 + RW / 2, yb2 - 0.17, "Must you cut vendor calls?")
arrow(ax, RX0 + RW / 2, yb2 - 0.01, RX0 + RW / 2, yb2 - 0.09, head=4)
arrow(ax, RX0 + RW / 2, yb2 - 0.26, RX0 + RW / 2, yb2 - 0.36, head=4)
# the cascade spans the full width (it follows the 100-per-class branch) so the rails can sit side by side below it
yb3 = card(LX0, min(yb2 - 0.36, yb - 0.2), W - 0.16, ORANGE, True, [
    ("Rule 4 · Classifier-first cascade", T_BODY, "semibold", INK),
    ("The classifier answers when it is sure; the other items go to the prompt and are sent with their nearest labelled "
     "examples.", T_NOTE, "normal", INK),
    (f"ToxicChat: {a(g1, 0)}% of items sent, no more than {a(m_g1)} points below the prompt on accuracy (non-inferior) "
     "· confirmed.", T_NOTE, "normal", INK),
    (f"But toxic-class precision fell {a(prec)} points (exploratory): set the threshold on precision and recall.",
     T_NOTE, "normal", INK),
])

# ---------------------------------------------------------------- rails
RY = yb3 - 0.16
CW = (W - 0.16 - 0.24) / 2
cols = [(0.08, "Always", GREEN), (0.08 + CW + 0.24, "Never", VERM)]
always = [
    ("Rule 2 · Define cryptic option names in one line",
     [f"No more than {a(m_h3, 0)} points below names on average", f"(non-inferior; LEDGAR {a(ledgar)} below) · confirmed"], False),
    ("Rule 2 · Use class shares only if live traffic matches them",
     f"State them (+{a(g2)} points · confirmed) or correct post hoc (exploratory)", False),
    ("Rule 5 · Confirm before you ship",
     "Held-out, de-duplicated items; content-free controls; freeze first", False),
    (["Rule 5 · Re-check retrieval when pool and live data", "differ in time or class mix"],
     [f"CFPB 2025 pool → 2026: prompt gain {sgn(ts, 2)} [{sgn(ts_ci[0], mode='away')}, {sgn(ts_ci[1], mode='away')}] · secondary"], True),
]
never = [
    ("Rule 1 · Expect persona, politeness or capitals to help",
     f"All within ±{a(m_eq, 0)} points in Runs 1 and 3 · confirmed", False),
    ("Rule 2 · Trust pool labels unchecked",
     ["A wrong label removes correct evidence (sharp loss at the last",
      "correct example) and adds evidence for a rival (worse when",
      "concentrated on one rival) · confirmed (Runs 1, 3, 4)"], False),
    ("Rule 4 · Judge rare classes by accuracy",
     "Measure precision and recall at your operating point", False),
]
for (x0, head, c), items in zip(cols, (always, never)):
    line(ax, [x0, x0 + CW], [RY + 0.02, RY + 0.02], color=RULE, lw=0.7)
    txt(ax, x0, RY - 0.11, head, weight="semibold")
    y = RY - 0.31
    for title, sub, dashed in items:
        subs = sub if isinstance(sub, list) else [sub]
        titles = title if isinstance(title, list) else [title]
        nt = len(titles)
        bar3(ax, x0 + 0.02, y - 0.05 - 0.16 * (nt - 1) - 0.15 * len(subs), y + 0.07, c, dashed=dashed)
        arts = [txt(ax, x0 + 0.12, y - 0.16 * i, t_, size=T_BODY) for i, t_ in enumerate(titles)]
        y -= 0.16 * (nt - 1)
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
save(fig, "v5_rules_v4")
