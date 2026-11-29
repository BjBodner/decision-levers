"""V5 v5 (Figure 6, section 9): the rules as a decision flow, with the Do 1-5 / Don't 1-5 labels of paper v14. 7.2 in.

    python experiments/plot_v5_rules_v5.py

Changes from plot_v5_rules_v4.py (paper/changes_v14.md, "Figure redraws needed", item 5):
  * every box and rail item carries section 9's label (Do 1 to Do 5, Don't 1 to Don't 5) instead of Rule 1 to Rule 5;
    all ten appear, including Don't 4 (wording is not security) and the new Don't 5 (class-mix shift);
  * the fork stays a label-budget question but no longer frames a crossover ("the label budget decides where to
    combine" is gone). About 5: Do 4, examples in the prompt (Run 2 confirmed, item-level; six pool draws +2.0 to +5.3;
    Runs 3 and 4 secondary). About 100: Do 4, keep the prompt or run one bare call x vote x classifier; pooled
    -0.03 [-0.53, +0.47] (observed); choose on privacy, latency and small-class recall (42.8% vs 29.7%, secondary).
    "Confirmed in Run 2 ... non-inferior" is no longer the branch headline, and that box is dashed (observed);
  * the cascade box is Don't 3; "(non-inferior)" -> "no more than 1.5 points worse"; "exploratory" -> "observed";
  * rails: Do 3 "drop doubtful examples"; Do 5 "100 to 200 held-out items confirm a large gain, not a near-tie";
    Don't 5 "carry shares across a class-mix shift (re-estimate them: -10.9 -> -2.0)".
Reads visuals_data_v5.csv. Writes experiments/figures/visuals/v5_rules_v5.{png,pdf} and v5_rules_v5_values.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

use_data("visuals_data_v5.csv")

W, H = 7.2, 5.62
fig, ax = canvas(W, H)
boxes = []
LINE_BIG, LINE_SMALL = 0.165, 0.15


def card(x0, y_top, w, ec, dashed, lines, lw=1.2):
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


def a(x, nd=1):
    return num(x, nd, mode="away")


def sa(x, nd=1):
    return sgn(x, nd, mode="away")


# ---------------------------------------------------------------- numbers (all from visuals_data_v5.csv)
g4b = sorted([v("G4a:vs_bare5:tweetfin"), v("G4b:vs_bare5:cfpb")])
x2lo, x2hi = v("R4_X2_G4_prompt_minus_bare_min"), v("R4_X2_G4_prompt_minus_bare_max")
x2n = int(v("R4_X2_G4_n_draws"))
h4b, h4b_ci = v("R3_H4_vs_bare5"), ci("R3_H4_vs_bare5")
p5b, p5b_ci = v("R4_p5_prompt_minus_bare"), ci("R4_p5_prompt_minus_bare")
pool, pool_ci = v("R15_pool_RE9"), ci("R15_pool_RE9")
kpool = int(v("R15_pool_RE9_k"))
wcp, wcc = v("R4_wcr100_prompt"), v("R4_wcr100_product")
g1, m_g1 = v("G1c_share_sent"), v("margin_G1c")
prec = -v("tox2_G1c cascade (frozen threshold):precision:minus_knn20") * 100
t1 = sorted([v("T1a"), v("T1b"), v("T1c")])
g2 = v("G2")
m_h3, ledgar = v("margin_H3"), -v("R3_H3b_ledgar")
m_eq = v("margin_H1")
assert v("margin_T6") == m_eq
shuf = sorted([-v("hero_shuffled_tweets"), -v("hero_shuffled_CFPB")])
ts0, ts1 = v("R4_TS_product_minus_prompt"), v("R15_TS_EM_product_minus_prompt")
trace_note("R4_X3a", "supports the Do 3 wording (a deleted example costs less than a relabelled one); no number printed")
trace_note("R4_X3b", "supports the Do 3 wording (wrong labels on one rival cost most); no number printed")

# ---------------------------------------------------------------- the fork
txt(ax, W / 2, H - 0.16, "How many labelled examples per class do you have?", weight="semibold", ha="center")
LX0, LW = 0.08, 3.22
RX0, RW = 3.5, 3.62
arrow(ax, W / 2 - 0.4, H - 0.27, LX0 + LW / 2, H - 0.6)
arrow(ax, W / 2 + 0.4, H - 0.27, RX0 + RW / 2, H - 0.6)
txt(ax, (W / 2 - 0.4 + LX0 + LW / 2) / 2 - 0.12, H - 0.4, "about 5", size=T_NOTE, ha="right")
txt(ax, (W / 2 + 0.4 + RX0 + RW / 2) / 2 + 0.12, H - 0.4, "about 100", size=T_NOTE, ha="left")

yb = card(LX0, H - 0.6, LW, GREEN, False, [
    ("Do 4 · Put the nearest labelled examples", T_BODY, "semibold", INK),
    ("in the prompt", T_BODY, "semibold", INK),
    (f"Run 2: +{a(g4b[0], 0)} to +{a(g4b[1], 0)} points over the bare call · confirmed, item-level", T_NOTE, "normal", INK),
    (f"{x2n} pool draws: +{a(x2lo)} to +{a(x2hi)}", T_NOTE, "normal", INK),
    (f"Run 3: +{a(h4b)} [{a(h4b_ci[0])}, +{a(h4b_ci[1])}] · secondary", T_NOTE, "normal", INK),
    (f"Run 4: +{a(p5b)} [+{a(p5b_ci[0])}, +{a(p5b_ci[1])}] · secondary", T_NOTE, "normal", INK),
])

yb2 = card(RX0, H - 0.6, RW, PURPLE, True, [
    ("Do 4 · Keep the prompt, or run one bare call", T_BODY, "semibold", INK),
    ("× vote × classifier on your machine", T_BODY, "semibold", INK),
    (f"Pooled over {kpool} pre-registered comparisons: {sa(pool, 2)} [{sa(pool_ci[0], 2)}, {sa(pool_ci[1], 2)}]"
     " · observed", T_NOTE, "normal", INK),
    ("Accuracy does not pick the design; choose on", T_NOTE, "normal", INK),
    ("  privacy: the combination sends the text only", T_NOTE, "normal", INK),
    ("  latency: one bare call plus local work", T_NOTE, "normal", INK),
    ("  small-class recall: mean worst-class recall · secondary", T_NOTE, "normal", INK),
    (f"    prompt {a(wcp)}%, combination {a(wcc)}%", T_NOTE, "normal", INK),
    ("Test both on your own held-out data.", T_NOTE, "normal", INK),
])
txt(ax, RX0 + RW / 2, yb2 - 0.17, "Must you cut vendor calls?", weight="semibold", ha="center")
arrow(ax, RX0 + RW / 2, yb2 - 0.01, RX0 + RW / 2, yb2 - 0.09, head=4)
arrow(ax, RX0 + RW / 2, yb2 - 0.26, RX0 + RW / 2, yb2 - 0.36, head=4)
yb3 = card(LX0, min(yb2 - 0.36, yb - 0.2), W - 0.16, ORANGE, True, [
    ("Classifier-first cascade · Don't 3: don't judge rare classes by accuracy", T_BODY, "semibold", INK),
    ("The classifier answers when it is sure; the other items go to the prompt with their nearest labelled examples.",
     T_NOTE, "normal", INK),
    (f"ToxicChat: {a(g1, 0)}% of items sent, no more than {a(m_g1)} points below the prompt on accuracy · confirmed; "
     f"but toxic-class precision fell {a(prec)} points · observed.", T_NOTE, "normal", INK),
    ("Set the threshold on precision and recall at your operating point.", T_NOTE, "normal", INK),
])

# ---------------------------------------------------------------- rails
RY = yb3 - 0.16
CW = (W - 0.16 - 0.24) / 2
cols = [(0.08, "Do, at any budget", GREEN), (0.08 + CW + 0.24, "Don't, at any budget", VERM)]
do = [
    ("Do 1 · Give the model information it lacks",
     f"Retrieved examples +{num(t1[0])} to +{num(t1[1 + 1])}; true shares +{num(g2)} · confirmed", False),
    ("Do 2 · Define cryptic option names in one line",
     [f"No more than {a(m_h3, 0)} points below readable names on average", f"(LEDGAR {a(ledgar)} below) · confirmed"], False),
    ("Do 3 · Check pool labels; drop doubtful examples",
     ["Deleting costs less than relabelling; wrong labels on", "one rival cost most · confirmed"], False),
    ("Do 5 · Confirm before you ship",
     ["100 to 200 held-out items confirm a large gain,", "not a near-tie · observed"], True),
]
dont = [
    ("Don't 1 · Expect wrappers to help",
     f"Persona, politeness, capitals: within ±{a(m_eq, 0)} points · confirmed", False),
    ("Don't 2 · State shares live traffic doesn't match",
     f"Shuffled shares cost {num(shuf[0])} to {num(shuf[1])} points · confirmed, item-level", False),
    ("Don't 4 · Treat wording as security",
     "A guard sentence and a claim field fell to simple search · observed", True),
    ("Don't 5 · Carry shares across a class-mix shift",
     [f"Re-estimate them: {sa(ts0)} → {sa(ts1)} on the complaints split", "(secondary; correction observed)"], True),
]
for (x0, head, c), items in zip(cols, (do, dont)):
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
        y -= 0.15 + 0.15 * len(subs) + 0.04
    print(f"{head} rail ends at {y + 0.1:.2f} in")

for x0, y0, w, h, arts in boxes:
    for t in arts:
        bb = ext(t)
        if bb.x1 > x0 + w - 0.04 or bb.y0 < y0 + 0.02:
            raise SystemExit(f"text spills out of its box: {t.get_text()!r} ({bb.x1:.2f} > {x0 + w - 0.04:.2f} "
                             f"or {bb.y0:.2f} < {y0 + 0.02:.2f})")
save(fig, "v5_rules_v5")
