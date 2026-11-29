# V1 v9 (Figure 2, paper v22): as v8, with the Do 2 chip reading "Do 2 · helps on unclear names" (was "helps on cryptic
# ids") and the lever text "One-line description", to match Do 2's new wording (author, 2026-11-11).
# The drawn request is unchanged. The v8 docstring follows.
"""V1 v8 (Figure 2, paper v20): as v7, with the class-share chip reading "Don't 2 · hurts if shares are wrong" in vermillion
(was "helps only if shares match", which implied that true shares help; audit_v12 L-10). Nothing else changes.
v7 docstring follows.
"V1 v7 (Figure 2, paper v19): as v6, with the wrong-label chip relabelled "Don't 3 · hurts" (was "Do 3 · hurts",
which read as if the audit rule hurt; review v11 R3 W6). Nothing else changes. v6 docstring:
V1 v6 (Figure 2, section 2.1): as v5, with the post-call share chip relabelled "Don't 2 · observed".

    python experiments/plot_v1_anatomy_v6.py

Change from plot_v1_anatomy_v5.py (paper/changes_v18.md): the post-call share lever belongs to Don't 2 of the
paper's Table 2 (state no unmeasured shares), so its chip now reads "Don't 2 · observed" instead of "Don't 5 · observed".
Nothing else changes. The v5 docstring follows.

V1 v5 (Figure 2, section 2.1): "Where each lever plugs in", with the Do / Don't rule labels of paper v14 section 9.

    python experiments/plot_v1_anatomy_v5.py

Changes from plot_v1_anatomy.py (paper/changes_v14.md, "Figure redraws needed", item 2):
  * the numbered circles 1-7 are gone; each chip carries the rule label of section 9 ("Don't 1 · within ±2",
    "Don't 2 · helps only if shares match", "Do 1 · helps", "Do 2 · helps on cryptic ids", "Do 3 · hurts",
    "Don't 5 · observed"); "0 no effect" becomes "within ±2" (audit_v8 M-5);
  * the definition is drawn on a cryptic id (opt_17, illustrative), not on the readable name top_up_failed;
  * the post-call lever multiplies by re-estimated class shares (Don't 5); dashed chips say "observed", not
    "exploratory";
  * the request column is narrower so that the labels and the longer chips fit.

The request is the flagship Banking77 item (paper/worked_examples/flagship_banking77.json), with the real wire field
names. Each lever's text is real: the persona prefix and companion question are the confirmatory arms' strings
(paper_v7 Appendix H, via the persona and flagship JSONs where possible), the definition is the blind Banking77
definition of top_up_failed (registry_post/datasets/b77full_blind_defs.json), and the swapped label is the flagship's
own T4a request. The levers are shown together for illustration; each tested arm changes one of them.
Six levers inside the vendor band, one after the call. Chips say "+ helps / 0 no effect / - hurts" in words;
exploratory chips are dashed. No accuracy numbers (they live in Figure 1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

use_data("visuals_data_v5.csv")

WE = ROOT / "paper" / "worked_examples"
d = json.loads((WE / "flagship_banking77.json").read_text(encoding="utf-8"))
R = d["requests"]
gold = d["gold"]
q = R["2_retrieved_examples"]["wire_request"]["questions"]["q"]
crit_ex = q["criteria"][gold]
swap_lab = d["corruption"]["labels_shown_instead"][0]
swap_val = R["3_top3_relabelled"]["wire_request"]["questions"]["q"]["criteria"][swap_lab]
defs = json.loads((ROOT / "registry_post" / "datasets" / "b77full_blind_defs.json").read_text(encoding="utf-8"))["definitions"]
def_lab = R["1_bare"]["argmax"]                     # top_up_failed
def_val = defs[def_lab]
persona = json.loads((WE / "persona_tweets_1.json").read_text(encoding="utf-8"))
P = R["2_retrieved_examples"]["probabilities"]
n_opt = int(v("we_flag_n_options"))
assert n_opt == len(q["criteria"])

# exact strings of the confirmatory arms (paper_v7 Appendix H); cross-checked against the persona worked example
PERSONA = "You are a senior expert analyst with twenty years of experience."
assert PERSONA in json.dumps(persona, ensure_ascii=False), "persona text not found in persona_tweets_1.json"
SHARES = "Approximate share of past cases by option: "
COMPANION = "Does the text contain a question?"

W, H = 7.2, 3.9
fig, ax = canvas(W, H)
BAND_X1 = 3.9
FX, VX, VX1 = 0.16, 1.64, 3.82       # field name, value start, value end
LX, CHIP_R = 4.06, 7.14              # lever label x, chips right edge
CRYPTIC = "opt_17"                   # illustrative cryptic id (paper v14 Figure 2 alt text)
PITCH = 0.2

ax.add_patch(Rectangle((0.04, 1.02), BAND_X1 - 0.04, H - 1.06, fc=VENDOR_BAND, ec="none", zorder=0))
txt(ax, 0.12, H - 0.15, "Sent to the vendor: one request", weight="semibold")
txt(ax, 0.12, 0.78, "Returned", weight="semibold")


def field(y, name, caption):
    txt(ax, FX, y, name, size=T_MONO, family=MONO)
    txt(ax, FX, y - 0.15, caption, size=T_FLOOR, color=MUTED)


def band(y, color):
    ax.add_patch(Rectangle((VX - 0.04, y - PITCH / 2 + 0.015), VX1 - VX + 0.06, PITCH - 0.03, fc=tint(color, 0.15),
                           ec="none", zorder=1))


def fit(s, x0, x1, size=T_NOTE, family=None):
    """Draw s from x0, cutting it with an ellipsis so it ends before x1."""
    t = txt(ax, x0, 0, s, size=size, family=family)
    while ext(t).x1 > x1 and len(s) > 4:
        s = s[:-2].rstrip() + "…"
        if s.endswith("……"):
            s = s[:-1]
        t.set_text(s)
    return t


def kv(y, key, value, value_color=INK):
    t = txt(ax, VX, y, key + ":", size=T_MONO, family=MONO)
    x = ext(t).x1 + 0.06
    tv = fit(value, x, VX1)
    tv.set_y(y)
    tv.set_color(value_color)


levers = []  # (y, n, label, chip text, colour, dashed, extra chip)
y = H - 0.45
# state
field(y, "state", "the text")
fit(f"“{d['state']}”", VX, VX1).set_y(y)
y -= 0.42
# instructions
field(y, "questions.q.instructions", "the question")
band(y, GREY)
fit(f"[{PERSONA}] ", VX, VX1, size=T_NOTE).set_y(y)
levers.append((y, 1, "Persona, politeness, capitals", "Don't 1 · within ±2", GREY, False, None))
y -= PITCH
fit(f"“{q['instructions']}”", VX, VX1).set_y(y)
y -= PITCH
band(y, VERM)
fit(f"[+ “{SHARES}…”]", VX, VX1).set_y(y)
levers.append((y, 2, "Class-share sentence", "Don't 2 · hurts if shares are wrong", VERM, False, None))
y -= 0.36
# criteria
field(y, "questions.q.criteria", "options and descriptions")
band(y, GREEN)
kv(y, gold, crit_ex)
levers.append((y, 3, "Retrieved labelled examples", "Do 1 · helps", GREEN, False, None))
y -= PITCH
band(y, GREEN)
kv(y, CRYPTIC, f"“{def_val}”")
levers.append((y, 4, "One-line description", "Do 2 · helps on unclear names", GREEN, False, None))
y -= PITCH
band(y, VERM)
kv(y, swap_lab, swap_val)
levers.append((y, 5, "Wrong labels on those examples", "Don't 3 · hurts", VERM, False, None))
y -= PITCH
txt(ax, VX, y, f"… {n_opt - 3} more options: null", size=T_MONO, family=MONO, color=MUTED)
y -= 0.36
# extra questions
field(y, "questions.q2 … q8", "more questions")
rbox(ax, VX - 0.04, y - 0.085, VX1 - VX + 0.06, 0.17, ec=MID, fc=WHITE, lw=0.7, dashed=True, r=0.03, z=1)
fit(f"q2: “{COMPANION}”  …", VX, VX1).set_y(y)
levers.append((y, 6, "Extra questions on the same text", "Don't 1 · within ±2", GREY, False, "fewer tokens per answer"))
# returned answer
y_ans = 0.5
arrow(ax, 1.0, 1.0, 1.0, 0.66, lw=0.9)
field(y_ans, "answers.q.probabilities", "one probability per option")
yy = y_ans + 0.1
for name in (gold, R["1_bare"]["argmax"]):
    p = v(f"we_flag_2_retrieved_examples:p:{name}")
    assert p == P.get(name, 0.0)
    txt(ax, VX, yy, ("✓ " if name == gold else "  ") + name, size=T_FLOOR, family=MONO,
        weight="bold" if name == gold else "normal")
    ax.add_patch(Rectangle((VX + 1.42, yy - 0.04), 0.55 * p, 0.08, fc=GREEN, ec="none", zorder=2))
    txt(ax, VX + 1.42 + 0.55 * p + 0.04, yy, f"{p * 100:.0f}%", size=T_FLOOR)
    yy -= 0.15
txt(ax, VX, yy, f"  … {n_opt - 2} more", size=T_FLOOR, family=MONO, color=MUTED)
levers.append((y_ans + 0.03, 7, "After the call: × re-estimated shares", "Don't 2 · observed", GREEN, True, None))

# levers column
for yl, n, label, chip_s, c, dashed, extra in levers:
    if n != 7:
        line(ax, [VX1 + 0.05, LX - 0.06], [yl, yl], color=MUTED, lw=0.5, z=1)
    else:
        line(ax, [VX + 2.28, LX - 0.06], [yl, yl], color=MUTED, lw=0.5, z=1)
    tl = txt(ax, LX, yl, label, size=T_BODY)
    t, (cx0, cw) = chip(ax, 0, yl, chip_s, ec=c, fc=tint(c, 0.15) if c != GREY else WHITE, size=T_FLOOR,
                        dashed=dashed, h=0.15)
    dx = CHIP_R - (cx0 + cw)
    t.set_x(t.get_position()[0] + dx)
    ax.patches[-1].set_x(cx0 + dx)
    if ext(tl).x1 > cx0 + dx - 0.08:
        raise SystemExit(f"lever label runs into its chip: {label!r}")
    if extra:
        t2, (cx2, cw2) = chip(ax, 0, yl - 0.19, extra, ec=c, fc=WHITE, size=T_FLOOR, dashed=True, h=0.15)
        dx2 = CHIP_R - (cx2 + cw2)
        t2.set_x(t2.get_position()[0] + dx2)
        ax.patches[-1].set_x(cx2 + dx2)
        txt(ax, cx2 + dx2 - 0.06, yl - 0.19, "observed:", size=T_FLOOR, color=MUTED, ha="right")

txt(ax, 0.12, 0.08, "Bare call = this request with every option description null and no lever applied. "
    "Levers are shown together here; each tested request changes one.", size=T_FLOOR, color=MUTED)
trace_note("we_flag_n_options", "count of options in the request; drives the '… more options' lines")
save(fig, "v1_anatomy_v9")

