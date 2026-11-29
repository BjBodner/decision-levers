"""V2 v5 (Figure P.1, extended appendix): "How to test a prompt change before you ship it". 3.4 in wide.

    python experiments/plot_v2_protocol_v5.py

Change from plot_v2_protocol_v4.py (paper/changes_v14.md, "Figure redraws needed", item 6; audit_v8 L-4 / M-7):
step 2 reads "Calibrate the rule on content-free edits" (was "... on edits that change nothing"). Nothing else changes.
Reads visuals_data_v5.csv (a superset of v4). Writes experiments/figures/visuals/v2_protocol_v5.{png,pdf} and
v2_protocol_v5_values.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

use_data("visuals_data_v5.csv")

W, H = 3.4, 4.32
fig, ax = canvas(W, H)

n_flag, n_null = int(v("v2_null_flagged")), int(v("v2_null_n"))
r1n, r1p = int(v("run1_tests")), int(v("run1_pass"))
r2n, r2p = int(v("run2_tests")), int(v("run2_pass"))
r3n, r3p = int(v("run3_tests")), int(v("run3_pass"))
r4n, r4p = int(v("run4_tests")), int(v("run4_pass"))
n4 = int(v("run4_n_datasets"))
v("R4_X1a"), v("R4_X1b")  # traced: the two tests that were not shown
t2 = v("T2")

RAIL_X = 0.13
NUM_X = 0.42
TX = 0.6
steps = [  # title, sub-lines, top y, exploratory?
    ("Screen candidate edits on development data", ["Cheap paired comparisons; nothing is claimed yet."], True),
    ("Calibrate the rule on content-free edits",
     [f"With no effect floor, the rule promoted or flagged {n_flag} of {n_null}."], True),
    ("Freeze hypotheses, margins and code", ["Hash every file before the first test call."], None),
    (f"Run 1 on held-out test items: {r1n} tests, {r1p} passed",
     [f"The one that didn't pass: the prompt beat the vote", f"it was predicted to equal ({sgn(t2)} points)."], False),
    (f"Run 2 on items never sent before: {r2n} tests, {r2p} passed",
     ["Not confirmed: that the nearest examples' labels", "matter more than others'."], False),
    (f"Run 3, fresh items of 4 datasets: {r3n} tests, {r3p} passed",
     ["Deposited publicly (a GitHub gist) before the first call.",
      "One pass is uneven: on LEDGAR, ids with definitions",
      f"fell {num(-v('R3_H3b_ledgar'), mode='away')} points below names."], False),
    (f"Run 4, frozen internally: {r4n} tests, {r4p} passed",
     ["Not deposited. Not shown: the local combination at 5",
      f"and at 100 labels per class, on fresh items of {n4} datasets."], False),
]
y = H - 0.14
tops = []
for i, (title, subs, expl) in enumerate(steps):
    tops.append(y)
    # step number in a circle (ink outline)
    ax.add_patch(Circle((NUM_X, y - 0.07), 0.075, fc=WHITE, ec=INK, lw=0.8, zorder=3))
    txt(ax, NUM_X, y - 0.072, str(i + 1), size=T_NOTE, ha="center", weight="semibold")
    txt(ax, TX, y - 0.07, title, size=T_BODY, weight="semibold")
    yy = y - 0.07 - 0.17
    for s in subs:
        txt(ax, TX, yy, s, size=T_NOTE, color=MUTED)
        yy -= 0.15
    if i == 1:  # unit chart: 53 squares, 12 filled
        sq, gap, per_row = 0.068, 0.022, 27
        x0, y0 = TX, yy - 0.02
        for k in range(n_null):
            r_, c_ = divmod(k, per_row)
            filled = k < n_flag
            ax.add_patch(Rectangle((x0 + c_ * (sq + gap), y0 - r_ * (sq + gap) - sq), sq, sq,
                                   fc=INK if filled else WHITE, ec=INK if filled else MID, lw=0.5, zorder=3))
        yy = y0 - 2 * (sq + gap) - 0.06
    y = yy - 0.05
bottom = y + 0.04
# connector line between step circles
line(ax, [NUM_X, NUM_X], [tops[0] - 0.15, tops[-1] + 0.01], color=RULE, lw=0.8, z=1)
# rail: exploratory (steps 1-2, dashed) | confirmatory (steps 4-5, solid); freeze is the boundary
ex_top, ex_bot = tops[0] - 0.02, tops[2] + 0.02
cf_top, cf_bot = tops[3] - 0.02, bottom + 0.02
bar3(ax, RAIL_X + 0.1, ex_bot, ex_top, MUTED, dashed=True)
bar3(ax, RAIL_X + 0.1, cf_bot, cf_top, INK)
txt(ax, RAIL_X, (ex_top + ex_bot) / 2, "exploratory", size=T_FLOOR, color=MUTED, ha="center", rotation=90)
txt(ax, RAIL_X, (cf_top + cf_bot) / 2, "confirmatory", size=T_FLOOR, color=INK, ha="center", rotation=90)
print(f"content bottom at {bottom:.2f} in")
save(fig, "v2_protocol_v5")
