# fig_crossmodel_v4 (Figure 5, paper v22): three panels; the "Do 2: define cryptic ids" panel (Run 5 R2c, the ids-vs-definitions
# rescue) is dropped, because the author no longer treats the rescue as a main result (2026-11-11). The panels widen to
# fill the same 7.2 in, and the footer loses the +10 threshold sentence. Nothing else changes.
# fig_crossmodel_v3 (Figure 5, paper v20; review v12 R4 W3): the third panel reads "Three wrong labels shown" (was "Do 3:
# three wrong labels", which matched neither Do 3, the audit, nor Don't 3). Nothing else changes.
# fig_crossmodel_v3 (Figure 5): as v1, with the key text "pre-registered test passed" reworded to "planned test passed"
# (paper/changes_v18.md). Nothing else changes. The v1 docstring follows.
"""Figure 7 (paper v15): the four Run 5 tests per model, as dots with 90% class-cluster intervals. 7.2 x 3.1 in.

    python experiments/plot_crossmodel_v1.py

Reads experiments/results/run5_primary.csv only (no API call). For every model it plots the decisive estimate of each
pre-registered test (R1: the lever, persona or politeness, with the larger p, on which the intersection-union test
decides; R2a, R2b, R2c: the pooled estimate) and Jev 1.13's estimate on the same items (the file's
ref_jev113_estimate / ref_jev113_ci90 columns, from Jev 1.13's standard-tier row). Filled = the model's pre-registered
decision passed (R1: within +-2; Jev 1.14: within +-3, a screen); hollow = inconclusive; a black square = Jev 1.13 on
the same items (a reference, not a Run 5 test). Okabe-Ito colours (visuals_style): grey = wording, green =
information added, vermillion = wrong information.

Writes experiments/figures/visuals/fig_crossmodel_v1.{png,pdf} and fig_crossmodel_v1_values.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402
from visuals_style import plt, used  # noqa: E402

NAME = "fig_crossmodel_v4"
SRC = "experiments/results/run5_primary.csv"

rows = list(csv.DictReader(open(RES / "run5_primary.csv", encoding="utf-8")))
get = {(r["model"], r["test"]): r for r in rows}

MODELS = [  # (alias in the CSV, label)
    ("jev-1.13", "Jev 1.13 (same items)"),
    ("jev-1.14", "Jev 1.14 (anchor)"),
    ("decider", "Perplexity Decider v1.2"),
    ("decider-flash", "Perplexity Decider Flash"),
    ("luna-decisions", "OpenAI Decisions (luna)"),
    ("ms-decision-1", "Microsoft-Decision-1"),
    ("d1-ultra", "Liquid d1-ultra"),
    ("kev-4b", "Kev-4B"),
    ("solar-decide", "Upstage Solar Decide"),
]
PANELS = [  # (test, title, colour, xlim, ticks)
    ("R1", "Don't 1: wrappers", GREY, (-4.5, 4.5), [-4, -2, 0, 2, 4]),
    ("R2a", "Do 1: retrieved examples", GREEN, (-2, 16), [0, 5, 10, 15]),
    ("R2b", "Three wrong labels shown", VERM, (-80, 5), [-75, -50, -25, 0]),
]


def trace(key, value, lo, hi, status, locator, note=""):
    used[key] = {"key": key, "value": value, "ci_lo": lo, "ci_hi": hi, "unit": "accuracy points",
                 "status": status, "source_file": SRC, "source_locator": locator, "formula": "100 x estimate",
                 "note": note}


W, H = 7.2, 3.1
fig = plt.figure(figsize=(W, H))
LEFT, PW, GAP, BOT, PH = 1.55, 1.76, 0.14, 0.62, 2.12
ny = len(MODELS)
ys = {m: ny - 1 - i for i, (m, _) in enumerate(MODELS)}

for j, (test, title, col, xlim, ticks) in enumerate(PANELS):
    ax = fig.add_axes([(LEFT + j * (PW + GAP)) / W, BOT / H, PW / W, PH / H])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.7, ny - 0.3)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:+d}".replace("-", MINUS) if t else "0" for t in ticks], fontsize=T_NOTE)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=T_BODY, loc="left", pad=4, weight="semibold")
    if test == "R1":
        ax.axvspan(-2, 2, color=tint(GREY, 0.18), zorder=0, lw=0)
    ax.axvline(0, color=RULE, lw=0.6, zorder=1)
    if test == "R2c":
        ax.axvline(10, color=MUTED, lw=0.6, ls=(0, (3, 1.6)), zorder=1)
    for y in range(ny):
        ax.axhline(y, color="#F2F2F2", lw=0.5, zorder=0)
    for m, label in MODELS:
        y = ys[m]
        if m == "jev-1.13":
            r = get[("d1-ultra", test)]       # Jev 1.13 on the standard-tier items (same for every standard model)
            est = 100 * float(r["ref_jev113_estimate"])
            lo, hi = (100 * x for x in json.loads(r["ref_jev113_ci90"]))
            ax.plot([lo, hi], [y, y], color=BLACK, lw=1.0, zorder=3, solid_capstyle="butt")
            ax.plot(est, y, marker="s", ms=4.2, mfc=BLACK, mec=BLACK, zorder=4, ls="none")
            trace(f"{test}:jev-1.13", est, lo, hi, "reference (Jev 1.13 on the same items)",
                  f"model=d1-ultra; test={test}; columns ref_jev113_estimate, ref_jev113_ci90")
            continue
        r = get[(m, test)]
        if r["estimate"] in ("nan", ""):
            if j == 0:
                ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), y, "dropped at its pilot (HTTP 422)",
                        fontsize=T_FLOOR, color=MUTED, va="center", ha="left")
            trace(f"{test}:{m}", "", "", "", r["decision"], f"model={m}; test={test}",
                  "no response: pilot failed; counts as not confirmed")
            continue
        est, lo, hi = (100 * float(r[c]) for c in ("estimate", "ci90_lo", "ci90_hi"))
        passed = r["decision"].startswith(("confirmed", "equivalent"))
        ax.plot([lo, hi], [y, y], color=col, lw=1.2, zorder=3, solid_capstyle="butt")
        ax.plot(est, y, marker="o", ms=4.4, mfc=col if passed else WHITE, mec=col, mew=1.1, zorder=4, ls="none")
        note = ""
        if m == "jev-1.14" and test == "R1":
            note = "minimal tier: a +-3 screen, not the +-2 claim"
        if m == "luna-decisions" and test == "R2c":
            note = "validity flag: refusals left 123/200 and 167/200 complete items"
        trace(f"{test}:{m}", est, lo, hi, r["decision"], f"model={m}; test={test}; n={r['n_items']}", note)
    if j == 0:
        for m, label in MODELS:
            fig.text((LEFT - 0.08) / W, (BOT + (ys[m] + 0.7) / (ny + 0.4) * PH) / H, label, fontsize=T_NOTE,
                     ha="right", va="center", color=INK)

fig.text(0.1 / W, 0.04 / H, "Accuracy change in points, 90% class-cluster intervals. Filled: the model's "
         "planned test passed; hollow: inconclusive.\nBlack square: Jev 1.13 on the same items (reference). "
         "Grey band: ±2 points.",
         fontsize=T_FLOOR, color=MUTED, ha="left", va="bottom", linespacing=1.3)
save(fig, NAME)
