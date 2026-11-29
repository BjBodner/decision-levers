"""V3 (Figure 4, §4): "One question, three requests". The flagship Banking77 worked example, 7.2 in wide.

    python experiments/plot_v3_worked_example.py

One real test question (b77full-test-2966, wording 2 of 2), drawn by the pre-declared seed in
paper/worked_examples/extract_worked_examples.py from the requests that the examples fixed and the swapped labels broke.
Three rows: bare call (wrong) -> + retrieved labelled examples (right) -> same examples with the 3 labels swapped (wrong).
Each row: the payload lines that differ (git-style gutter), and the probabilities of a FIXED option set (correct answer,
the bare call's choice, the swapped-label choice, all other options summed), so mass can be followed across rows.
Two honesty strips: request-level fixed / broken / unchanged counts over all 1,200 and 800 requests
(worked_examples_stats.csv; the build asserts (fixed - broken) / requests == the published estimate).
Payload text is read from the JSON, never retyped. Writes experiments/figures/visuals/v3_worked_example.{png,pdf}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

FLAG = ROOT / "paper" / "worked_examples" / "flagship_banking77.json"
d = json.loads(FLAG.read_text(encoding="utf-8"))
R = d["requests"]
gold = d["gold"]
r1, r2, r3 = R["1_bare"], R["2_retrieved_examples"], R["3_top3_relabelled"]
bare_pick, swap_pick = r1["argmax"], r3["argmax"]
instr = r1["wire_request"]["questions"]["q"]["instructions"]
n_opt = int(v("we_flag_n_options"))
assert n_opt == len(r1["wire_request"]["questions"]["q"]["criteria"])
# numbers come through visuals_data_v2.csv (same values; the JSON is the source file of those rows)
tok = {k: int(v(f"we_flag_{k}:tokens")) for k in R}

W, H = 7.2, 4.88
fig, ax = canvas(W, H)
MONO_CH = 0.0573          # inches per Consolas character at 7.5 pt (measured below and asserted)
DX0, DX1 = 1.34, 4.78     # diff panel
BX_NAME, BX_BAR0, BX_BAR1 = 4.88, 6.44, 6.86   # probability panel: names, bar span
MAXCH = int((DX1 - DX0 - 0.1) / MONO_CH)


def cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 2] + "…" + s[-1]


def wrap(s: str, n: int, indent: str = "    ") -> list[str]:
    out, cur = [], ""
    for tok_ in s.split("; "):
        piece = tok_ if not cur else cur + "; " + tok_
        if len(piece) <= n:
            cur = piece
        else:
            out.append(cur + ";")
            cur = indent + tok_
    out.append(cur)
    return out


# ---------------------------------------------------------------- header: the text and the question
y = H - 0.17
txt(ax, 0.06, y, "the text", size=T_NOTE, color=MUTED)
txt(ax, DX0, y, f"“{d['state']}”", size=T_TITLE, weight="semibold")
y -= 0.22
txt(ax, 0.06, y, "the question", size=T_NOTE, color=MUTED)
txt(ax, DX0, y, f"“{instr}”  ·  {n_opt} options  ·  correct answer: ", size=T_NOTE)
t_last = ext(ax.texts[-1])
txt(ax, t_last.x1 + 0.05, y, gold, size=T_MONO, family=MONO, weight="bold")
line(ax, [0.06, W - 0.06], [y - 0.14, y - 0.14], color=RULE, lw=0.6)
txt(ax, (BX_NAME + BX_BAR1) / 2 + 0.1, y - 0.25, "the model's answer", size=T_NOTE, color=MUTED, ha="center")
txt(ax, (DX0 + DX1) / 2, y - 0.25, "what changes in the request", size=T_NOTE, color=MUTED, ha="center")


# ---------------------------------------------------------------- rows
def diff_lines(rk):
    crit = R[rk]["wire_request"]["questions"]["q"]["criteria"]
    if rk == "1_bare":
        return [(" ", f"{gold}: null"), (" ", f"{bare_pick}: null"), (" ", f"… {n_opt - 2} more options: null")]
    if rk == "2_retrieved_examples":
        val = crit[gold]                      # 'Examples: "a"; "b"; "c"' (real wire text)
        head, rest = val.split(": ", 1)
        parts = rest.split("; ")
        lines = [f"{gold}:", f"  {head}:"]
        for i, part in enumerate(parts):
            lines.append("    " + part + (";" if i < len(parts) - 1 else ""))
        return [("+", cut(s_, MAXCH - 2)) for s_ in lines] + [(" ", f"… {n_opt - 1} more options: null")]
    out = []
    for lab in d["corruption"]["labels_shown_instead"]:
        out.append(("~", cut(f"{lab}: {crit[lab]}", MAXCH - 2)))
    out.append(("-", f"{gold}: null  (true label of all 3)"))
    out.append((" ", f"… {n_opt - 4} more options: null"))
    return out


def probs(rk):
    p = R[rk]["probabilities"]
    keys = [gold, bare_pick, swap_pick]
    shown = [p.get(k, 0.0) for k in keys]
    for k in keys:
        if k in p:
            v(f"we_flag_{rk}:p:{k}")
    other = sum(val for k, val in p.items() if k not in keys)
    return list(zip(keys + [f"other {n_opt - 3} (summed)"], shown + [other]))


rows = [
    ("1_bare", "1 · Bare call", "✗ wrong", BLACK, None),
    ("2_retrieved_examples", "2 · + 3 retrieved\n   labelled examples", "✓ right", GREEN, GREEN),
    ("3_top3_relabelled", "3 · Same examples,\n   3 labels swapped", "✗ wrong", VERM, VERM),
]
y_top = y - 0.42
LINE = 0.135
for rk, title, outcome, bar_c, diff_c in rows:
    dl = diff_lines(rk)
    h = max(len(dl) * LINE + 0.12, 4 * 0.145 + 0.08)
    y0 = y_top - h
    # left: title, outcome, tokens
    txt(ax, 0.06, y_top - 0.1, title, weight="semibold", va="top", linespacing=1.05)
    n_title = title.count("\n") + 1
    yo = y_top - 0.1 - n_title * 0.15 - 0.06
    txt(ax, 0.06, yo, outcome, size=T_NOTE, weight="semibold")
    extra = tok[rk] - tok["1_bare"]
    tk = f"{tok[rk]:,} input tokens" + (f" (+{extra})" if extra else "")
    txt(ax, 0.06, yo - 0.15, tk, size=T_FLOOR, color=MUTED)
    # diff box
    rbox(ax, DX0, y0 + 0.02, DX1 - DX0, h - 0.04, ec=LIGHT, fc="#FAFAFA", lw=0.6, r=0.03, z=1)
    yy = y_top - 0.1
    for g, s in dl:
        if g in "+~":
            ax.add_patch(Rectangle((DX0 + 0.03, yy - LINE / 2), DX1 - DX0 - 0.06, LINE,
                                   fc=tint(diff_c, 0.15), ec="none", zorder=1.5))
        txt(ax, DX0 + 0.06, yy, g, size=T_MONO, family=MONO, color=MUTED if g == " " else INK)
        t = txt(ax, DX0 + 0.06 + 1.6 * MONO_CH, yy, s, size=T_MONO, family=MONO,
                color=MUTED if g in " -" else INK)
        if g == "~":  # underline the swapped label in vermillion
            lab = s.split(":")[0]
            bb = ext(t)
            w_lab = bb.width * len(lab) / len(s)
            line(ax, [bb.x0, bb.x0 + w_lab], [yy - 0.06, yy - 0.06], color=VERM, lw=1.1, z=4)
        yy -= LINE
    # probability bars for a fixed option set
    yb = y_top - 0.12
    for name, p in probs(rk):
        mark = "✓ " if name == gold else ("✗ " if name == R[rk]["argmax"] and not R[rk]["correct"] else "")
        txt(ax, BX_NAME, yb, mark + name, size=T_FLOOR, family=MONO, weight="bold" if name == gold else "normal",
            color=INK if (name == gold or mark) else MUTED)
        ax.add_patch(Rectangle((BX_BAR0, yb - 0.045), (BX_BAR1 - BX_BAR0) * p, 0.09, fc=bar_c, ec="none", zorder=2))
        line(ax, [BX_BAR0, BX_BAR0], [yb - 0.06, yb + 0.06], color=RULE, lw=0.5, z=1)
        txt(ax, BX_BAR0 + (BX_BAR1 - BX_BAR0) * p + 0.04, yb, f"{p * 100:.0f}%", size=T_FLOOR)
        yb -= 0.145
    y_top = y0 - 0.06

# ---------------------------------------------------------------- honesty strips
def strip(y, approach, verb_sentence):
    n = int(v(f"we_{approach}:n_requests"))
    f_, b_ = int(v(f"we_{approach}:fixed")), int(v(f"we_{approach}:broken"))
    rr, ww = int(v(f"we_{approach}:both_right")), int(v(f"we_{approach}:both_wrong"))
    net = v(f"we_{approach}:net_points")
    assert abs(100 * (f_ - b_) / n - v(f"we_{approach}:published_estimate_points")) < 0.005
    txt(ax, DX0, y + 0.16, verb_sentence.format(n=f"{n:,}", items=f"{n // 2:,}", f=f_, b=b_, net=sgn(net)),
        size=T_NOTE)
    x = DX0
    span = W - 0.08 - DX0
    segs = [(f_, GREEN, "fixed"), (b_, VERM, "broken"), (rr, LIGHT, "unchanged, right"), (ww, MID, "unchanged, wrong")]
    below = []
    for cnt, c, lab in segs:
        w = span * cnt / n
        ax.add_patch(Rectangle((x, y - 0.075), max(w - 0.02, 0.01), 0.15, fc=c, ec="none", zorder=2))
        s = f"{cnt} {lab}" if lab.startswith("unchanged") else f"{cnt}"
        if w > 0.55 or (w > 0.2 and not lab.startswith("unchanged")):
            txt(ax, x + 0.04, y, s if w > 0.55 else f"{cnt}", size=T_FLOOR, z=6)
        else:
            below.append((x + w / 2, f"{cnt} {lab}"))
        x += w
    # labels for narrow segments, below the strip, left to right without overlap
    xl = None
    for xc, s in below:
        xs = max(xc - 0.02, (xl or 0) + 0.12)
        line(ax, [xc, xc], [y - 0.08, y - 0.13], color=MUTED, lw=0.5)
        t = txt(ax, xs, y - 0.2, s, size=T_FLOOR, color=INK)
        bb = ext(t)
        if bb.x1 > W - 0.06:
            t.set_ha("right")
            t.set_x(W - 0.06)
            bb = ext(t)
        xl = bb.x1


y_s = y_top - 0.36
txt(ax, 0.06, y_s + 0.16, "All requests", weight="semibold")
txt(ax, 0.06, y_s, "one test question\n× one wording", size=T_FLOOR, color=MUTED, va="top", linespacing=1.05)
strip(y_s, "knn_examples_banking77",
      "Examples vs bare: of {n} requests ({items} questions × 2 wordings), {f} fixed, {b} broken: net {net} points.")
strip(y_s - 0.62, "wrong_labels_banking77",
      "Swapped labels vs clean examples: of {n} requests, {b} broken, {f} fixed: net {net} points.")
src = (f"Banking77 test item {d['dataset']['source_row']} ({d['dataset']['source']}, {d['dataset']['licence']}), drawn by "
       f"seed from {int(v('we_flag_eligible'))} eligible requests · full requests: paper/worked_examples/"
       f"flagship_banking77.json")
txt(ax, 0.06, 0.1, src, size=T_FLOOR, color=MUTED)

# guard the mono width assumption
probe = txt(ax, 0, -5, "x" * 40, size=T_MONO, family=MONO)
w40 = ext(probe).width
probe.remove()
assert abs(w40 / 40 - MONO_CH) < 0.004, w40 / 40
save(fig, "v3_worked_example")
