"""Figure 1 v8 (first-page hero): the edits that move a decision model, better or worse.

    python experiments/plot_fig1_main_v8.py            # final: experiments/figures/visuals/fig1_main_v8.{png,pdf,_values.csv}
    python experiments/plot_fig1_main_v8.py --draft r1 # review draft: reports/visuals/fig1_v8_rounds/fig1_main_v8_r1.png

One shared accuracy axis (points), one bold bar per lever, small dots for single models.
  * Run 5 levers (definitions, retrieved examples, wrong labels): bar = round-17 random-effects mean over the six other
    APIs that completed Run 5 (r17_run5_mixed.csv, "6 completed vendor models"), whisker = its 90% interval; dots =
    each model's paired estimate (run5_primary.csv; Jev 1.13 from the ref_jev113_* columns), Jev in black.
  * Placement (Jev 1.13 only): one-rival penalty in a separate block (run6_primary.csv P2) and inside the option
    descriptions (run6_secondary.csv, A X3b, class clusters); "x2" is their ratio.
  * Stale shares (Jev 1.13 only, observed): run7_primary.csv E7a, hollow.
  * Wording aside: range of the Run 5 R1 estimates over all 8 models (run5_primary.csv).
Every plotted or printed number is traced in fig1_main_v8_values.csv with its source file and line. No API calls.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import (GREEN, VERM, BLACK, INK, MUTED, RULE, MINUS, ROOT, RES, OUTDIR,  # noqa: E402
                           check_layout, plt, tint)
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

DRAFT = sys.argv[sys.argv.index("--draft") + 1] if "--draft" in sys.argv else None

# ------------------------------------------------------------------ data
P5, T5, MIX = RES / "run5_primary.csv", RES / "run5_transfer.csv", RES / "r17_run5_mixed.csv"
P6, S6, P7 = RES / "run6_primary.csv", RES / "run6_secondary.csv", RES / "run7_primary.csv"


def load(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


prim, trans, mix, p6, s6, p7 = (load(p) for p in (P5, T5, MIX, P6, S6, P7))
trace: list[dict] = []


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def tr(element, value, src, line, cols, lo="", hi="", status="", model="", formula=""):
    trace.append(dict(element=element, model=model, value_pts=value, ci90_lo_pts=lo, ci90_hi_pts=hi, status=status,
                      source_file=rel(src) if isinstance(src, Path) else src, source_line=line,
                      source_columns=cols, formula=formula))


def find(rows, **kw) -> tuple[dict, int]:
    for i, r in enumerate(rows):
        if all(r[k] == v for k, v in kw.items()):
            return r, i + 2  # 1-based file line, header is line 1
    raise KeyError(kw)


MODELS = ["jev-1.13", "jev-1.14", "decider", "decider-flash", "luna-decisions", "ms-decision-1", "d1-ultra", "kev-4b"]
NAMES = {"jev-1.13": "Jev 1.13", "jev-1.14": "Jev 1.14", "decider": "Perplexity Decider v1.2",
         "decider-flash": "Perplexity Decider Flash", "luna-decisions": "OpenAI Decisions",
         "ms-decision-1": "Microsoft-Decision-1", "d1-ultra": "Liquid d1-ultra", "kev-4b": "Kev-4B"}


def model_point(model: str, test: str) -> dict:
    if model == "jev-1.13":
        r, line = find(prim, model="d1-ultra", test=test)  # every standard-tier row carries Jev 1.13's reference
        lo, hi = json.loads(r["ref_jev113_ci90"])
        d = dict(est=100 * float(r["ref_jev113_estimate"]), lo=100 * lo, hi=100 * hi, status="reference",
                 cols="ref_jev113_estimate, ref_jev113_ci90")
    else:
        r, line = find(prim, model=model, test=test)
        d = dict(est=100 * float(r["estimate"]), lo=100 * float(r["ci90_lo"]), hi=100 * float(r["ci90_hi"]),
                 status=r["decision"], cols="estimate, ci90_lo, ci90_hi, decision")
    d.update(model=model, line=line)
    return d


def pooled(lever: str) -> dict:
    r, line = find(mix, lever=lever, models="6 completed vendor models")
    lo, hi = (float(s) for s in r["ci90_random_effects_pts (t, M-1 df)"].strip("[]").split(","))
    return dict(est=float(r["pooled_effect_pts"]), lo=lo, hi=hi, tau=float(r["between_model_sd_tau_pts"]), line=line)


def n_confirmed(test: str) -> tuple[int, int, str]:
    r, line = find(trans, test=test)
    return len(json.loads(r["confirmed_on"])), line, r["verdict"]


def rnd(x: float, nd: int) -> float:
    return round(x, nd)  # Python's half-to-even, the paper's rule for frozen-table values


def sg(x: float, nd: int = 0) -> str:
    s = f"{abs(rnd(x, nd)):.{nd}f}"
    return s if float(s) == 0 else ("+" if x > 0 else MINUS) + s


RUN5 = [  # (test, r17 lever name, label, sub-label, colour)
    ("R2c", "R2c definitions (> +10)", "Define cryptic option names", "one-line definitions vs bare ids", GREEN),
    ("R2a", "R2a retrieved examples", "Add retrieved examples", "20 nearest labelled examples vs none", GREEN),
    ("R2b", "R2b three wrong labels", "Relabel 3 examples wrongly", "3 shown examples, all mislabelled", VERM),
]
levers = []
for test, mname, label, sub, col in RUN5:
    pl = pooled(mname)
    pts = [model_point(m, test) for m in MODELS]
    nconf, tline, verd = n_confirmed(test)
    levers.append(dict(kind="run5", test=test, label=label, sub=sub, color=col, pooled=pl, pts=pts, nconf=nconf))
    big = sg(pl["est"])
    tr(f"bar + big number: {label}", rnd(pl["est"], 2), MIX, pl["line"],
       "pooled_effect_pts, ci90_random_effects_pts (t, M-1 df)", lo=pl["lo"], hi=pl["hi"],
       status="exploratory summary (round 17) of per-model confirmed tests", model="6 other APIs (random effects)",
       formula=f"printed as {big}")
    for p in pts:
        tr(f"dot: {label}", rnd(p["est"], 2), P5, p["line"], p["cols"], lo=rnd(p["lo"], 2), hi=rnd(p["hi"], 2),
           status=p["status"], model=NAMES[p["model"]])
    tr(f"count: {label}", nconf, T5, tline, "confirmed_on (count), verdict", status=verd, model="7 other APIs",
       formula="Solar Decide (failed pilot) counts as not confirmed")

# placement (Run 6, Jev 1.13): one-rival penalty in a separate block vs inside the option descriptions
r_blk, l_blk = find(p6, test="P2")
r_in, l_in = find(s6, test="A X3b: mean_k (S_k - R_k), k = 2, 3 (cached)", scheme="class")
r_ix, l_ix = find(p6, test="P3")
blk = dict(est=100 * float(r_blk["estimate"]), lo=100 * float(r_blk["ci90_lo"]), hi=100 * float(r_blk["ci90_hi"]))
ins = dict(est=100 * float(r_in["estimate"]), lo=100 * float(r_in["ci90_lo"]), hi=100 * float(r_in["ci90_hi"]))
ratio = ins["est"] / blk["est"]
tr("bar: wrong examples in a separate block (one-rival penalty)", rnd(blk["est"], 2), P6, l_blk,
   "estimate, ci90_lo, ci90_hi, decision", lo=rnd(blk["lo"], 2), hi=rnd(blk["hi"], 2), status=r_blk["decision"],
   model="Jev 1.13")
tr("bar: wrong examples inside the option descriptions (one-rival penalty)", rnd(ins["est"], 2), S6, l_in,
   "estimate, ci90_lo, ci90_hi (scheme = class)", lo=rnd(ins["lo"], 2), hi=rnd(ins["hi"], 2),
   status="secondary (cached Run 4 arm A); the A - B difference is P3", model="Jev 1.13")
tr("big number: x2 inside a description", rnd(ratio, 2), "derived", f"{rel(S6)}:{l_in} / {rel(P6)}:{l_blk}",
   "estimate / estimate", status="derived ratio", model="Jev 1.13", formula=f"{ins['est']:.2f} / {blk['est']:.2f}")
tr("support: excess inside descriptions (P3, confirmed)", rnd(100 * float(r_ix["estimate"]), 2), P6, l_ix,
   "estimate, ci90_lo, ci90_hi, decision", lo=rnd(100 * float(r_ix["ci90_lo"]), 2),
   hi=rnd(100 * float(r_ix["ci90_hi"]), 2), status=r_ix["decision"][:40], model="Jev 1.13",
   formula="not printed; licenses the filled marker")
r_e6, l_e6 = find(p7, test="E6a")
tr("caption: Run 7 E6a (excess from the rival's own description)", rnd(100 * float(r_e6["estimate"]), 2), P7, l_e6,
   "estimate, ci90_lo, ci90_hi, decision", lo=rnd(100 * float(r_e6["ci90_lo"]), 2),
   hi=rnd(100 * float(r_e6["ci90_hi"]), 2), status=r_e6["decision"], model="Jev 1.13", formula="caption only")

# stale shares (Run 7 E7a, Jev 1.13, observed only)
r_st, l_st = find(p7, test="E7a")
stale = dict(est=100 * float(r_st["estimate"]), lo=100 * float(r_st["ci90_lo"]), hi=100 * float(r_st["ci90_hi"]))
tr("bar + big number: stale class shares", rnd(stale["est"], 2), P7, l_st, "estimate, ci90_lo, ci90_hi, decision",
   lo=rnd(stale["lo"], 2), hi=rnd(stale["hi"], 2), status=r_st["decision"], model="Jev 1.13",
   formula=f"printed as {sg(stale['est'])}")

# wording: Run 5 R1 over all 8 models
r1 = [model_point(m, "R1") for m in MODELS]
r1_lo, r1_hi = min(r1, key=lambda q: q["est"]), max(r1, key=lambda q: q["est"])
for p in r1:
    tr("aside: wording dot (and range ends)", rnd(p["est"], 2), P5, p["line"], p["cols"], status=p["status"],
       model=NAMES[p["model"]], formula=f"range end, printed as {sg(p['est'], 1)}" if p in (r1_lo, r1_hi) else "")

# ------------------------------------------------------------------ layout (inches)
TITLE = "Surprise! What you show a decision model makes it better (or worse)"
W, H = 7.0, 3.95
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

VMIN, VMAX = -72.0, 90.0
X0, X1 = 2.55, 6.90
S = (X1 - X0) / (VMAX - VMIN)


def X(v: float) -> float:
    return X0 + (v - VMIN) * S


ZX = X(0)
ROW_TOP = 3.12
ROW_H = 0.44
SEP = 0.12        # gap between the Run 5 rows and the Jev-only rows
BAR_H = 0.18
DOT_DY = -0.15    # dot rug offset below the bar centre
LBL_R = 2.42


def T(x, y, s, size=8.0, color=INK, ha="left", va="center", weight="normal", z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight, zorder=z, **kw)


def row_y(i):
    return ROW_TOP - (i + 0.5) * ROW_H - (SEP if i >= 3 else 0)


# title + subtitle
T(0.08, H - 0.2, TITLE, size=13, weight="bold")
T(0.08, H - 0.46, "Change in accuracy (points) from one edit to the request. "
  "Top three bars: mean of the 6 other APIs (90% interval). Dots: each model.", size=8.3, color=MUTED)

# axis: zero line, light gridlines, ticks under the last row
y_bot = row_y(4) - ROW_H / 2
ax.plot([ZX, ZX], [y_bot + 0.02, ROW_TOP + 0.06], color=INK, lw=0.9, zorder=3)
for t in (-60, -40, -20, 20, 40, 60, 80):
    ax.plot([X(t)] * 2, [y_bot + 0.02, ROW_TOP + 0.02], color="#EDEDED", lw=0.6, zorder=0)
for t in (-60, -40, -20, 0, 20, 40, 60, 80):
    T(X(t), y_bot - 0.03, ("+" if t > 0 else (MINUS if t < 0 else "")) + f"{abs(t)}", size=7.5, color=MUTED,
      ha="center", va="top")
T(ZX - 0.06, ROW_TOP + 0.14, "← worse", size=8.5, weight="semibold", color=VERM, ha="right")
T(ZX + 0.06, ROW_TOP + 0.14, "better →", size=8.5, weight="semibold", color=GREEN, ha="left")
# badge, right of the direction cue
ax.add_patch(FancyBboxPatch((X1 - 1.30, ROW_TOP + 0.03), 1.30, 0.22, boxstyle="round,pad=0,rounding_size=0.05",
                            fc=INK, ec="none", zorder=5))
T(X1 - 0.65, ROW_TOP + 0.14, "8 decision models", size=9, weight="semibold", color="white", ha="center")

# group divider: the last two rows are Jev 1.13 only
yd = row_y(2) - ROW_H / 2 - SEP / 2
ax.plot([0.1, X1], [yd, yd], color=RULE, lw=0.6, ls=(0, (2, 2)), zorder=1)
T(X1, yd - 0.02, "Jev 1.13 only", size=7.5, color=MUTED, ha="right", va="top", style="italic")


def label(i, name, sub):
    y = row_y(i)
    T(LBL_R, y + 0.075, name, size=9.3, weight="semibold", ha="right")
    T(LBL_R, y - 0.095, sub, size=7.5, color=MUTED, ha="right")


def bar(y, v, color, hollow=False, h=BAR_H, z=3):
    x0, x1 = sorted((ZX, X(v)))
    if hollow:
        ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, fc="white", ec=color, lw=1.3, zorder=z))
    else:
        ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, fc=color, ec="none", zorder=z))


def whisker(y, lo, hi, color=INK):
    ax.plot([X(lo), X(hi)], [y, y], color=color, lw=1.0, zorder=5, solid_capstyle="butt")
    for v in (lo, hi):
        ax.plot([X(v)] * 2, [y - 0.045, y + 0.045], color=color, lw=1.0, zorder=5)


# Run 5 rows
for i, L in enumerate(levers):
    y = row_y(i)
    yb = y + 0.035
    label(i, L["label"], f"confirmed on {L['nconf']} of 7 other APIs")
    pl = L["pooled"]
    bar(yb, pl["est"], L["color"])
    whisker(yb, pl["lo"], pl["hi"])
    others = [p for p in L["pts"] if not p["model"].startswith("jev")]
    jevs = [p for p in L["pts"] if p["model"].startswith("jev")]
    for p in others + jevs:   # Jev on top
        c = BLACK if p in jevs else L["color"]
        ax.plot([X(p["est"])], [y + DOT_DY], marker="o", ms=3.6, mfc=c, mec="white", mew=0.5, zorder=4)
    big = sg(pl["est"])
    if abs(pl["est"]) > 20:   # inside the bar, white, at the zero end (clear of the whisker)
        sgn = 1 if pl["est"] > 0 else -1
        T(ZX + sgn * 0.08, yb, big, size=15, weight="bold", color="white", ha="left" if sgn > 0 else "right", z=7)
    else:
        T(X(pl["hi"]) + 0.07, yb, big, size=15, weight="bold", color=L["color"], ha="left", z=7)
    if L["test"] == "R2b":
        T(X(max(p["est"] for p in jevs)) + 0.07, y + DOT_DY, "Jev", size=7.5, weight="semibold", ha="left")

# placement row (Jev 1.13, Runs 6 and 7)
i = 3
y = row_y(i)
label(i, "Wrong labels inside a description", "aimed at one rival · confirmed (Runs 6, 7)")
bar(y + 0.07, blk["est"], tint(VERM, 0.45), h=0.12)
bar(y - 0.065, ins["est"], VERM, h=0.12)
T(ZX + 0.06, y + 0.07, f"in a separate block {sg(blk['est'], 1)}", size=7.5, color=MUTED, ha="left")
T(ZX + 0.06, y - 0.065, f"inside the rival's description {sg(ins['est'], 1)}", size=7.5, color=INK, ha="left")
T(X(ins["est"]) - 0.07, y, "×2", size=15, weight="bold", color=VERM, ha="right")

# stale shares row (observed only)
i = 4
y = row_y(i)
label(i, "State last year's class shares", "observed only, item-level (8 classes)")
bar(y, stale["est"], VERM, hollow=True)
whisker(y, stale["lo"], stale["hi"], color=MUTED)
T(X(stale["lo"]) - 0.07, y, sg(stale["est"]), size=15, weight="bold", color=VERM, ha="right")

# wording aside: a slim grey row under the axis, one tick per model sits on zero
ya = y_bot - 0.40
ax.plot([0.1, X1], [ya + 0.19, ya + 0.19], color=RULE, lw=0.6, zorder=1)
T(LBL_R, ya, "Wording (persona, politeness)", size=8.5, weight="semibold", color=MUTED, ha="right")
for p in r1:
    ax.plot([X(p["est"])], [ya], marker="|", ms=7, mew=1.0, color=MUTED, zorder=4)  # ticks: no status claim
T(X(r1_hi["est"]) + 0.1, ya, f"about 0 on all 8 models ({sg(r1_lo['est'], 1)} to {sg(r1_hi['est'], 1)})",
  size=8.5, color=MUTED, ha="left")

# footnotes (2 lines)
T(0.08, 0.19, "Filled: confirmed under class-cluster 90% intervals; hollow: observed only. Black dots: Jev 1.13 and "
  "1.14. Run 5 bars are a post hoc random-effects mean.", size=7, color=MUTED)
T(0.08, 0.07, "Counts are out of 7 other APIs; Solar Decide failed its pilot and counts as not confirmed.",
  size=7, color=MUTED)

problems = check_layout(fig, strict=False)

if DRAFT:
    out = ROOT / "reports" / "visuals" / "fig1_v8_rounds"
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"fig1_main_v8_{DRAFT}.png"
    fig.savefig(png, dpi=300, facecolor="white")
    print("draft:", png, "| layout problems:", len(problems))
else:
    if problems:
        raise SystemExit("layout problems; final not saved")
    png = OUTDIR / "fig1_main_v8.png"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(OUTDIR / "fig1_main_v8.pdf", facecolor="white")
    cols = ["element", "model", "value_pts", "ci90_lo_pts", "ci90_hi_pts", "status", "source_file", "source_line",
            "source_columns", "formula"]
    with open(OUTDIR / "fig1_main_v8_values.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(trace)
    print("wrote", rel(png), "+ .pdf + _values.csv", len(trace), "rows")
