"""Figure 1 v7 (main results, first page): what makes a decision model better or worse, on 8 decision models.

    python experiments/plot_fig1_main_v7.py            # final: experiments/figures/visuals/fig1_main_v7.{png,pdf,_values.csv}
    python experiments/plot_fig1_main_v7.py --draft r1 # review draft: reports/visuals/fig1_v7_rounds/fig1_main_v7_r1.png

Lever ladder: four stacked bands share one zero line; each band has its own symmetric x-scale with labelled ticks.
One sub-row per model: Jev 1.13 (reference estimate on the same items), Jev 1.14 (version anchor) and the six other
decision APIs that completed Run 5. Points are paired accuracy changes with class-cluster 90% intervals.

Every plotted or printed number comes from experiments/results/run5_primary.csv (per-model estimates, intervals and
decisions; Jev 1.13 from the ref_jev113_* columns) and run5_transfer.csv (verdicts). The one count not in a CSV,
"5 of 7 excluding OpenAI's incomplete cells", is from experiments/findings.md section 28, item 4. Each is traced in
fig1_main_v7_values.csv with its source file and line. No API calls.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import (GREEN, VERM, GREY, BLACK, INK, MUTED, RULE, MINUS, ROOT, RES, OUTDIR,  # noqa: E402
                           check_layout, plt)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

DRAFT = sys.argv[sys.argv.index("--draft") + 1] if "--draft" in sys.argv else None

# ------------------------------------------------------------------ data
PRIMARY = RES / "run5_primary.csv"
TRANSFER = RES / "run5_transfer.csv"
FINDINGS = "experiments/findings.md"

with open(PRIMARY, encoding="utf-8", newline="") as f:
    prim = list(csv.DictReader(f))
with open(TRANSFER, encoding="utf-8", newline="") as f:
    trans = list(csv.DictReader(f))

trace: list[dict] = []


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def prow(model: str, test: str) -> tuple[dict, int]:
    for i, r in enumerate(prim):
        if r["model"] == model and r["test"] == test:
            return r, i + 2  # 1-based file line (header is line 1)
    raise KeyError((model, test))


# Order inside each band (top to bottom). Jev first, then the six other APIs that completed Run 5.
MODELS = [
    ("jev-1.13", "Jev 1.13 (reference, same items)"),
    ("jev-1.14", "Jev 1.14"),
    ("decider", "Perplexity Decider v1.2"),
    ("decider-flash", "Perplexity Decider Flash"),
    ("luna-decisions", "OpenAI Decisions (gpt-6-luna)"),
    ("ms-decision-1", "Microsoft-Decision-1"),
    ("d1-ultra", "Liquid d1-ultra"),
    ("kev-4b", "Kev-4B"),
]
OTHERS = [m for m, _ in MODELS if not m.startswith("jev")]

LEVERS = [
    dict(test="R2c", name="Define cryptic option names", sub="one-line definitions vs bare ids (opt_17)",
         color=GREEN, R=100),
    dict(test="R2a", name="Add retrieved examples", sub="20 nearest labelled examples vs none",
         color=GREEN, R=15),
    dict(test="R1", name="Add persona / politeness", sub="a fixed wording line vs none",
         color=GREY, R=8, band=2),
    dict(test="R2b", name="Relabel 3 examples wrongly", sub="3 shown examples, all mislabelled",
         color=VERM, R=80),
]


def point(model: str, test: str) -> dict:
    """Estimate, interval (accuracy points) and status of one model on one test, traced to its source line."""
    if model == "jev-1.13":
        r, line = prow("d1-ultra", test)  # every standard-tier row carries the same Jev 1.13 reference
        lo, hi = json.loads(r["ref_jev113_ci90"])
        d = dict(est=100 * float(r["ref_jev113_estimate"]), lo=100 * lo, hi=100 * hi, decision="reference",
                 filled=True, cols="ref_jev113_estimate, ref_jev113_ci90")
    else:
        r, line = prow(model, test)
        dec = r["decision"]
        d = dict(est=100 * float(r["estimate"]), lo=100 * float(r["ci90_lo"]), hi=100 * float(r["ci90_hi"]),
                 decision=dec, filled=dec in ("confirmed", "confirmed (harm)", "equivalent"),
                 cols="estimate, ci90_lo, ci90_hi, decision")
    d.update(model=model, test=test, line=line)
    return d


def rnd(x: float, nd: int) -> float:
    return round(x, nd)  # Python rounds half to even, as the paper does


def fmt(x: float, nd: int, signed=True) -> str:
    x = rnd(x, nd)
    s = f"{abs(x):.{nd}f}"
    if float(s) == 0:
        return s
    return ("+" if x > 0 else MINUS) + s if signed else (MINUS + s if x < 0 else s)


def verdict(test: str) -> tuple[int, str, int]:
    for i, r in enumerate(trans):
        if r["test"] == test:
            return len(json.loads(r["confirmed_on"])), r["verdict"], i + 2
    raise KeyError(test)


# ------------------------------------------------------------------ figure
W, H = 7.0, 4.25
fig = plt.figure(figsize=(W, H))
R_ = fig.canvas.get_renderer()

LBL_R = 1.98            # right edge of lever labels (in)
PX0, PW = 2.10, 4.66    # plot x-origin and width (in)
TOP, BOT = 3.5, 0.9    # band stack extent (in)
GAP = 0.16
NB = len(LEVERS)
BH = (TOP - BOT - GAP * (NB - 1)) / NB
ZERO_X = PX0 + PW / 2
JEV13, JEV14 = "jev-1.13", "jev-1.14"


def tick_label(t: float) -> str:
    return ("+" if t > 0 else (MINUS if t < 0 else "")) + f"{abs(t):g}"


fig.text(0.06 / W, (H - 0.08) / H, "Information helps, wrong information hurts, wording does nothing",
         fontsize=12, weight="semibold", color=INK, va="top")
# "8 decision models" badge, right of the title
fig.patches.append(FancyBboxPatch(((W - 1.47) / W, (H - 0.3) / H), 1.38 / W, 0.22 / H, transform=fig.transFigure,
                                  boxstyle="round,pad=0,rounding_size=0.012", fc=INK, ec="none"))
fig.text((W - 0.78) / W, (H - 0.19) / H, "8 decision models", fontsize=9.5, weight="semibold", color="white",
         ha="center", va="center")
fig.text(0.06 / W, (H - 0.36) / H,
         "Change in accuracy (points) from one edit to the request: one dot per model, with its 90% interval. "
         "Each band has its own scale.",
         fontsize=8.5, color=MUTED, va="top")
# direction cue on its own line, centred on the shared zero
fig.text((ZERO_X - 0.1) / W, (TOP + 0.07) / H, "← worse", fontsize=9, weight="semibold", color=VERM, ha="right",
         va="bottom")
fig.text((ZERO_X + 0.1) / W, (TOP + 0.07) / H, "better →", fontsize=9, weight="semibold", color=GREEN, ha="left",
         va="bottom")
fig.lines.append(Line2D([ZERO_X / W] * 2, [(TOP + 0.04) / H, (TOP + 0.2) / H], color=INK, lw=0.8,
                        transform=fig.transFigure))

for b, L in enumerate(LEVERS):
    y0 = TOP - (b + 1) * BH - b * GAP
    ax = fig.add_axes([PX0 / W, y0 / H, PW / W, BH / H])
    R = L["R"]
    ax.set_xlim(-R, R)
    n = len(MODELS)
    ax.set_ylim(n - 0.4, -0.6)
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ticks = [-R, -L["band"], 0, L["band"], R] if "band" in L else [-R, 0, R]
    ax.set_xticks(ticks)
    ax.set_xticklabels([tick_label(t) for t in ticks], fontsize=7.5)
    ax.tick_params(axis="x", length=2, pad=1, colors=MUTED)
    for t, lab in zip(ticks, ax.get_xticklabels()):
        if abs(t) == R:   # the band's scale is what the eye should read
            lab.set_color(INK)
            lab.set_fontweight("semibold")
    if L["color"] == VERM:
        ax.axvspan(-R, 0, color="#FBEFE6", lw=0, zorder=0)
    if L["color"] == GREEN:
        ax.axvspan(0, R, color="#E6F4EF", lw=0, zorder=0)
    if "band" in L:
        ax.axvspan(-L["band"], L["band"], color="#E4E4E4", lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    pts = {}
    for k, (m, mlab) in enumerate(MODELS):
        p = point(m, L["test"])
        pts[m] = p
        c = BLACK if m.startswith("jev") else L["color"]
        ax.plot([p["lo"], p["hi"]], [k, k], color=c, lw=1.3, solid_capstyle="butt", zorder=3)
        mk = "s" if m == JEV13 else "o"
        if p["filled"]:
            ax.plot([p["est"]], [k], marker=mk, ms=4.4, mfc=c, mec="white", mew=0.4, zorder=4)
        else:
            ax.plot([p["est"]], [k], marker=mk, ms=4.0, mfc="white", mec=c, mew=1.1, zorder=4)
        trace.append(dict(element=f"point: {L['name']}", lever_test=L["test"], model=mlab,
                          value_pts=rnd(p["est"], 2), ci90_lo_pts=rnd(p["lo"], 2), ci90_hi_pts=rnd(p["hi"], 2),
                          status=p["decision"], source_file=rel(PRIMARY), source_line=p["line"],
                          source_columns=p["cols"]))
    # lever label + colour bar
    yc = y0 + BH / 2
    fig.text(LBL_R / W, (yc + 0.08) / H, L["name"], fontsize=9.5, weight="semibold", color=INK, ha="right",
             va="center")
    fig.text(LBL_R / W, (yc - 0.11) / H, L["sub"], fontsize=7.5, color=MUTED, ha="right", va="center")
    fig.patches.append(Rectangle(((LBL_R + 0.04) / W, (y0 + 0.03) / H), 0.035 / W, (BH - 0.06) / H,
                                 transform=fig.transFigure, fc=L["color"], ec="none"))
    # verdict, written into the band's empty side
    oth = [pts[m] for m in OTHERS]
    lo_p, hi_p = min(oth, key=lambda q: q["est"]), max(oth, key=lambda q: q["est"])
    nd = 0 if max(abs(lo_p["est"]), abs(hi_p["est"])) >= 20 else 1
    a, z = (hi_p, lo_p) if L["test"] == "R2b" else (lo_p, hi_p)
    rng = f"{fmt(a['est'], nd)} to {fmt(z['est'], nd)}"
    jev = f"Jev {fmt(pts[JEV13]['est'], nd)} (1.13), {fmt(pts[JEV14]['est'], nd)} (1.14)"
    nconf, verd, tline = verdict(L["test"])
    cnt = {"R1": f"within ±2 on {nconf} of 7 other APIs",
           "R2c": f"confirmed on {nconf} of 7 other APIs*"}.get(L["test"], f"confirmed on {nconf} of 7 other APIs")
    if L["test"] in ("R2c", "R2a"):
        tx, ha = -0.06 * R, "right"
    elif L["test"] == "R2b":
        tx, ha = 0.06 * R, "left"
    else:
        tx, ha = L["band"] + 0.04 * R, "left"
    ax.text(tx, 0.3, rng + " points", fontsize=10, weight="semibold", color=INK, ha=ha, va="center", zorder=6)
    ax.text(tx, 2.6, "on the 6 other APIs", fontsize=7.5, color=MUTED, ha=ha, va="center", zorder=6)
    ax.text(tx, 4.5, jev, fontsize=7.5, color=INK, ha=ha, va="center", zorder=6)
    ax.text(tx, 6.4, cnt, fontsize=7.5, color=MUTED, ha=ha, va="center", zorder=6)
    for p in (lo_p, hi_p):
        trace.append(dict(element=f"text range: {L['name']}", lever_test=L["test"], model=p["model"],
                          value_pts=rnd(p["est"], nd), ci90_lo_pts="", ci90_hi_pts="", status=p["decision"],
                          source_file=rel(PRIMARY), source_line=p["line"], source_columns="estimate"))
    for m in (JEV13, JEV14):
        p = pts[m]
        trace.append(dict(element=f"text Jev: {L['name']}", lever_test=L["test"], model=m,
                          value_pts=rnd(p["est"], nd), ci90_lo_pts="", ci90_hi_pts="", status=p["decision"],
                          source_file=rel(PRIMARY), source_line=p["line"], source_columns=p["cols"]))
    trace.append(dict(element=f"text count: {L['name']}", lever_test=L["test"], model="7 other APIs",
                      value_pts=nconf, ci90_lo_pts="", ci90_hi_pts="", status=verd, source_file=rel(TRANSFER),
                      source_line=tline, source_columns="confirmed_on (count), verdict"))
    if L["test"] == "R2c":
        trace.append(dict(element="footnote: definitions count without OpenAI's incomplete cells",
                          lever_test="R2c", model="7 other APIs", value_pts=5, ci90_lo_pts="", ci90_hi_pts="",
                          status="still transfers (sensitivity)", source_file=FINDINGS,
                          source_line="section 28, item 4", source_columns="text"))

# ------------------------------------------------------------------ key (two lines)
yk = 0.6


def key_marker(x, mk, fc, ec, ms=4.6):
    fig.lines.append(Line2D([x / W], [yk / H], marker=mk, ms=ms, mfc=fc, mec=ec, mew=1.1, transform=fig.transFigure))


def key_text(x, s, color=INK):
    t = fig.text((x + 0.07) / W, yk / H, s, fontsize=7.5, color=color, va="center")
    return t.get_window_extent(renderer=R_).x1 / fig.dpi + 0.17


x = 0.1
key_marker(x, "s", BLACK, BLACK)
x = key_text(x, "Jev 1.13 (reference, same items)")
key_marker(x, "o", BLACK, BLACK)
x = key_text(x, "Jev 1.14")
key_marker(x, "o", GREY, GREY)
x = key_text(x, "6 other decision APIs (named below)")
key_marker(x, "o", "white", GREY, ms=4.2)
x = key_text(x, "hollow: inconclusive")
yk = 0.42
fig.text(0.06 / W, yk / H, "Rows in every band, top to bottom: Jev 1.13, Jev 1.14, Perplexity Decider v1.2, "
         "Decider Flash, OpenAI Decisions, Microsoft-Decision-1, Liquid d1-ultra, Kev-4B.",
         fontsize=7, color=MUTED, va="center")
fig.text(0.06 / W, 0.25 / H,
         "Filled: confirmed in the model's pre-registered test (grey: within ±2 points; Jev 1.14: a ±3 screen). "
         "90% intervals resample gold classes.",
         fontsize=7, color=MUTED, va="center")
fig.text(0.06 / W, 0.1 / H,
         "*5 of 7 without OpenAI's incomplete cells. Solar Decide failed its pilot and counts as not confirmed.",
         fontsize=7, color=MUTED, va="center")

problems = check_layout(fig, strict=False)

if DRAFT:
    out = ROOT / "reports" / "visuals" / "fig1_v7_rounds"
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"fig1_main_v7_{DRAFT}.png"
    fig.savefig(png, dpi=300, facecolor="white")
    print("draft:", png)
else:
    if problems:
        raise SystemExit("layout problems; final not saved")
    png = OUTDIR / "fig1_main_v7.png"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(OUTDIR / "fig1_main_v7.pdf", facecolor="white")
    cols = ["element", "lever_test", "model", "value_pts", "ci90_lo_pts", "ci90_hi_pts", "status", "source_file",
            "source_line", "source_columns"]
    with open(OUTDIR / "fig1_main_v7_values.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(trace)
    print("wrote", rel(png), "+ .pdf + _values.csv", len(trace), "rows")
