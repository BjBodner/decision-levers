"""Figure 1 v11 (paper v22): as v10, with three author-approved changes (2026-11-11):
  * the "Define cryptic option names +79" bar is dropped (the ids-vs-definitions rescue is no longer a headline);
  * a harm bar for wrong labels aimed at one rival is added: "Wrong labels piled on one option", the six-vendor
    random-effects mean of Run 8's T2 (one rival minus distinct rivals, fresh items), -6.27 [-8.38, -4.15], from
    experiments/results/r18_random_effects.csv (round 18, exploratory), checked against that file; the caption says
    it is compared with spreading the same wrong labels; transfer count 6 of 6 from run8_transfer.csv (T2);
  * the title returns to the author's original wording, "Surprise! Examples make decision models better (or worse)".
Rows top to bottom: examples (+6), wording (about 0), one rival (-6), 30% pool noise (-13). Same style and checks.

    python experiments/plot_fig1_main_v11.py             # final: experiments/figures/visuals/fig1_main_v11.{png,pdf,_values.csv}

v10 docstring:

Figure 1 v10 (paper v19): as v9, with the constructed-display bar ("3 incorrectly labeled examples", Run 5 R2b,
-27.65) replaced by the realistic pool-noise cost, labelled "30% incorrectly labeled examples in the pool": the
six-vendor random-effects mean of Run 8's N1 (30% confusable pool noise minus the clean pool, fresh items),
-12.62 [-20.91, -4.32], from experiments/results/r18_random_effects.csv (round 18, exploratory; author-approved
change, review v11 item 1). The dict entry is checked against that file. Title, subtitle, style and the
no-footnote rule are unchanged; transfer counts stay in the caption. The v9 docstring follows.

    python experiments/plot_fig1_main_v10.py             # final: experiments/figures/visuals/fig1_main_v10.{png,pdf,_values.csv}

v9:

    python experiments/plot_fig1_main_v9.py              # final: experiments/figures/visuals/fig1_main_v9.{png,pdf,_values.csv}
    python experiments/plot_fig1_main_v9.py --draft r1   # review draft: reports/visuals/fig1_v9_rounds/fig1_main_v9_r1.png
    python experiments/plot_fig1_main_v9.py --draft p1 --preview-placement   # layout preview with the placement bar

ALL BAR VALUES LIVE IN THE `BARS` DICT BELOW. To add the Run 8 placement result, overwrite BARS["placement"] with the
six-API pooled mean (est, lo, hi, n_models=6, source, line) and set include=True. The final build draws only bars with
n_models == 6, so the footnote "Mean over 6 decision APIs" is true of every bar it prints. Until Run 8 lands, the
placement entry holds the Jev 1.13 value (Run 6) and is drawn only in a draft with --preview-placement, which is
stamped PREVIEW and is not for the paper.

Rows, ranked better -> worse on one accuracy axis (points):
  * Run 5 bars = round-17 random-effects mean over the six other APIs that completed Run 5 (r17_run5_mixed.csv,
    "6 completed vendor models"), thin whisker = its 90% interval; "6 of 7" = run5_transfer.csv confirmed_on.
    The script checks the dict against those files, so a stale hand edit fails loudly.
  * wording stub = the same pooled means for the persona and politeness prefixes (both about 0), printed as "≈ 0".
Dropped from v8 (author, 2026-11-10: "still too complicated"): per-model dots, the single-model rows, the stale-shares
row, the badge, the tick axis and the second footnote line.
Every plotted or printed number is traced in fig1_main_v9_values.csv with its source file and line. No API calls.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import GREEN, VERM, INK, MUTED, MINUS, ROOT, RES, OUTDIR, check_layout, plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

DRAFT = sys.argv[sys.argv.index("--draft") + 1] if "--draft" in sys.argv else None
PREVIEW = "--preview-placement" in sys.argv
if PREVIEW and not DRAFT:
    raise SystemExit("--preview-placement is for drafts only (it may draw a bar that is not a 6-API mean)")

# ================================================================== THE BAR VALUES (edit here)
# est / lo / hi in accuracy points; lo-hi = 90% interval; n_models = APIs averaged; source = file + 1-based line.
R17 = "experiments/results/r17_run5_mixed.csv"
R18 = "experiments/results/r18_random_effects.csv"
BARS = {
    # v11: dropped from the figure (author, 2026-11-11); kept here, not drawn, so the trace records it.
    "definitions": dict(label="Define cryptic option names", color="green", est=78.65, lo=71.92, hi=85.37,
                        n_models=6, source=R17, line=10, lever="R2c definitions (> +10)", test="R2c", include=False),
    # v11: wrong labels all on one rival minus the same wrong labels spread over distinct rivals (Run 8 T2).
    "one_rival": dict(label="Wrong labels piled on one option", color="verm", est=-6.27, lo=-8.38, hi=-4.15,
                      n_models=6, source=R18, line=7, lever=None, r18_test="T2", test8="T2", include=True),
    "examples": dict(label="Add retrieved examples", color="green", est=5.64, lo=2.02, hi=9.26,
                     n_models=6, source=R17, line=6, lever="R2a retrieved examples", test="R2a", include=True),
    # v10: the realistic pool-noise cost replaces the constructed display (Run 5 R2b, -27.65, dropped).
    "pool_noise": dict(label="30% incorrectly labeled examples in the pool", color="verm", est=-12.62, lo=-20.91,
                       hi=-4.32, n_models=6, source=R18, line=2, lever=None, r18_test="N1", test8="N1", include=True),
    # TEMPORARY (Jev 1.13 only, Run 6 A X3b class clusters): one-rival penalty with the wrong examples inside the
    # option descriptions; 1.95x the separate-block penalty (-6.77, run6_primary.csv line 3); excess P3 = +6.42
    # [+4.95, +7.88]. Replace with the Run 8 six-API mean, then set include=True.
    "placement": dict(label="Twice as bad inside a description", color="verm", est=-13.20, lo=-14.74, hi=-11.72,
                      big="×2", n_models=1, source="experiments/results/run6_secondary.csv", line=19,
                      lever=None, test=None, include=False),
}
WORDING = {  # grey stub, printed as "≈ 0"
    "persona": dict(est=-0.15, lo=-0.84, hi=0.54, n_models=6, source=R17, line=2, lever="R1 persona"),
    "politeness": dict(est=-0.19, lo=-0.76, hi=0.38, n_models=6, source=R17, line=4, lever="R1 politeness"),
}
ORDER = ["examples", "WORDING", "one_rival", "pool_noise", "placement"]   # top to bottom (v11)
# ==================================================================

# ------------------------------------------------------------------ data
T5, MIX = RES / "run5_transfer.csv", RES / "r17_run5_mixed.csv"
RE18, T8 = RES / "r18_random_effects.csv", RES / "run8_transfer.csv"


def load(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


trans, mix, re18, trans8 = load(T5), load(MIX), load(RE18), load(T8)
trace: list[dict] = []


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def tr(element, value, src, line, cols, lo="", hi="", status="", model="", formula=""):
    trace.append(dict(element=element, model=model, value_pts=value, ci90_lo_pts=lo, ci90_hi_pts=hi, status=status,
                      source_file=rel(src), source_line=line, source_columns=cols, formula=formula))


def find(rows, **kw) -> tuple[dict, int]:
    for i, r in enumerate(rows):
        if all(r[k] == v for k, v in kw.items()):
            return r, i + 2  # 1-based file line, header is line 1
    raise KeyError(kw)


def pooled(lever: str) -> dict:
    r, line = find(mix, lever=lever, models="6 completed vendor models")
    lo, hi = (float(s) for s in r["ci90_random_effects_pts (t, M-1 df)"].strip("[]").split(","))
    return dict(est=float(r["pooled_effect_pts"]), lo=lo, hi=hi, line=line, n=int(r["n_models"]))


def n_confirmed(test: str) -> tuple[int, int, str]:
    r, line = find(trans, test=test)
    return len(json.loads(r["confirmed_on"])), line, r["verdict"]


def sg(x: float) -> str:
    s = f"{abs(round(x)):.0f}"   # Python's half-to-even, the paper's rule for frozen-table values
    return s if float(s) == 0 else ("+" if x > 0 else MINUS) + s


COLS = "pooled_effect_pts, ci90_random_effects_pts (t, M-1 df)"
STATUS = "exploratory summary (round 17) of per-model confirmed tests"

COLOR = {"green": GREEN, "verm": VERM}


def check_against_r17(key: str, b: dict):
    """A dict entry that names an r17 lever must match that file to 2 decimals (catches stale hand edits)."""
    pl = pooled(b["lever"])
    got = (round(pl["est"], 2), round(pl["lo"], 2), round(pl["hi"], 2), pl["line"], pl["n"])
    want = (b["est"], b["lo"], b["hi"], b["line"], b["n_models"])
    if got != want:
        raise SystemExit(f"BARS[{key!r}] disagrees with {MIX.name}: dict {want} vs file {got}")


STATUS18 = "exploratory summary (round 18) of six per-model Run 8 tests (fresh items)"


def check_against_r18(key: str, b: dict):
    """A dict entry that names a Run 8 test must match r18_random_effects.csv (6 vendors) to 2 decimals."""
    r, line = find(re18, test=b["r18_test"], models="6 vendor models (Run 8)")
    lo, hi = (float(s) for s in r["ci90_random_effects_pts (t, M-1 df)"].strip("[]").split(","))
    got = (round(float(r["pooled_effect_pts"]), 2), round(lo, 2), round(hi, 2), line, int(r["n_units"]))
    want = (b["est"], b["lo"], b["hi"], b["line"], b["n_models"])
    if got != want:
        raise SystemExit(f"BARS[{key!r}] disagrees with {RE18.name}: dict {want} vs file {got}")


bars = {}
for key, b in BARS.items():
    if b["lever"]:
        check_against_r17(key, b)
    if b.get("r18_test"):
        check_against_r18(key, b)
    show = b["include"] or (PREVIEW and key == "placement")
    if not show:
        why = ("dropped in v11 (author, 2026-11-11): not a headline result" if key == "definitions"
               else f"held for Run 8 (n_models = {b['n_models']})")
        tr(f"not drawn: {b['label']}", b["est"], ROOT / b["source"], b["line"], "estimate, ci90_lo, ci90_hi",
           lo=b["lo"], hi=b["hi"], status=why,
           model=f"{b['n_models']} API(s)", formula=f"{b.get('big', '')} kept out of the final")
        continue
    if not PREVIEW and b["n_models"] != 6:
        raise SystemExit(f"BARS[{key!r}] has n_models={b['n_models']}; the final figure prints only 6-API means")
    b = dict(b, color=COLOR[b["color"]], big=b.get("big") or sg(b["est"]))
    if b.get("test"):
        b["nconf"], tline, verd = n_confirmed(b["test"])
        tr(f"caption count: {b['label']}", b["nconf"], T5, tline, "confirmed_on (count), verdict", status=verd,
           model="7 other APIs", formula="caption only ('6 of 7'); Solar Decide (failed pilot) counts as not confirmed")
    elif b.get("test8"):
        r8, l8 = find(trans8, claim=b["test8"])
        b["nconf"] = len(json.loads(r8["confirmed_joint"]))
        tr(f"caption count: {b['label']}", b["nconf"], T8, l8, "confirmed_joint (count), verdict", status=r8["verdict"],
           model="6 other APIs (Run 8)", formula="caption only ('6 of 6', one correction across models)")
    else:
        b["nconf"] = None
    bars[key] = b
    r18 = bool(b.get("r18_test"))
    tr(f"bar + big number + whisker: {b['label']}", b["est"], ROOT / b["source"], b["line"],
       "pooled_effect_pts, ci90_random_effects_pts (t, M-1 df)" if (b["lever"] or r18) else "estimate, ci90_lo, ci90_hi",
       lo=b["lo"], hi=b["hi"],
       status=STATUS if b["lever"] else (STATUS18 if r18 else "PREVIEW ONLY"),
       model=f"{b['n_models']} other APIs (random effects)" if (b["lever"] or r18) else f"{b['n_models']} API(s)",
       formula=f"printed as {b['big']}")

for key, w in WORDING.items():
    check_against_r17(key, w)
    tr(f"wording stub: {w['lever']}", w["est"], MIX, w["line"], COLS, lo=w["lo"], hi=w["hi"], status=STATUS,
       model="6 other APIs (random effects)", formula="printed as '≈ 0' (no bar, no interval drawn)")
assert all(abs(w["est"]) < 0.5 and -1 < w["lo"] and w["hi"] < 1 for w in WORDING.values())
n1, l1, v1 = n_confirmed("R1")
tr("not printed: wording equivalence count", n1, T5, l1, "confirmed_on (count), verdict", status=v1,
   model="7 other APIs", formula="caption only: wording is equivalent on 4 of 7 (partially transfers)")

# ------------------------------------------------------------------ layout (inches)
TITLE = "Surprise! Examples make decision models better (or worse)"   # the author's original wording (v11, 2026-11-11)
SUB = "Changes in accuracy averaged over 6 decision APIs"
FOOT = "Whiskers: 90% interval. Means pooled post hoc; details in Section 6."   # transfer counts: caption only
rows = [k for k in ORDER if k == "WORDING" or k in bars]
ROW_H = 0.52
W, H = 7.0, (1.26 if PREVIEW else 1.08) + ROW_H * len(rows)   # no footnote in the final: it lives in the caption
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def T(x, y, s, size=10.0, color=INK, ha="left", va="center", weight="normal", z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight, zorder=z, **kw)


M = 0.12              # outer margin
GAP = 0.14            # label to zero line
NUM_W = 0.70          # room kept for a big number beyond a whisker
LBL_PT, NUM_PT = 12.5, 22
WORD_LABEL = "Persona or polite wording"


def width_in(s: str, size: float, weight="semibold") -> float:
    t = T(0, 0, s, size=size, weight=weight)
    w = t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


# diverging labels: a row's label sits beside the zero line, on the side away from its bar
left_labels = [WORD_LABEL] + [b["label"] for b in bars.values() if b["est"] >= 0]
ZX = M + max(width_in(s, LBL_PT) for s in left_labels) + GAP
VMIN = min(b["lo"] for b in bars.values())   # outer whisker ends
VMAX = max(b["hi"] for b in bars.values())
S = min((W - M - NUM_W - ZX) / VMAX, (ZX - M - NUM_W) / -VMIN)   # inches per point


def X(v: float) -> float:
    return ZX + v * S


ROW_TOP = H - 0.90
BAR_H = 0.32

T(M, H - 0.24, TITLE, size=13.5, weight="bold")
T(M, H - 0.53, SUB, size=10.5, color=MUTED)
T(ZX - 0.08, ROW_TOP + 0.10, "← worse", size=9.5, weight="semibold", color=VERM, ha="right")
T(ZX + 0.08, ROW_TOP + 0.10, "better →", size=9.5, weight="semibold", color=GREEN, ha="left")

y_bot = ROW_TOP - len(rows) * ROW_H
ax.plot([ZX, ZX], [y_bot + 0.04, ROW_TOP - 0.02], color=INK, lw=1.0, zorder=3)

for i, key in enumerate(rows):
    y = ROW_TOP - (i + 0.5) * ROW_H
    r = bars.get(key)
    if key == "WORDING":
        T(ZX - GAP, y, WORD_LABEL, size=LBL_PT, weight="semibold", color=MUTED, ha="right")
        ax.add_patch(FancyBboxPatch((ZX - 0.05, y - 0.05), 0.10, 0.10, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=MUTED, ec="none", zorder=4))   # a "bar" too small to see: about 0
        T(ZX + 0.16, y, "≈ 0", size=NUM_PT - 3, weight="bold", color=MUTED, ha="left")
        continue
    pos = r["est"] > 0
    T(ZX - GAP if pos else ZX + GAP, y, r["label"], size=LBL_PT, weight="semibold", ha="right" if pos else "left")
    x0, x1 = sorted((ZX, X(r["est"])))
    ax.add_patch(Rectangle((x0, y - BAR_H / 2), x1 - x0, BAR_H, fc=r["color"], ec="none", zorder=3))
    ax.plot([X(r["lo"]), X(r["hi"])], [y, y], color=INK, lw=1.0, zorder=5, solid_capstyle="butt")
    for v in (r["lo"], r["hi"]):
        ax.plot([X(v)] * 2, [y - 0.05, y + 0.05], color=INK, lw=1.0, zorder=5)
    if pos:
        T(X(r["hi"]) + 0.08, y, r["big"], size=NUM_PT, weight="bold", color=r["color"], ha="left")
    else:
        T(X(r["lo"]) - 0.08, y, r["big"], size=NUM_PT, weight="bold", color=r["color"], ha="right")

if PREVIEW and bars.get("placement", {}).get("n_models") != 6:   # the stamp replaces the footnote: not for the paper
    T(M, 0.15, "PREVIEW, NOT FOR THE PAPER: the last bar is not yet a 6-API mean (waits for Run 8)", size=8.5,
      color=VERM, weight="bold")
# final: no footnote in the image; FOOT text is in reports/visuals/fig1_v9_caption.md

problems = check_layout(fig, strict=False)

if DRAFT:
    out = ROOT / "reports" / "visuals" / "fig1_v9_rounds"
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"fig1_main_v9_{DRAFT}.png"
    fig.savefig(png, dpi=300, facecolor="white")
    print("draft:", png, "| layout problems:", len(problems))
else:
    if problems:
        raise SystemExit("layout problems; final not saved")
    png = OUTDIR / "fig1_main_v11.png"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(OUTDIR / "fig1_main_v11.pdf", facecolor="white")
    cols = ["element", "model", "value_pts", "ci90_lo_pts", "ci90_hi_pts", "status", "source_file", "source_line",
            "source_columns", "formula"]
    with open(OUTDIR / "fig1_main_v11_values.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(trace)
    print("wrote", rel(png), "+ .pdf + _values.csv", len(trace), "rows")
