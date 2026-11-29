"""Figure 0 (hero): "Information, not instructions" in two panels.

    python experiments/plot_fig0_hero.py

(a) Phrasing vs information: confirmatory effects (accuracy points, 90% CIs) in three bands.
    * Phrasing (no information): T6 persona / capitals / politeness on tweets and CFPB (6 components) and
      T8 probe first / last (2 components). Component estimates and 90% CIs come from the `components` JSON of
      gate_primary.csv (the pre-registered M0 bootstrap; r10_a1_components.csv M0 reproduces them).
    * Information added: T1a-c retrieval (gate_primary.csv), G2 true shares vs none, pooled (gate2_primary.csv),
      T7a definitions (gate_primary.csv), G4 retrieval prompt vs bare Jev at 5 labels per class
      (vs_bare5 components of G4a / G4b in gate2_primary.csv). The cryptic-id contrast behind T7b
      (cryptic ids bare vs cryptic ids + definitions) is an off-scale arrow, from gate_arms.csv.
    * Information removed: T4a / T4b, three wrong top-neighbour labels (gate_primary.csv).
    Marker shape = confirmatory run (Run 1 circle, Run 2 diamond).

(b) The label budget decides where to combine: accuracy vs labels per class (log x), tweets and CFPB.
    * Solid markers: Run 2 fresh test items at P = 5 and P = 100.
        - retrieval prompt (dense kNN-20) and bare Jev: gate2_descriptive.csv (G2_<ds>_dense5 / _dense100 arms);
        - best local classifier: the highest-accuracy non-Jev comparator per dataset and budget in
          r12_a3_p5_comparators.csv (P = 5) and r12_a4_p100_novendor.csv (P = 100);
        - local combination bare x vote x tuned LR: same two files.
    * Thin grey: development curve (exploratory, dev items): r9_baselines_best.csv, jev_gk20_dense arm,
      `strongest` baseline (3 draws) at P = 1, 5, 20, 100.

Reads only result files (no API calls). Writes
  experiments/figures/fig0_hero.png, experiments/figures/fig0_hero.pdf,
  experiments/results/fig0_hero_values.csv (every plotted number), and prints that table.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
FIG = ROOT / "experiments" / "figures"
OUT_PNG = FIG / "fig0_hero.png"
OUT_PDF = FIG / "fig0_hero.pdf"
OUT_CSV = RES / "fig0_hero_values.csv"

OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
DEV_GREY = "#8C8C8C"

BAND_STYLE = {
    "Phrasing (no information)": OKABE["blue"],
    "Information added": OKABE["green"],
    "Information removed": OKABE["verm"],
}
RUN_MARKER = {"Run 1": "o", "Run 2": "D"}
DS_NAME = {"tweetfin": "tweets", "cfpb": "CFPB"}

rows: list[dict] = []  # values table


def pts(v: float) -> str:
    """Signed one-decimal label; values that round to zero print as 0.0 (no '-0.0')."""
    s = f"{v:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s


def rec(**kw):
    rows.append(kw)
    return kw


# ---------------------------------------------------------------------------------------------- panel (a) data
gp = pd.read_csv(RES / "gate_primary.csv").set_index("test")
g2p = pd.read_csv(RES / "gate2_primary.csv").set_index("test")
arms = pd.read_csv(RES / "gate_arms.csv").set_index("arm")


def comp(df, test, key, value):
    for c in json.loads(df.loc[test, "components"]):
        if c.get(key) == value:
            return c
    raise KeyError(f"{test}: no component {key}={value}")


forest: list[dict] = []
band = "Phrasing (no information)"
for ds in ("tweetfin", "cfpb"):
    for lever, name in (("persona", "persona prefix"), ("caps", "capitals"), ("polite", "politeness")):
        c = comp(gp, "T6", "arm", f"GATE_{ds}_{lever}")
        forest.append(rec(panel="a", band=band, label=f"{name.capitalize()} · {DS_NAME[ds]}", code="T6",
                          run="Run 1", dataset=ds, P="", estimate=100 * c["estimate"],
                          ci90_lo=100 * c["ci90"][0], ci90_hi=100 * c["ci90"][1], n=c["n"],
                          source=f"gate_primary.csv T6 components[{c['arm']}]"))
for arm, name in (("GATE_tweetfin_fan_k8", "first"), ("GATE_tweetfin_fan_k8_last", "last")):
    c = comp(gp, "T8", "arm", arm)
    forest.append(rec(panel="a", band=band, label=f"7 unrelated questions, probe {name} · tweets", code="T8",
                      run="Run 1", dataset="tweetfin", P="", estimate=100 * c["estimate"],
                      ci90_lo=100 * c["ci90"][0], ci90_hi=100 * c["ci90"][1], n=c["n"],
                      source=f"gate_primary.csv T8 components[{arm}]"))


def from_row(df, test, label, code, run, ds, band, fname):
    r = df.loc[test]
    return rec(panel="a", band=band, label=label, code=code, run=run, dataset=ds, P="",
               estimate=100 * r["estimate"], ci90_lo=100 * r["ci90_lo"], ci90_hi=100 * r["ci90_hi"],
               n=int(r["n_items"]), source=f"{fname} {test}")


band = "Information added"
forest.append(from_row(gp, "T1a", "Retrieved labelled examples · Banking77", "T1a", "Run 1", "b77full", band,
                       "gate_primary.csv"))
forest.append(from_row(gp, "T1b", "Retrieved labelled examples · CLINC150", "T1b", "Run 1", "clinc", band,
                       "gate_primary.csv"))
forest.append(from_row(gp, "T1c", "Retrieved labelled examples · tweets", "T1c", "Run 1", "tweetfin", band,
                       "gate_primary.csv"))
for ds, test in (("tweetfin", "G4a"), ("cfpb", "G4b")):
    c = comp(g2p, test, "comp", f"vs_bare5:{ds}")
    forest.append(rec(panel="a", band=band, label=f"Retrieved examples, 5 labels/class · {DS_NAME[ds]}",
                      code=f"G4 vs bare", run="Run 2", dataset=ds, P=5, estimate=100 * c["estimate"],
                      ci90_lo=100 * c["ci90"][0], ci90_hi=100 * c["ci90"][1], n=c["n"],
                      source=f"gate2_primary.csv {test} components[vs_bare5:{ds}]"))
forest.append(from_row(g2p, "G2", "True class shares vs none · tweets + CFPB", "G2", "Run 2",
                       "tweetfin+cfpb", band, "gate2_primary.csv"))
forest.append(from_row(gp, "T7a", "One-line label definitions · MetaTool", "T7a", "Run 1", "metatool", band,
                       "gate_primary.csv"))
a7 = arms.loc["GATE_metatool_c_defs"]
t7b = rec(panel="a", band=band, label="Definitions for cryptic tool ids · MetaTool", code="T7b arms",
          run="Run 1", dataset="metatool_c", P="", estimate=100 * a7["d_acc"], ci90_lo=100 * a7["d_acc_ci90_lo"],
          ci90_hi=100 * a7["d_acc_ci90_hi"], n=int(a7["n"]),
          source="gate_arms.csv GATE_metatool_c_defs d_acc (acc_c -> acc_t); off-scale arrow")
t7b_acc = (100 * a7["acc_c"], 100 * a7["acc_t"])
rec(panel="a", band=band, label="  cryptic ids, no definitions (accuracy %)", code="T7b arms", run="Run 1",
    dataset="metatool_c", P="", estimate=t7b_acc[0], ci90_lo="", ci90_hi="", n=int(a7["n"]),
    source="gate_arms.csv GATE_metatool_c_defs acc_c")
rec(panel="a", band=band, label="  cryptic ids + definitions (accuracy %)", code="T7b arms", run="Run 1",
    dataset="metatool_c", P="", estimate=t7b_acc[1], ci90_lo="", ci90_hi="", n=int(a7["n"]),
    source="gate_arms.csv GATE_metatool_c_defs acc_t")

band = "Information removed"
forest.append(from_row(gp, "T4a", "3 wrong neighbour labels · Banking77", "T4a", "Run 1", "b77full", band,
                       "gate_primary.csv"))
forest.append(from_row(gp, "T4b", "3 wrong neighbour labels · tweets", "T4b", "Run 1", "tweetfin", band,
                       "gate_primary.csv"))

T6_MARGIN = 100 * float(gp.loc["T6", "margin"])
assert abs(T6_MARGIN - 100 * float(gp.loc["T8", "margin"])) < 1e-9

# ---------------------------------------------------------------------------------------------- panel (b) data
gd = pd.read_csv(RES / "gate2_descriptive.csv")
a3 = pd.read_csv(RES / "r12_a3_p5_comparators.csv")
a4 = pd.read_csv(RES / "r12_a4_p100_novendor.csv")
r9 = pd.read_csv(RES / "r9_baselines_best.csv")
g2s = pd.read_csv(RES / "gate2_secondary.csv")


def short_local(name: str) -> str:
    n = name.lower()
    if "centroid" in n:
        return "nearest centroid"
    if "minilm" in n:
        return "fine-tuned MiniLM"
    if "lr" in n:
        return "tuned LR"
    if "vote" in n:
        return "kNN vote"
    return name


conf: dict[str, dict] = {}
for ds in ("tweetfin", "cfpb"):
    arm5 = gd[gd.arm == f"G2_{ds}_dense5"].iloc[0]
    arm100 = gd[gd.arm == f"G2_{ds}_dense100"].iloc[0]
    bare = 100 * arm100["acc_c"]
    assert abs(bare - 100 * arm5["acc_c"]) < 1e-9
    p5, p100 = 100 * arm5["acc_t"], 100 * arm100["acc_t"]
    s3 = a3[(a3.dataset == ds) & a3.comparator.notna()]
    s4 = a4[(a4.dataset == ds) & a4.comparator.notna()]
    # cross-check the prompt accuracy stored in the comparator files
    assert abs(s3.acc_prompt_pts.iloc[0] - p5) < 0.01 and abs(s4.acc_prompt_pts.iloc[0] - p100) < 0.01
    loc3 = s3[~s3.comparator.str.contains("Jev")]
    loc4 = s4[~s4.comparator.str.contains("bare")]
    b3 = loc3.loc[loc3.acc_comparator_pts.idxmax()]
    b4 = loc4.loc[loc4.acc_comparator_pts.idxmax()]
    ens3 = s3[s3.comparator == "bare Jev x vote x tuned LR (P=5)"].iloc[0]
    ens4 = s4[s4.comparator == "bare x vote x tuned LR (G5 ensemble)"].iloc[0]
    ncls = int(g2s[(g2s.test == f"G2_{ds}") & (g2s.scheme == "class")].n_clusters.iloc[0])
    conf[ds] = dict(
        n=int(arm100["n"]), ncls=ncls,
        prompt={5: p5, 100: p100}, bare=bare,
        local={5: b3.acc_comparator_pts, 100: b4.acc_comparator_pts},
        local_name={5: b3.comparator, 100: b4.comparator},
        ens={5: ens3.acc_comparator_pts, 100: ens4.acc_comparator_pts},
    )
    for P, v, src in ((5, p5, f"G2_{ds}_dense5 acc_t"), (100, p100, f"G2_{ds}_dense100 acc_t")):
        rec(panel="b", band="Run 2 (fresh items)", label="Retrieval prompt (Jev kNN-20)", code="", run="Run 2",
            dataset=ds, P=P, estimate=v, ci90_lo="", ci90_hi="", n=int(arm100["n"]),
            source=f"gate2_descriptive.csv {src}")
    for P in (5, 100):
        rec(panel="b", band="Run 2 (fresh items)", label="Bare Jev", code="", run="Run 2", dataset=ds, P=P,
            estimate=bare, ci90_lo="", ci90_hi="", n=int(arm100["n"]),
            source=f"gate2_descriptive.csv G2_{ds}_dense{P} acc_c")
    for P, b, fname in ((5, b3, "r12_a3_p5_comparators.csv"), (100, b4, "r12_a4_p100_novendor.csv")):
        lo, hi = ast.literal_eval(b.acc_comparator_ci90.replace("+", ""))
        rec(panel="b", band="Run 2 (fresh items)", label=f"Best local classifier: {b.comparator}", code="",
            run="Run 2", dataset=ds, P=P, estimate=b.acc_comparator_pts, ci90_lo=lo, ci90_hi=hi, n=int(b.n),
            source=f"{fname} max acc over local comparators")
    for P, e, fname in ((5, ens3, "r12_a3_p5_comparators.csv"), (100, ens4, "r12_a4_p100_novendor.csv")):
        lo, hi = ast.literal_eval(e.acc_comparator_ci90.replace("+", ""))
        rec(panel="b", band="Run 2 (fresh items)", label=f"Local combination: {e.comparator}", code="",
            run="Run 2", dataset=ds, P=P, estimate=e.acc_comparator_pts, ci90_lo=lo, ci90_hi=hi, n=int(e.n),
            source=f"{fname} '{e.comparator}'")

dev: dict[str, pd.DataFrame] = {}
for ds in ("tweetfin", "cfpb"):
    d = r9[(r9.dataset == ds) & (r9.jev_arm == "jev_gk20_dense") & (r9.which == "strongest")].sort_values("P")
    dev[ds] = d
    for _, r in d.iterrows():
        rec(panel="b", band="Development (exploratory)", label="Jev kNN-20 (dense), dev items", code="",
            run="dev", dataset=ds, P=int(r.P), estimate=100 * r.jev_acc, ci90_lo="", ci90_hi="", n=int(r.n),
            source="r9_baselines_best.csv jev_gk20_dense strongest jev_acc")
        rec(panel="b", band="Development (exploratory)", label=f"Strongest baseline, dev items ({r.system})",
            code="", run="dev", dataset=ds, P=int(r.P), estimate=100 * r.base_acc, ci90_lo="", ci90_hi="",
            n=int(r.n), source=f"r9_baselines_best.csv jev_gk20_dense strongest base_acc ({r.n_seeds} draws)")

# ---------------------------------------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11.5, "xtick.labelsize": 10.5,
                     "ytick.labelsize": 10.5, "legend.fontsize": 10, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(16, 7.8))
AX_BOT, AX_TOP = 0.215, 0.795
axA = fig.add_axes([0.215, AX_BOT, 0.300, AX_TOP - AX_BOT])           # forest
axT = fig.add_axes([0.695, AX_BOT, 0.140, AX_TOP - AX_BOT])           # tweets
axC = fig.add_axes([0.848, AX_BOT, 0.140, AX_TOP - AX_BOT], sharey=axT)  # CFPB

# ---- panel (a)
XL, XR = -40.0, 20.0
order = ["Phrasing (no information)", "Information added", "Information removed"]
ylabels, ypos, y = [], [], 0.0
band_spans = {}
items_by_band = {b: [f for f in forest if f["band"] == b] for b in order}
# put the cryptic-id arrow row directly under the T7a row
ia = items_by_band["Information added"]
ia.insert(ia.index(next(f for f in ia if f["code"] == "T7a")) + 1, t7b)
for b in order:
    y += 0.9  # band header gap
    top = y - 0.45
    for f in items_by_band[b]:
        f["_y"] = y
        ylabels.append(f["label"])
        ypos.append(y)
        y += 1.0
    band_spans[b] = (top, y - 0.55)
    y += 0.25
axA.set_ylim(y - 0.2, -0.1)

axA.axvspan(-T6_MARGIN, T6_MARGIN, color=OKABE["blue"], alpha=0.13, lw=0, zorder=0)
axA.axvline(0, color="#444444", lw=0.9, zorder=1)
for b in order:
    col = BAND_STYLE[b]
    y0, y1 = band_spans[b]
    axA.text(XL + 0.4, y0 - 0.05, b, color=col, fontsize=11.5, fontweight="bold", va="center", ha="left")
for f in forest:
    if f is t7b:
        continue
    col = BAND_STYLE[f["band"]]
    axA.plot([f["ci90_lo"], f["ci90_hi"]], [f["_y"], f["_y"]], color=col, lw=2.2, solid_capstyle="butt", zorder=3)
    axA.plot(f["estimate"], f["_y"], marker=RUN_MARKER[f["run"]], ms=7.5 if f["run"] == "Run 1" else 7,
             mfc=col, mec="white", mew=0.8, color=col, zorder=4)
    txt = f"{pts(f['estimate'])}  [{pts(f['ci90_lo'])}, {pts(f['ci90_hi'])}]"
    axA.text(XR + 0.8, f["_y"], txt, fontsize=9.3, va="center", ha="left", color="#333333", clip_on=False)
    axA.text(XR + 21.0, f["_y"], f["code"], fontsize=8, va="center", ha="left", color="#8a8a8a", clip_on=False)
# off-scale arrow for cryptic ids
yy = t7b["_y"]
axA.annotate("", xy=(XR - 0.3, yy), xytext=(0, yy),
             arrowprops=dict(arrowstyle="-|>", color=OKABE["green"], lw=2.0, mutation_scale=16), zorder=4)
axA.plot(0, yy, marker="o", ms=7.5, mfc="white", mec=OKABE["green"], mew=1.6, zorder=5)
axA.text(1.2, yy + 0.38, f"off scale: accuracy {t7b_acc[0]:.1f}% → {t7b_acc[1]:.1f}%", fontsize=9,
         color="#1f6f55", va="top", ha="left")
axA.text(XR + 0.8, yy, f"{pts(t7b['estimate'])}  [{pts(t7b['ci90_lo'])}, {pts(t7b['ci90_hi'])}]", fontsize=9.3,
         va="center", ha="left", color="#333333", clip_on=False)
axA.text(XR + 21.0, yy, "T7b arms", fontsize=8, va="center", ha="left", color="#8a8a8a", clip_on=False)
axA.text(XR + 0.8, -0.05, "estimate [90% CI]", fontsize=9, va="center", ha="left", color="#555555",
         style="italic", clip_on=False)

axA.set_xlim(XL, XR)
axA.set_yticks(ypos)
axA.set_yticklabels(ylabels)
axA.tick_params(axis="y", length=0)
axA.set_xlabel("Effect on accuracy (percentage points)")
axA.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
axA.set_axisbelow(True)
for s in ("top", "right", "left"):
    axA.spines[s].set_visible(False)
TITLE_Y = AX_TOP + 0.075
fig.text(0.012, TITLE_Y, "(a) Phrasing vs information", fontsize=13, fontweight="bold", ha="left",
         va="bottom")
fig.text(0.012 + 0.188, TITLE_Y, "(confirmatory effects, 90% CI)", fontsize=10.5, color="#555555", ha="left",
         va="bottom")

# ---- panel (b)
LINE = {
    "prompt": (OKABE["green"], "o", "-", "Retrieval prompt (Jev kNN-20)"),
    "local": (OKABE["orange"], "s", "-", "Best local classifier"),
    "bare": (OKABE["black"], "D", "--", "Bare Jev (no examples)"),
    "ens": (OKABE["purple"], "^", "-", "Local combination: bare Jev × vote × tuned LR"),
}
XT = [1, 5, 20, 100]
for ax, ds in ((axT, "tweetfin"), (axC, "cfpb")):
    c = conf[ds]
    d = dev[ds]
    ax.plot(d.P, 100 * d.jev_acc, color=DEV_GREY, lw=1.1, ls="-", marker="o", ms=3.5, mfc="white", mew=0.9,
            zorder=2)
    ax.plot(d.P, 100 * d.base_acc, color=DEV_GREY, lw=1.1, ls=(0, (4, 2)), marker="s", ms=3.5, mfc="white",
            mew=0.9, zorder=2)
    ax.hlines(c["bare"], 0.8, 130, color=OKABE["black"], lw=1.4, ls="--", zorder=3)
    ax.plot([5, 100], [c["bare"], c["bare"]], ls="none", marker="D", ms=6.5, color=OKABE["black"], mec="white",
            mew=0.8, zorder=5)
    for key in ("prompt", "local", "ens"):
        col, m, ls, _ = LINE[key]
        ax.plot([5, 100], [c[key][5], c[key][100]], color=col, lw=2.2, ls=ls, marker=m, ms=8.5 if m == "^" else 7.5,
                mec="white", mew=0.8, zorder=4 if key != "ens" else 4.5)
    # names of the best local classifier at each budget
    for P in (5, 100):
        nm = short_local(c["local_name"][P])
        if P == 5:
            ax.text(P * 1.12, c["local"][P] - 2.0, nm, fontsize=8.8, color="#9a6500", ha="left", va="top")
        elif c["local"][P] >= max(c["prompt"][P], c["ens"][P]):  # top point at P=100: label above it
            ax.text(P * 1.08, c["local"][P] + 2.0, nm, fontsize=8.8, color="#9a6500", ha="right", va="bottom")
        else:
            ax.text(P * 1.08, c["local"][P] - 4.0, nm, fontsize=8.8, color="#9a6500", ha="right", va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 135)
    ax.set_xticks(XT)
    ax.set_xticklabels([str(x) for x in XT])
    ax.minorticks_off()
    ax.set_xlabel("Labels per class (log scale)")
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{'Financial tweets' if ds == 'tweetfin' else 'CFPB complaints'}\n"
                 f"{c['ncls']} classes, n = {c['n']:,}", fontsize=11, linespacing=1.3)
    # annotate the gaps at the two budgets
    g5 = c["prompt"][5] - c["local"][5]
    ax.annotate("", xy=(5, c["local"][5] + 0.6), xytext=(5, c["prompt"][5] - 0.6),
                arrowprops=dict(arrowstyle="<->", color="#555555", lw=0.9, shrinkA=0, shrinkB=0), zorder=1)
    ax.text(4.3, (c["prompt"][5] + c["local"][5]) / 2, f"prompt\n{g5:+.1f}", fontsize=8.8, color="#444444",
            ha="right", va="center")
axT.set_ylabel("Accuracy (%)")
plt.setp(axC.get_yticklabels(), visible=False)
lo = min(min(100 * dev[ds].base_acc.min(), conf[ds]["local"][5]) for ds in dev) - 4
axT.set_ylim(max(30, 5 * (lo // 5)), 86)
fig.text(0.648, TITLE_Y, "(b) The label budget decides where to combine", fontsize=13,
         fontweight="bold", ha="left", va="bottom")

# ---- legends
legA = [
    Line2D([], [], color="#555555", marker="o", ls="none", ms=7.5, label="Run 1 (held-out test items)"),
    Line2D([], [], color="#555555", marker="D", ls="none", ms=7, label="Run 2 (never-sent items)"),
    Patch(facecolor=OKABE["blue"], alpha=0.25, label=f"±{T6_MARGIN:.0f}-point equivalence margin"),
]
fig.legend(handles=legA, loc="lower left", bbox_to_anchor=(0.012, 0.055), ncol=3, frameon=False,
           title="(a) bars: 90% CI. Marker shape = confirmatory run", title_fontsize=9.5, alignment="left")
legB = [Line2D([], [], color=LINE[k][0], marker=LINE[k][1], ls=LINE[k][2], lw=2.0, ms=7, mec="white",
               label=LINE[k][3]) for k in ("prompt", "local", "bare", "ens")]
legB += [Line2D([], [], color=DEV_GREY, marker="o", mfc="white", ls="-", lw=1.1, ms=4,
                label="Development: Jev kNN-20"),
         Line2D([], [], color=DEV_GREY, marker="s", mfc="white", ls=(0, (4, 2)), lw=1.1, ms=4,
                label="Development: strongest baseline")]
fig.legend(handles=legB, loc="lower left", bbox_to_anchor=(0.575, 0.0), ncol=2, frameon=False,
           title="(b) Solid markers: confirmatory Run 2, fresh test items.  Thin grey: development items "
                 "(exploratory).", title_fontsize=9.5, alignment="left", columnspacing=1.4)

fig.suptitle("Information, not instructions", x=0.012, ha="left", fontsize=17, fontweight="bold", y=0.985)
fig.text(0.012, 0.925, "Prompt edits that add no information do nothing; edits that add information help; wrong "
         "information hurts. The label budget decides whether to combine prior and evidence in the prompt or "
         "locally.", fontsize=11, color="#333333", ha="left")

FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PNG, dpi=200, facecolor="white")
fig.savefig(OUT_PDF, facecolor="white")

# ---------------------------------------------------------------------------------------------- values table
tab = pd.DataFrame(rows, columns=["panel", "band", "label", "code", "run", "dataset", "P", "estimate", "ci90_lo",
                                  "ci90_hi", "n", "source"])
for col in ("estimate", "ci90_lo", "ci90_hi"):
    tab[col] = tab[col].apply(lambda v: round(float(v), 2) if v != "" else "")
tab.to_csv(OUT_CSV, index=False, encoding="utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass
with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 200):
    print(tab.drop(columns=["source"]).to_string(index=False))
print(f"\nwrote {OUT_PNG}\nwrote {OUT_PDF}\nwrote {OUT_CSV}")
