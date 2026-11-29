"""Figure 2 of paper_v7: the fifteen pre-registered Run 1 tests (corrected copy of plot_fig24_v2.py).

    python experiments/plot_fig24_v3.py

Changes from fig24_confirmatory_v2.png (paper_v7; audit_v6 L1, raw_v6_R4 W11 / I7):
  * the exploratory wild-bootstrap lines are labelled "M3" in the legend, matching the caption and Appendix G.5;
  * the T2 legend entry reads "not equivalent (no superiority test registered)", so it implies no superiority decision;
  * the Bonferroni-level legend swatch is drawn in the decision colours (one small swatch per colour) instead of grey.

Reads only result files (no API calls, no cache access):
  * experiments/results/gate_primary.csv   pre-registered estimates, 90% and Bonferroni-level intervals, decisions
  * experiments/results/r10_a1_components.csv   round-10 re-analysis (EXPLORATORY, post hoc):
        - method M0 (the pre-registered bootstrap, recomputed) supplies Bonferroni-level intervals for the T6 and
          T8 components, which gate_primary.csv does not store;
        - method M3 (wild class-cluster bootstrap, each paraphrase its own component) supplies the robustness
          intervals drawn as thin black lines under the T6, T7b and T8 rows.
Writes experiments/figures/fig24_confirmatory_v2.png.

Changes from fig24_confirmatory.png: the T2 legend entry says "not equivalent (prompt better)" instead of
"refuted"; every row's colour is derived from, and checked against, the `decision` column of gate_primary.csv;
the T7b margin is drawn one-sided (-2 and above); T6/T8 components get Bonferroni-level bars; the legend sits
below the axes; colours are Okabe-Ito.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "experiments" / "figures" / "fig24_confirmatory_v3.png"

OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}

# decision string in gate_primary.csv -> (legend label, colour)
DECISION_STYLE = {
    "confirmed": ("confirmed (superiority)", OKABE["blue"]),
    "confirmed (harm)": ("confirmed (harm)", OKABE["verm"]),
    "equivalent": ("equivalent / non-inferior", OKABE["green"]),
    "non-inferior": ("equivalent / non-inferior", OKABE["green"]),
    "not equivalent": ("not equivalent (no superiority test registered)", OKABE["orange"]),
}

TEST_LABEL = {
    "T1a": "T1a retrieval gain, Banking77 (77)",
    "T1b": "T1b retrieval gain, CLINC150",
    "T1c": "T1c retrieval gain, tweets",
    "T2": "T2 dense prompt vs fixed vote, B77+CLINC (TOST)",
    "T3a": "T3a dense prompt vs vote, tweets",
    "T3b": "T3b dense prompt vs vote, CFPB",
    "T3c": "T3c dense prompt vs vote, ToxicChat",
    "T4a": "T4a 3 wrong top labels, Banking77 (77)",
    "T4b": "T4b 3 wrong top labels, tweets",
    "T5a": "T5a true vs shuffled shares, tweets",
    "T5b": "T5b true vs shuffled shares, CFPB",
    "T7a": "T7a definitions, readable MetaTool",
    "T7b": "T7b ids+defs vs names+defs (non-inf., -2)",
}
COMP_LABEL = {
    "GATE_tweetfin_persona": ("T6 persona, tweets (TOST)", "tweetfin_persona"),
    "GATE_tweetfin_caps": ("T6 capitals, tweets (TOST)", "tweetfin_caps"),
    "GATE_tweetfin_polite": ("T6 politeness, tweets (TOST)", "tweetfin_polite"),
    "GATE_cfpb_persona": ("T6 persona, CFPB (TOST)", "cfpb_persona"),
    "GATE_cfpb_caps": ("T6 capitals, CFPB (TOST)", "cfpb_caps"),
    "GATE_cfpb_polite": ("T6 politeness, CFPB (TOST)", "cfpb_polite"),
    "GATE_tweetfin_fan_k8": ("T8 probe first (TOST)", "tweetfin_fan_k8"),
    "GATE_tweetfin_fan_k8_last": ("T8 probe last (TOST)", "tweetfin_fan_k8_last"),
}
ORDER = ["T1a", "T1b", "T1c", "T2", "T3a", "T3b", "T3c", "T4a", "T4b", "T5a", "T5b", "T6", "T7a", "T7b", "T8"]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def r10_lookup(rows: list[dict], method_prefix: str) -> dict:
    """(test, arm, part) -> row for one method of r10_a1_components.csv."""
    return {(r["test"], r["arm"], r["part"]): r for r in rows if r["method"].startswith(method_prefix)}


def build_rows() -> list[dict]:
    prim = {r["test"]: r for r in read_csv(RES / "gate_primary.csv")}
    comp = read_csv(RES / "r10_a1_components.csv")
    m0, m3 = r10_lookup(comp, "M0"), r10_lookup(comp, "M3")
    rows = []
    for t in ORDER:
        p = prim[t]
        decision = p["decision"]
        if decision not in DECISION_STYLE:
            raise SystemExit(f"unknown decision {decision!r} for {t}")
        kind = p["kind"]
        if t in ("T6", "T8"):
            for c in json.loads(p["components"]):
                label, key = COMP_LABEL[c["arm"]]
                b = m0[(t, key, "avg")]
                # sanity: the recomputed M0 estimate matches the stored gate estimate
                assert abs(float(b["estimate_pts"]) - 100 * c["estimate"]) < 0.01, (t, key)
                w = [m3[(t, key, "para0")], m3[(t, key, "para1")]]
                rows.append(dict(test=t, label=label, kind=kind, decision=decision,
                                 est=100 * c["estimate"], lo=100 * c["ci90"][0], hi=100 * c["ci90"][1],
                                 blo=float(b["ci_bonf_lo_pts"]), bhi=float(b["ci_bonf_hi_pts"]), bonf_src="r10 M0",
                                 wild=(min(float(x["ci90_lo_pts"]) for x in w), max(float(x["ci90_hi_pts"]) for x in w))))
        else:
            wild = None
            if t == "T7b":
                w = [m3[(t, "metatool_c_defs", "para0")], m3[(t, "metatool_c_defs", "para1")]]
                wild = (min(float(x["ci90_lo_pts"]) for x in w), max(float(x["ci90_hi_pts"]) for x in w))
            rows.append(dict(test=t, label=TEST_LABEL[t], kind=kind, decision=decision,
                             est=100 * float(p["estimate"]), lo=100 * float(p["ci90_lo"]), hi=100 * float(p["ci90_hi"]),
                             blo=100 * float(p["ci_bonf_lo"]), bhi=100 * float(p["ci_bonf_hi"]), bonf_src="gate_primary",
                             wild=wild))
    return rows


def main() -> None:
    rows = build_rows()
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9.2, 10.4))
    margin = 2.0
    xmin, xmax = -45, 23
    for i, r in enumerate(rows):
        y = n - 1 - i
        _, col = DECISION_STYLE[r["decision"]]
        if r["kind"] == "tost":
            ax.fill_betweenx([y - 0.42, y + 0.42], -margin, margin, color=OKABE["grey"], alpha=0.25, lw=0)
        elif r["kind"] == "noninf":
            ax.fill_betweenx([y - 0.42, y + 0.42], -margin, xmax, color=OKABE["grey"], alpha=0.25, lw=0)
        ax.plot([r["blo"], r["bhi"]], [y, y], color=col, lw=7, alpha=0.30, solid_capstyle="butt")
        ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=2.6, solid_capstyle="butt")
        ax.plot([r["est"]], [y], "o", color=col, ms=6.5)
        if r["wild"] is not None:
            ax.plot(list(r["wild"]), [y - 0.30, y - 0.30], color=OKABE["black"], lw=1.0)
            ax.plot(list(r["wild"]), [y - 0.30, y - 0.30], "|", color=OKABE["black"], ms=5)
    ax.axvline(0, color=OKABE["black"], lw=0.9)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["label"] for r in rows][::-1], fontsize=9)
    ax.set_ylim(-0.8, n - 0.3)
    ax.set_xlim(xmin, xmax)
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("paired accuracy difference, points (treatment minus reference)")
    ax.set_title("Pre-registered confirmatory run on held-out test items (Jev 1.13): 15 tests,\n"
                 "90% cluster-bootstrap intervals, Holm across the family", fontsize=10.5)

    handles = []
    seen = set()
    for dec in ("confirmed", "confirmed (harm)", "equivalent", "not equivalent"):
        lab, col = DECISION_STYLE[dec]
        if lab in seen:
            continue
        seen.add(lab)
        handles.append(Line2D([0], [0], color=col, lw=2.6, marker="o", ms=6, label=lab))
    from matplotlib.legend_handler import HandlerTuple  # noqa: E402
    bonf = tuple(Line2D([0], [0], color=OKABE[c], lw=7, alpha=0.30) for c in ("blue", "verm", "green", "orange"))
    handles += [
        Patch(facecolor=OKABE["grey"], alpha=0.25, label="margin: +/-2 points (TOST); -2 and above for T7b"),
        Line2D([0], [0], color=OKABE["black"], lw=1.0, marker="|", ms=5,
               label="M3 (exploratory): wild class-cluster 90% intervals, each\n"
                     "paraphrase its own component (envelope of the two)"),
    ]
    labels = [h.get_label() for h in handles]
    handles.insert(4, bonf)
    labels.insert(4, "Bonferroni-level interval (alpha 0.05/15 per side),\nin the decision colour")
    fig.legend(handles=handles, labels=labels, loc="lower center", ncol=2, fontsize=8.2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160)

    # verification table: every row's colour comes from its gate_primary decision
    print(f"wrote {OUT}")
    for r in rows:
        lab, _ = DECISION_STYLE[r["decision"]]
        print(f"{r['label']:<48} decision={r['decision']:<16} legend='{lab}' est={r['est']:+.2f} "
              f"ci90=[{r['lo']:+.2f},{r['hi']:+.2f}] bonf=[{r['blo']:+.2f},{r['bhi']:+.2f}] ({r['bonf_src']})"
              + (f" wild=[{r['wild'][0]:+.2f},{r['wild'][1]:+.2f}]" if r["wild"] else ""))


if __name__ == "__main__":
    main()
