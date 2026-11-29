"""Run 10 numbers for paper v24 (cache-free: reads Run 10 / Run 9 result CSVs) -> reports/run10/paper_v24_numbers.md,
and the paper figure experiments/figures/run10/run10_paper.png.

    python experiments/run10_paper_numbers.py

Six-model results = the six other vendors (the pre-registered family, joint Holm over 6 x 8). Seven-model = plus Jev 1.14
via OpenRouter (addendum 1; joint Holm over 7 x 8). Jev 1.13 = Run 9 (closed cells about 78% complete).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "reports" / "run10" / "paper_v24_numbers.md"
FIG = ROOT / "experiments" / "figures" / "run10"
SIX = ["decider", "decider-flash", "luna-decisions", "ms-decision-1", "d1-ultra", "kev-4b"]
SEVEN = SIX + ["jev-1.14-or"]
LAB = {"decider": "Decider", "decider-flash": "Decider Flash", "luna-decisions": "OpenAI Decisions",
       "ms-decision-1": "Microsoft-Decision-1", "d1-ultra": "d1-ultra", "kev-4b": "Kev-4B", "jev-1.14-or": "Jev 1.14",
       "jev-1.13": "Jev 1.13 (Run 9)"}
T = ["D1", "D2", "D3", "D4", "D5", "N1", "N2", "N3"]
PLAIN = {"D1": "Retrieved examples vs bare", "D2": "Cryptic ids vs readable names", "D3": "Three wrong labels vs three correct",
         "D4": "Wrong labels on one rival vs spread", "D5": "30% wrong labels in the pool vs clean pool",
         "N1": "One-line descriptions on names", "N2": "True class shares stated", "N3": "Persona and politeness wrappers"}
SHORT = {"D1": "Retrieved examples", "D2": "Cryptic ids (vs names)", "D3": "Three wrong labels shown",
         "D4": "Wrong labels on one rival", "D5": "30% wrong labels in pool", "N1": "Descriptions on names",
         "N2": "Class shares stated", "N3": "Persona, politeness"}
SIGN = {"D1": 1, "D2": -1, "D3": -1, "D4": -1, "D5": -1}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def holm(ps: dict, alpha=0.05):
    order = sorted(ps, key=lambda k: ps[k])
    m, out, still = len(ps), {}, True
    for i, k in enumerate(order):
        still = still and ps[k] <= alpha / (m - i)
        out[k] = still
    return out


rows = [r for r in csv.DictReader(open(RES / "run10_open_vs_closed.csv", encoding="utf-8")) if r["excl_scotlease"] == "False"]
rows_x = [r for r in csv.DictReader(open(RES / "run10_open_vs_closed.csv", encoding="utf-8")) if r["excl_scotlease"] == "True"]
get = {(r["model"], r["technique"]): r for r in rows}
getx = {(r["model"], r["technique"]): r for r in rows_x}
jev13 = {r["technique"]: r for r in csv.DictReader(open(RES / "run9_open_vs_closed.csv", encoding="utf-8"))}
bare = {r["model"]: r for r in csv.DictReader(open(RES / "run10_bare_gap.csv", encoding="utf-8"))}
rank = {r["model"]: r for r in csv.DictReader(open(RES / "run10_rank.csv", encoding="utf-8"))}
eff = list(csv.DictReader(open(RES / "run10_effects.csv", encoding="utf-8")))
comp = list(csv.DictReader(open(RES / "run10_completeness.csv", encoding="utf-8")))


def fam(models, tag):
    ps = {(m, t): f(get[(m, t)]["diff_p_two"]) for m in models for t in T if (m, t) in get and math.isfinite(f(get[(m, t)]["diff_p_two"]))}
    rej = holm(ps)
    out = []
    for t in T:
        rs = [get[(m, t)] for m in models if (m, t) in get]
        o, c = [f(r["open_pts"]) for r in rs], [f(r["closed_pts"]) for r in rs]
        up = sum(1 for r in rs if rej.get((r["model"], t)) and f(r["diff_pts"]) > 0)
        dn = sum(1 for r in rs if rej.get((r["model"], t)) and f(r["diff_pts"]) < 0)
        s = SIGN.get(t)
        hold = sum(1 for r in rs if s and ((s > 0 and f(r["closed_lo"]) > 0) or (s < 0 and f(r["closed_hi"]) < 0)))
        hold_o = sum(1 for r in rs if s and ((s > 0 and f(r["open_lo"]) > 0) or (s < 0 and f(r["open_hi"]) < 0)))
        flips = sum(1 for r in rs if (f(r["open_lo"]) > 0 and f(r["closed_hi"]) < 0) or (f(r["open_hi"]) < 0 and f(r["closed_lo"]) > 0))
        cx = [f(getx[(r["model"], t)]["closed_pts"]) for r in rs if (r["model"], t) in getx]
        out.append({"t": t, "open": np.nanmean(o), "closed": np.nanmean(c), "closed_x": np.nanmean(cx), "omin": min(o), "omax": max(o),
                    "cmin": min(c), "cmax": max(c), "hold_closed": hold, "hold_open": hold_o, "n": len(rs), "rej_o_gt_c": up,
                    "rej_c_gt_o": dn, "flips": flips})
    return out, len(ps), sum(rej.values())


L = ["# Run 10 numbers for paper v24", "", "All effects in accuracy points. Pooled per model = dataset-equal mean per side "
     "(open: CLINC-V, LEDGAR, MetaTool; closed: KitchenOps, OpsDeck, ScotLease, BeamDesk). 'Mean' rows = plain mean over models. "
     "'Holds' = 90% interval excludes 0 in the expected direction (D1 positive, D2-D5 negative). Joint Holm at 0.05.", ""]
for models, tag in ((SIX, "Six other models (pre-registered family)"), (SEVEN, "Seven models (six + Jev 1.14)")):
    res, ntest, nrej = fam(models, tag)
    L += [f"## {tag}: {ntest} tests, {nrej} rejected by joint Holm", "",
          "| Technique | Open mean [range] | Closed mean [range] | Closed mean without ScotLease | Holds open | Holds closed | Rejections open>closed / closed>open | Sign flips |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res:
        hold = f"{r['hold_open']} of {r['n']}" if r["t"] in SIGN else "-"
        holdc = f"{r['hold_closed']} of {r['n']}" if r["t"] in SIGN else "-"
        L.append(f"| {r['t']} {PLAIN[r['t']]} | {r['open']:+.1f} [{r['omin']:+.1f}, {r['omax']:+.1f}] | {r['closed']:+.1f} "
                 f"[{r['cmin']:+.1f}, {r['cmax']:+.1f}] | {r['closed_x']:+.1f} | {hold} | {holdc} | {r['rej_o_gt_c']} / {r['rej_c_gt_o']} | {r['flips']} |")
    L.append("")
L += ["## Per model: open -> closed [closed 90% CI], and open - closed [90% CI]", ""]
for t in T:
    L += [f"**{t} {PLAIN[t]}**", "", "| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |", "|---|---|---|---|---|"]
    for m in SEVEN:
        r = get.get((m, t))
        if r:
            L.append(f"| {LAB[m]} | {f(r['open_pts']):+.1f} | {f(r['closed_pts']):+.1f} [{f(r['closed_lo']):+.1f}, {f(r['closed_hi']):+.1f}] | "
                     f"{f(r['diff_pts']):+.1f} [{f(r['diff_lo']):+.1f}, {f(r['diff_hi']):+.1f}] | {f(r['diff_p_two']):.4f} |")
    j = jev13.get(t)
    if j:
        L.append(f"| Jev 1.13 (Run 9) | {f(j['open_pts']):+.1f} | {f(j['closed_pts']):+.1f} [{f(j['closed_lo']):+.1f}, {f(j['closed_hi']):+.1f}] | "
                 f"{f(j['diff_pts']):+.1f} [{f(j['diff_lo']):+.1f}, {f(j['diff_hi']):+.1f}] | {f(j['diff_p_two']):.4f} |")
    L.append("")
L += ["## Bare accuracy and rank agreement", "", "| Model | Bare open | Bare closed | Open - closed [90% CI] | Spearman 8 techniques [90%] | Without D2, D3 |",
      "|---|---|---|---|---|---|"]
for m in SEVEN:
    b, k = bare.get(m), rank.get(m)
    L.append(f"| {LAB[m]} | {f(b['open_acc']):.1f} | {f(b['closed_acc']):.1f} | {f(b['gap_pts']):+.1f} [{f(b['gap_lo']):+.1f}, {f(b['gap_hi']):+.1f}] | "
             f"{f(k['spearman']):.2f} [{f(k['lo90']):.2f}, {f(k['hi90']):.2f}] | {f(k['spearman_excl_D2_D3']):.2f} |")
L.append("")
L += ["## Names experiment across models (Run 10) — E2 (two-word + description vs two-word) and E5 (brand-word names)", "",
      "| Model | MetaTool E1 one-word | MetaTool E2 | OpsDeck E2 | OpsDeck E5 brand word | OpsDeck E4 ids+desc vs names+desc |", "|---|---|---|---|---|---|"]
for m in SEVEN:
    def e(ds, t):
        r = next((x for x in eff if x["model"] == m and x["dataset"] == ds and x["technique"] == t), None)
        return f"{f(r['effect_pts']):+.1f} [{f(r['lo_pts']):+.1f}, {f(r['hi_pts']):+.1f}]" if r and math.isfinite(f(r["effect_pts"])) else "n/a"
    L.append(f"| {LAB[m]} | {e('metatool', 'E1')} | {e('metatool', 'E2')} | {e('opsdeck24', 'E2')} | {e('opsdeck24', 'E5')} | {e('opsdeck24', 'E4')} |")
L.append("")
L += ["## Completeness (share of unique requests answered)", "", "| Model | " + " | ".join(
    ["metatool", "opsdeck24", "ledgar", "scotlease25", "beamdesk14", "clinc_v", "kitchen80"]) + " |", "|---|" + "---|" * 7]
cp = {(c["model"], c["dataset"]): f(c["pct"]) for c in comp}
for m in SEVEN:
    L.append(f"| {LAB[m]} | " + " | ".join(f"{cp.get((m, k), math.nan):.0f}%" for k in
                                         ["metatool", "opsdeck24", "ledgar", "scotlease25", "beamdesk14", "clinc_v", "kitchen80"]) + " |")
L += ["", "## Facts for the text (from logs and cache checks, 2026-11-11)", "",
      "* Spend (ledger, stage RUN10): six vendors $14.8 (OpenAI Decisions $6.12, Microsoft-Decision-1 $2.39, Kev-4B $2.23, d1-ultra $2.18, "
      "Decider $1.24, Decider Flash $0.62); Jev 1.14 $4.74. Ledger after Run 10: $94.26.",
      "* OpenAI Decisions refused 3,830 requests after one re-send: cryptic-id cells 2,627 (KitchenOps 1,019, OpsDeck 775, CLINC-V 362, "
      "BeamDesk 177, ScotLease 110, LEDGAR 93, MetaTool 91), OpsDeck brand-word names 939, other cells fewer than 200.",
      "* Jev 1.14 via OpenRouter: 108,405 of 116,202 requests; the remaining 7,797 (all KitchenOps) failed with HTTP 402 (OpenRouter "
      "credit exhausted). KitchenOps is about 54% complete for Jev 1.14; its effects there use only complete items.",
      "* Decider Flash on ScotLease (cache check): bare 98.9%; with three correctly labelled examples 28.1%; the same examples under wrong "
      "labels 96.9%; nearest examples (kNN-20) 28.6%. On BeamDesk: bare 94.7%, nearest examples 52.7%.",
      "* d1-ultra on BeamDesk: bare 90.6%, nearest examples 53.2%, with 490 of 1,200 answers on 'Sample Environment' (gold for 94).",
      "* Deviations: OpenAI Decisions ran without the 20-request pilot (its pilot stopped on 2 refusals, the known ids-cell behaviour); "
      "manifest refrozen four times before Jev 1.14's first request (freezes kept in registry_post/run10/).", ""]
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", OUT)

# ---------------------------------------------------------------- paper figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": ["Segoe UI"], "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
order = ["jev-1.14-or", "jev-1.13"] + SIX
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.85), dpi=300, sharey=True)
for ax, t in zip(axes.flat, T):
    for i, m in enumerate(order):
        y = len(order) - 1 - i
        if m == "jev-1.13":
            r = jev13.get(t)
            if not r:
                continue
            vals = [(f(r["open_pts"]), f(r["open_lo"]), f(r["open_hi"])), (f(r["closed_pts"]), f(r["closed_lo"]), f(r["closed_hi"]))]
        else:
            r = get.get((m, t))
            if not r:
                continue
            vals = [(f(r["open_pts"]), f(r["open_lo"]), f(r["open_hi"])), (f(r["closed_pts"]), f(r["closed_lo"]), f(r["closed_hi"]))]
        for dy, (e, lo, hi), col, mk in zip((0.17, -0.17), vals, ("#0072B2", "#D55E00"), ("o", "s")):
            if math.isfinite(e):
                ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=1.0)
                ax.plot([e], [y + dy], mk, color=col, ms=3.6, mfc=col if m != "jev-1.13" else "white")
    ax.axvline(0, color="#888888", lw=0.7)
    ax.set_title(SHORT[t], fontsize=8, loc="left")
    ax.tick_params(labelsize=7)
    ax.grid(axis="x", color="#eeeeee", lw=0.5)
axes[0, 0].set_yticks(range(len(order)))
axes[0, 0].set_yticklabels([LAB[m].replace(" (Run 9)", "*") for m in order][::-1], fontsize=7)
axes[1, 0].set_yticks(range(len(order)))
axes[1, 0].set_yticklabels([LAB[m].replace(" (Run 9)", "*") for m in order][::-1], fontsize=7)
axes[0, 0].plot([], [], "o", color="#0072B2", ms=4, label="public datasets")
axes[0, 0].plot([], [], "s", color="#D55E00", ms=4, label="private datasets")
fig.legend(loc="lower right", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.99, 0.0))
fig.supxlabel("Change in accuracy (points); * Jev 1.13 from Run 9 (hollow)", fontsize=7.5, x=0.30, y=0.02)
fig.tight_layout(rect=(0, 0.04, 1, 1))
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "run10_paper.png")
fig.savefig(FIG / "run10_paper.pdf")
print("wrote", FIG / "run10_paper.png")
