"""Run 10 analysis (cache only): Run 9's per-dataset effects, open vs closed pooled effects and contrasts, per model, for the
six other decision models; Jev 1.13's Run 9 numbers alongside. Plan: reports/preregistration_run10.md.

Partial data are fine: an item enters a contrast only when every request of both arms is cached, so running this while
Run 10 sends gives provisional tables (completeness is printed per model and dataset)."""
from __future__ import annotations

import csv
import json
import math
import time

import numpy as np

from . import run9 as R9
from . import run10 as R10
from .run9_analysis import holm, rank_boot, write_csv

OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
SIGN = {"D1": +1, "D2": -1, "D3": -1, "D4": -1, "D5": -1}
TECHS = list(R9.TECH)


def _jev():
    p = R9.RESULTS / "run9_open_vs_closed.csv"
    if not p.exists():
        return {}
    return {r["technique"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}


def completeness(arms, cache, ms) -> list[dict]:
    out = []
    for m in ms:
        tk = R10.tasks_for(arms, m)
        for k, rows in tk.items():
            keys = {r[0] for r in rows}
            n_in = sum(1 for x in keys if cache.get(x) is not None)
            out.append({"model": m, "dataset": k, "unique": len(keys), "cached": n_in, "pct": 100 * n_in / max(len(keys), 1)})
    return out


def analyse(bd, arms, cache, ms, write: bool = True) -> dict:
    comp = completeness(arms, cache, ms)
    for c in comp:
        R9.log(f"{c['model']:15s} {c['dataset']:12s} {c['cached']:>6,} / {c['unique']:>6,} ({c['pct']:.0f}%)")
    pct = {(c["model"], c["dataset"]): c["pct"] for c in comp}
    eff_rows, pooled, bare_rows, names_rows, rank_rows = [], [], [], [], []
    blocks_all = {}
    for m in ms:
        tk = R10.tasks_for(arms, m)
        blocks = {}
        for k in R9.OPEN + R9.CLOSED:
            if k not in tk:
                blocks[k] = {}
                continue
            rows, b = R9.dataset_rows(bd, tk, cache, k)
            for r in rows:
                r.update(model=m, pct_cached=pct.get((m, k)))
            eff_rows += rows
            names_rows += [r for r in rows if r["technique"].startswith("E")]
            blocks[k] = b
        blocks_all[m] = blocks
        for excl in (False, True):
            closed = [k for k in R9.CLOSED if not (excl and k == "scotlease25")]
            for t, (desc, *_r) in R9.TECH.items():
                bo = [blocks[k][t] for k in R9.OPEN if blocks[k].get(t)]
                bc = [blocks[k][t] for k in closed if blocks[k].get(t)]
                so, sc = R9.summarise(bo, f"{m}/open/{t}"), R9.summarise(bc, f"{m}/closed/{t}")
                dd = R9.contrast(bo, bc, f"{m}/diff/{t}")
                pooled.append({"model": m, "excl_scotlease": excl, "technique": t, "desc": desc,
                               "open_pts": 100 * so["est"], "open_lo": 100 * so["lo"], "open_hi": 100 * so["hi"], "open_datasets": len(bo),
                               "closed_pts": 100 * sc["est"], "closed_lo": 100 * sc["lo"], "closed_hi": 100 * sc["hi"],
                               "closed_datasets": len(bc), "diff_pts": 100 * dd["est"], "diff_lo": 100 * dd["lo"],
                               "diff_hi": 100 * dd["hi"], "diff_p_two": dd["p_two"]})
        bo = [blocks[k]["bare"] for k in R9.OPEN if blocks[k].get("bare")]
        bc = [blocks[k]["bare"] for k in R9.CLOSED if blocks[k].get("bare")]
        if bo and bc:
            dd = R9.contrast(bo, bc, f"{m}/bare")
            so, sc = R9.summarise(bo, f"{m}/bare/open"), R9.summarise(bc, f"{m}/bare/closed")
            bare_rows.append({"model": m, "open_acc": 100 * so["est"], "closed_acc": 100 * sc["est"], "gap_pts": 100 * dd["est"],
                              "gap_lo": 100 * dd["lo"], "gap_hi": 100 * dd["hi"]})
        techs = [t for t in TECHS if all(any(blocks[k].get(t) for k in side) for side in (R9.OPEN, R9.CLOSED))]
        if len(techs) >= 4:
            rho, lo, hi = rank_boot(blocks, techs, B=1000)
            t2 = [t for t in techs if t not in ("D2", "D3")]
            rho2, lo2, hi2 = rank_boot(blocks, t2, B=1000) if len(t2) >= 4 else (math.nan,) * 3
            rank_rows.append({"model": m, "n_techniques": len(techs), "spearman": rho, "lo90": lo, "hi90": hi,
                              "spearman_excl_D2_D3": rho2, "lo90_excl": lo2, "hi90_excl": hi2})
    main = [r for r in pooled if not r["excl_scotlease"]]
    for m in ms:                                            # Holm within each model
        hp = holm({r["technique"]: r["diff_p_two"] for r in main if r["model"] == m and math.isfinite(r["diff_p_two"] or math.nan)})
        for r in main:
            if r["model"] == m and r["technique"] in hp:
                r["p_holm_model"], r["reject_holm_model"] = hp[r["technique"]]["p_holm"], hp[r["technique"]]["reject"]
    hj = holm({(r["model"], r["technique"]): r["diff_p_two"] for r in main if math.isfinite(r["diff_p_two"] or math.nan)})
    for r in main:
        h = hj.get((r["model"], r["technique"]))
        if h:
            r["p_holm_joint"], r["reject_holm_joint"] = h["p_holm"], h["reject"]
    for r in main:                                          # holds on closed data / sign flips
        s = SIGN.get(r["technique"])
        r["holds_closed"] = (bool(s * r["closed_lo"] > 0 if s > 0 else s * r["closed_hi"] > 0) if s and math.isfinite(r["closed_lo"])
                             else None)
        r["sign_flip"] = bool(math.isfinite(r["open_lo"]) and math.isfinite(r["closed_lo"]) and
                              ((r["open_lo"] > 0 and r["closed_hi"] < 0) or (r["open_hi"] < 0 and r["closed_lo"] > 0)))
    verdict = []
    for t in TECHS:
        rs = [r for r in main if r["technique"] == t]
        rej = [r for r in rs if r.get("reject_holm_joint")]
        up = sum(r["diff_pts"] > 0 for r in rej)
        dn = len(rej) - up
        hold = [r for r in rs if r.get("holds_closed")]
        verdict.append({"technique": t, "desc": R9.TECH[t][0], "models": len(rs),
                        "closed_mean_pts": float(np.nanmean([r["closed_pts"] for r in rs])) if rs else math.nan,
                        "open_mean_pts": float(np.nanmean([r["open_pts"] for r in rs])) if rs else math.nan,
                        "joint_rejections_open_gt_closed": up, "joint_rejections_closed_gt_open": dn,
                        "leakage_sensitive": max(up, dn) >= 2, "holds_closed_models": len(hold) if t in SIGN else None,
                        "sign_flips": sum(r["sign_flip"] for r in rs)})
    out = {"pooled": pooled, "bare": bare_rows, "rank": rank_rows, "verdict": verdict, "completeness": comp}
    if write:
        write_csv(R10.RESULTS / "run10_effects.csv", eff_rows)
        write_csv(R10.RESULTS / "run10_open_vs_closed.csv", pooled)
        write_csv(R10.RESULTS / "run10_bare_gap.csv", bare_rows)
        write_csv(R10.RESULTS / "run10_rank.csv", rank_rows)
        write_csv(R10.RESULTS / "run10_names_experiment.csv", names_rows)
        write_csv(R10.RESULTS / "run10_verdict.csv", verdict)
        write_csv(R10.RESULTS / "run10_completeness.csv", comp)
        table(out, ms, names_rows)
        plots(out, ms)
    return out


def f1(e, lo=None, hi=None) -> str:
    if e is None or not math.isfinite(e):
        return "n/a"
    if lo is None or not math.isfinite(lo):
        return f"{e:+.1f}"
    return f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def table(out, ms, names_rows) -> None:
    jev = _jev()
    main = [r for r in out["pooled"] if not r["excl_scotlease"]]
    get = {(r["model"], r["technique"]): r for r in main}
    comp = out["completeness"]
    tot = sum(c["unique"] for c in comp)
    got = sum(c["cached"] for c in comp)
    L = [f"# Run 10: open vs closed datasets on the six other decision models ({time.strftime('%Y-%m-%d %H:%M')} local)", "",
         f"Requests in: {got:,} of {tot:,} ({100 * got / max(tot, 1):.0f}%). Effects in accuracy points, pooled as dataset-equal "
         "means per side (open: CLINC-V, LEDGAR, MetaTool; closed: KitchenOps, OpsDeck, ScotLease, BeamDesk); 90% wild-cluster "
         "intervals. Jev 1.13 = Run 9 (closed cells about 78% complete).", "",
         "## 1. Open → closed, per technique and model", "",
         "| Technique | " + " | ".join(R10.LABEL_M[m] for m in ms) + " | Jev 1.13 |", "|---|" + "---|" * (len(ms) + 1)]
    for t in TECHS:
        cells = []
        for m in ms:
            r = get.get((m, t))
            cells.append("n/a" if not r or not math.isfinite(r["closed_pts"]) else
                         f"{r['open_pts']:+.1f} → {r['closed_pts']:+.1f}" + (" *" if r.get("reject_holm_joint") else ""))
        j = jev.get(t)
        cells.append(f"{float(j['open_pts']):+.1f} → {float(j['closed_pts']):+.1f}" if j else "n/a")
        L.append(f"| {t}: {R9.TECH[t][0]} | " + " | ".join(cells) + " |")
    L += ["", "\\* open − closed rejects under Holm over all 6 × 8 tests.", "",
          "## 2. Verdicts", "",
          "| Technique | Open mean | Closed mean | Models where it holds on closed data | Joint rejections (open > closed / closed > open) | Sign flips | Verdict |",
          "|---|---|---|---|---|---|---|"]
    for v in out["verdict"]:
        hold = f"{v['holds_closed_models']} of {v['models']}" if v["holds_closed_models"] is not None else "(near-zero effect)"
        L.append(f"| {v['technique']}: {v['desc']} | {v['open_mean_pts']:+.1f} | {v['closed_mean_pts']:+.1f} | {hold} | "
                 f"{v['joint_rejections_open_gt_closed']} / {v['joint_rejections_closed_gt_open']} | {v['sign_flips']} | "
                 f"{'leakage-sensitive' if v['leakage_sensitive'] else 'no sign of leakage'} |")
    L += ["", "## 3. Per model: open − closed difference [90% CI]", "",
          "| Technique | " + " | ".join(R10.LABEL_M[m] for m in ms) + " |", "|---|" + "---|" * len(ms)]
    for t in TECHS:
        L.append(f"| {t} | " + " | ".join(f1(get[(m, t)]["diff_pts"], get[(m, t)]["diff_lo"], get[(m, t)]["diff_hi"])
                                           if (m, t) in get else "n/a" for m in ms) + " |")
    L += ["", "## 4. Rank agreement and bare accuracy", "", "| Model | Spearman (8 techniques) | Without D2, D3 | Bare open | Bare closed | Gap open − closed |",
          "|---|---|---|---|---|---|"]
    rk = {r["model"]: r for r in out["rank"]}
    bg = {r["model"]: r for r in out["bare"]}
    for m in ms:
        r, b = rk.get(m), bg.get(m)
        L.append(f"| {R10.LABEL_M[m]} | " + (f"{r['spearman']:.2f} [{r['lo90']:.2f}, {r['hi90']:.2f}]" if r else "n/a") + " | "
                 + (f"{r['spearman_excl_D2_D3']:.2f}" if r and math.isfinite(r['spearman_excl_D2_D3']) else "n/a") + " | "
                 + (f"{b['open_acc']:.1f} | {b['closed_acc']:.1f} | {f1(b['gap_pts'], b['gap_lo'], b['gap_hi'])}" if b else "n/a | n/a | n/a") + " |")
    try:
        rj = json.loads((R9.RESULTS / "run9_rank.json").read_text(encoding="utf-8"))
        L.append(f"| Jev 1.13 (Run 9) | {rj['spearman']:.2f} [{rj['lo90']:.2f}, {rj['hi90']:.2f}] | {rj['spearman_excl_D2_D3']:.2f} | | | |")
    except Exception:  # noqa: BLE001
        pass
    L += ["", "## 5. Names experiment (per model)", "", "| Model | Dataset | Contrast | Effect [90% CI] | n |", "|---|---|---|---|---|"]
    for r in names_rows:
        L.append(f"| {R10.LABEL_M[r['model']]} | {R9.LABEL[r['dataset']]} | {r['technique']}: {r['desc']} | "
                 f"{f1(r['effect_pts'], r['lo_pts'], r['hi_pts'])} | {r['n_items']} |")
    L += ["", "## 6. Completeness", "", "| Model | " + " | ".join(R9.LABEL[k] for k in R10.ORDER) + " |", "|---|" + "---|" * len(R10.ORDER)]
    cp = {(c["model"], c["dataset"]): c for c in comp}
    for m in ms:
        L.append(f"| {R10.LABEL_M[m]} | " + " | ".join(f"{cp[(m, k)]['pct']:.0f}%" if (m, k) in cp else "-" for k in R10.ORDER) + " |")
    R10.REPORT.mkdir(parents=True, exist_ok=True)
    (R10.REPORT / "open_vs_closed.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    R9.log("wrote reports/run10/open_vs_closed.md")


def plots(out, ms) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R10.FIG.mkdir(parents=True, exist_ok=True)
    main = [r for r in out["pooled"] if not r["excl_scotlease"]]
    jev = _jev()
    allm = list(ms) + ["jev-1.13"]
    col = {m: OKABE[i % len(OKABE)] for i, m in enumerate(allm)}
    mk = dict(zip(allm, "osD^vP*Xh"))
    # (1) open vs closed scatter: every (model, technique)
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=200)
    lim = [-100, 30]
    ax.plot(lim, lim, color="#999999", lw=1, ls="--", zorder=0)
    ax.axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax.axvline(0, color="#dddddd", lw=0.8, zorder=0)
    for m in allm:
        if m == "jev-1.13":
            pts = [(float(j["open_pts"]), float(j["closed_pts"]), t) for t, j in jev.items()]
        else:
            pts = [(r["open_pts"], r["closed_pts"], r["technique"]) for r in main if r["model"] == m
                   and math.isfinite(r["open_pts"]) and math.isfinite(r["closed_pts"])]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=34, marker=mk[m], color=col[m], label=R10.LABEL_M[m],
                       edgecolor="white", linewidth=0.5, alpha=0.9)
    ax.set_xlabel("Effect on open (public) datasets, accuracy points")
    ax.set_ylabel("Effect on closed (private synthetic) datasets, accuracy points")
    ax.set_title("Each technique, each model: open vs closed", fontsize=11, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    fig.tight_layout()
    fig.savefig(R10.FIG / "run10_open_vs_closed_scatter.png")
    plt.close(fig)
    # (2) per technique panels: open and closed per model with intervals
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), dpi=200, sharey=False)
    for ax, t in zip(axes.flat, TECHS):
        for i, m in enumerate(allm):
            if m == "jev-1.13":
                j = jev.get(t)
                if not j:
                    continue
                vals = [(float(j["open_pts"]), float(j["open_lo"]), float(j["open_hi"])),
                        (float(j["closed_pts"]), float(j["closed_lo"]), float(j["closed_hi"]))]
            else:
                r = next((x for x in main if x["model"] == m and x["technique"] == t), None)
                if not r:
                    continue
                vals = [(r["open_pts"], r["open_lo"], r["open_hi"]), (r["closed_pts"], r["closed_lo"], r["closed_hi"])]
            for s, (e, lo, hi), c in zip((-0.17, 0.17), vals, ("#0072B2", "#D55E00")):
                if math.isfinite(e):
                    ax.errorbar(i + s, e, yerr=[[e - lo if math.isfinite(lo) else 0], [hi - e if math.isfinite(hi) else 0]],
                                fmt="o", ms=4, color=c, elinewidth=1, capsize=0)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(f"{t}: {R9.TECH[t][0]}", fontsize=8.5, loc="left")
        ax.set_xticks(range(len(allm)))
        ax.set_xticklabels([R10.LABEL_M[m].replace("Microsoft-Decision-1", "MS-Dec-1").replace("OpenAI Decisions", "OpenAI")
                            for m in allm], rotation=60, fontsize=7, ha="right")
        ax.tick_params(axis="y", labelsize=7)
    axes.flat[0].plot([], [], "o", color="#0072B2", label="open (public)")
    axes.flat[0].plot([], [], "o", color="#D55E00", label="closed (private)")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Technique effects by model, open vs closed datasets (accuracy points, 90% intervals)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(R10.FIG / "run10_panels.png")
    plt.close(fig)
    R9.log("wrote experiments/figures/run10/run10_open_vs_closed_scatter.png, run10_panels.png")
