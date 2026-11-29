"""Run 9 analysis (cache only): per-dataset effects, open vs closed pooled effects and their difference, matched pairs,
rank correlation, bare-accuracy gap, the names experiment; CSVs, the side-by-side table and the figures.

Called by `python -m jev_prompt_lab.stages.run9 --analyze` (or at the end of --live). Intervals: 90% wild-cluster
restricted bootstrap-t with Webb weights, gold classes as clusters (round 17/18 conventions; stages/run9.wcr_ci). Pooled
effects: dataset-equal means within a side. Open - closed: the contrast of the two dataset-equal means, classes resampled
within each dataset (stages/run9.contrast). Holm over the 8 techniques for the open - closed tests.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from . import run9 as R

OKABE = {"open": "#0072B2", "closed": "#D55E00", "grey": "#999999", "green": "#009E73", "purple": "#CC79A7",
         "sky": "#56B4E9", "yellow": "#F0E442", "orange": "#E69F00"}


def holm(p: dict, alpha: float = 0.05) -> dict:
    m = len(p)
    order = sorted(p, key=lambda k: (p[k], k))
    out, run, still = {}, 0.0, True
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        still = still and p[k] <= alpha / (m - i)
        out[k] = {"p_holm": run, "reject": bool(still)}
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v) for k, v in r.items()})
    R.log(f"wrote {path.relative_to(R.ROOT).as_posix()} ({len(rows)} rows)")


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def rank_boot(blocks: dict, techs: list[str], B: int = 2000) -> tuple[float, float, float]:
    """Pairs class bootstrap (one class draw per dataset, shared by every technique of that dataset) of the Spearman
    correlation between the open and the closed pooled effects over `techs`."""
    rng = np.random.default_rng(R.SEED)
    blocks = {k: v for k, v in blocks.items() if any(v.get(t) for t in techs)}
    if not techs or not any(k in blocks for k in R.CLOSED):
        return float("nan"), float("nan"), float("nan")
    sides ={"open": [k for k in R.OPEN if k in blocks], "closed": [k for k in R.CLOSED if k in blocks]}
    classes = {k: sorted({c for t in techs if blocks[k].get(t) for c in blocks[k][t]["cls"]}) for k in blocks}
    point = []
    for side in ("open", "closed"):
        point.append([np.mean([np.mean(blocks[k][t]["v"]) for k in sides[side] if blocks[k].get(t)]) for t in techs])
    rho = spearman(point[0], point[1])
    out = []
    for _ in range(B):
        eff = {}
        for k in blocks:
            cl = classes[k]
            w = dict(zip(cl, rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)))))
            for t in techs:
                bl = blocks[k].get(t)
                if not bl:
                    continue
                ww = np.array([w.get(c, 0) for c in bl["cls"]], float)
                eff[(k, t)] = float((ww * bl["v"]).sum() / max(ww.sum(), 1e-9))
        e = [[np.mean([eff[(k, t)] for k in sides[s] if (k, t) in eff]) for t in techs] for s in ("open", "closed")]
        out.append(spearman(e[0], e[1]))
    lo, hi = np.nanquantile(out, [0.05, 0.95])
    return rho, float(lo), float(hi)


def analyse(bd, tasks, cache) -> dict:
    import os
    if os.environ.get("R9_PROVISIONAL") == "1":       # interim blocks for closed datasets during an outage
        prog = R.REPORT / "progress.md"
        for k in R.CLOSED:
            if k not in bd.ds:
                continue
            rws, _bl = R.dataset_rows(bd, tasks, cache, k)
            n_in = sum(1 for r in tasks[k] if cache.get(r[0]) is not None)
            with open(prog, "a", encoding="utf-8") as f:
                f.write(f"**PROVISIONAL** ({n_in:,} of {len(tasks[k]):,} requests in; only items complete in both arms "
                        f"of a contrast; TypeSafe outage)\n\n" + R.progress_block(k, rws))
    rows, blocks = [], {}
    for k in R.OPEN + R.CLOSED:
        if k not in bd.ds:
            blocks[k] = {}
            continue
        r, b = R.dataset_rows(bd, tasks, cache, k)
        rows += r
        blocks[k] = b
    write_csv(R.RESULTS / "run9_effects.csv", rows)
    # ---- pooled per side and open - closed
    pooled, diffs = [], {}
    for t, (desc, *_r) in R.TECH.items():
        bo = [blocks[k][t] for k in R.OPEN if blocks[k].get(t)]
        bc = [blocks[k][t] for k in R.CLOSED if blocks[k].get(t)]
        so, sc = R.summarise(bo, f"open/{t}"), R.summarise(bc, f"closed/{t}")
        dd = R.contrast(bo, bc, f"diff/{t}")
        diffs[t] = dd
        pooled.append({"technique": t, "desc": desc, "open_pts": 100 * so["est"], "open_lo": 100 * so["lo"], "open_hi": 100 * so["hi"],
                       "open_datasets": len(bo), "closed_pts": 100 * sc["est"], "closed_lo": 100 * sc["lo"],
                       "closed_hi": 100 * sc["hi"], "closed_datasets": len(bc), "diff_pts": 100 * dd["est"],
                       "diff_lo": 100 * dd["lo"], "diff_hi": 100 * dd["hi"], "diff_p_two": dd["p_two"]})
    hp = holm({r["technique"]: r["diff_p_two"] for r in pooled if math.isfinite(r["diff_p_two"])})
    for r in pooled:
        h = hp.get(r["technique"], {})
        r["diff_p_holm"], r["diff_reject_holm"] = h.get("p_holm"), h.get("reject")
    pooled.sort(key=lambda r: -abs(r["open_pts"]))
    write_csv(R.RESULTS / "run9_open_vs_closed.csv", pooled)
    # ---- matched pairs
    pairs = []
    for c, o in R.PAIR.items():
        if not o:
            continue
        for t in R.TECH:
            if blocks[o].get(t) and blocks[c].get(t):
                dd = R.contrast([blocks[o][t]], [blocks[c][t]], f"pair/{o}/{c}/{t}")
                so, sc = R.summarise([blocks[o][t]], f"{o}/{t}"), R.summarise([blocks[c][t]], f"{c}/{t}")
                pairs.append({"open": o, "closed": c, "technique": t, "open_pts": 100 * so["est"], "closed_pts": 100 * sc["est"],
                              "diff_pts": 100 * dd["est"], "diff_lo": 100 * dd["lo"], "diff_hi": 100 * dd["hi"],
                              "diff_p_two": dd["p_two"]})
    write_csv(R.RESULTS / "run9_pairs.csv", pairs)
    # ---- bare accuracy gap (leakage signal)
    bare = []
    for c, o in list(R.PAIR.items()) + [(None, None)]:
        if c is None:
            bo = [blocks[k]["bare"] for k in R.OPEN if blocks[k].get("bare")]
            bc = [blocks[k]["bare"] for k in R.CLOSED if blocks[k].get("bare")]
            dd, name = R.contrast(bo, bc, "bare/all"), "pooled (3 open vs 4 closed)"
            so, sc = R.summarise(bo, "bare/open"), R.summarise(bc, "bare/closed")
        elif o and blocks[o].get("bare") and blocks[c].get("bare"):
            dd, name = R.contrast([blocks[o]["bare"]], [blocks[c]["bare"]], f"bare/{o}/{c}"), f"{o} vs {c}"
            so, sc = R.summarise([blocks[o]["bare"]], f"bare/{o}"), R.summarise([blocks[c]["bare"]], f"bare/{c}")
        else:
            continue
        bare.append({"comparison": name, "open_acc": 100 * so["est"], "closed_acc": 100 * sc["est"], "gap_pts": 100 * dd["est"],
                     "gap_lo": 100 * dd["lo"], "gap_hi": 100 * dd["hi"]})
    write_csv(R.RESULTS / "run9_bare_gap.csv", bare)
    # ---- rank correlation over the 8 techniques
    techs = [t for t in R.TECH if all(any(blocks[k].get(t) for k in side) for side in (R.OPEN, R.CLOSED))]
    rho, lo, hi = rank_boot(blocks, techs)
    rank = {"techniques": techs, "spearman": rho, "lo90": lo, "hi90": hi}
    # also without the two extreme-scale techniques (D2 ids, D3 display), which dominate the ranking
    t2 = [t for t in techs if t not in ("D2", "D3")]
    rho2, lo2, hi2 = rank_boot(blocks, t2)
    rank.update({"spearman_excl_D2_D3": rho2, "lo90_excl": lo2, "hi90_excl": hi2, "techniques_excl": t2})
    (R.RESULTS / "run9_rank.json").write_text(json.dumps(rank, indent=1), encoding="utf-8")
    # ---- names experiment
    e2 = [r for r in rows if r["technique"].startswith("E")]
    write_csv(R.RESULTS / "run9_names_experiment.csv", e2)
    adj, tools = adjusted(blocks)
    write_csv(R.RESULTS / "run9_adjusted.csv", adj)
    write_csv(R.RESULTS / "run9_tools_decomposition.csv", tools)
    table(pooled, pairs, bare, rank, e2, rows, adj, tools)
    plots(pooled, rows)
    plot_vs_bare(rows, adj)
    return {"pooled": pooled, "pairs": pairs, "bare": bare, "rank": rank, "adjusted": adj}


# ============================================================================================ difficulty adjustment
# EXPLORATORY (added 2026-11-11 at the coordinator's request, after the provisional blocks were seen; not pre-registered).
CEILING = "scotlease25"


def _cov(bare_acc: float, kind: str) -> float:
    """Difficulty covariate from the bare accuracy (a proportion): headroom in points, or the bare log-odds."""
    if kind == "headroom":
        return 100.0 * (1.0 - bare_acc)
    p = min(max(bare_acc, 0.5 / 1000), 1 - 0.5 / 1000)
    return math.log(p / (1 - p))


def meta_reg(e, s, x, closed):
    """Random-effects meta-regression e = a + b x + c closed (+ u + eps), tau^2 by the method of moments, HKSJ variance,
    t on k - 3 df. Returns dict with c, its 90% interval (HKSJ and HKSJ with q >= 1), b, tau^2, k."""
    from scipy.stats import t as tdist
    e, s, x, closed = (np.asarray(v, float) for v in (e, s, x, closed))
    s = np.maximum(s, 0.1)      # floor of 0.1 points: a dataset whose items never change (SE 0) would get infinite weight
    k, p = len(e), 3
    X = np.column_stack([np.ones(k), x, closed])
    if k <= p or np.linalg.matrix_rank(X) < p:
        return None
    w0 = 1.0 / np.maximum(s ** 2, 1e-6)
    W0 = np.diag(w0)
    A0 = np.linalg.inv(X.T @ W0 @ X)
    b0 = A0 @ X.T @ W0 @ e
    Q = float(((e - X @ b0) ** 2 * w0).sum())
    P = W0 - W0 @ X @ A0 @ X.T @ W0
    tau2 = max(0.0, (Q - (k - p)) / float(np.trace(P)))
    w = 1.0 / (s ** 2 + tau2)
    W = np.diag(w)
    A = np.linalg.inv(X.T @ W @ X)
    beta = A @ X.T @ W @ e
    q = float(((e - X @ beta) ** 2 * w).sum()) / (k - p)
    tq = float(tdist.ppf(0.95, k - p))
    se, se_mod = math.sqrt(q * A[2, 2]), math.sqrt(max(q, 1.0) * A[2, 2])
    seb = math.sqrt(q * A[1, 1])
    return {"c": float(beta[2]), "c_lo": float(beta[2] - tq * se), "c_hi": float(beta[2] + tq * se),
            "c_lo_mod": float(beta[2] - tq * se_mod), "c_hi_mod": float(beta[2] + tq * se_mod),
            "p_two": float(2 * tdist.sf(abs(beta[2]) / max(se, 1e-12), k - p)), "b": float(beta[1]), "b_se": seb,
            "a": float(beta[0]), "tau2": tau2, "k": k, "df": k - p, "A": A, "q": q}


def _w_mean(v, cls, w):
    ww = np.array([w.get(c, 0) for c in cls], float)
    return float((ww * np.asarray(v)).sum() / max(ww.sum(), 1e-9))


def adjusted(blocks: dict, B: int = 2000) -> tuple[list[dict], list[dict]]:
    """Per technique: the open - closed shift at matched difficulty (c), with and without the ceiling dataset, for two
    covariates (headroom = 100 - bare accuracy; bare log-odds). HKSJ meta-regression intervals (primary) and a class
    bootstrap within datasets (secondary; it ignores between-dataset heterogeneity, so it is narrower)."""
    out, tools = [], []
    ks = [k for k in R.OPEN + R.CLOSED if blocks.get(k) and blocks[k].get("bare")]
    rng = np.random.default_rng(R.SEED + 7)
    for t, (desc, *_r) in R.TECH.items():
        have = [k for k in ks if blocks[k].get(t)]
        for kind in ("headroom", "logodds"):
            for excl in (False, True):
                use = [k for k in have if not (excl and k == CEILING)]
                e = [100 * float(np.mean(blocks[k][t]["v"])) for k in use]
                s = [100 * R.cr1_se([blocks[k][t]]) for k in use]
                x = [_cov(float(np.mean(blocks[k]["bare"]["v"])), kind) for k in use]
                cl = [1.0 if k in R.CLOSED else 0.0 for k in use]
                m = meta_reg(e, s, x, cl)
                row = {"technique": t, "desc": desc, "covariate": kind, "without_ceiling": excl, "datasets": len(use)}
                if m is None:
                    out.append(dict(row, note="too few datasets"))
                    continue
                # class bootstrap within datasets (effects and bare accuracy from the same resampled classes)
                cs = []
                for _ in range(B if kind == "headroom" else 0):
                    eb, xb = [], []
                    for k in use:
                        cls_all = sorted(set(blocks[k]["bare"]["cls"]))
                        wts = dict(zip(cls_all, rng.multinomial(len(cls_all), np.full(len(cls_all), 1 / len(cls_all)))))
                        eb.append(100 * _w_mean(blocks[k][t]["v"], blocks[k][t]["cls"], wts))
                        xb.append(_cov(_w_mean(blocks[k]["bare"]["v"], blocks[k]["bare"]["cls"], wts), kind))
                    X = np.column_stack([np.ones(len(use)), xb, cl])
                    try:
                        cs.append(float(np.linalg.lstsq(X, np.asarray(eb), rcond=None)[0][2]))
                    except np.linalg.LinAlgError:
                        pass
                blo, bhi = (np.quantile(cs, [0.05, 0.95]) if cs else (float("nan"), float("nan")))
                raw_o = np.mean([ei for ei, c in zip(e, cl) if c == 0])
                raw_c = np.mean([ei for ei, c in zip(e, cl) if c == 1])
                out.append(dict(row, raw_open_minus_closed=float(raw_o - raw_c), shift_open_minus_closed=-m["c"],
                                shift_lo=-m["c_hi"], shift_hi=-m["c_lo"], shift_lo_mod=-m["c_hi_mod"], shift_hi_mod=-m["c_lo_mod"],
                                p_two_hksj=m["p_two"], slope_per_cov_unit=m["b"], slope_se=m["b_se"], tau2=m["tau2"], df=m["df"],
                                boot_shift_lo=-float(bhi), boot_shift_hi=-float(blo)))
                # OpsDeck vs MetaTool (both tool catalogues): how much of the raw difference remains at matched difficulty
                if kind == "headroom" and not excl and "opsdeck24" in use and "metatool" in use:
                    io, im = use.index("opsdeck24"), use.index("metatool")
                    raw = e[io] - e[im]
                    expl = m["b"] * (x[io] - x[im])
                    rem = raw - expl
                    se_rem = math.sqrt(s[io] ** 2 + s[im] ** 2 + (x[io] - x[im]) ** 2 * m["b_se"] ** 2)
                    tools.append({"technique": t, "desc": desc, "opsdeck_pts": e[io], "metatool_pts": e[im],
                                  "raw_opsdeck_minus_metatool": raw, "headroom_opsdeck": x[io], "headroom_metatool": x[im],
                                  "explained_by_headroom": expl, "remaining": rem, "remaining_lo": rem - 1.645 * se_rem,
                                  "remaining_hi": rem + 1.645 * se_rem,
                                  "share_remaining": rem / raw if abs(raw) > 1e-9 else float("nan")})
    return out, tools


def plot_vs_bare(rows, adj) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    byd = {(r["dataset"], r["technique"]): r for r in rows}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.4))
    for ax, t in zip(axes.ravel(), R.TECH):
        xs = {"open": [], "closed": []}
        for k in R.OPEN + R.CLOSED:
            r, b = byd.get((k, t)), byd.get((k, "BARE"))
            if not r or not b or not math.isfinite(r["effect_pts"]):
                continue
            side = "open" if k in R.OPEN else "closed"
            x, e = b["effect_pts"], r["effect_pts"]
            xs[side].append((x, e))
            ax.errorbar(x, e, yerr=[[e - r["lo_pts"]], [r["hi_pts"] - e]] if math.isfinite(r["lo_pts"]) else None,
                        fmt="o" if side == "open" else "s", color=OKABE[side], ms=6, capsize=2, lw=1,
                        mfc="white" if k == CEILING else OKABE[side])
            ax.annotate(R.LABEL[k].split(" ")[0].split("-")[0], (x, e), textcoords="offset points", xytext=(4, 3), fontsize=7)
        m = next((a for a in adj if a["technique"] == t and a["covariate"] == "headroom" and not a["without_ceiling"]
                  and "shift_open_minus_closed" in a), None)
        if m:
            # common-slope lines of the meta-regression: e = a + b (100 - bare) + c closed
            allx = [p[0] for v in xs.values() for p in v]
            gx = np.linspace(min(allx) - 1, max(allx) + 1, 50)
            sl = m["slope_per_cov_unit"]
            for side, sign in (("open", 0.0), ("closed", 1.0)):
                pts = xs[side]
                if not pts:
                    continue
                # intercept so that the line passes through the side's covariate-adjusted mean
                xm, em = np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts])
                ax.plot(gx, em + sl * ((100 - gx) - (100 - xm)), color=OKABE[side], lw=1.2, ls="-" if side == "open" else "--")
            ax.set_title(f"{t}: {R.TECH[t][0]}\nshift at matched headroom {m['shift_open_minus_closed']:+.1f} "
                         f"[{m['shift_lo']:+.1f}, {m['shift_hi']:+.1f}]", fontsize=8)
        else:
            ax.set_title(f"{t}: {R.TECH[t][0]}", fontsize=8)
        ax.axhline(0, color=OKABE["grey"], lw=0.6)
        ax.tick_params(labelsize=8)
    fig.supxlabel("Bare-call accuracy of the dataset (%)")
    fig.supylabel("Effect (accuracy points), 90% wild-cluster interval")
    fig.suptitle("EXPLORATORY: effect vs bare accuracy. Blue circles = open, orange squares = closed (hollow = ScotLease, "
                 "ceiling); lines = the meta-regression's common slope through each side's mean", fontsize=10)
    fig.tight_layout()
    fig.savefig(R.FIG / "run9_effect_vs_bare.png", dpi=150)
    plt.close(fig)
    ALT["vs_bare"] = ("Eight panels, one per technique: x = the dataset's bare-call accuracy, y = the technique's effect, "
                      "open datasets as blue circles and closed as orange squares (ScotLease hollow, a ceiling dataset), "
                      "with 90% intervals and two parallel fitted lines (solid open, dashed closed) from a meta-regression "
                      "on headroom; each title gives the open - closed shift at matched headroom.")
    (R.FIG / "alt_text.json").write_text(json.dumps(ALT, indent=1), encoding="utf-8")


def f1(x, lo=None, hi=None) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]" if lo is not None and math.isfinite(lo) else f"{x:+.1f}"


def _adj_rows(adj, kind, excl):
    return {a["technique"]: a for a in adj if a["covariate"] == kind and a["without_ceiling"] == excl}


def table(pooled, pairs, bare, rank, e2, rows, adj=(), tools=()) -> None:
    R.REPORT.mkdir(parents=True, exist_ok=True)
    L = ["# Run 9: open vs closed datasets on Jev 1.13", ""]
    if adj:
        h, hx, lo_, lx = (_adj_rows(adj, "headroom", False), _adj_rows(adj, "headroom", True),
                          _adj_rows(adj, "logodds", False), _adj_rows(adj, "logodds", True))
        L += ["## Headline (EXPLORATORY): open − closed at matched difficulty", "",
              "Bare accuracy differs a lot between datasets (ScotLease-25 is at the ceiling, 99.7%), and helpful effects grow "
              "with headroom, so the raw pooled difference is confounded by difficulty. Per technique, a random-effects "
              "meta-regression of the per-dataset effect on headroom (100 − bare accuracy) with an open/closed indicator "
              "(τ² by moments; HKSJ variance; t on k − 3 df). The shift is open minus closed at the same headroom. "
              "Exploratory: added after the provisional results were seen, not pre-registered.", "",
              "| Technique | Raw open − closed | Shift at matched headroom [90% HKSJ] | the same without ScotLease | "
              "Shift at matched bare log-odds | the same without ScotLease | Class-bootstrap 90% (headroom, all) |",
              "|---|---|---|---|---|---|---|"]

        def cell(a):
            if not a or "shift_open_minus_closed" not in a:
                return "n/a"
            return f"{a['shift_open_minus_closed']:+.1f} [{a['shift_lo']:+.1f}, {a['shift_hi']:+.1f}] (k = {a['datasets']})"
        for t in R.TECH:
            a = h.get(t, {})
            bs = (f"[{a['boot_shift_lo']:+.1f}, {a['boot_shift_hi']:+.1f}]" if a.get("boot_shift_lo") is not None
                  and math.isfinite(a.get("boot_shift_lo", float('nan'))) else "n/a")
            L.append(f"| {t}: {R.TECH[t][0]} | {a.get('raw_open_minus_closed', float('nan')):+.1f} | {cell(a)} | "
                     f"{cell(hx.get(t))} | {cell(lo_.get(t))} | {cell(lx.get(t))} | {bs} |")
        L += ["", "HKSJ intervals carry the between-dataset heterogeneity (with 6 or 7 datasets they are wide); the class "
              "bootstrap resamples gold classes within datasets only, so it is narrower and optimistic.", ""]
        if tools:
            L += ["### OpsDeck-24 vs MetaTool (both tool catalogues): how much of the difference remains at matched headroom", "",
                  "| Technique | OpsDeck | MetaTool | Raw OpsDeck − MetaTool | Explained by headroom (slope × Δheadroom) | "
                  "Remaining [90%] | Share remaining |", "|---|---|---|---|---|---|---|"]
            for r in tools:
                L.append(f"| {r['technique']}: {r['desc']} | {r['opsdeck_pts']:+.1f} | {r['metatool_pts']:+.1f} | "
                         f"{r['raw_opsdeck_minus_metatool']:+.1f} | {r['explained_by_headroom']:+.1f} | "
                         f"{f1(r['remaining'], r['remaining_lo'], r['remaining_hi'])} | {r['share_remaining']:.0%} |")
            L += ["", f"Headroom: OpsDeck {tools[0]['headroom_opsdeck']:.1f}, MetaTool {tools[0]['headroom_metatool']:.1f} points. "
                  "The slope is the meta-regression's common slope over all seven datasets.", ""]
        L += [f"![{ALT_VS}](../../experiments/figures/run9/run9_effect_vs_bare.png)", "",
              "## Pre-specified raw comparison", ""]
    L += [
         "Accuracy points, 90% wild-cluster (gold-class) intervals. Open = Run 8's fresh items of CLINC150 (validation split, "
         "1,500), LEDGAR (555) and MetaTool (399); closed = the four private synthetic datasets (about 1,000 test items each). "
         "Pooled effects are dataset-equal means within a side. Difference = open minus closed (classes resampled within each "
         "dataset); Holm over the 8 techniques. Ranked by the size of the open effect.", "",
         "| Rank | Technique | Open effect [90% CI] | Closed effect [90% CI] | Open - closed [90% CI] | p (Holm) |",
         "|---|---|---|---|---|---|"]
    for i, r in enumerate(pooled, 1):
        ph = r.get("diff_p_holm")
        phs = f"{ph:.3f}{' *' if r.get('diff_reject_holm') else ''}" if ph is not None else "n/a"
        L.append(f"| {i} | {r['technique']}: {r['desc']} | {f1(r['open_pts'], r['open_lo'], r['open_hi'])} | "
                 f"{f1(r['closed_pts'], r['closed_lo'], r['closed_hi'])} | {f1(r['diff_pts'], r['diff_lo'], r['diff_hi'])} | {phs} |")
    L += ["", "\\* the open - closed difference passes Holm at 0.05 (two-sided).", "",
          f"**Rank correlation** (Spearman, the 8 pooled effects, open vs closed): {rank['spearman']:.2f} "
          f"[{rank['lo90']:.2f}, {rank['hi90']:.2f}] (90% class bootstrap); without D2 and D3 (the two largest-scale "
          f"effects): {rank['spearman_excl_D2_D3']:.2f} [{rank['lo90_excl']:.2f}, {rank['hi90_excl']:.2f}].", "",
          "## Bare-call accuracy (leakage signal)", "", "| Comparison | Open | Closed | Gap (open - closed) [90% CI] |",
          "|---|---|---|---|"]
    for b in bare:
        L.append(f"| {b['comparison']} | {b['open_acc']:.1f}% | {b['closed_acc']:.1f}% | {f1(b['gap_pts'], b['gap_lo'], b['gap_hi'])} |")
    L += ["", "## Matched pairs (open minus its closed mirror)", "",
          "| Technique | CLINC-V − KitchenOps | MetaTool − OpsDeck | LEDGAR − ScotLease |", "|---|---|---|---|"]
    by = {(p["open"], p["technique"]): p for p in pairs}
    for t in R.TECH:
        cells = []
        for o in ("clinc_v", "metatool", "ledgar"):
            p = by.get((o, t))
            cells.append(f"{p['open_pts']:+.1f} vs {p['closed_pts']:+.1f}: {f1(p['diff_pts'], p['diff_lo'], p['diff_hi'])}" if p else "n/a")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    L += ["", "## Per dataset", "", "| Technique | " + " | ".join(R.LABEL[k] for k in R.OPEN + R.CLOSED) + " |",
          "|---|" + "---|" * len(R.OPEN + R.CLOSED)]
    byd = {(r["dataset"], r["technique"]): r for r in rows}
    for t in list(R.TECH) + ["BARE"]:
        cells = []
        for k in R.OPEN + R.CLOSED:
            r = byd.get((k, t))
            cells.append(f1(r["effect_pts"], r["lo_pts"], r["hi_pts"]) if r and math.isfinite(r["effect_pts"]) else "n/a")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    L += ["", "## Names experiment (one-word vs two-word names vs two-word + description)", "",
          "| Dataset | Contrast | Effect [90% CI] | Treatment acc | Control acc |", "|---|---|---|---|---|"]
    for r in e2:
        L.append(f"| {R.LABEL[r['dataset']]} | {r['technique']}: {r['desc']} | {f1(r['effect_pts'], r['lo_pts'], r['hi_pts'])} | "
                 f"{r['treat_acc']:.1f}% | {r['ctrl_acc']:.1f}% |")
    L += ["", "## Figures", "",
          f"![{ALT['paired']}](../../experiments/figures/run9/run9_paired.png)", "",
          f"![{ALT['scatter']}](../../experiments/figures/run9/run9_scatter.png)", "",
          f"![{ALT['panels']}](../../experiments/figures/run9/run9_panels.png)", ""]
    (R.REPORT / "open_vs_closed.md").write_text("\n".join(L), encoding="utf-8")
    R.log("wrote reports/run9/open_vs_closed.md")


ALT_VS = ("Eight panels, one per technique: effect against the dataset's bare accuracy, open datasets as blue circles and "
          "closed as orange squares (ScotLease hollow, a ceiling dataset), with parallel fitted lines per side from the "
          "headroom meta-regression; titles give the open minus closed shift at matched headroom.")
ALT = {"paired": "Dot-and-interval chart, one row per technique ranked by the open effect: blue dot = pooled effect on the "
                 "three open datasets, orange square = pooled effect on the four closed datasets, with 90% intervals; a "
                 "vertical line at zero.",
       "scatter": "Scatter of the eight techniques: x = pooled open effect, y = pooled closed effect, in accuracy points, with "
                  "90% interval whiskers and a dashed y = x line; points near the line mean the effect is the same on open "
                  "and closed data.",
       "panels": "Eight small panels, one per technique: each dataset's effect with its 90% interval, open datasets in blue "
                 "circles and closed datasets in orange squares, and a vertical line at zero."}


def plots(pooled, rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R.FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # 1. paired dot-and-interval
    P = [r for r in pooled]
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(P) + 1.4))
    handles = {}
    for i, r in enumerate(P):
        y = len(P) - 1 - i
        for side, mk, off in (("open", "o", 0.14), ("closed", "s", -0.14)):
            e, lo, hi = r[f"{side}_pts"], r[f"{side}_lo"], r[f"{side}_hi"]
            if math.isfinite(e):
                h = ax.errorbar(e, y + off, xerr=[[e - lo], [hi - e]] if math.isfinite(lo) else None, fmt=mk,
                                color=OKABE[side], ms=6, capsize=3, lw=1.4)
                handles.setdefault(side, h)
    ax.axvline(0, color=OKABE["grey"], lw=1)
    ax.set_yticks(range(len(P)))
    ax.set_yticklabels([f"{r['technique']}: {r['desc']}" for r in P][::-1])
    ax.set_xlabel("Change in accuracy (points), 90% wild-cluster interval")
    ax.set_title("Jev 1.13: technique effects on open vs closed datasets")
    ax.legend([handles[s] for s in ("open", "closed") if s in handles],
              [{"open": "open (3 public datasets)", "closed": "closed (4 private synthetic datasets)"}[s]
               for s in ("open", "closed") if s in handles], loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(R.FIG / "run9_paired.png", dpi=160)
    plt.close(fig)
    # 2. scatter with y = x
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    xs = [r["open_pts"] for r in P]
    ys = [r["closed_pts"] for r in P]
    lim = [min(xs + ys + [0]) - 5, max(xs + ys + [0]) + 5]
    ax.plot(lim, lim, ls="--", color=OKABE["grey"], lw=1, label="y = x")
    ax.axhline(0, color=OKABE["grey"], lw=0.6)
    ax.axvline(0, color=OKABE["grey"], lw=0.6)
    for r in P:
        ax.errorbar(r["open_pts"], r["closed_pts"], xerr=[[r["open_pts"] - r["open_lo"]], [r["open_hi"] - r["open_pts"]]],
                    yerr=[[r["closed_pts"] - r["closed_lo"]], [r["closed_hi"] - r["closed_pts"]]], fmt="o",
                    color=OKABE["purple"], ms=5, capsize=2, lw=1)
        ax.annotate(r["technique"], (r["open_pts"], r["closed_pts"]), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Open datasets: pooled effect (points)")
    ax.set_ylabel("Closed datasets: pooled effect (points)")
    ax.set_title("Open vs closed effects (Jev 1.13)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(R.FIG / "run9_scatter.png", dpi=160)
    plt.close(fig)
    # 3. per-dataset panels
    techs = list(R.TECH)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8))
    byd = {(r["dataset"], r["technique"]): r for r in rows}
    ks = list(R.OPEN) + list(R.CLOSED)
    for ax, t in zip(axes.ravel(), techs):
        for j, k in enumerate(ks):
            r = byd.get((k, t))
            y = len(ks) - 1 - j
            if not r or not math.isfinite(r["effect_pts"]):
                continue
            side = "open" if k in R.OPEN else "closed"
            e, lo, hi = r["effect_pts"], r["lo_pts"], r["hi_pts"]
            ax.errorbar(e, y, xerr=[[e - lo], [hi - e]] if math.isfinite(lo) else None, fmt="o" if side == "open" else "s",
                        color=OKABE[side], ms=5, capsize=2, lw=1.2)
        ax.axvline(0, color=OKABE["grey"], lw=0.8)
        ax.set_yticks(range(len(ks)))
        ax.set_yticklabels([R.LABEL[k] for k in ks][::-1], fontsize=8)
        ax.set_title(f"{t}: {R.TECH[t][0]}", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
    fig.supxlabel("Change in accuracy (points), 90% wild-cluster interval; blue circles = open, orange squares = closed")
    fig.tight_layout()
    fig.savefig(R.FIG / "run9_panels.png", dpi=150)
    plt.close(fig)
    (R.FIG / "alt_text.json").write_text(json.dumps(ALT, indent=1), encoding="utf-8")
    R.log("wrote figures to experiments/figures/run9/")
