"""Forest plot and multiplicity table for every Jev 1.13 screened arm (free re-analysis; reviewers R1, R4).

Normal approximation to the bootstrap interval: se = (hi - lo) / (2 * 1.645); two-sided p from z = d_logp / se;
Benjamini-Hochberg q over the whole screened family. Arms flagged under the original S1 rule and under the 0.03 floor.
Writes experiments/results/forest_r6.csv and experiments/figures/fig8_forest.png.
"""
from __future__ import annotations

import csv
from math import erf, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
FILES = ["s1_r1.csv", "s1_r2.csv", "s1_r3.csv", "s1_r3b.csv", "s1_r4_clinc.csv"]
FLOOR = 0.04
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00", "grey": "#7a7a7a"}


def pval(z: float) -> float:
    return 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))


def main() -> None:
    rows, seen = [], set()
    for f in FILES:
        for r in csv.DictReader((RES / f).open(encoding="utf-8")):
            if r["tech"] in seen or r["tech"].startswith("AA_"):
                continue
            seen.add(r["tech"])
            d, lo, hi = float(r["d_logp"]), float(r["ci90_lo"]), float(r["ci90_hi"])
            se = max((hi - lo) / (2 * 1.645), 1e-6)
            rows.append({"tech": r["tech"], "dataset": r["dataset"], "d_acc": float(r["d_acc"]), "d_logp": d, "lo": lo, "hi": hi,
                         "p": pval(d / se), "promote_old": r["promote"] == "True", "harm_old": r["harm"] == "True"})
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p"])
    q = [0.0] * m
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, rows[i]["p"] * m / rank)
        q[i] = prev
    for i, r in enumerate(rows):
        r["q_bh"] = q[i]
        r["flag_old"] = r["promote_old"] or r["harm_old"]
        r["meets_floor"] = abs(r["d_logp"]) >= FLOOR
        r["flag_floor"] = r["flag_old"] and r["meets_floor"]
        r["flag_bh"] = r["q_bh"] < 0.10 and r["meets_floor"]
    with (RES / "forest_r6.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n_old = sum(r["flag_old"] for r in rows); n_fl = sum(r["flag_floor"] for r in rows); n_bh = sum(r["flag_bh"] for r in rows)
    print(f"{m} distinct arms; flagged by original S1 rule {n_old}; also |d_logp|>={FLOOR}: {n_fl}; BH q<0.10 and floor: {n_bh}")

    srt = sorted(rows, key=lambda r: r["d_logp"])
    fig, ax = plt.subplots(figsize=(8.5, 0.19 * m + 1.6))
    ax.axvspan(-FLOOR, FLOOR, color="#dddddd", alpha=0.7, label=f"null band (|Δ| < {FLOOR})")
    for y, r in enumerate(srt):
        col = OI["blue"] if r["flag_floor"] and r["d_logp"] > 0 else OI["verm"] if r["flag_floor"] else OI["grey"]
        ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=1.4)
        ax.plot(r["d_logp"], y, "o", color=col, ms=3.5)
    ax.set_yticks(range(m)); ax.set_yticklabels([f"{r['tech']} ({r['dataset']})" for r in srt], fontsize=6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Change in gold log-probability vs control (90% bootstrap interval)")
    ax.set_title("Every screened arm on Jev 1.13 (dev split): promoted (blue) / harmful (vermillion) after the 0.04 floor", fontsize=9)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    out = ROOT / "experiments" / "figures" / "fig8_forest.png"
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
