"""visuals_data_v4.csv = every row of v3 plus the Run 4 rows the v4 figures need.

    python experiments/build_visuals_data_v4.py

No API calls. Runs build_visuals_data_v3.py (which rewrites v1-v3 unchanged), then appends, from
experiments/results/run4_primary.csv, run4_secondary.csv and run4_timesplit.csv:
  * Run 4 test / pass counts and the number of datasets;
  * X1a, X1b (local combination non-inferiority at 5 and 100 per class) and X3a-c (why wrong labels hurt);
  * X1a_cent (bare x nearest centroid at 5 per class, secondary) and the X3 "all three changed" costs;
  * the CFPB time split: prompt minus bare and product minus prompt (accuracy, near-duplicate clusters).
"""
from __future__ import annotations

import csv
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = RES / "visuals_data_v4.csv"

g = runpy.run_path(str(ROOT / "experiments" / "build_visuals_data_v3.py"))
rows: list[dict] = list(g["rows"])
read = g["read"]
idx = {r["key"]: r for r in rows}


def add(panel, key, label, value, lo=None, hi=None, unit="points", status="", src="", loc="", formula=""):
    def r(x):
        return "" if x is None or x == "" else float(x)
    row = dict(visual="run4", panel=panel, key=key, label=label, value=r(value), ci_lo=r(lo), ci_hi=r(hi), unit=unit,
               status=status, source_file=src, source_locator=loc, formula=formula)
    rows.append(row)
    idx[key] = row


P = "experiments/results/run4_primary.csv"
S = "experiments/results/run4_secondary.csv"
T = "experiments/results/run4_timesplit.csv"

prim = {r["test"]: r for r in read("run4_primary.csv")}
add("counts", "run4_tests", "Run 4 pre-registered tests", len(prim), unit="count", status="descriptive", src=P, loc="rows")
add("counts", "run4_pass", "Run 4 tests passed (reject=True)", sum(r["reject"] == "True" for r in prim.values()),
    unit="count", status="confirmatory", src=P, loc="reject==True")
add("counts", "run4_n_datasets", "datasets in Run 4 X1", len(json.loads(prim["X1b"]["per_dataset"])), unit="count",
    status="descriptive", src=P, loc="test=X1b; len(per_dataset)")
for t in ("X1a", "X1b", "X3a", "X3b", "X3c"):
    r = prim[t]
    add("tests", f"R4_{t}", f"Run 4 {t}: {r['desc'][:90]}", float(r["estimate"]) * 100, float(r["ci90_lo"]) * 100,
        float(r["ci90_hi"]) * 100, status=f"confirmatory ({r['decision']})", src=P, loc=f"test={t}; estimate, ci90")

sec = [r for r in read("run4_secondary.csv")]


def srow(test, scheme="class"):
    return [r for r in sec if r["test"] == test and r["scheme"] == scheme][0]


r = srow("X1a_cent")
add("secondary", "R4_X1a_cent", "Run 4: bare x nearest centroid(5) minus the kNN-20 prompt(5), class clusters",
    float(r["estimate"]) * 100, float(r["ci90_lo"]) * 100, float(r["ci90_hi"]) * 100,
    status="secondary (pre-specified, no decision)", src=S, loc="test=X1a_cent; scheme=class")
for t in ("del 3 - clean", "dist 3 - clean", "same 3 - clean"):
    r = srow(t)
    add("secondary", f"R4_{t.replace(' ', '_')}", f"Run 4 X3 component: {t}", float(r["estimate"]) * 100,
        float(r["ci90_lo"]) * 100, float(r["ci90_hi"]) * 100, status="secondary (X3 component)", src=S,
        loc=f"test={t}; scheme=class")

# Run 4 at 5 per class (secondary): the prompt's lead over bare and over the tuned classifier (rows store bare/LR minus
# the prompt, so the sign is flipped)
for t, key, lab in (("X1_p5_bare", "R4_p5_prompt_minus_bare", "bare call"),
                    ("X1_p5_lr_alone", "R4_p5_prompt_minus_lr", "tuned classifier")):
    r = srow(t)
    add("secondary", key, f"Run 4 at 5/class: prompt minus {lab}, class clusters", -float(r["estimate"]) * 100,
        -float(r["ci90_hi"]) * 100, -float(r["ci90_lo"]) * 100, status="secondary (pre-specified, no decision)", src=S,
        loc=f"test={t}; scheme=class", formula="-(estimate); CI = -(CI) swapped")

# X2 pool redraws of the G5 difference (Run 2 items)
x2 = [r for r in read("run4_x2.csv") if r["test"] == "X2 G5 product - prompt100"
      and r["analysis"] == "across pool draws (group clusters)"][0]
draws = json.loads(x2["draws_estimates"])
add("x2", "R4_X2_G5_n_draws", "X2: pool draws of the G5 product minus prompt(100)", len(draws), unit="count",
    status="secondary", src="experiments/results/run4_x2.csv",
    loc="test='X2 G5 product - prompt100'; analysis='across pool draws (group clusters)'; len(draws_estimates)")
add("x2", "R4_X2_G5_above_zero", "X2: draws with the G5 difference above zero", sum(d > 0 for d in draws), unit="count",
    status="secondary", src="experiments/results/run4_x2.csv",
    loc="test='X2 G5 product - prompt100'; analysis='across pool draws (group clusters)'; draws_estimates > 0")
add("x2", "R4_X2_G5_min", "X2: smallest G5 difference across draws", min(draws) * 100, status="secondary",
    src="experiments/results/run4_x2.csv", loc="min(draws_estimates)")
add("x2", "R4_X2_G5_max", "X2: largest G5 difference across draws", max(draws) * 100, status="secondary",
    src="experiments/results/run4_x2.csv", loc="max(draws_estimates)")

for r in read("run4_timesplit.csv"):
    if r["analysis"] == "time split, contrast (group clusters)" and r["test"] in ("TS_prompt_minus_bare",
                                                                                  "TS_product_minus_prompt"):
        lo, hi = json.loads(r["accuracy_ci90"])
        add("timesplit", f"R4_{r['test']}", f"CFPB time split (2025 pool, natural shares -> 2026 items): {r['test']}",
            float(r["accuracy"]) * 100, lo * 100, hi * 100, status="secondary (near-duplicate clusters)", src=T,
            loc=f"test={r['test']}; analysis='time split, contrast (group clusters)'; accuracy, accuracy_ci90")

# time split: pool sizes of the small classes where the product collapsed (per-class rows, product recall < 0.65)
small = sorted({int(r["pool_count"]) for r in read("run4_timesplit.csv")
                if r["analysis"] == "time split, per-class recall" and r["test"] == "TS_recall_product"
                and r["pool_count"] and float(r["recall"]) < 0.65 and int(r["pool_count"]) < 20})
add("timesplit", "R4_TS_small_pool_min", "time split: smallest pool count among the collapsed classes", min(small),
    unit="count", status="descriptive", src=T, loc="test=TS_recall_product; per-class rows with recall < 0.65, pool < 20")
add("timesplit", "R4_TS_small_pool_max", "time split: largest pool count among the collapsed classes", max(small),
    unit="count", status="descriptive", src=T, loc="test=TS_recall_product; per-class rows with recall < 0.65, pool < 20")

# joint Holm over all confirmatory tests (sensitivity; quoted in the protocol caption)
hj = read("r14_holm29.csv")
add("holm", "R4_holm_joint_m", "joint Holm: number of confirmatory tests", int(hj[0]["m"]), unit="count",
    status="exploratory (sensitivity)", src="experiments/results/r14_holm29.csv", loc="m")
for r in hj:
    if r["decision_changes"] == "True":
        add("holm", f"R4_holm_joint_{r['test']}", f"joint Holm adjusted p, {r['test']} (decision would change)",
            r["p_holm_joint"], unit="p", status="exploratory (sensitivity)", src="experiments/results/r14_holm29.csv",
            loc=f"test={r['test']}; p_holm_joint")

fields = ["visual", "panel", "key", "label", "value", "ci_lo", "ci_hi", "unit", "status", "source_file",
          "source_locator", "formula"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")
for k in [k for k in idx if k.startswith(("R4_", "run4_"))]:
    r = idx[k]
    print(f"  {k:28s} {r['value']:.4f}  [{r['ci_lo']}, {r['ci_hi']}]")
