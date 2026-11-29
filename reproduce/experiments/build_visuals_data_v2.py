"""visuals_data_v2.csv = every row of v1 plus the rows the Phase-2 figures need.

    python experiments/build_visuals_data_v2.py

No API calls. Runs build_visuals_data_v1.py (which rewrites v1 unchanged), then appends:
  * hero (a): shuffled-vs-true shares with the sign flipped (wrong information), the cryptic-id arm contrast with CI;
  * hero (b): accuracy at 5 and 100 labels per class for the prompt, the bare call, the trained classifier and the
    local combination, tweets and CFPB, each with its status (in a pre-registered test or not);
  * V2: the 12-of-53 null count from r8_null_cv.csv (replaces the prose rows; spend and manifests are not plotted);
  * V4: relative vendor cost and accuracy differences, derived from gate2_descriptive.csv / r12_a6, with formulas;
  * V5: nothing new (uses v1 keys).
Columns as in v1, plus `formula` for derived rows.
"""
from __future__ import annotations

import csv
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = RES / "visuals_data_v2.csv"

g = runpy.run_path(str(ROOT / "experiments" / "build_visuals_data_v1.py"))
rows: list[dict] = [dict(r, formula="") for r in g["rows"]]
read = g["read"]
idx = {r["key"]: r for r in rows}


def add(visual, panel, key, label, value, lo=None, hi=None, unit="points", status="exploratory", src="", loc="",
        formula=""):
    def r(x):
        return "" if x is None or x == "" else float(x)
    row = dict(visual=visual, panel=panel, key=key, label=label, value=r(value), ci_lo=r(lo), ci_hi=r(hi), unit=unit,
               status=status, source_file=src, source_locator=loc, formula=formula)
    rows.append(row)
    idx[key] = row


def val(k):
    return float(idx[k]["value"])


# ------------------------------------------------------------------ hero (a)
for t, ds in (("T5a", "tweets"), ("T5b", "CFPB")):
    r = idx[t]
    add("hero", "a", f"hero_shuffled_{ds}", f"shuffled class shares vs true shares, {ds}", -float(r["value"]),
        -float(r["ci_hi"]), -float(r["ci_lo"]), status="confirmatory", src=r["source_file"],
        loc=r["source_locator"], formula=f"-({t} estimate); CI = -(CI) swapped")
for r in read("gate_arms.csv"):
    if r["arm"] == "GATE_metatool_c_defs":
        add("hero", "a", "hero_cryptic_ids_defs", "cryptic tool ids: bare vs with definitions (arm contrast)",
            float(r["d_acc"]) * 100, float(r["d_acc_ci90_lo"]) * 100, float(r["d_acc_ci90_hi"]) * 100,
            status="arm contrast on Run 1 test items (not a test)", src="experiments/results/gate_arms.csv",
            loc="arm=GATE_metatool_c_defs; d_acc, d_acc_ci90_lo, d_acc_ci90_hi")

# ------------------------------------------------------------------ hero (b)
gd = {r["arm"]: r for r in read("gate2_descriptive.csv") if r["analysis"] == "arm"}
for ds, name in (("tweetfin", "tweets"), ("cfpb", "CFPB")):
    for P in (5, 100):
        a = gd[f"G2_{ds}_dense{P}"]
        add("hero", "b", f"hb_{ds}_prompt_{P}", f"20 nearest labelled examples in the prompt, {P}/class, {name}",
            float(a["acc_t"]) * 100, unit="% accuracy", status="confirmatory (arm of G4 / G5)",
            src="experiments/results/gate2_descriptive.csv", loc=f"analysis=arm; arm=G2_{ds}_dense{P}; acc_t")
    add("hero", "b", f"hb_{ds}_bare", f"bare call, {name}", float(gd[f"G2_{ds}_dense5"]["acc_c"]) * 100,
        unit="% accuracy", status="confirmatory (arm of G4)", src="experiments/results/gate2_descriptive.csv",
        loc=f"analysis=arm; arm=G2_{ds}_dense5; acc_c")
for r in read("r12_a3_p5_comparators.csv"):
    ds = r["dataset"]
    if ds not in ("tweetfin", "cfpb"):
        continue
    if r["comparator"] == "tuned dense LR, P=5, prior-corrected (G4 comparator)":
        add("hero", "b", f"hb_{ds}_clf_5", "trained classifier, 5/class", r["acc_comparator_pts"], unit="% accuracy",
            status="confirmatory (G4 comparator)", src="experiments/results/r12_a3_p5_comparators.csv",
            loc=f"dataset={ds}; comparator={r['comparator']}; acc_comparator_pts")
    if r["comparator"] == "bare Jev x vote x tuned LR (P=5)":
        add("hero", "b", f"hb_{ds}_combo_5", "bare call x vote x classifier, 5/class", r["acc_comparator_pts"],
            unit="% accuracy", status="exploratory", src="experiments/results/r12_a3_p5_comparators.csv",
            loc=f"dataset={ds}; comparator={r['comparator']}; acc_comparator_pts")
for r in read("r12_a4_p100_novendor.csv"):
    ds = r["dataset"]
    if ds in ("tweetfin", "cfpb") and r["comparator"] == "tuned dense LR, prior-corrected":
        add("hero", "b", f"hb_{ds}_clf_100", "trained classifier, 100/class", r["acc_comparator_pts"],
            unit="% accuracy", status="exploratory (not in a test)", src="experiments/results/r12_a4_p100_novendor.csv",
            loc=f"dataset={ds}; comparator={r['comparator']}; acc_comparator_pts")
for r in read("r12_a6_g5_all_datasets.csv"):
    if r["run"] == "Run 2" and r["dataset"] in ("tweetfin", "cfpb"):
        add("hero", "b", f"hb_{r['dataset']}_combo_100", "bare call x vote x classifier, 100/class",
            r["acc_ensemble_pts"], unit="% accuracy", status="confirmatory (arm of G5)",
            src="experiments/results/r12_a6_g5_all_datasets.csv", loc=f"run=Run 2; dataset={r['dataset']}; acc_ensemble_pts")

# ------------------------------------------------------------------ V2: 12 of 53 from a results file
for r in read("r8_null_cv.csv"):
    if r["metric"] == "logp_c0.005" and r["scheme"] == "margin0_asymmetric_screen_py_rule":
        add("V2", "calibrate", "v2_null_flagged", "content-free edits flagged by the screen rule with no effect floor",
            r["test_flagged"], unit="count", status="exploratory", src="experiments/results/r8_null_cv.csv",
            loc="metric=logp_c0.005; scheme=margin0_asymmetric_screen_py_rule; test_flagged")
        add("V2", "calibrate", "v2_null_n", "content-free edits", r["test_n"], unit="count", status="descriptive",
            src="experiments/results/r8_null_cv.csv", loc="metric=logp_c0.005; scheme=margin0_asymmetric_screen_py_rule; test_n")

# ------------------------------------------------------------------ V4: derived costs and differences
for ds in ("tweetfin", "cfpb"):
    k = f"G2_{ds}_dense100"
    full = val(f"{k}:usd1k_arm")
    bare = val(f"{k}:usd1k_bare")
    casc = val(f"cascade_{ds}:usd_per_1k_cascade")
    add("V4", "table", f"v4_{ds}_cost_bare", "relative vendor cost, bare call (prompt = 100)", 100 * bare / full,
        unit="index", status="descriptive", src="experiments/results/gate2_descriptive.csv",
        loc=f"arm={k}; usd_per_1k_c / usd_per_1k_t", formula="100 * usd_per_1k_c / usd_per_1k_t")
    add("V4", "table", f"v4_{ds}_cost_combo", "relative vendor cost, local combination (= one bare call)",
        100 * bare / full, unit="index", status="descriptive", src="experiments/results/gate2_descriptive.csv",
        loc=f"arm={k}; usd_per_1k_c / usd_per_1k_t",
        formula="combination sends exactly one bare call per item, so its vendor cost = bare cost")
    add("V4", "table", f"v4_{ds}_cost_cascade", "relative vendor cost, cascade (prompt = 100)", 100 * casc / full,
        unit="index", status="descriptive", src="experiments/results/gate2_descriptive.csv",
        loc=f"analysis=cascade operating point (G1); dataset={ds}; usd_per_1k_cascade / usd_per_1k_full",
        formula="100 * usd_per_1k_cascade / usd_per_1k_full")
    add("V4", "table", f"v4_{ds}_dacc_bare", "bare call minus examples prompt",
        val(f"{k}:acc_bare") - val(f"{k}:acc_arm"), status="descriptive (Run 2 arm)",
        src="experiments/results/gate2_descriptive.csv", loc=f"arm={k}; acc_c - acc_t", formula="100 * (acc_c - acc_t)")
    add("V4", "table", f"v4_{ds}_dacc_combo", "local combination minus examples prompt",
        val(f"G5:ens:{ds}"), status="confirmatory (component of pooled G5, non-inferior)",
        src="experiments/results/gate2_primary.csv", loc=f"test=G5; components; comp=ens:{ds}")
    add("V4", "table", f"v4_{ds}_dacc_cascade", "cascade minus examples prompt",
        val(f"cascade_{ds}:acc_cascade") - val(f"cascade_{ds}:acc_full_knn20"), status="exploratory (no decision)",
        src="experiments/results/gate2_descriptive.csv", loc=f"analysis=cascade operating point (G1); dataset={ds}",
        formula="100 * (acc_cascade - acc_full_knn20)")
    add("V4", "table", f"v4_{ds}_share_sent", "cascade: share of items sent to the model",
        val(f"cascade_{ds}:share_sent_to_jev"), unit="%", status="descriptive",
        src="experiments/results/gate2_descriptive.csv", loc=f"analysis=cascade operating point (G1); dataset={ds}; share_sent_to_jev")

# ------------------------------------------------------------------ V3 / V1: worked examples (request-level counts)
import json  # noqa: E402

WE = ROOT / "paper" / "worked_examples"
STATS = RES / "worked_examples_stats.csv"
if STATS.exists():
    for r in read("worked_examples_stats.csv"):
        if r["approach"] not in ("knn_examples_banking77", "wrong_labels_banking77"):
            continue
        a = r["approach"]
        net = 100 * (int(r["fixed"]) - int(r["broken"])) / int(r["n_requests"])
        pub = float(r["published_estimate_points"])
        assert abs(net - pub) < 0.005, f"{a}: (fixed - broken) / requests = {net} != published {pub}"
        for col in ("n_items", "n_requests", "fixed", "broken", "both_right", "both_wrong", "net_points",
                    "published_estimate_points"):
            add("V3", "strip", f"we_{a}:{col}", f"{a} {col} (request level)", r[col],
                unit="points" if "points" in col else "count", status="confirmatory-items (Run 1)",
                src="experiments/results/worked_examples_stats.csv", loc=f"approach={a}; {col}",
                formula="asserted: 100*(fixed-broken)/n_requests == published_estimate_points" if col == "net_points" else "")
FLAG = WE / "flagship_banking77.json"
if FLAG.exists():
    d = json.loads(FLAG.read_text(encoding="utf-8"))
    add("V3", "flagship", "we_flag_eligible", "requests eligible for the seeded draw (bare wrong, examples right, "
        "3 swapped labels wrong)", d["sample"]["eligible_requests"], unit="count", status="descriptive",
        src="paper/worked_examples/flagship_banking77.json", loc="sample.eligible_requests")
    add("V3", "flagship", "we_flag_n_options", "options in the flagship question (Banking77)",
        len(d["requests"]["1_bare"]["wire_request"]["questions"]["q"]["criteria"]), unit="count", status="descriptive",
        src="paper/worked_examples/flagship_banking77.json", loc="len(requests.1_bare.wire_request.questions.q.criteria)")
    tw = d["sample"]["three_way_counts_over_shared_requests"]
    fixed_by_ex = sum(c for k, c in tw.items() if k.startswith("bare wrong / kNN right"))
    add("V3", "flagship", "we_flag_fixed_by_examples_shared", "shared requests the examples fixed (bare wrong, kNN right)",
        fixed_by_ex, unit="count", status="descriptive", src="paper/worked_examples/flagship_banking77.json",
        loc="sample.three_way_counts_over_shared_requests['bare wrong / kNN right / *']")
    add("V3", "flagship", "we_flag_fixed_then_broken_shared", "of those, broken again by the swapped labels",
        tw["bare wrong / kNN right / top-3 relabelled wrong"], unit="count", status="descriptive",
        src="paper/worked_examples/flagship_banking77.json",
        loc="sample.three_way_counts_over_shared_requests['bare wrong / kNN right / top-3 relabelled wrong']")
    add("V3", "flagship", "we_flag_shared", "requests in both T1a and T4a", d["sample"]["requests_in_both_arms"],
        unit="count", status="descriptive", src="paper/worked_examples/flagship_banking77.json",
        loc="sample.requests_in_both_arms")
    for rk, req in d["requests"].items():
        add("V3", "flagship", f"we_flag_{rk}:tokens", f"billed input tokens, {req['label']}", req["billed_input_tokens"],
            unit="tokens", status="descriptive", src="paper/worked_examples/flagship_banking77.json",
            loc=f"requests.{rk}.billed_input_tokens")
        for opt, p in req["probabilities"].items():
            add("V3", "flagship", f"we_flag_{rk}:p:{opt}", f"probability of {opt}, {req['label']}", p,
                unit="probability", status="descriptive", src="paper/worked_examples/flagship_banking77.json",
                loc=f"requests.{rk}.probabilities['{opt}']")

fields = ["visual", "panel", "key", "label", "value", "ci_lo", "ci_hi", "unit", "status", "source_file",
          "source_locator", "formula"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")
