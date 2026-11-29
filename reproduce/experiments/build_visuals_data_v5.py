"""visuals_data_v5.csv = every row of visuals_data_v4.csv plus the round-15 and Run 4 rows the v5 figures need.

    python experiments/build_visuals_data_v5.py

No API calls, nothing recomputed from responses. Reads visuals_data_v4.csv read-only (it does NOT rerun the v1-v4
builders, so no earlier data file is rewritten) and appends, from captured result files:
  * r15_pool100.csv: the 15 local-combination-minus-prompt comparisons at 100 per class (class-cluster 90% CI;
    ToxicChat with two classes uses the item / near-duplicate-group CI, as Figure 1's caption says), the pooled
    random-effects estimate over the nine pre-registered comparisons and its range;
  * run4_descriptive.csv: mean worst-class recall at 100 per class over Run 4's three datasets (prompt, product);
  * r15_ts_prior_correction.csv: the time-split product minus prompt after EM share re-estimation;
  * run4_x2.csv: the prompt's lead over the bare call at 5 per class across the six pool draws (min, max);
  * r13_a1_mechanism_fit.csv: the Run 3 wrong-label dose-response, observed and modelled (primary M-log fit on all four
    Run 1 + 2 datasets, no refit), pooled and per dataset, with 90% class-cluster intervals and LODO ranges (Figure 5).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
SRC = RES / "visuals_data_v4.csv"
OUT = RES / "visuals_data_v5.csv"
FIELDS = ["visual", "panel", "key", "label", "value", "ci_lo", "ci_hi", "unit", "status", "source_file",
          "source_locator", "formula"]


def read(name):
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


with open(SRC, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
idx = {r["key"]: r for r in rows}


def add(visual, panel, key, label, value, lo=None, hi=None, unit="points", status="", src="", loc="", formula=""):
    assert key not in idx, f"duplicate key {key}"

    def r(x):
        return "" if x is None or x == "" else float(x)
    row = dict(visual=visual, panel=panel, key=key, label=label, value=r(value), ci_lo=r(lo), ci_hi=r(hi), unit=unit,
               status=status, source_file=src, source_locator=loc, formula=formula)
    rows.append(row)
    idx[key] = row


def br(s):
    """'[-1.55, +0.00]' -> (-1.55, 0.0)"""
    a, b = s.strip().strip("[]").split(",")
    return float(a), float(b)


# ------------------------------------------------------------------ r15_pool100.csv (Figure 1b, Figure 4, Figure 6)
P = "experiments/results/r15_pool100.csv"
# status words of paper v14 (section 2.3; Figure 1 alt text): Run 1 observed; Run 2 tweets / CFPB confirmed, item-level
# (G5); Run 2 ToxicChat observed; Run 3 secondary (H5 / H5i); Run 4 not shown (X1b)
STATUS = {"Run 1": "observed", "Run 2 tweetfin": "confirmed, item-level", "Run 2 cfpb": "confirmed, item-level",
          "Run 2 toxicchat": "observed", "Run 3": "secondary", "Run 4": "not shown"}
pool = read("r15_pool100.csv")
for r in pool:
    if not r["table"].startswith("studies"):
        continue
    run, ds = r["study"].split(" ")[0] + " " + r["study"].split(" ")[1], r["study"].split(" ")[2]
    st = STATUS.get(f"{run} {ds}", STATUS.get(run))
    ds_key = ds.replace("cfpb3", "cfpb")
    tox = ds == "toxicchat"
    lo, hi = br(r["ci90_item(group)"] if tox else r["ci90_class"])
    add("V5_fig1", "b", f"R15_pool_{run.replace(' ', '')}_{ds_key}", f"local combination minus kNN-20 prompt at 100/class, "
        f"{r['study']}", r["estimate_pts"], lo, hi, status=f"{st} (file: {r['status']})", src=P,
        loc=f"study={r['study']}; estimate_pts, {'ci90_item(group) (two classes)' if tox else 'ci90_class'}")
    idx[f"R15_pool_{run.replace(' ', '')}_{ds_key}"]["pre_registered"] = str(run != "Run 1" and not (run == "Run 2" and tox))
pre = [r for r in pool if r["table"] == "pooled estimates" and r["set"].startswith("confirmatory/secondary only")
       and r["variance"] == "class-cluster SE"][0]
lo, hi = br(pre["re_ci90"])
add("V5_fig1", "b", "R15_pool_RE9", "random-effects pooled local combination minus prompt, the nine pre-registered "
    "comparisons (G5, H5/H5i, X1b)", pre["re_mu_pts"], lo, hi, status="observed (post hoc pooling, round 15)", src=P,
    loc="table=pooled estimates; set=confirmatory/secondary only (G5, H5/H5i, X1b); variance=class-cluster SE; re_mu_pts, re_ci90")
add("V5_fig1", "b", "R15_pool_RE9_k", "studies in the pooled estimate", pre["k_studies"], unit="count",
    status="descriptive", src=P, loc="same row; k_studies")
rlo, rhi = br(pre["range_pts"])
add("V5_fig1", "b", "R15_pool_RE9_range_lo", "smallest of the nine pre-registered comparisons", rlo, status="descriptive",
    src=P, loc="same row; range_pts[0]")
add("V5_fig1", "b", "R15_pool_RE9_range_hi", "largest of the nine pre-registered comparisons", rhi, status="descriptive",
    src=P, loc="same row; range_pts[1]")

# ------------------------------------------------------------------ worst-class recall at 100/class, Run 4 (Figures 4, 6)
D = "experiments/results/run4_descriptive.csv"
wc = [r for r in read("run4_descriptive.csv") if r["analysis"] == "X1 system metrics at P=100" and r["worst_class_recall"]]
for sysname, key in (("prompt", "R4_wcr100_prompt"), ("product", "R4_wcr100_product")):
    vals = [float(r["worst_class_recall"]) for r in wc if r["system"] == sysname]
    assert len(vals) == 3
    add("V5_fig4", "foot", key, f"Run 4 mean worst-class recall at 100/class, {sysname} (MASSIVE, LEDGAR, MetaTool)",
        100 * sum(vals) / len(vals), unit="%", status="secondary (pre-specified, no decision)", src=D,
        loc=f"analysis='X1 system metrics at P=100'; system={sysname}; worst_class_recall over 3 datasets",
        formula="100 * mean(worst_class_recall)")

# ------------------------------------------------------------------ time split after EM share re-estimation (Figure 6)
T = "experiments/results/r15_ts_prior_correction.csv"
em = [r for r in read("r15_ts_prior_correction.csv") if r["table"].startswith("B. contrasts")
      and r["setting"] == "EM shares (label-free)" and r["x"] == "product | local experts re-targeted to EM shares"][0]
lo, hi = br(em["accuracy_ci90_group"])
add("V5_fig6", "rail", "R15_TS_EM_product_minus_prompt", "time split: product minus prompt after EM share re-estimation",
    em["accuracy"], lo, hi, status="observed (post hoc, round 15)", src=T,
    loc="table=B. contrasts; setting=EM shares (label-free); x=product | local experts re-targeted to EM shares; "
        "y=prompt | x EM-estimated shares; accuracy, accuracy_ci90_group")

# ------------------------------------------------------------------ X2: prompt minus bare at 5/class over six pool draws
X = "experiments/results/run4_x2.csv"
x2 = [r for r in read("run4_x2.csv") if r["test"] == "X2 bare - prompt5 (G4, negated)"
      and r["analysis"] == "across pool draws (group clusters)"][0]
dr = [-100 * d for d in json.loads(x2["draws_estimates"])]
add("V5_fig6", "five", "R4_X2_G4_prompt_minus_bare_min", "X2: smallest prompt-minus-bare lead at 5/class over the pool draws",
    min(dr), status="secondary", src=X, loc="test='X2 bare - prompt5 (G4, negated)'; analysis='across pool draws (group "
    "clusters)'; -max(draws_estimates)", formula="-100 * draw")
add("V5_fig6", "five", "R4_X2_G4_prompt_minus_bare_max", "X2: largest prompt-minus-bare lead at 5/class over the pool draws",
    max(dr), status="secondary", src=X, loc="same row; -min(draws_estimates)", formula="-100 * draw")
add("V5_fig6", "five", "R4_X2_G4_n_draws", "X2: pool draws", len(dr), unit="count", status="secondary", src=X,
    loc="same row; len(draws_estimates)")

# ------------------------------------------------------------------ Figure 5: mechanism fit on Run 3 (r13)
M = "experiments/results/r13_a1_mechanism_fit.csv"
DSK = {"pooled (dataset-equal)": "pooled", "MASSIVE": "massive", "LEDGAR": "ledgar", "MetaTool": "metatool",
       "CFPB (Run 3)": "cfpb"}
for r in read("r13_a1_mechanism_fit.csv"):
    if not (r["table"].startswith("Run 3 H2 dose-response") and r["variant"] == "M-log (primary)"):
        continue
    d, k = DSK[r["dataset"]], int(r["k_relabelled"])
    loc = f"table=Run 3 H2 dose-response; variant=M-log (primary); dataset={r['dataset']}; k_relabelled={k}"
    ol, oh = br(r["obs_ci90"])
    pl, ph = br(r["pred_ci90"])
    add("V5_fig5", d, f"R13_{d}_obs_k{k}", f"Run 3 accuracy, {r['dataset']}, {k} relabelled, observed", r["obs_acc_pts"],
        ol, oh, unit="%", status="observed", src=M, loc=loc + "; obs_acc_pts, obs_ci90")
    add("V5_fig5", d, f"R13_{d}_model_k{k}", f"Run 3 accuracy, {r['dataset']}, {k} relabelled, model (fit on Runs 1-2, "
        "no refit)", r["pred_acc_pts"], pl, ph, unit="%", status="observed", src=M, loc=loc + "; pred_acc_pts, pred_ci90")
    gl, gh = br(r["pred_minus_obs_ci90"])
    add("V5_fig5", d, f"R13_{d}_gap_k{k}", f"model minus observed accuracy, {r['dataset']}, {k} relabelled",
        r["pred_minus_obs_pts"], gl, gh, status="observed", src=M, loc=loc + "; pred_minus_obs_pts, pred_minus_obs_ci90")
    if d == "pooled":
        ll, lh = br(r["pred_acc_lodo_range_pts"])
        add("V5_fig5", d, f"R13_pooled_lodo_k{k}", f"LODO range of the modelled pooled accuracy, {k} relabelled",
            "", ll, lh, unit="%", status="observed", src=M, loc=loc + "; pred_acc_lodo_range_pts")
        a, b = br(r["obs_lp_ci90"])
        add("V5_fig5", d, f"R13_pooled_obslp_k{k}", f"pooled correct-option log-probability, {k} relabelled, observed",
            r["obs_gold_logprob"], a, b, unit="nats", status="observed", src=M, loc=loc + "; obs_gold_logprob, obs_lp_ci90")
        a, b = br(r["pred_lp_ci90"])
        add("V5_fig5", d, f"R13_pooled_modellp_k{k}", f"pooled correct-option log-probability, {k} relabelled, model",
            r["pred_gold_logprob"], a, b, unit="nats", status="observed", src=M,
            loc=loc + "; pred_gold_logprob, pred_lp_ci90")

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")
for k, r in idx.items():
    if k.startswith(("R15_", "R4_wcr", "R4_X2_G4", "R13_pooled")):
        print(f"  {k:34s} {r['value']!s:>10}  [{r['ci_lo']}, {r['ci_hi']}]  {r['status']}")
