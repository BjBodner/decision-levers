"""Collect every number the Phase-1 visual plan (reports/visuals/visual_plan_v1.md) will plot.

    python experiments/build_visuals_data_v1.py

No API calls, no cache access. Reads only experiments/results/*.csv / *.json (and, for spend figures that exist only
in prose, quotes the findings.md section). Writes experiments/results/visuals_data_v1.csv with one row per number:

    visual, panel, key, label, value, ci_lo, ci_hi, unit, status, source_file, source_locator

Accuracy values are in points (x100). status is "confirmatory" (decided by a pre-registered rule), "exploratory",
"descriptive" (counts, tokens, costs) or "prose" (copied from findings.md / paper because no CSV holds it).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = RES / "visuals_data_v1.csv"
rows: list[dict] = []


def read(name: str) -> list[dict]:
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def add(visual, panel, key, label, value, lo=None, hi=None, unit="pts", status="exploratory",
        src="", loc=""):
    def r(x):
        if x is None or x == "":
            return ""
        return float(x)  # full precision, so figures can reproduce the frozen code's printing
    rows.append(dict(visual=visual, panel=panel, key=key, label=label, value=r(value), ci_lo=r(lo), ci_hi=r(hi),
                     unit=unit, status=status, source_file=src, source_locator=loc))


def pts(x):
    return None if x in (None, "", "nan") else float(x) * 100


# ---------------------------------------------------------------- Run 1 (gate_primary.csv)
g1 = {r["test"]: r for r in read("gate_primary.csv")}
for t in ["T1a", "T1b", "T1c", "T2", "T3a", "T3b", "T3c", "T4a", "T4b", "T5a", "T5b", "T7a", "T7b"]:
    r = g1[t]
    add("V6_ledger", "effect", t, r["desc"], pts(r["estimate"]), pts(r["ci90_lo"]), pts(r["ci90_hi"]),
        status="confirmatory", src="experiments/results/gate_primary.csv", loc=f"test={t}; decision={r['decision']}")
for t in ["T6", "T8"]:
    for c in json.loads(g1[t]["components"]):
        add("V6_ledger", "effect", f"{t}:{c['arm']}", f"{t} component {c['arm']}", c["estimate"] * 100,
            c["ci90"][0] * 100, c["ci90"][1] * 100, status="confirmatory",
            src="experiments/results/gate_primary.csv", loc=f"test={t}; components; decision={g1[t]['decision']}")
n_pass1 = sum(r["reject"] == "True" for r in g1.values())
add("V2_protocol", "run1", "run1_tests", "Run 1 pre-registered tests", len(g1), unit="count", status="descriptive",
    src="experiments/results/gate_primary.csv", loc="rows")
add("V2_protocol", "run1", "run1_pass", "Run 1 tests passed (reject=True)", n_pass1, unit="count",
    status="confirmatory", src="experiments/results/gate_primary.csv", loc="reject==True")

# ---------------------------------------------------------------- Run 2 (gate2_primary.csv)
g2 = {r["test"]: r for r in read("gate2_primary.csv")}
for t, r in g2.items():
    if r["estimate"] not in ("", "nan"):
        add("V6_ledger", "effect", t, r["desc"], pts(r["estimate"]), pts(r["ci90_lo"]), pts(r["ci90_hi"]),
            status="confirmatory", src="experiments/results/gate2_primary.csv", loc=f"test={t}; decision={r['decision']}")
    for c in json.loads(r["components"]):
        add("V6_ledger", "effect", f"{t}:{c['comp']}", f"{t} component {c['comp']}", c["estimate"] * 100,
            c["ci90"][0] * 100, c["ci90"][1] * 100, status="confirmatory",
            src="experiments/results/gate2_primary.csv", loc=f"test={t}; components")
add("V2_protocol", "run2", "run2_tests", "Run 2 pre-registered tests", len(g2), unit="count", status="descriptive",
    src="experiments/results/gate2_primary.csv", loc="rows")
add("V2_protocol", "run2", "run2_pass", "Run 2 tests passed", sum(r["reject"] == "True" for r in g2.values()),
    unit="count", status="confirmatory", src="experiments/results/gate2_primary.csv", loc="reject==True")
add("V4_pipelines", "cascade", "G1c_share_sent", "cascade share of items sent to Jev, ToxicChat (Run 2)",
    float(g2["G1c"]["share_sent_to_jev"]) * 100, unit="%", status="confirmatory",
    src="experiments/results/gate2_primary.csv", loc="test=G1c; share_sent_to_jev")

# ---------------------------------------------------------------- freeze manifests (V2)
for name, run in [("gate_run_meta.json", "run1"), ("gate2_run_meta.json", "run2")]:
    meta = json.loads((RES / name).read_text(encoding="utf-8"))
    for ds, d in meta["datasets"].items():
        if isinstance(d, dict) and "items" in d:
            add("V2_protocol", run, f"{run}_items_{ds}", f"{run} items, {ds}", d["items"], unit="count",
                status="descriptive", src=f"experiments/results/{name}", loc=f"datasets.{ds}.items")

# ---------------------------------------------------------------- null calibration 12/53 (V2)
# The pooled 12/53 is tabulated in paper_v7 Appendix B.1; the in-sample 7/23 is in nullcal_r5_rates.csv.
for r in read("nullcal_r5_rates.csv"):
    if r["dataset"] == "ALL" and r["rule"] == "ci_and_flip":
        add("V2_protocol", "screen", "null_insample_flagged", "content-free arms flagged in-sample (no floor)",
            r["k"], unit="count", status="exploratory", src="experiments/results/nullcal_r5_rates.csv",
            loc="dataset=ALL; rule=ci_and_flip")
        add("V2_protocol", "screen", "null_insample_n", "content-free arms in-sample", r["n_arms"], unit="count",
            status="descriptive", src="experiments/results/nullcal_r5_rates.csv", loc="dataset=ALL; n_arms")
for k, lab, v in [("null_heldout_flagged", "content-free arms flagged held-out (no floor)", 5),
                  ("null_heldout_n", "content-free arms held-out", 30),
                  ("null_pooled_flagged", "content-free arms flagged, pooled", 12),
                  ("null_pooled_n", "content-free arms, pooled", 53)]:
    add("V2_protocol", "screen", k, lab, v, unit="count", status="prose", src="paper/paper_v7.md",
        loc="Appendix B.1 table, row 'Original rule as coded, both directions'")

# Spend by stage (only in prose)
for k, lab, v, loc in [("spend_screen", "screen and development spend (approx.)", 23.5, "reports/Narrative and audit v7.md §2 Inventory"),
                       ("spend_run1", "Run 1 spend", 4.26, "experiments/findings.md §18 header"),
                       ("spend_post", "post-unsealing batch spend", 1.16, "experiments/findings.md §20 header"),
                       ("spend_run2", "Run 2 spend", 1.63, "experiments/findings.md §21 header"),
                       ("spend_total", "total Jev spend", 31.09, "experiments/findings.md §21 header")]:
    add("V2_protocol", "spend", k, lab, v, unit="USD", status="prose", src=loc.split(" §")[0], loc=loc)
add("V2_protocol", "freeze", "run1_manifest_files", "Run 1 freeze manifest files", 41, unit="count", status="prose",
    src="experiments/findings.md", loc="§18 first paragraph")
add("V2_protocol", "freeze", "run2_manifest_files", "Run 2 freeze manifest files", 48, unit="count", status="prose",
    src="experiments/findings.md", loc="§21 Setup")

# ---------------------------------------------------------------- Run 2 descriptive: tokens and $ per 1k (V1, V4)
for r in read("gate2_descriptive.csv"):
    if r["analysis"] == "arm" and r["arm"] in ("G2_tweetfin_dense100", "G2_cfpb_dense100", "G2_toxicchat_dense100",
                                               "G2_tweetfin_shares", "G2_cfpb_shares", "G2_tweetfin_dense5",
                                               "G2_cfpb_dense5"):
        a = r["arm"]
        loc = f"analysis=arm; arm={a}"
        add("V4_pipelines", "tokens", f"{a}:acc_bare", f"bare accuracy ({r['dataset']}, Run 2)", pts(r["acc_c"]),
            status="descriptive", src="experiments/results/gate2_descriptive.csv", loc=loc + "; acc_c")
        add("V4_pipelines", "tokens", f"{a}:acc_arm", f"arm accuracy ({a})", pts(r["acc_t"]),
            status="descriptive", src="experiments/results/gate2_descriptive.csv", loc=loc + "; acc_t")
        add("V4_pipelines", "tokens", f"{a}:tok_bare", f"bare input tokens ({r['dataset']})", r["tok_c"], unit="tokens",
            status="descriptive", src="experiments/results/gate2_descriptive.csv", loc=loc + "; tok_c")
        add("V4_pipelines", "tokens", f"{a}:tok_arm", f"arm input tokens ({a})", r["tok_t"], unit="tokens",
            status="descriptive", src="experiments/results/gate2_descriptive.csv", loc=loc + "; tok_t")
        add("V4_pipelines", "cost", f"{a}:usd1k_bare", f"bare USD per 1,000 decisions ({r['dataset']})", r["usd_per_1k_c"],
            unit="USD/1k", status="descriptive", src="experiments/results/gate2_descriptive.csv", loc=loc + "; usd_per_1k_c")
        add("V4_pipelines", "cost", f"{a}:usd1k_arm", f"arm USD per 1,000 decisions ({a})", r["usd_per_1k_t"],
            unit="USD/1k", status="descriptive", src="experiments/results/gate2_descriptive.csv", loc=loc + "; usd_per_1k_t")
    if r["analysis"].startswith("cascade operating point"):
        ds = r["dataset"]
        loc = f"analysis=cascade operating point (G1); dataset={ds}"
        for col, lab, unit, f in [("share_sent_to_jev", "share sent to Jev", "%", 100), ("acc_cascade", "cascade accuracy", "pts", 100),
                                  ("acc_full_knn20", "full kNN-20 accuracy", "pts", 100),
                                  ("usd_per_1k_cascade", "cascade USD per 1k", "USD/1k", 1),
                                  ("usd_per_1k_full", "full kNN-20 USD per 1k", "USD/1k", 1)]:
            add("V4_pipelines", "cascade", f"cascade_{ds}:{col}", f"{lab} ({ds}, Run 2)", float(r[col]) * f, unit=unit,
                status="confirmatory" if ds == "toxicchat" and col == "share_sent_to_jev" else "descriptive",
                src="experiments/results/gate2_descriptive.csv", loc=loc + f"; {col}")

# ---------------------------------------------------------------- local combination by dataset (V4, V5)
for r in read("r12_a6_g5_all_datasets.csv"):
    if r["dataset"] in ("b77full", "clinc", "tweetfin", "cfpb", "toxicchat"):
        add("V5_decision", "g5_by_dataset", f"G5x_{r['run'].replace(' ', '')}_{r['dataset']}",
            f"bare x vote x LR minus kNN-20, {r['dataset']} ({r['run']})", r["ensemble_minus_knn20_pts"],
            r["ci90_lo_pts"], r["ci90_hi_pts"], status="exploratory" if r["run"] == "Run 1" else "confirmatory-items, exploratory split",
            src="experiments/results/r12_a6_g5_all_datasets.csv", loc=f"run={r['run']}; dataset={r['dataset']}")
        if r["run"] == "Run 2":
            add("V4_pipelines", "accuracy", f"acc_ens_{r['dataset']}", f"bare x vote x LR accuracy ({r['dataset']}, Run 2)",
                r["acc_ensemble_pts"], status="exploratory", src="experiments/results/r12_a6_g5_all_datasets.csv",
                loc=f"run=Run 2; dataset={r['dataset']}; acc_ensemble_pts")
            add("V4_pipelines", "accuracy", f"acc_knn20_{r['dataset']}", f"kNN-20 prompt accuracy ({r['dataset']}, Run 2)",
                r["acc_knn20_pts"], status="exploratory", src="experiments/results/r12_a6_g5_all_datasets.csv",
                loc=f"run=Run 2; dataset={r['dataset']}; acc_knn20_pts")

# ---------------------------------------------------------------- 5 labels per class comparators (V5)
want5 = {"bare Jev (G4 comparator)": "bare", "tuned dense LR, P=5, prior-corrected (G4 comparator)": "tuned_lr",
         "(b) dense nearest centroid, P=5, prior-corrected": "centroid",
         "(a) fine-tuned MiniLM-L6, P=5 (fixed 40 epochs), prior-corrected": "minilm",
         "(c) bare Jev x vote (P=5), per paraphrase": "bare_x_vote", "bare Jev x centroid (P=5)": "bare_x_centroid"}
for r in read("r12_a3_p5_comparators.csv"):
    if r["dataset"].startswith("pooled") and r["comparator"] in want5:
        k = want5[r["comparator"]]
        add("V5_decision", "p5", f"p5_prompt_minus_{k}", f"5/class: prompt minus {r['comparator']} (pooled)",
            r["prompt_minus_comparator_pts"], r["ci90_lo_pts"], r["ci90_hi_pts"], status="exploratory",
            src="experiments/results/r12_a3_p5_comparators.csv", loc=f"dataset=pooled; comparator={r['comparator']}")
        add("V5_decision", "p5", f"p5_acc_{k}", f"5/class accuracy, {r['comparator']} (pooled)", r["acc_comparator_pts"],
            status="exploratory", src="experiments/results/r12_a3_p5_comparators.csv",
            loc=f"dataset=pooled; comparator={r['comparator']}; acc_comparator_pts")
        if k == "bare":
            add("V5_decision", "p5", "p5_acc_prompt", "5/class accuracy, kNN-20 prompt (pooled)", r["acc_prompt_pts"],
                status="exploratory", src="experiments/results/r12_a3_p5_comparators.csv", loc="dataset=pooled; acc_prompt_pts")

# ---------------------------------------------------------------- ToxicChat precision / recall (V4 cascade caveat)
for r in read("r12_a1_toxicchat_recall.csv"):
    if r["run"].startswith("Run 2") and r["metric"] in ("precision", "recall", "recall_at_p90", "ap"):
        add("V4_pipelines", "toxic", f"tox2_{r['system']}:{r['metric']}", f"{r['system']} {r['metric']} (ToxicChat, Run 2)",
            r["estimate"], r["ci90_lo"], r["ci90_hi"], unit="proportion", status="exploratory",
            src="experiments/results/r12_a1_toxicchat_recall.csv", loc=f"run=Run 2; system={r['system']}; metric={r['metric']}")
        if r["this_minus_dense_kNN-20_Jev"]:
            add("V4_pipelines", "toxic", f"tox2_{r['system']}:{r['metric']}:minus_knn20",
                f"{r['system']} minus kNN-20, {r['metric']}", float(r["this_minus_dense_kNN-20_Jev"]),
                r["diff_ci90_lo"], r["diff_ci90_hi"], unit="proportion", status="exploratory",
                src="experiments/results/r12_a1_toxicchat_recall.csv", loc=f"run=Run 2; system={r['system']}; metric={r['metric']}; this_minus_dense_kNN-20_Jev")

# ---------------------------------------------------------------- shortlist (b4), packing (b5), shares (b2), phrasing (b6), defs (b3)
for r in read("r10_batch4_b4_arms.csv"):
    t = r["tech"]
    if t.startswith("R10_") and "_sl5_vs_bare" in t:
        ds = r["dataset"]
        loc = f"tech={t}"
        add("V4_pipelines", "shortlist", f"sl_{ds}:acc", f"shortlist accuracy ({ds})", pts(r["acc_t"]), status="exploratory",
            src="experiments/results/r10_batch4_b4_arms.csv", loc=loc + "; acc_t")
        add("V4_pipelines", "shortlist", f"sl_{ds}:acc_bare", f"bare accuracy ({ds})", pts(r["acc_c"]), status="exploratory",
            src="experiments/results/r10_batch4_b4_arms.csv", loc=loc + "; acc_c")
        add("V4_pipelines", "shortlist", f"sl_{ds}:tok", f"shortlist tokens per decision ({ds})", r["tok_per_decision_t"],
            unit="tokens", status="descriptive", src="experiments/results/r10_batch4_b4_arms.csv", loc=loc + "; tok_per_decision_t")
        add("V4_pipelines", "shortlist", f"sl_{ds}:no_call", f"items with a one-label shortlist, no call ({ds})",
            float(r["sl_single_share"]) * 100, unit="%", status="exploratory",
            src="experiments/results/r10_batch4_b4_arms.csv", loc=loc + "; sl_single_share")
        add("V4_pipelines", "shortlist", f"sl_{ds}:gold_in", f"gold in shortlist ({ds})", float(r["sl_gold_recall"]) * 100,
            unit="%", status="exploratory", src="experiments/results/r10_batch4_b4_arms.csv", loc=loc + "; sl_gold_recall")
    if t.startswith("GATE_") and "dense" in t:
        ds = r["dataset"]
        add("V4_pipelines", "shortlist", f"sl_{ds}:acc_knn20", f"dense kNN-20 accuracy ({ds})", pts(r["acc_t"]),
            status="exploratory", src="experiments/results/r10_batch4_b4_arms.csv", loc=f"tech={t}; acc_t")
        add("V4_pipelines", "shortlist", f"sl_{ds}:tok_knn20", f"dense kNN-20 input tokens ({ds})", r["tok_t"], unit="tokens",
            status="descriptive", src="experiments/results/r10_batch4_b4_arms.csv", loc=f"tech={t}; tok_t")
for r in read("r10_batch4_b4_tests.csv"):
    if "_sl5_vs_dense_gk20" in r["comparison"] and r["metric"] == "acc":
        add("V4_pipelines", "shortlist", f"sl_{r['dataset']}:minus_knn20", f"shortlist minus kNN-20 ({r['dataset']})",
            pts(r["estimate"]), pts(r["ci90_lo"]), pts(r["ci90_hi"]), status="exploratory",
            src="experiments/results/r10_batch4_b4_tests.csv", loc=f"comparison={r['comparison']}; metric=acc")

for r in read("r10_batch4_b5_tests.csv"):
    if r["tech"] == "R10_cfpb_pack3":
        if r["question"] == "tokens":
            add("V1_anatomy", "packing", "pack_tok_separate", "3 separate calls, input tokens (CFPB)", r["tok_separate_3calls"],
                unit="tokens", status="descriptive", src="experiments/results/r10_batch4_b5_tests.csv", loc="tech=R10_cfpb_pack3; question=tokens")
            add("V1_anatomy", "packing", "pack_tok_packed", "packed request, input tokens (CFPB)", r["tok_packed"],
                unit="tokens", status="descriptive", src="experiments/results/r10_batch4_b5_tests.csv", loc="tech=R10_cfpb_pack3; question=tokens")
        elif r["d_acc"]:
            add("V1_anatomy", "packing", f"pack_dacc_{r['question']}", f"packed minus separate accuracy, {r['question']}",
                pts(r["d_acc"]), pts(r["d_acc_ci90_lo"]), pts(r["d_acc_ci90_hi"]), status="exploratory",
                src="experiments/results/r10_batch4_b5_tests.csv", loc=f"tech=R10_cfpb_pack3; question={r['question']}")

shares_keep = {"R10_tweetfin_prior_true_vs_bare: treatment - control": "stated_true_vs_none",
               "R10_tweetfin_prior_uniform_vs_bare: treatment - control": "stated_uniform_vs_none",
               "R10_cfpb_prior_true_vs_bare: treatment - control": "stated_true_vs_none",
               "R10_cfpb_prior_uniform_vs_bare: treatment - control": "stated_uniform_vs_none",
               "offline mult (bare x shares) - bare": "posthoc_mult_vs_none",
               "true shares in the prompt - offline mult": "stated_minus_posthoc"}
for r in read("r10_batch4_b2_tests.csv"):
    if r["metric"] == "acc" and r["comparison"] in shares_keep:
        add("V6_ledger", "shares", f"shares_{r['dataset']}:{shares_keep[r['comparison']]}", f"{r['comparison']} ({r['dataset']})",
            pts(r["estimate"]), pts(r["ci90_lo"]), pts(r["ci90_hi"]), status="exploratory",
            src="experiments/results/r10_batch4_b2_tests.csv", loc=f"comparison={r['comparison']}; dataset={r['dataset']}; metric=acc")

for r in read("r10_batch4_b6_tests.csv"):
    if r["metric"] == "acc" and r["dataset"] == "pooled" and r["include_gate_stimulus"] == "False":
        add("V6_ledger", "phrasing_random", f"b6_{r['lever']}", f"{r['lever']}: 5 stimuli, pooled tweets + CFPB",
            pts(r["estimate"]), pts(r["ci90_lo"]), pts(r["ci90_hi"]), status="exploratory",
            src="experiments/results/r10_batch4_b6_tests.csv", loc=f"lever={r['lever']}; dataset=pooled; metric=acc; include_gate_stimulus=False")

for r in read("gate_arms.csv"):
    if r["arm"] in ("GATE_metatool_defs", "GATE_metatool_c_defs"):
        add("V3_worked", "defs", f"{r['arm']}:acc_c", f"bare accuracy ({r['dataset']})", pts(r["acc_c"]), status="confirmatory-items",
            src="experiments/results/gate_arms.csv", loc=f"arm={r['arm']}; acc_c")
        add("V3_worked", "defs", f"{r['arm']}:acc_t", f"with definitions ({r['dataset']})", pts(r["acc_t"]), status="confirmatory-items",
            src="experiments/results/gate_arms.csv", loc=f"arm={r['arm']}; acc_t")
    if r["arm"] in ("GATE_b77full_gk20_tfidf_P100", "GATE_b77full_top3", "GATE_tweetfin_gk20_tfidf_P100", "GATE_tweetfin_top3"):
        for col in ("acc_c", "acc_t"):
            add("V3_worked", "flagship", f"{r['arm']}:{col}", f"{r['arm']} {col}", pts(r[col]), status="confirmatory-items",
                src="experiments/results/gate_arms.csv", loc=f"arm={r['arm']}; {col}")
        add("V3_worked", "flagship", f"{r['arm']}:tok_c", f"{r['arm']} control tokens", r["tok_c"], unit="tokens",
            status="descriptive", src="experiments/results/gate_arms.csv", loc=f"arm={r['arm']}; tok_c")
        add("V3_worked", "flagship", f"{r['arm']}:tok_t", f"{r['arm']} treatment tokens", r["tok_t"], unit="tokens",
            status="descriptive", src="experiments/results/gate_arms.csv", loc=f"arm={r['arm']}; tok_t")

# ---------------------------------------------------------------- fixed / broken / unchanged counts (V3 honesty strip)
# Item accuracy is the mean over 2 paraphrases (0, 0.5, 1); "improved" = acc_t > acc_c (by 0.5 or 1), "worsened" = acc_t < acc_c;
# "half" = 0.5 in both arms.
# Cross-check only: the worked-examples agent's worked_examples_stats.csv is the source the figure will cite.
counts: dict[str, dict[str, int]] = {}
for r in read("gate_items.csv"):
    a = r["arm"]
    if a not in ("GATE_b77full_gk20_tfidf_P100", "GATE_tweetfin_gk20_tfidf_P100", "GATE_b77full_top3", "GATE_metatool_c_defs"):
        continue
    c = counts.setdefault(a, {"improved": 0, "worsened": 0, "both_right": 0, "both_wrong": 0, "half": 0})
    ac, at = float(r["acc_c"]), float(r["acc_t"])
    if at > ac:
        c["improved"] += 1
    elif at < ac:
        c["worsened"] += 1
    elif ac == 1.0:
        c["both_right"] += 1
    elif ac == 0.0:
        c["both_wrong"] += 1
    else:
        c["half"] += 1
for a, c in counts.items():
    for k, v in c.items():
        add("V3_worked", "honesty", f"{a}:{k}", f"{a}: items {k} (paraphrase-mean item accuracy)", v, unit="count",
            status="descriptive", src="experiments/results/gate_items.csv",
            loc=f"arm={a}; compare acc_t vs acc_c per item")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")
