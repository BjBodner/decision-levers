"""Check the paper's headline numbers against the aggregate result tables shipped in this folder.

    python reproduce/check_paper_numbers.py            # prints a check table; exit code 1 if any check fails

No API call, no network, no per-item data: it only reads the small aggregate CSVs in experiments/results/ and
experiments/figures/ (written by the original run and analysis scripts). Each row compares a number as printed in
the paper (paper_v29.md: abstract, Tables 4 and 5, Figure 1(b), Figure 3, Table 6 and the Run 10 leakage verdicts) with the
value in its source table, rounded the way the paper rounds it. PASS = equal within half a unit of the paper's last
printed digit. This checks that the paper quotes its tables correctly; it does not re-run the statistics (that needs
the per-item model outputs, which are not released).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "experiments" / "results"
FIG = HERE / "experiments" / "figures"

_cache: dict[str, list[dict]] = {}


def rows(name: str) -> list[dict]:
    if name not in _cache:
        p = (FIG / name) if "/" in name else (RES / name)
        with open(p, encoding="utf-8", newline="") as f:
            _cache[name] = list(csv.DictReader(f))
    return _cache[name]


def pick(name: str, **where) -> dict:
    hit = [r for r in rows(name) if all(str(r.get(k)) == str(v) for k, v in where.items())]
    if not hit:
        raise KeyError(f"{name}: no row with {where}")
    return hit[0]


def pts(x) -> float:
    return 100.0 * float(x)


def fl(x) -> float:
    return float(x)


def ci(name, key="ci90", scale=pts, **where):
    r = pick(name, **where)
    return scale(r[f"{key}_lo"]), scale(r[f"{key}_hi"])


def parse_ci(s: str) -> tuple[float, float]:
    a, b = s.strip("[] ").split(",")
    return float(a), float(b)


CHECKS: list[tuple[str, str, str, object]] = []    # (where in the paper, quantity, paper value as printed, recomputed)


def add(where, what, paper, value):
    CHECKS.append((where, what, paper, value))


def add_est_ci(where, what, paper_est, paper_ci, est, lohi):
    add(where, what, paper_est, est)
    if paper_ci:
        lo, hi = parse_ci(paper_ci)
        add(where, what + " (90% CI low)", f"{lo:+.{_dec(paper_ci)}f}", lohi[0])
        add(where, what + " (90% CI high)", f"{hi:+.{_dec(paper_ci)}f}", lohi[1])


def _dec(s: str) -> int:
    s = s.split(",")[0].strip("[] +−-")
    return len(s.split(".")[1]) if "." in s else 0


def primary(name, test, model=None, family=None, **kw):
    where = {"test": test}
    if model:
        where["model"] = model
    if family:
        where["family"] = family
    where.update(kw)
    r = pick(name, **where)
    return pts(r["estimate"]), (pts(r["ci90_lo"]), pts(r["ci90_hi"]))


def build() -> None:
    # ------------------------------------------------------------------ Run 1 (Gate): retrieval, Table 4 / abstract
    for t, lab, e, c in (("T1a", "Banking77", "+11.2", "[+7.5, +15.2]"), ("T1b", "CLINC150", "+5.9", "[+4.2, +7.6]"),
                         ("T1c", "tweets", "+8.7", "[+7.5, +10.0]")):
        add_est_ci("Table 4, Run 1", f"retrieved examples vs bare, {lab}", e, c, *primary("gate_primary.csv", t))
    # ------------------------------------------------------------------ Run 2
    add_est_ci("Table 7, Run 2", "true class shares vs none", "+1.9", "[+1.1, +2.7]", *primary("gate2_primary.csv", "G2"))
    add("Section 5, Run 2", "cascade vs examples prompt (ToxicChat)", "-0.2", primary("gate2_primary.csv", "G1c")[0])
    # ------------------------------------------------------------------ Run 3: wrappers within +-2
    comp = json.loads(pick("run3_primary.csv", test="H1")["components"])
    for lev, e, c in (("persona", "-0.3", "[-1.0, +0.3]"), ("polite", "-0.1", "[-0.5, +0.4]")):
        add_est_ci("Section 3 / Table 7, Run 3", f"{lev} vs bare (5 stimuli x 3 wordings)", e, c,
                   pts(comp[lev]["estimate"]), tuple(pts(x) for x in comp[lev]["ci90"]))
    # ------------------------------------------------------------------ Run 4: delete / relabel / one rival; local routes
    for t, lab, e, c in (("X3a", "delete minus relabel to distinct rivals", "+13.1", "[+11.7, +14.7]"),
                         ("X3b", "one rival minus distinct rivals", "-13.2", "[-14.7, -11.7]"),
                         ("X3c", "extra cost of deleting the last correct example", "+10.1", "[+7.5, +12.7]"),
                         ("X1a", "bare x classifier vs prompt at 5 per class", "-0.6", "[-1.7, +0.3]"),
                         ("X1b", "local combination vs prompt at 100 per class", "-0.7", "[-1.6, +0.1]")):
        add_est_ci("Table 4 / Table 7, Run 4", lab, e, c, *primary("run4_primary.csv", t))
    # ------------------------------------------------------------------ Run 6 and Run 7: placement, stale shares
    add_est_ci("Table 4, Run 6", "clean examples, block vs bare call", "+7.0", "[+4.2, +9.8]", *primary("run6_primary.csv", "P1"))
    r = pick("run6_secondary.csv", test="clean A - clean B")
    add_est_ci("Table 4, Run 6", "clean examples, descriptions minus block", "+0.5", "[-0.3, +1.4]", pts(r["estimate"]),
               (pts(r["ci90_lo"]), pts(r["ci90_hi"])))
    add_est_ci("Table 4, Run 6", "one-rival penalty, descriptions minus block", "+6.4", "[+5.0, +7.9]", *primary("run6_primary.csv", "P3"))
    for t, lab, e, c in (("E6a", "placement, equal-length descriptions", "+7.4", "[+5.5, +9.3]"),
                         ("E6b", "placement, each label named once", "+8.1", "[+5.7, +10.4]"),
                         ("E7a", "last year's shares vs true shares", "-11.5", "[-20.4, -1.3]"),
                         ("E7b", "shares from 100 labelled recent items vs true", "+0.7", "[-0.2, +1.6]")):
        add_est_ci("Table 4, Run 7", lab, e, c, *primary("run7_primary.csv", t))
    # ------------------------------------------------------------------ Run 8 on Jev 1.13 (Table 4, abstract, Table 7)
    J = dict(model="jev-1.13")
    for t, fam, lab, e, c in (("T3", "J", "retrieved examples vs bare, fresh items", "+7.7", "[+5.6, +9.9]"),
                              ("N2", "J", "30% uniform pool noise vs clean", "-3.9", "[-5.0, -2.9]"),
                              ("N1", "J", "30% confusable pool noise vs clean", "-7.0", "[-8.2, -6.0]"),
                              ("N4", "J", "30% confusable pool vs bare call", "+0.7", "[-1.5, +2.9]"),
                              ("T2", "J", "one rival minus distinct rivals, fresh items", "-13.8", "[-15.1, -12.5]"),
                              ("L3", "J", "examples prompt vs bare at 5 per class", "+3.1", "[+1.8, +4.6]"),
                              ("L2", "J", "bare x centroid vs prompt at 5 per class", "-1.2", "[-2.0, -0.5]"),
                              ("L1", "J", "local combination vs prompt at 100 per class", "-0.7", "[-1.6, +0.1]"),
                              ("T1", "J", "ids with definitions minus names", "-2.3", "[-3.8, -1.0]"),
                              ("W1", "W", "capitals line vs bare", "+0.25", None),
                              ("W2", "W", "seven unrelated questions vs alone", "+0.30", None),
                              ("W5", "W", "persona and politeness vs equal-length prefix", "+1.08", "[-0.02, +2.22]"),
                              ("W3", "W", "true shares vs none (Run 8)", "-0.4", "[-1.0, +0.4]"),
                              ("W4", "W", "shuffled shares vs none", "-1.1", "[-2.0, -0.2]"),
                              ("S1", "J", "natural-share pool vs bare", "+1.9", "[-0.4, +4.9]"),
                              ("W6", "W", "blind definitions on MetaTool names", "+6.5", "[+1.4, +12.3]"),
                              ("H1", "A", "placement penalty, fresh items", "+6.4", "[+3.3, +9.4]")):
        add_est_ci("Table 4 / Table 7, Run 8", lab, e, c, *primary("run8_primary.csv", t, family=fam, **J))
    sec = lambda test: pick("run8_secondary.csv", model="jev-1.13", test=test, analysis="secondary")  # noqa: E731
    for test, lab, e, c in (("baseline: knn100 - lm100", "retrieved vs label-matched random", "+1.8", "[+0.8, +2.9]"),
                            ("baseline: knn100 - fixed1", "retrieved vs fixed one-shot set", "+3.2", "[+1.5, +5.4]"),
                            ("baseline: fixed1 - bare", "Figure 1(b): same example for every text", "+1.65", None),
                            ("baseline: lm100 - bare", "Figure 1(b): random examples from the pool", "+3.10", None),
                            ("label budget (pooled): prompt100 - bare", "Figure 1(b): nearest examples (100 per class)", "+4.67", None),
                            ("label budget (pooled): prompt20 - bare", "nearest examples at 20 per class, pooled", "+3.6", None),
                            ("noise c10 - clean", "10% confusable noise vs clean", "-1.8", None),
                            ("noise c10 - bare", "10% confusable pool vs bare", "+8.1", None),
                            ("noise u50 - clean", "50% uniform noise vs clean", "-10.2", None),
                            ("noise c50 - clean", "50% confusable noise vs clean", "-19.3", None),
                            ("audit_rand - C30 (gain from auditing)", "auditing a random 10%", "+0.7", None),
                            ("audit_top - C30 (gain from auditing)", "auditing the most-retrieved 10%", "+1.0", None),
                            ("baseline: ccal(bare) - bare", "contextual calibration vs bare", "-2.2", None),
                            ("baseline: bcal(bare) - bare", "batch calibration vs bare", "+0.2", None),
                            ("baseline: knn100 - ccal(bare)", "retrieval ahead of contextual calibration", "+10.0", None),
                            ("baseline: knn100 - bcal(bare)", "retrieval ahead of batch calibration", "+7.5", None),
                            ("curve clinc_v: prompt5 - bare", "Figure 3: CLINC150 gain at 5 per class", "+5.5", None),
                            ("curve clinc_v: prompt100 - bare", "Figure 3: CLINC150 gain at 100 per class", "+6.4", None),
                            ("curve ledgar: prompt5 - bare", "Figure 3: LEDGAR gain at 5 per class", "+0.7", None),
                            ("curve ledgar: prompt100 - bare", "Figure 3: LEDGAR gain at 100 per class", "+2.9", None),
                            ("curve clinc_v: lr5 - prompt5", "classifier alone vs prompt, CLINC150, 5 per class", "-7.5", None),
                            ("curve ledgar: lr5 - prompt5", "classifier alone vs prompt, LEDGAR, 5 per class", "-7.9", None),
                            ("curve clinc_v: lr100 - prompt100", "classifier alone vs prompt, CLINC150, 100 per class", "-2.5", None),
                            ("curve ledgar: lr100 - prompt100", "classifier alone vs prompt, LEDGAR, 100 per class", "-2.6", None),
                            ("curve clinc_v: bxlr100 - prompt100", "Figure 3 pink line: bare x classifier vs prompt", "-1.0", None)):
        r = sec(test)
        add_est_ci("Run 8 secondary (Sections 4-5, Figures 1b and 3)", lab, e, c, pts(r["estimate"]),
                   (pts(r["ci90_lo"]), pts(r["ci90_hi"])))
    # Figure 3 plotted values
    for ds, bare in (("clinc_v", "92.6"), ("ledgar", "91.4")):
        add("Figure 3", f"{ds} bare-call accuracy", bare, fl(pick("visuals/fig_pool_size_v1_values.csv", dataset=ds, labels_per_class=5)["bare"]))
    paper_fig3 = {"clinc_v": {"prompt": ("98.0", "98.6", "99.0"), "bare_x_classifier": ("95.9", "97.0", "97.9"),
                              "local_classifier": ("90.5", "95.2", "96.5"), "nearest_centroid": ("89.8", "93.9", "94.3")},
                  "ledgar": {"prompt": ("92.1", "92.6", "94.3"), "bare_x_classifier": ("92.3", "92.4", "93.2"),
                             "local_classifier": ("84.1", "88.7", "91.7"), "nearest_centroid": ("83.4", "87.4", "88.5")}}
    for ds, sys_ in paper_fig3.items():
        for col, vals in sys_.items():
            for P, v in zip((5, 20, 100), vals):
                add("Figure 3", f"{ds} {col} at {P} per class", v,
                    fl(pick("visuals/fig_pool_size_v1_values.csv", dataset=ds, labels_per_class=P)[col]))
    # ------------------------------------------------------------------ Run 9 names experiment (Table 4, abstract)
    nm = lambda ds, t: pick("run9_names_experiment.csv", dataset=ds, technique=t)  # noqa: E731
    for ds, t, lab, e, c in (("metatool", "E1", "MetaTool one-word vs two-word names", "-10.7", "[-17.7, -3.9]"),
                             ("metatool", "E2", "MetaTool description on two-word names", "+10.7", "[+4.0, +17.2]"),
                             ("opsdeck24", "E1", "OpsDeck function word vs two-word names", "+0.4", "[-3.4, +4.2]"),
                             ("opsdeck24", "E5", "OpsDeck brand word vs two-word names", "-63.7", "[-74.5, -52.9]"),
                             ("opsdeck24", "E2", "OpsDeck description on two-word names", "+25.0", "[+14.2, +35.8]")):
        r = nm(ds, t)
        add_est_ci("Table 4, Run 9 (names)", lab, e, c, fl(r["effect_pts"]), (fl(r["lo_pts"]), fl(r["hi_pts"])))
    add("Section 4.1, Run 9", "OpsDeck brand-word accuracy (%)", "5.8", fl(nm("opsdeck24", "E5")["treat_acc"]))
    # ------------------------------------------------------------------ Table 5: cross-model
    re_ = lambda test, models: pick("r18_random_effects.csv", test=test, models=models)  # noqa: E731
    for test, lab, e, c in (("N1", "30% confusable noise, six others pooled", "-12.6", "[-20.9, -4.3]"),
                            ("T2", "one-rival penalty, six others pooled", "-6.3", "[-8.4, -4.2]"),
                            ("T3", "retrieval, six others pooled", "+1.1", "[-5.8, +8.0]")):
        r = re_(test, "6 vendor models (Run 8)")
        add_est_ci("Table 5 / Section 6 (Run 8 random effects)", lab, e, c, fl(r["pooled_effect_pts"]),
                   parse_ci(r["ci90_random_effects_pts (t, M-1 df)"]))
    r = re_("T3", "5 vendors without Decider Flash (LEDGAR collapse)")
    add_est_ci("Section 6", "retrieval pooled without Decider Flash", "+4.2", "[+0.9, +7.5]", fl(r["pooled_effect_pts"]),
               parse_ci(r["ci90_random_effects_pts (t, M-1 df)"]))
    add("Table 2 / Section 6", "between-model SD of retrieval, fresh items", "7.9", fl(re_("T3", "6 vendor models (Run 8)")["between_model_sd_tau_pts"]))
    mx = lambda lever: pick("r17_run5_mixed.csv", lever=lever, models="6 completed vendor models")  # noqa: E731
    for lever, lab, e, c, sd in (("R1 persona", "Run 5 persona", "-0.15", None, "0.2"), ("R1 politeness", "Run 5 politeness", "-0.19", None, "0.5"),
                                 ("R2a retrieved examples", "Run 5 retrieval", "+5.6", "[+2.0, +9.3]", "3.5"),
                                 ("R2b three wrong labels", "Run 5 three wrong labels", "-27.7", "[-34.6, -20.7]", "6.3")):
        r = mx(lever)
        add_est_ci("Table 5, Run 5 (random effects)", lab, e, c, fl(r["pooled_effect_pts"]), parse_ci(r["ci90_random_effects_pts (t, M-1 df)"]))
        add("Table 5, Run 5 (random effects)", lab + ", between-model SD", sd, fl(r["between_model_sd_tau_pts"]))
    t5 = {x["test"]: x for x in rows("run5_transfer.csv")}
    add("Table 5, Run 5", "wrappers within +-2: models confirmed (of 7)", "4", len(json.loads(t5["R1"]["confirmed_on"])))
    add("Table 5, Run 5", "retrieval confirmed (of 7)", "6", len(json.loads(t5["R2a"]["confirmed_on"])))
    add("Table 5, Run 5", "three wrong labels confirmed (of 7)", "6", len(json.loads(t5["R2b"]["confirmed_on"])))
    t8 = {x["claim"]: x for x in rows("run8_transfer.csv")}
    for claim, lab, n, opp in (("T3", "retrieval", "4", "1"), ("T2", "one rival vs distinct", "6", "0"),
                               ("N1", "30% confusable noise", "6", "0"), ("T1", "ids with definitions (no more than 2 worse)", "1", "0")):
        add("Table 5, Run 8", f"{lab}: confirmed under the joint correction (of 6)", n, len(json.loads(t8[claim]["confirmed_joint"])))
        add("Table 5, Run 8", f"{lab}: opposite models", opp, len(json.loads(t8[claim]["opposite"])))
    ta = {x["claim"]: x for x in rows("run8_addendum_transfer.csv")}
    add("Table 5, Run 8", "placement: confirmed under the joint correction (of 6)", "3", len(json.loads(ta["H1"]["confirmed_joint"])))
    add("Table 5, Run 8", "placement: confirmed before the correction across models", "4", len(json.loads(ta["H1"]["confirmed_per_model_holm"])))
    add("Table 5, Run 8", "placement: opposite models", "2", len(json.loads(ta["H1"]["opposite"])))
    add("Table 5, Run 8", "stale shares: confirmed under the joint correction", "0", len(json.loads(ta["H2"]["confirmed_joint"])))
    add("Table 5, Run 8", "stale shares: confirmed before the correction", "2", len(json.loads(ta["H2"]["confirmed_per_model_holm"])))
    V = ("decider", "decider-flash", "luna-decisions", "ms-decision-1", "d1-ultra", "kev-4b")
    for test, fam, lab, lo, hi in (("T3", "V", "retrieval", "-14.5", "+7.2"), ("T1", "V", "ids with definitions minus names", "-3.6", "+0.4"),
                                   ("T2", "V", "one rival vs distinct", "-10.1", "-2.8"), ("N1", "V", "30% confusable noise", "-29.0", "-4.4"),
                                   ("H1", "A", "placement penalty", "-15.9", "+9.0"), ("H2", "A", "stale shares", "-16.3", "-3.9")):
        vals = [primary("run8_primary.csv", test, model=m, family=fam)[0] for m in V]
        add("Table 5, Run 8 range over six models", f"{lab}: lowest", lo, min(vals))
        add("Table 5, Run 8 range over six models", f"{lab}: highest", hi, max(vals))
    C = dict(model="luna-logprob")
    for test, fam, lab, e in (("T3", "C", "chat model: retrieval", "+12.2"), ("T2", "C", "chat model: one rival", "-10.2"),
                              ("N1", "C", "chat model: 30% confusable noise", "-11.7"), ("T1", "C", "chat model: ids with definitions", "-0.8"),
                              ("W", "C", "chat model: persona and politeness", "+0.35"), ("H1", "A", "chat model: placement", "-4.8"),
                              ("H2", "A", "chat model: stale shares", "-12.8")):
        add("Table 5, chat model", lab, e, primary("run8_primary.csv", test, family=fam, **C)[0])
    add("Table 5, Jev 1.13", "stale shares (Run 8 reference)", "-11.4", primary("run8_primary.csv", "H2", family="A", **J)[0])
    # ------------------------------------------------------------------ Table 6 and the Run 10 leakage verdicts
    j9 = {x["technique"]: x for x in rows("run9_open_vs_closed.csv")}
    for t, op, cl in (("D1", "+7.7", "+10.1"), ("D2", "-82.7", "-85.6"), ("D3", "-49.5", "-56.1"), ("D4", "-13.8", "-12.5"),
                      ("D5", "-7.0", "-7.8"), ("N1", "+2.3", "+7.1"), ("N2", "+1.1", "+1.5"), ("N3", "+0.4", "-0.8")):
        add("Table 6, Jev 1.13 (Run 9)", f"{t} public", op, fl(j9[t]["open_pts"]))
        add("Table 6, Jev 1.13 (Run 9)", f"{t} private", cl, fl(j9[t]["closed_pts"]))
    o10 = [x for x in rows("run10_open_vs_closed.csv") if x["excl_scotlease"] == "False"]
    for t, op, cl in (("D1", "+1.1", "+0.3"), ("D2", "-83.4", "-81.6"), ("D3", "-20.5", "-23.6"), ("D4", "-6.3", "-3.3"),
                      ("D5", "-12.6", "-14.1"), ("N1", "+1.0", "+7.6"), ("N2", "+0.5", "-0.1"), ("N3", "+0.1", "-0.5")):
        rs = [x for x in o10 if x["technique"] == t and x["model"] in V]
        add("Table 6, six others mean (Run 10)", f"{t} public", op, sum(fl(x["open_pts"]) for x in rs) / len(rs))
        add("Table 6, six others mean (Run 10)", f"{t} private", cl, sum(fl(x["closed_pts"]) for x in rs) / len(rs))
        jv = [x for x in o10 if x["technique"] == t and x["model"] == "jev-1.14-or"][0]
        add("Table 6, Jev 1.14 (Run 10)", f"{t} public", {"D1": "+6.9", "D2": "-83.4", "D3": "-51.6", "D4": "-15.4", "D5": "-7.1", "N1": "+1.5",
                                                         "N2": "+0.3", "N3": "+0.1"}[t], fl(jv["open_pts"]))
        add("Table 6, Jev 1.14 (Run 10)", f"{t} private", {"D1": "+9.7", "D2": "-85.9", "D3": "-54.4", "D4": "-14.6", "D5": "-8.5", "N1": "+7.3",
                                                          "N2": "+1.0", "N3": "-1.3"}[t], fl(jv["closed_pts"]))
    pub_ne_priv = {"D1": "0", "D2": "0", "D3": "1", "D4": "3", "D5": "1", "N1": "2", "N2": "0", "N3": "0"}
    for t, n in pub_ne_priv.items():
        rs = [x for x in o10 if x["technique"] == t and x["model"] in V]
        add("Table 6 / Section 7 (Run 10 verdict)", f"{t}: public != private after the joint Holm correction (of 6)", n,
            sum(x["reject_holm_joint"] == "True" for x in rs))
    six = [x for x in o10 if x["model"] in V]
    add("Section 7 (Run 10 verdict)", "differences passing the joint correction (of 48)", "7", sum(x["reject_holm_joint"] == "True" for x in six))
    flagged = sorted(t for t in pub_ne_priv
                     if max(sum(x["reject_holm_joint"] == "True" and fl(x["diff_pts"]) > 0 for x in six if x["technique"] == t),
                            sum(x["reject_holm_joint"] == "True" and fl(x["diff_pts"]) < 0 for x in six if x["technique"] == t)) >= 2)
    add("Section 7 (Run 10 verdict)", "techniques flagged by the distortion test (>= 2 models, same direction)", "D4, N1", ", ".join(flagged))
    add("Section 7 (Run 10 verdict)", "clear effects that changed sign over the 48 cells", "1",
        sum(x["sign_flip"] == "True" for x in six))
    kev = [x for x in o10 if x["model"] == "kev-4b" and x["technique"] == "D4"][0]
    add("Section 7 (Run 10)", "Kev-4B one-rival penalty, public", "-2.8", fl(kev["open_pts"]))
    add("Section 7 (Run 10)", "Kev-4B one-rival penalty, private", "+6.7", fl(kev["closed_pts"]))
    g = pick("run10_bare_gap.csv", model="decider-flash")
    add_est_ci("Section 7 (Run 10)", "Decider Flash bare-call gap, public minus private", "+4.7", "[+0.4, +9.1]", fl(g["gap_pts"]),
               (fl(g["gap_lo"]), fl(g["gap_hi"])))
    rk = [fl(x["spearman"]) for x in rows("run10_rank.csv") if x["model"] in V + ("jev-1.14-or",)]
    add("Section 7 (Run 10)", "lowest rank correlation", "0.76", min(rk))
    add("Section 7 (Run 10)", "highest rank correlation", "1.00", max(rk))


def judge(paper: str, value) -> tuple[str, str]:
    if isinstance(value, str) or not any(ch.isdigit() for ch in paper) or "," in paper:
        return ("PASS" if str(value) == paper else "FAIL"), str(value)
    p = float(paper.replace("−", "-"))
    d = len(paper.split(".")[1]) if "." in paper else 0
    shown = f"{value:+.{d}f}" if paper.startswith(("+", "-")) else f"{value:.{d}f}"
    return ("PASS" if abs(float(value) - p) <= 0.5 * 10 ** -d + 1e-9 else "FAIL"), shown


def main() -> int:
    build()
    out, n_pass, n_fail = [], 0, 0
    for where, what, paper, value in CHECKS:
        st, shown = judge(paper, value)
        n_pass += st == "PASS"
        n_fail += st == "FAIL"
        out.append((st, where, what, paper, shown))
    w = max(len(x[1]) for x in out)
    for st, where, what, paper, shown in out:
        print(f"{st:4}  {where:<{w}}  {what:<72}  paper {paper:>8}  tables {shown:>8}")
    print(f"\n{len(out)} checks: {n_pass} PASS, {n_fail} FAIL")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
