"""visuals_data_v3.csv = every row of v2 plus the Run 3 rows the v3 figures need.

    python experiments/build_visuals_data_v3.py

No API calls. Runs build_visuals_data_v2.py (which rewrites v1 and v2 unchanged), then appends, from the Run 3 result
files (experiments/results/run3_primary.csv, run3_secondary.csv, run3_descriptive.csv):
  * H1 persona and politeness components (class clusters, pooled over 4 datasets);
  * H2 slope and the cumulative k = 0 -> 3 cost (descriptive steps row, class clusters);
  * H3 (b) ids + definitions minus names + definitions, pooled and LEDGAR;
  * H4 components (vs bare, vs nearest centroid, vs tuned classifier), pooled and CFPB;
  * H5 (topical) and H5i (intent / tool) estimates;
  * CFPB (new rows) arm accuracies at 5 and 100 labels per class, for the hero's Run 3 overlay;
  * Run 3 test and pass counts.
"""
from __future__ import annotations

import csv
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = RES / "visuals_data_v3.csv"

g = runpy.run_path(str(ROOT / "experiments" / "build_visuals_data_v2.py"))
rows: list[dict] = list(g["rows"])
read = g["read"]
idx = {r["key"]: r for r in rows}


def add(panel, key, label, value, lo=None, hi=None, unit="points", status="", src="", loc="", formula=""):
    def r(x):
        return "" if x is None or x == "" else float(x)
    row = dict(visual="run3", panel=panel, key=key, label=label, value=r(value), ci_lo=r(lo), ci_hi=r(hi), unit=unit,
               status=status, source_file=src, source_locator=loc, formula=formula)
    rows.append(row)
    idx[key] = row


P = "experiments/results/run3_primary.csv"
S = "experiments/results/run3_secondary.csv"
D = "experiments/results/run3_descriptive.csv"

prim = {r["test"]: r for r in read("run3_primary.csv")}
add("counts", "run3_tests", "Run 3 pre-registered tests", len(prim), unit="count", status="descriptive", src=P, loc="rows")
add("counts", "run3_pass", "Run 3 tests passed (reject=True)", sum(r["reject"] == "True" for r in prim.values()),
    unit="count", status="confirmatory", src=P, loc="reject==True")

# pre-registered margins quoted in words on the rules figure
g2p = {r["test"]: r for r in read("gate2_primary.csv")}
g1p = {r["test"]: r for r in read("gate_primary.csv")}
add("margins", "margin_G5", "G5 non-inferiority margin (Run 2)", float(g2p["G5"]["margin"]) * 100,
    status="pre-registered margin", src="experiments/results/gate2_primary.csv", loc="test=G5; margin")
add("margins", "margin_G1c", "G1c non-inferiority margin (Run 2)", float(g2p["G1c"]["margin"]) * 100,
    status="pre-registered margin", src="experiments/results/gate2_primary.csv", loc="test=G1c; margin")
add("margins", "margin_T6", "T6 equivalence margin (Run 1)", float(g1p["T6"]["margin"]) * 100,
    status="pre-registered margin", src="experiments/results/gate_primary.csv", loc="test=T6; margin")
add("margins", "margin_H1", "H1 equivalence margin (Run 3)", float(prim["H1"]["margin"]) * 100,
    status="pre-registered margin", src=P, loc="test=H1; margin")
add("margins", "margin_H3", "H3(b) non-inferiority margin (Run 3)", float(prim["H3"]["margin"]) * 100,
    status="pre-registered margin", src=P, loc="test=H3; margin")
add("counts", "run3_n_datasets", "datasets in Run 3 H1 / H4", len(json.loads(prim["H1"]["per_dataset"])), unit="count",
    status="descriptive", src=P, loc="test=H1; len(per_dataset)")

c1 = json.loads(prim["H1"]["components"])
for lever in ("persona", "polite"):
    c = c1[lever]
    add("hero_a", f"R3_H1_{lever}", f"Run 3 H1 {lever} vs bare, pooled over 4 datasets (class clusters)",
        c["estimate"] * 100, c["ci90"][0] * 100, c["ci90"][1] * 100, status="confirmatory (H1 IUT, equivalent)",
        src=P, loc=f"test=H1; components.{lever}.estimate / ci90")

h2 = prim["H2"]
add("hero_a", "R3_H2_slope", "Run 3 H2 slope per relabelled gold example", float(h2["estimate"]) * 100,
    float(h2["ci90_lo"]) * 100, float(h2["ci90_hi"]) * 100, status="confirmatory (H2)", src=P,
    loc="test=H2; estimate, ci90_lo, ci90_hi")
for r in read("run3_descriptive.csv"):
    if r["analysis"].startswith("H2 steps") and r["step"] in ("0->1", "1->2", "2->3", "0->3"):
        lo, hi = json.loads(r["ci90"])
        add("hero_a", f"R3_H2_step_{r['step']}", f"Run 3 H2 accuracy change, k {r['step']} (pooled, class clusters)",
            float(r["estimate"]) * 100, lo * 100, hi * 100,
            status="descriptive step of the confirmed H2 dose test", src=D,
            loc=f"analysis='H2 steps (pooled, class clusters)'; step={r['step']}")

c3 = json.loads(prim["H3"]["components"])
kb = [k for k in c3 if k.startswith("b:")][0]
cb = c3[kb]
add("hero_a", "R3_H3b", "Run 3 H3(b) ids + definitions minus names + definitions, pooled (MASSIVE, LEDGAR, CFPB)",
    cb["estimate"] * 100, cb["ci90"][0] * 100, cb["ci90"][1] * 100, status="confirmatory (H3 IUT, non-inferior -2)",
    src=P, loc=f"test=H3; components['{kb}']")
add("hero_a", "R3_H3b_ledgar", "Run 3 H3(b) on LEDGAR alone", cb["per_dataset"]["ledgar"] * 100,
    status="per-dataset component (qualifier: not consistent across datasets)", src=P,
    loc=f"test=H3; components[{kb!r}].per_dataset.ledgar")
ka = [k for k in c3 if k.startswith("a:")][0]
add("hero_a", "R3_H3a", "Run 3 H3(a) ids + definitions minus ids", c3[ka]["estimate"] * 100, c3[ka]["ci90"][0] * 100,
    c3[ka]["ci90"][1] * 100, status="confirmatory (H3 IUT, > +10)", src=P, loc=f"test=H3; components['{ka}']")

sec = {r["test"]: r for r in read("run3_secondary.csv") if r["scheme"] == "class" and r["analysis"].startswith("secondary")}
c4 = json.loads(sec["H4"]["components"])
add("counts", "run3_h4_n_datasets", "datasets in Run 3 H4", len(json.loads(sec["H4"]["per_dataset"])), unit="count",
    status="descriptive", src=S, loc="test=H4; scheme=class; len(per_dataset)")
for comp, lab in (("vs_bare5", "bare call"), ("vs_cent", "nearest centroid"), ("vs_lr5", "tuned classifier")):
    c = c4[comp]
    add("hero_b", f"R3_H4_{comp}", f"Run 3 H4 at 5/class, prompt minus {lab}, pooled over 4 datasets", c["estimate"] * 100,
        c["ci90"][0] * 100, c["ci90"][1] * 100, status="secondary (pre-specified, no decision)", src=S,
        loc=f"test=H4; scheme=class; components.{comp}")
    add("hero_b", f"R3_H4_{comp}_cfpb", f"Run 3 H4 at 5/class, prompt minus {lab}, CFPB new rows",
        c["per_dataset"]["cfpb3"]["estimate"] * 100, status="secondary (pre-specified, no decision)", src=S,
        loc=f"test=H4; scheme=class; components.{comp}.per_dataset.cfpb3.estimate")
for t, lab in (("H5", "topical (LEDGAR, CFPB)"), ("H5i", "intent / tool (MASSIVE, MetaTool)")):
    r = sec[t]
    add("hero_b", f"R3_{t}", f"Run 3 {t}: bare x vote x classifier minus the prompt at 100/class, {lab}",
        float(r["estimate"]) * 100, float(r["ci90_lo"]) * 100, float(r["ci90_hi"]) * 100,
        status="secondary (pre-specified, no decision)", src=S, loc=f"test={t}; scheme=class; estimate, ci90")
add("hero_b", "R3_H5_cfpb", "Run 3 H5 on CFPB new rows", json.loads(sec["H5"]["per_dataset"])["cfpb3"]["estimate"] * 100,
    status="secondary (pre-specified, no decision)", src=S, loc="test=H5; scheme=class; per_dataset.cfpb3.estimate")

arms = {r["arm"]: r for r in read("run3_descriptive.csv") if r["analysis"] == "arm"}
for P_ in (5, 100):
    a = arms[f"R3_cfpb3_dense{P_}"]
    add("hero_b", f"R3_cfpb_prompt_{P_}", f"Run 3 CFPB new rows: prompt accuracy at {P_}/class", float(a["acc_t"]) * 100,
        unit="% accuracy", status="secondary arm (Run 3)", src=D, loc=f"analysis=arm; arm=R3_cfpb3_dense{P_}; acc_t")
    add("hero_b", f"R3_cfpb_bare_{P_}", f"Run 3 CFPB new rows: bare accuracy ({P_}/class item set)", float(a["acc_c"]) * 100,
        unit="% accuracy", status="secondary arm (Run 3)", src=D, loc=f"analysis=arm; arm=R3_cfpb3_dense{P_}; acc_c")
add("hero_b", "R3_cfpb_clf_5", "Run 3 CFPB new rows: tuned classifier at 5/class",
    idx["R3_cfpb_prompt_5"]["value"] - idx["R3_H4_vs_lr5_cfpb"]["value"], unit="% accuracy",
    status="secondary (derived)", src=f"{D}; {S}", loc="R3_cfpb3_dense5 acc_t; H4 components.vs_lr5.per_dataset.cfpb3",
    formula="prompt_5 - (prompt minus tuned classifier)")
add("hero_b", "R3_cfpb_combo_100", "Run 3 CFPB new rows: bare x vote x classifier at 100/class",
    idx["R3_cfpb_prompt_100"]["value"] + idx["R3_H5_cfpb"]["value"], unit="% accuracy",
    status="secondary (derived)", src=f"{D}; {S}", loc="R3_cfpb3_dense100 acc_t; H5 per_dataset.cfpb3",
    formula="prompt_100 + (combination minus prompt)")

# absolute vendor cost of the local combination: one bare call per item (local vote + classifier compute not counted)
for ds in ("tweetfin", "cfpb"):
    bare = idx[f"G2_{ds}_dense100:usd1k_bare"]
    add("V4", f"v4_{ds}_usd1k_combo", "local combination: vendor USD per 1,000 decisions (= one bare call; local compute "
        "not counted)", bare["value"], unit="USD/1k", status="descriptive (derived)",
        src="experiments/results/gate2_descriptive.csv", loc=f"arm=G2_{ds}_dense100; usd_per_1k_c",
        formula="one bare call per item, so vendor cost = bare cost")

fields = ["visual", "panel", "key", "label", "value", "ci_lo", "ci_hi", "unit", "status", "source_file",
          "source_locator", "formula"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")
for k in ("run3_tests", "run3_pass", "R3_H1_persona", "R3_H1_polite", "R3_H2_slope", "R3_H2_step_0->3", "R3_H3b",
          "R3_H3b_ledgar", "R3_H4_vs_bare5", "R3_H4_vs_cent", "R3_H5", "R3_H5i", "R3_cfpb_prompt_5", "R3_cfpb_prompt_100",
          "R3_cfpb_bare_5", "R3_cfpb_clf_5", "R3_cfpb_combo_100"):
    r = idx[k]
    print(f"  {k:22s} {r['value']:.4f}  [{r['ci_lo']}, {r['ci_hi']}]")
