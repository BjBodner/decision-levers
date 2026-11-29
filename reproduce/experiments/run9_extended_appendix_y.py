"""Build Extended Appendix Y (Run 9 in full) from the paper's Appendix Y plus the result files, and insert it into
paper/extended_appendix.md before the extended reference list, replacing an earlier Extended Appendix Y if present.
Aggregates only: no private item text. Run after refreshing paper_v22.md's Appendix Y (Run 9 refresh):

    python experiments/run9_extended_appendix_y.py
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\user\OneDrive\Medium\new_posts\jev_prompt_engineering")
sys.path.insert(0, str(ROOT / "experiments"))
from run9_paper_numbers import sg, ci, r1  # noqa: E402

RES = ROOT / "experiments" / "results"
paper = (ROOT / "paper" / "paper_v22.md").read_text(encoding="utf-8")
ext_p = ROOT / "paper" / "extended_appendix.md"
ext = ext_p.read_text(encoding="utf-8")
if "## Extended Appendix Y." in ext:   # replace the earlier version
    a = ext.index("\n---\n\n## Extended Appendix Y.")
    b = ext.index("## References (extended appendix)")
    ext = ext[:a] + ext[b:]

y = paper[paper.index("## Appendix Y."):].strip()
y = y.replace("## Appendix Y. Run 9: four private synthetic datasets and the names experiment",
              "## Extended Appendix Y. Run 9 in full: four private synthetic datasets (leakage check) and the names "
              "experiment (plan fixed locally; difficulty adjustment exploratory)")
y = y.replace("It ran on Jev 1.13 only. Extended Appendix Y gives the label sets, per-dataset intervals, the generation "
              "prompts in outline and the four figures of the run.",
              "It ran on Jev 1.13 only. This appendix repeats the paper's Appendix Y and adds the per-dataset intervals "
              "(Y.6), the generation method in outline (Y.7), the public label sets (Y.8) and the run's four figures "
              "(Y.9). Paper Section 7 and Table 6 give the summary.")

y = y.replace("Intervals are in Extended Appendix Y.", "Intervals are in Table Y.7.")
rows = list(csv.DictReader(open(RES / "run9_effects.csv", encoding="utf-8")))
E = {(r["dataset"], r["technique"]): r for r in rows}
DS = [("clinc_v", "CLINC150 (V)"), ("ledgar", "LEDGAR"), ("metatool", "MetaTool"), ("kitchen80", "KitchenOps-80"),
      ("opsdeck24", "OpsDeck-24"), ("scotlease25", "ScotLease-25"), ("beamdesk14", "BeamDesk-14")]
TECH = [("D1", "Retrieved kNN-20 examples vs bare"), ("D2", "Cryptic ids vs readable names"),
        ("D3", "Three wrong labels vs three correct (display)"), ("D4", "One rival vs distinct rivals (k = 2, 3)"),
        ("D5", "30% confusable pool noise vs clean pool"), ("N1", "Descriptions on readable names vs names"),
        ("N2", "True class shares stated vs none"), ("N3", "Persona and politeness wrappers vs bare"),
        ("BARE", "Bare-call accuracy (%)")]
out = ["", "**Y.6 Per-dataset effects with intervals.**", "",
       "**Table Y.7.** Every Run 9 effect on Jev 1.13 by dataset (accuracy points; 90% wild-cluster intervals with "
       "gold classes resampled; the last row is bare-call accuracy in percent). Only items complete in both arms of a "
       "contrast enter it; `run9_effects.csv` gives the item and class counts.", "",
       "| Dataset | " + " | ".join(f"{t}" for t, _ in TECH[:-1]) + " | Bare (%) |",
       "|---" * (len(TECH) + 1) + "|"]
for ds, lbl in DS:
    cells = []
    for t, _ in TECH:
        r = E[(ds, t)]
        if r["effect_pts"] == "nan":
            cells.append("n/a")
        elif t == "BARE":
            cells.append(f"{r1(float(r['effect_pts']))} [{r1(float(r['lo_pts']))}, {r1(float(r['hi_pts']))}]")
        else:
            cells.append(f"{sg(float(r['effect_pts']))} {ci(float(r['lo_pts']), float(r['hi_pts']))}")
    out.append(f"| {lbl} | " + " | ".join(cells) + " |")
out.append("")
out.append("Codes: " + "; ".join(f"{t}, {d}" for t, d in TECH[:-1]) + ".")
out.append("")
ovc = list(csv.DictReader(open(RES / "run9_open_vs_closed.csv", encoding="utf-8")))
out += ["**Table Y.8.** The pre-specified pooled comparison with Holm p-values (dataset-equal means; open גˆ’ closed "
        "with classes resampled within each dataset; Holm over the eight techniques; ranked by the size of the open "
        "effect).", "",
        "| Technique | Open [90% CI] | Closed [90% CI] | Open גˆ’ closed [90% CI] | p (Holm) |", "|---|---|---|---|---|"]
for r in ovc:
    out.append(f"| {r['technique']}: {r['desc']} | {sg(float(r['open_pts']))} {ci(float(r['open_lo']), float(r['open_hi']))} | "
               f"{sg(float(r['closed_pts']))} {ci(float(r['closed_lo']), float(r['closed_hi']))} | "
               f"{sg(float(r['diff_pts']))} {ci(float(r['diff_lo']), float(r['diff_hi']))} | {float(r['diff_p_holm']):.3f} |")
rank = json.loads((RES / "run9_rank.json").read_text(encoding="utf-8"))
gap = list(csv.DictReader(open(RES / "run9_bare_gap.csv", encoding="utf-8")))
g = gap[-1]
out += ["", f"Against the fixed criteria: no sign flip; no open גˆ’ closed difference passes Holm; no masked null "
        f"(descriptions on names help on both sides); Spearman {rank['spearman']:.2f} [{rank['lo90']:.2f}, "
        f"{rank['hi90']:.2f}], or {rank['spearman_excl_D2_D3']:.2f} [{rank['lo90_excl']:.2f}, {rank['hi90_excl']:.2f}] "
        f"without D2 and D3, so the ranking is preserved. Bare-call accuracy, pooled open גˆ’ closed: "
        f"{sg(float(g['gap_pts']))} {ci(float(g['gap_lo']), float(g['gap_hi']))} (open {r1(float(g['open_acc']))}%, "
        f"closed {r1(float(g['closed_acc']))}%).", ""]

out += ["**Y.7 Generation method in outline.**", "",
        "* *Generation prompt* (one class per batch; 10 items for short-text sets, 6 for long): the setting and its "
        "glossary of invented names; the target class and its private brief, not to be quoted; the public definitions "
        "of its two confusable neighbours under \"must not be confused with\"; for 30% of batches a near-miss "
        "instruction to share vocabulary or context with one neighbour while still belonging clearly to the target; "
        "one line per item fixing its persona, style, length range and spelling; the dataset's rules (for clauses, "
        "one clause type with defined terms and no heading; for tools, never name a catalogue tool); no two items "
        "starting with the same three words; JSON output. About 5% of items were asked to mention one other topic in "
        "passing, and are flagged.",
        "* *System prompt* (generators): write realistic evaluation data, every item clearly in the target class, in "
        "the voice of real people rather than of the guidance; never use real brand, product, company, facility, "
        "court-case or person names.",
        "* *Validator prompt*: assign each text to exactly one label of the full label guide (name, definition, "
        "typical content), or UNCLEAR if no label or two labels fit equally; 8 to 15 texts from mixed classes per "
        "request, in a seeded order.",
        "* *Request settings*: data collection denied at the provider; JSON responses; reasoning disabled (Haiku) or "
        "minimal (Gemini), after a pilot in which hidden reasoning truncated Haiku's JSON.",
        "* *Pilot* (about 100 items per dataset, two rounds): validator agreement 93 to 100% after the prompt fixes, "
        "duplicates 0 to 2%; one OpsDeck brief that collided with a neighbour was rewritten.",
        "* *Firewall*: items exist only in the private run folder and the local response cache; no item text appears "
        "in any public file, figure or appendix; the observation tags of Run 9 differ from earlier runs', so the "
        "never-sent scans of Runs 3 to 8 are unchanged. Jev 1.13 saw the items through TypeSafe's API, whose policy on "
        "training with API traffic was not checked.",
        "* *Residual risks*: Jev 1.13's backbone is undisclosed and could share a family with a generator; the label "
        "sets, definitions and briefs were written with Claude (the same vendor as one generator, not a tested "
        "model); validation by language models keeps items that such models label consistently, which can make the "
        "private sets easier and less noisy than human-labelled benchmarks.", ""]

qc = json.loads((ROOT / "experiments" / "run9_closed" / "full" / "qc_report.json").read_text(encoding="utf-8"))
out += ["**Y.8 Label sets** (public names; definitions and briefs are in the run's specification file, and only the "
        "names and definitions are shown to models).", ""]
for k, lbl in (("kitchen80", "KitchenOps-80"), ("opsdeck24", "OpsDeck-24"), ("scotlease25", "ScotLease-25"),
               ("beamdesk14", "BeamDesk-14")):
    names = sorted(qc["datasets"][k]["class_balance_final"])
    out.append(f"* *{lbl}* ({len(names)}): " + ", ".join(f"`{n}`" if k == "kitchen80" else n for n in names) + ".")
out.append("")

alt = json.loads((ROOT / "experiments" / "figures" / "run9" / "alt_text.json").read_text(encoding="utf-8"))
out += ["**Y.9 Figures.**", "",
        f"![Figure Y1. Run 9, pooled effects by side. {alt['paired']}](../experiments/figures/run9/run9_paired.png)", "",
        f"![Figure Y2. Run 9, open against closed pooled effects. {alt['scatter']}](../experiments/figures/run9/run9_scatter.png)", "",
        f"![Figure Y3. Run 9, every dataset's effect. {alt['panels']}](../experiments/figures/run9/run9_panels.png)", "",
        f"![Figure Y4. Run 9, exploratory: effect against bare-call accuracy (the paper's Figure 6). {alt['vs_bare']}](../experiments/figures/run9/run9_effect_vs_bare.png)", "",
        "Sources: `experiments/results/run9_*.csv` and `run9_rank.json`; figures from `run9_analysis.py`; every number "
        "the paper quotes is listed with its file and column by `experiments/run9_paper_numbers.py` "
        "(`reports/run9/paper_v22_numbers.md`).", ""]

block = "\n---\n\n" + y + "\n" + "\n".join(out) + "\n"
i = ext.index("## References (extended appendix)")
# keep the separator that precedes the references
ext = ext[:i] + block + ext[i:]
ext_p.write_text(ext, encoding="utf-8", newline="\n")
print("inserted", len(block), "chars")




