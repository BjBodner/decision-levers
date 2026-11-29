"""Every Run 9 number quoted in paper v22, formatted from the result files (no API call, no cache access).

    python experiments/run9_paper_numbers.py            # prints the ledger and writes reports/run9/paper_v22_numbers.md

The ledger lists each number as the paper prints it, with its file, row and column, so the paper can be refreshed
when Run 9 completes: rerun run9_analysis.py, rerun this script, and replace any number whose printed value changed.
It also prints the Markdown of Appendix Y's tables (Y.2 to Y.6), which the paper carries verbatim.
Rounding: halves away from zero, one decimal (the paper's rule for text), signed with a typographic minus.
"""
from __future__ import annotations

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
QC = ROOT / "experiments" / "run9_closed" / "full" / "qc_report.json"
MINUS = "−"

DS = [("clinc_v", "CLINC150"), ("ledgar", "LEDGAR"), ("metatool", "MetaTool"), ("kitchen80", "KitchenOps-80"),
      ("opsdeck24", "OpsDeck-24"), ("scotlease25", "ScotLease-25"), ("beamdesk14", "BeamDesk-14")]
TECH = [("D2", "Cryptic ids vs readable names"), ("D3", "Three wrong labels vs three correct (display)"),
        ("D4", "One rival vs distinct rivals"), ("D1", "Retrieved examples vs bare call"),
        ("D5", "30% confusable pool noise vs clean pool"), ("N1", "Descriptions on readable names vs names"),
        ("N2", "True class shares stated vs none"), ("N3", "Persona and politeness vs bare call")]


def r1(x: float, nd: int = 1) -> str:
    q = Decimal(str(abs(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return str(q)


def sg(x: float, nd: int = 1) -> str:
    s = r1(x, nd)
    if float(s) == 0:
        return s
    return ("+" if x > 0 else MINUS) + s


def ci(lo: float, hi: float, nd: int = 1) -> str:
    return f"[{sg(lo, nd)}, {sg(hi, nd)}]"


def load(name: str) -> list[dict]:
    with open(RES / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


LEDGER: list[tuple[str, str, str]] = []


def note(where: str, printed: str, source: str):
    LEDGER.append((where, printed, source))


def main():
    eff = load("run9_effects.csv")
    ovc = {r["technique"]: r for r in load("run9_open_vs_closed.csv")}
    adj = load("run9_adjusted.csv")
    dec = {r["technique"]: r for r in load("run9_tools_decomposition.csv")}
    names = load("run9_names_experiment.csv")
    gap = load("run9_bare_gap.csv")
    pairs = load("run9_pairs.csv")
    rank = json.loads((RES / "run9_rank.json").read_text(encoding="utf-8"))
    E = {(r["dataset"], r["technique"]): r for r in eff}
    A = {(r["technique"], r["covariate"], r["without_ceiling"]): r for r in adj}
    N = {(r["dataset"], r["technique"]): r for r in names}
    out: list[str] = []

    # ---- Table 6 (main text)
    out.append("### Table 6 (Section 7)\n")
    out.append("| Technique | Open | Closed | Open − closed [90% CI] | Matched headroom: all; no ScotLease |")
    out.append("|---|---|---|---|---|")
    for t, label in TECH:
        o = ovc[t]
        a_all, a_no = A[(t, "headroom", "False")], A[(t, "headroom", "True")]
        row = (f"| {label} | {sg(float(o['open_pts']))} | {sg(float(o['closed_pts']))} | "
               f"{sg(float(o['diff_pts']))} {ci(float(o['diff_lo']), float(o['diff_hi']))} | "
               f"{sg(float(a_all['shift_open_minus_closed']))}; {sg(float(a_no['shift_open_minus_closed']))} |")
        out.append(row)
        note("Table 6 " + t, row, "run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv "
             "(covariate=headroom, without_ceiling False/True, shift_open_minus_closed)")
    note("Section 7, abstract: rank correlation", f"{rank['spearman']:.2f} [{rank['lo90']:.2f}, {rank['hi90']:.2f}]; "
         f"without D2, D3 {rank['spearman_excl_D2_D3']:.2f} [{rank['lo90_excl']:.2f}, {rank['hi90_excl']:.2f}]",
         "run9_rank.json")
    note("Section 7: smallest Holm p", f"{min(float(r['diff_p_holm']) for r in ovc.values()):.3f}",
         "run9_open_vs_closed.csv diff_p_holm (D3)")
    note("Section 7: any Holm rejection", str(any(r["diff_reject_holm"] == "True" for r in ovc.values())),
         "run9_open_vs_closed.csv diff_reject_holm")
    g = gap[-1]
    note("Section 7: pooled bare gap", f"{sg(float(g['gap_pts']))} {ci(float(g['gap_lo']), float(g['gap_hi']))}",
         "run9_bare_gap.csv pooled row")
    for t in ("D1", "N1", "D3"):
        note(f"Section 7: headroom slope {t}", f"{float(A[(t, 'headroom', 'False')]['slope_per_cov_unit']):.2f}",
             "run9_adjusted.csv headroom, all, slope_per_cov_unit")
    for nc in ("False", "True"):
        a = A[("N1", "headroom", nc)]
        note(f"Section 7: N1 matched shift (without ScotLease = {nc})",
             f"{sg(float(a['shift_open_minus_closed']))} {ci(float(a['shift_lo']), float(a['shift_hi']))}",
             "run9_adjusted.csv N1 headroom (the paper states it as closed gains more: the sign flipped)")
    d = dec["N1"]
    note("Section 7: OpsDeck vs MetaTool N1", f"{sg(float(d['opsdeck_pts']))} vs {sg(float(d['metatool_pts']))}; raw gap "
         f"{sg(float(d['raw_opsdeck_minus_metatool']))}, remaining {sg(float(d['remaining']))} "
         f"{ci(float(d['remaining_lo']), float(d['remaining_hi']))}", "run9_tools_decomposition.csv N1")
    note("Section 7 caveat: ScotLease bare", f"{float(E[('scotlease25', 'BARE')]['effect_pts']):.1f}%",
         "run9_effects.csv scotlease25 BARE")

    # ---- names experiment (Section 4.1, Tables 2, 4, 7, abstract)
    for (ds, t), r in N.items():
        note(f"Section 4.1 / Tables 2, 4: names {ds} {t}",
             f"{sg(float(r['effect_pts']))} {ci(float(r['lo_pts']), float(r['hi_pts']))}; treatment "
             f"{float(r['treat_acc']):.1f}%, control {float(r['ctrl_acc']):.1f}%", "run9_names_experiment.csv")
    note("Section 4.1 / Table 2: OpsDeck ids alone accuracy", f"{float(E[('opsdeck24', 'D2')]['treat_acc']):.1f}%",
         "run9_effects.csv opsdeck24 D2 treat_acc")
    for ds in ("clinc_v", "ledgar", "metatool", "opsdeck24"):
        note(f"Section 4.1 / Table 7: N1 {ds}", sg(float(E[(ds, 'N1')]['effect_pts'])), "run9_effects.csv N1")

    # ---- Appendix Y tables
    out.append("\n### Table Y.2 (per dataset, points)\n")
    out.append("| Dataset | " + " | ".join(t for t, _ in TECH) + " | Bare (%) |")
    out.append("|---" * (len(TECH) + 2) + "|")
    for ds, lbl in DS:
        cells = []
        for t, _ in TECH:
            r = E[(ds, t)]
            cells.append("n/a" if r["effect_pts"] == "nan" else sg(float(r["effect_pts"])))
        cells.append(r1(float(E[(ds, "BARE")]["effect_pts"])))
        out.append(f"| {lbl} | " + " | ".join(cells) + " |")

    out.append("\n### Table Y.3 (matched pairs: open minus its private mirror)\n")
    P = {(r["open"], r["technique"]): r for r in pairs}
    out.append("| Technique | CLINC150 − KitchenOps | MetaTool − OpsDeck | LEDGAR − ScotLease |")
    out.append("|---|---|---|---|")
    for t, label in TECH:
        cells = []
        for o in ("clinc_v", "metatool", "ledgar"):
            r = P.get((o, t))
            cells.append("n/a" if r is None else f"{sg(float(r['diff_pts']))} {ci(float(r['diff_lo']), float(r['diff_hi']))}")
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    gp = {r["comparison"]: r for r in gap}
    cells = []
    for k in ("clinc_v vs kitchen80", "metatool vs opsdeck24", "ledgar vs scotlease25"):
        r = gp[k]
        cells.append(f"{sg(float(r['gap_pts']))} {ci(float(r['gap_lo']), float(r['gap_hi']))}")
    out.append("| Bare-call accuracy | " + " | ".join(cells) + " |")

    out.append("\n### Table Y.4 (exploratory: open − closed shift at matched difficulty)\n")
    out.append("| Technique | Headroom, all [90% HKSJ] | Headroom, no ScotLease | Log-odds, all | Log-odds, no ScotLease "
               "| Slope per point of headroom |")
    out.append("|---|---|---|---|---|---|")
    for t, label in TECH:
        c = []
        for cov in ("headroom", "logodds"):
            for nc in ("False", "True"):
                a = A[(t, cov, nc)]
                c.append(f"{sg(float(a['shift_open_minus_closed']))} {ci(float(a['shift_lo']), float(a['shift_hi']))}")
        sl = float(A[(t, "headroom", "False")]["slope_per_cov_unit"])
        out.append(f"| {t} | " + " | ".join(c) + f" | {sg(sl, 2)} |")

    out.append("\n### Table Y.5 (OpsDeck-24 vs MetaTool at matched headroom)\n")
    out.append("| Technique | OpsDeck | MetaTool | Raw gap | Explained by headroom | Remaining [90%] |")
    out.append("|---|---|---|---|---|---|")
    for t, label in TECH:
        if t not in dec:
            continue
        d = dec[t]
        out.append(f"| {t} | {sg(float(d['opsdeck_pts']))} | {sg(float(d['metatool_pts']))} | "
                   f"{sg(float(d['raw_opsdeck_minus_metatool']))} | {sg(float(d['explained_by_headroom']))} | "
                   f"{sg(float(d['remaining']))} {ci(float(d['remaining_lo']), float(d['remaining_hi']))} |")

    out.append("\n### Table Y.6 (names experiment)\n")
    out.append("| Dataset | Contrast | Effect [90% CI] | Accuracy: treatment; control | Items |")
    out.append("|---|---|---|---|---|")
    for r in names:
        ds = "MetaTool" if r["dataset"] == "metatool" else "OpsDeck-24"
        out.append(f"| {ds} | {r['technique']}: {r['desc']} | {sg(float(r['effect_pts']))} "
                   f"{ci(float(r['lo_pts']), float(r['hi_pts']))} | {float(r['treat_acc']):.1f}%; "
                   f"{float(r['ctrl_acc']):.1f}% | {r['n_items']} |")

    if QC.exists():   # private folder; aggregates only
        q = json.loads(QC.read_text(encoding="utf-8"))["datasets"]
        out.append("\n### Table Y.1 QC columns (from the private qc_report.json; aggregates only)\n")
        for k, v in q.items():
            st = v["status"]
            kept = st.get("kept", 0) + st.get("relabelled", 0)
            out.append(f"* {k}: generated {v['generated']:,}, kept {kept:,}, validator agreement "
                       f"{100 * v['agree_V_rate']:.1f}%, final agreement {100 * v['final_agree_rate']:.1f}%, duplicates "
                       f"{100 * v['dedupe']['dup_rate']:.1f}%, open twins dropped {st.get('open_twin', 0)}, max cosine to "
                       f"open data p99 {v['dedupe']['open_max_cos_p99']:.2f}, words median {v['words_median']}")

    ledger = ["| Where in the paper | Printed | Source |", "|---|---|---|"]
    ledger += [f"| {w} | {p.replace('|', '/')} | {s} |" for w, p, s in LEDGER]
    text = "# Run 9 numbers in paper v22 (generated)\n\n" + "\n".join(ledger) + "\n\n" + "\n".join(out) + "\n"
    dst = ROOT / "reports" / "run9" / "paper_v22_numbers.md"
    dst.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
