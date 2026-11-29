"""Build reports/audit_notes/round14/open_clones_pilot.md from its .src.md: splice the generated tables from
tables_out.md into the {{...}} placeholders, then check every number in the hand-written cross-model summary matrix
against results_arms.csv (value to 0.1 point and the '*' = CI-excludes-0 flag). Exits non-zero on any mismatch.

    C:/Users/user/.jev-prompt-lab/venv_llm/Scripts/python.exe experiments/clones/build_note.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "reports" / "audit_notes" / "round14" / "open_clones_pilot.src.md"
OUT = SRC.with_name("open_clones_pilot.md")
ARM = {"kNN-20 vs bare": "knn20_P100", "top-3 wrong": "top3_wrong", "persona": "phr_persona", "expert classifier": "role_expert",
       "true vs shuffled shares": "prior_true_all_vs_shuffled", "abstract ids": "N101_abs_bare_vs_names_bare",
       "ids + kNN-20": "N101_abs_gk_vs_abs_bare", "names + definitions": "def_what", "ids + definitions (derived)": "abs_def_vs_abs_bare"}
COLS = [("jev", "jev_d_acc", "jev_d_acc_lo", "jev_d_acc_hi"), ("kev-0.8b", "d_acc", "d_acc_lo", "d_acc_hi"),
        ("openjev-1.7b", "d_acc", "d_acc_lo", "d_acc_hi"), ("laya", "d_acc", "d_acc_lo", "d_acc_hi"),
        ("laya-ext", "d_acc", "d_acc_lo", "d_acc_hi"), ("q0.5b", "q0.5b_d_acc", "q0.5b_lo", "q0.5b_hi"),
        ("q1.5b", "q1.5b_d_acc", "q1.5b_lo", "q1.5b_hi")]


def sections(text: str) -> dict:
    """tables_out.md -> {key: markdown}: per-model accuracy tables, bare, speed."""
    out = {}
    for m in ("kev-0.8b", "openjev-1.7b", "laya", "laya-ext"):
        s = re.search(rf"(### {re.escape(m)}: change in accuracy.*?)\n\n{re.escape(m)}: accuracy control", text, re.S)
        out[m] = s.group(1).strip()
    out["bare"] = re.search(r"### Bare request.*?\n\n(\|.*?)\n\n###", text, re.S).group(1).strip()
    out["speed"] = re.search(r"### CPU cost per request.*?\n\n(\|.*?)\n\n###", text, re.S).group(1).strip()
    return out


def check_matrix(note: str) -> int:
    rows = list(csv.DictReader((HERE / "results_arms.csv").open(encoding="utf-8")))
    idx = {(r["model"], r["dataset"], r["arm"]): r for r in rows}
    block = note.split("## Cross-model summary", 1)[1].split("\n\n", 2)[1]
    bad = n = 0
    for line in block.splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        ds, arm = cells[0], ARM[cells[1]]
        for (who, k, lo, hi), cell in zip(COLS, cells[2:]):
            src = idx.get(("kev-0.8b" if who in ("jev", "q0.5b", "q1.5b") else who, ds, arm), {})
            if who in ("q0.5b", "q1.5b") and not src.get(k):        # Qwen columns: any clone row carries them
                src = next((idx[(m, ds, arm)] for m in ("openjev-1.7b", "laya") if idx.get((m, ds, arm), {}).get(k)), src)
            if cell == "n/a":
                ok = not src.get(k)
            else:
                v = float(cell.rstrip("*").replace("−", "-"))
                exp = round(100 * float(src[k]), 1)
                star = float(src[lo]) > 0 or float(src[hi]) < 0
                ok = abs(v - exp) < 0.051 and cell.endswith("*") == star
            n += 1
            if not ok:
                bad += 1
                print(f"MISMATCH {ds} {arm} {who}: note '{cell}' vs csv {src.get(k)} [{src.get(lo)}, {src.get(hi)}]")
    print(f"summary matrix: {n} cells checked, {bad} mismatches")
    return bad


def main():
    note = SRC.read_text(encoding="utf-8")
    sec = sections((HERE / "tables_out.md").read_text(encoding="utf-8"))
    for k, v in sec.items():
        note = note.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[^}]+\}\}", note)
    assert not left, left
    bad = check_matrix(note)
    OUT.write_text(note, encoding="utf-8")
    print(f"wrote {OUT}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
