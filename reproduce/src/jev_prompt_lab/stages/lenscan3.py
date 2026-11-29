"""Round-3 long-context ladder: single-hop needles L1 (synonym), L2 (in-sentence alias), L3 (relative time), Jev 1.13, dev.

Lengths L = filler sentences around the facts: 12, 150, 600, 1500. Variants:
  P14  plain long state (the control)                                         -- every cell
  N20  question restated at the END of state ('Question: ...')                (Lost in the Middle, 2307.03172)
  N21  'only sentences about valve V-xx matter; ignore all other text'         (Shi et al., 2302.00093)
N20/N21 exist only for L >= 600 AND, in a live run, only for cells whose P14 baseline accuracy is < 0.95 (the baseline
cells are run and read first; there is nothing to mitigate where the model is already at ceiling). --dry and --mock
run every mitigation cell so the grid and the estimate cover the worst case.

    python -m jev_prompt_lab.stages.lenscan3            # dry: call count + cost estimate
    python -m jev_prompt_lab.stages.lenscan3 --mock     # offline check, SEPARATE mock cache
    python -m jev_prompt_lab.stages.lenscan3 --live     # spends money
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..budget import BudgetGuard
from ..cache import Cache, cache_key
from ..config import CHARS_PER_TOKEN, ROOT, data_dir, load_env, models
from ..datasets.needles2 import LADDER, ladder
from ..runner import Task, run_tasks
from ..types import Request
from .lenscan import BINS, _ci
from .lenscan2 import CHARS_PER_TOKEN_MEASURED, PER_QUESTION_LIMIT, estimate
from .s0_smoke import req_hash

STAGE = "S1"
LENGTHS = (12, 150, 600, 1500)
VARIANTS = ("P14", "N20", "N21")
OUT = ROOT / "experiments" / "results" / "lenscan3_r3.csv"
MIT_FROM_L = 600
CEILING = 0.95            # mitigate only cells whose P14 baseline accuracy is below this


def make_variant(req: Request, variant: str, target: str) -> Request:
    if variant == "P14":
        return req
    if variant == "N20":
        return replace(req, state=f"{req.state}\n\nQuestion: {req.instructions}")
    if variant == "N21":
        return replace(req, instructions=f"{req.instructions} Only sentences about valve {target} matter; "
                                         f"ignore all other text.")
    raise ValueError(variant)


def build_tasks(n: int = 100, seed: int = 0, lengths=LENGTHS, tasks_=LADDER, variants=VARIANTS,
                cells: set[tuple[str, int]] | None = None) -> list[Task]:
    """`cells` restricts the grid to (task, L) pairs (used for the adaptive mitigation phase); None = all cells."""
    out = []
    for task in tasks_:
        for L in lengths:
            if cells is not None and (task, L) not in cells:
                continue
            for it in ladder(task, n, seed, L):
                for var in variants:
                    if var != "P14" and L < MIT_FROM_L:
                        continue
                    rq = make_variant(it.request, var, it.meta["target"])
                    out.append(Task(rq, {"tech": f"{task}_{var}_L{L}", "task": task, "variant": var, "arm": var,
                                         "L": L, "k": 0, "item_id": it.id, "gold": it.gold, "rep": 0,
                                         "depth": it.meta["depth"], "req": req_hash(rq)}))
    return out


def baseline_acc(cache: Cache, tasks: list[Task], model_id: str) -> dict[tuple[str, int], float]:
    hits: dict[tuple[str, int], list[float]] = {}
    for t in tasks:
        r = cache.get(cache_key(model_id, t.request, t.rep))
        hits.setdefault((t.tag["task"], t.tag["L"]), []).append(float(r.argmax() == t.tag["gold"]))
    return {k: float(np.mean(v)) for k, v in hits.items()}


def select_cells(acc: dict[tuple[str, int], float], ceiling: float = CEILING) -> set[tuple[str, int]]:
    """Cells that get N20/N21: long enough to matter and not already at ceiling."""
    return {(task, L) for (task, L), a in acc.items() if L >= MIT_FROM_L and a < ceiling}


def analyze(cache: Cache, tasks: list[Task], model_id: str) -> list[dict]:
    recs: dict[tuple, list] = {}
    for t in tasks:
        r = cache.get(cache_key(model_id, t.request, t.rep))
        recs.setdefault((t.tag["task"], t.tag["variant"], t.tag["L"]), []).append(
            (float(r.argmax() == t.tag["gold"]), r.probs.get(t.tag["gold"], 0.0), t.tag["depth"], r.input_tokens))
    rows = []
    for (task, var, L), lst in sorted(recs.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        groups = [("all", lst)] + [(nm, [x for x in lst if lo <= x[2] < hi]) for nm, lo, hi in BINS]
        for bname, g in groups:
            m, lo, hi = _ci([x[0] for x in g])
            rows.append({"task": task, "variant": var, "L": L, "depth_bin": bname, "n": len(g), "acc": m,
                         "ci_lo": lo, "ci_hi": hi,
                         "mean_p_gold": float(np.mean([x[1] for x in g])) if g else float("nan"),
                         "mean_in_tokens": float(np.mean([x[3] for x in g])) if g else float("nan")})
    return rows


def write_csv(rows: list[dict], path: Path = OUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


async def run(cache: Cache, n: int = 100, mock: bool = False, alias: str = "jev-1.13", out: Path = OUT,
              lengths=LENGTHS, cap: float = 2.0, adaptive: bool | None = None) -> list[dict]:
    """Phase 1: P14 baseline in every cell. Phase 2: N20/N21 where the baseline is < CEILING (all cells if not adaptive;
    default adaptive only for live runs)."""
    adaptive = (not mock) if adaptive is None else adaptive
    spec = models()[alias]
    be = make_backend(spec, mock=mock)
    guard = BudgetGuard(cache)
    try:
        base = build_tasks(n, lengths=lengths, variants=("P14",))
        await run_tasks(base, be, cache, guard, STAGE, concurrency=16, cell_cap_usd=cap)
        acc = baseline_acc(cache, base, spec.model_id)
        cells = select_cells(acc) if adaptive else {(t, L) for t in LADDER for L in lengths if L >= MIT_FROM_L}
        mit = build_tasks(n, lengths=lengths, variants=("N20", "N21"), cells=cells) if cells else []
        if mit:
            await run_tasks(mit, be, cache, guard, STAGE, concurrency=16, cell_cap_usd=cap)
    finally:
        await be.aclose()
    rows = analyze(cache, base + mit, spec.model_id)
    write_csv(rows, out)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--cap", type=float, default=2.0)
    a = ap.parse_args()
    load_env()
    lengths = tuple(int(x) for x in a.lengths.split(","))
    mid = models()["jev-1.13"].model_id
    cache = Cache(data_dir() / ("cache_mock.sqlite" if a.mock else "cache.sqlite"))   # mock never touches real cache
    if not (a.live or a.mock) or a.dry:
        b = estimate(build_tasks(a.n, lengths=lengths, variants=("P14",)), cache, mid)
        full = estimate(build_tasks(a.n, lengths=lengths), cache, mid)
        print(f"LENSCAN3 dry run: {full['requests']} requests worst case ({full['calls']} uncached), longest state "
              f"{full['max_chars']:,} chars (~{full['max_tokens_likely']:,} tokens at {CHARS_PER_TOKEN_MEASURED} chars/token)")
        print(f"  baseline phase only (P14, {b['requests']} requests): est ${b['usd_measured']:.3f} measured ratio | "
              f"${b['usd_fitted']:.3f} fitted (undercounts) | ${b['usd_upper']:.3f} upper ({CHARS_PER_TOKEN} chars/token)")
        print(f"  worst case incl. N20/N21 in every L>={MIT_FROM_L} cell: est ${full['usd_measured']:.3f} measured | "
              f"${full['usd_fitted']:.3f} fitted | ${full['usd_upper']:.3f} upper")
        print(f"  live run executes N20/N21 only where the P14 baseline is < {CEILING:.2f}, so cost lands between the two.")
        if full["over_limit"]:
            print(f"  WARNING: longest request is near the {PER_QUESTION_LIMIT:,} per-question default.")
        return
    out = OUT.with_name("lenscan3_r3_mock.csv") if a.mock else OUT       # mock numbers never land in the real CSV
    rows = asyncio.run(run(cache, a.n, mock=a.mock, cap=a.cap, lengths=lengths, out=out))
    print(f"{'task':<5}{'variant':<8}{'L':>6}{'n':>5}{'acc':>7}{'tokens':>9}")
    for r in rows:
        if r["depth_bin"] == "all":
            print(f"{r['task']:<5}{r['variant']:<8}{r['L']:>6}{r['n']:>5}{r['acc']:>7.3f}{r['mean_in_tokens']:>9.0f}")
    print(f"wrote {out}  spent so far ${cache.total_spend():.3f}")


if __name__ == "__main__":
    main()
