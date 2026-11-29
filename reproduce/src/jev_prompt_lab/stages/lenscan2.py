"""Round-2 long-context scan: hardened needles N34 (low-overlap, two-hop) and N35 (conflicting updates), Jev 1.13, dev.

Lengths L = filler sentences around the facts. Variants (L >= 600 only):
  P14  plain long state (the control)
  N20  question restated at the END of state ('Question: ...')            (Lost in the Middle, 2307.03172)
  N21  'only sentences about valve V-xx ... matter; ignore all other text' (Shi et al., 2302.00093)
       N34 wording: '... valve V-xx and the intake it controls ...'; N35 has no intake, so the clause is dropped.

L=3000 is ~26k tokens (round 1 measured 13.1k tokens at L=1500), under the documented 32k per-question default, so the
TypeSafe-Danger-Zone-Long-Context header is NOT sent. That header (262k context) is described in docs.typesafe.ai but this
stage could not re-read the docs; if a live call at L=3000 is rejected for size, drop 3000 with --lengths 150,600,1500.

    python -m jev_prompt_lab.stages.lenscan2            # dry: call count + cost estimate
    python -m jev_prompt_lab.stages.lenscan2 --mock     # offline check, SEPARATE mock cache
    python -m jev_prompt_lab.stages.lenscan2 --live     # spends money
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..budget import BudgetGuard, cost_usd, estimate_tokens
from ..cache import Cache, cache_key
from ..config import CHARS_PER_TOKEN, ROOT, data_dir, load_env, models
from ..datasets.needles import TASKS, needles
from ..runner import Task, run_tasks
from ..types import Request
from .lenscan import BINS, _ci
from .s0_smoke import req_hash

STAGE = "S1"
LENGTHS = (150, 600, 1500, 3000)
VARIANTS = ("P14", "N20", "N21")
OUT = ROOT / "experiments" / "results" / "lenscan2_r2.csv"
MIT_FROM_L = 600
CHARS_PER_TOKEN_MEASURED = 5.4     # round 1: 71,029 chars <-> 13.1k tokens at L=1500 (incl. ~292 wrapper tokens)
PER_QUESTION_LIMIT = 32_000


def make_variant(req: Request, variant: str, task: str, target: str) -> Request:
    if variant == "P14":
        return req
    if variant == "N20":
        return replace(req, state=f"{req.state}\n\nQuestion: {req.instructions}")
    if variant == "N21":
        scope = f"valve {target} and the intake it controls" if task == "N34" else f"valve {target}"
        return replace(req, instructions=f"{req.instructions} Only sentences about {scope} matter; "
                                         f"ignore all other text.")
    raise ValueError(variant)


def build_tasks(n: int = 100, seed: int = 0, lengths=LENGTHS, tasks_=TASKS) -> list[Task]:
    out = []
    for task in tasks_:
        for L in lengths:
            for it in needles(task, n, seed, L):
                for var in VARIANTS:
                    if var != "P14" and L < MIT_FROM_L:
                        continue
                    rq = make_variant(it.request, var, task, it.meta["target"])
                    out.append(Task(rq, {"tech": f"{task}_{var}_L{L}", "task": task, "variant": var, "arm": var,
                                         "L": L, "k": 0, "item_id": it.id, "gold": it.gold, "rep": 0,
                                         "depth": it.meta["depth"], "req": req_hash(rq)}))
    return out


def estimate(tasks: list[Task], cache: Cache | None, model_id: str) -> dict:
    spec = next(s for s in models().values() if s.model_id == model_id)
    seen: dict[str, Task] = {}
    for t in tasks:
        seen.setdefault(cache_key(model_id, t.request, t.rep), t)
    todo = [t for k, t in seen.items() if cache is None or cache.get(k) is None]
    chars = [len(json.dumps(t.request.wire(model_id))) for t in todo]
    fitted = sum(estimate_tokens(t.request, model_id) for t in todo)
    measured = sum(292 + c / CHARS_PER_TOKEN_MEASURED for c in chars)
    upper = sum(292 + c / CHARS_PER_TOKEN for c in chars)
    biggest = int(max((292 + c / CHARS_PER_TOKEN_MEASURED for c in chars), default=0))
    return {"requests": len(tasks), "calls": len(todo), "max_chars": max(chars, default=0),
            "max_tokens_likely": biggest, "over_limit": biggest > PER_QUESTION_LIMIT * 0.94,
            "usd_fitted": cost_usd(spec, fitted), "usd_measured": cost_usd(spec, measured),
            "usd_upper": cost_usd(spec, upper)}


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
              lengths=LENGTHS, cap: float = 2.0) -> list[dict]:
    spec = models()[alias]
    tasks = build_tasks(n, lengths=lengths)
    be = make_backend(spec, mock=mock)
    try:
        await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=16, cell_cap_usd=cap)
    finally:
        await be.aclose()
    rows = analyze(cache, tasks, spec.model_id)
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
        e = estimate(build_tasks(a.n, lengths=lengths), cache, mid)
        print(f"LENSCAN2 dry run: {e['requests']} requests ({e['calls']} uncached), longest state {e['max_chars']:,} chars "
              f"(~{e['max_tokens_likely']:,} tokens at {CHARS_PER_TOKEN_MEASURED} chars/token)\n"
              f"  est ${e['usd_measured']:.3f} (measured ratio) | ${e['usd_fitted']:.3f} (fitted formula, undercounts) "
              f"| ${e['usd_upper']:.3f} (upper bound, {CHARS_PER_TOKEN} chars/token)")
        if e["over_limit"]:
            print(f"  WARNING: longest request ~{e['max_tokens_likely']:,} tokens is near the {PER_QUESTION_LIMIT:,} "
                  f"per-question default; use --lengths 150,600,1500 if it is rejected.")
        return
    rows = asyncio.run(run(cache, a.n, mock=a.mock, cap=a.cap, lengths=lengths))
    print(f"{'task':<5}{'variant':<8}{'L':>6}{'n':>5}{'acc':>7}{'tokens':>9}")
    for r in rows:
        if r["depth_bin"] == "all":
            print(f"{r['task']:<5}{r['variant']:<8}{r['L']:>6}{r['n']:>5}{r['acc']:>7.3f}{r['mean_in_tokens']:>9.0f}")
    print(f"wrote {OUT}  spent so far ${cache.total_spend():.3f}")


if __name__ == "__main__":
    main()
