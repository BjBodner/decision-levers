"""Long-context scan (P14, N20, N21) on hardened planted-fact items, Jev 1.13, dev only.

Accuracy by distractor length L and by the relative depth of the target valve's sentence. Variants for L>=150:
  N20  question repeated at the END of the state (Lost in the Middle, 2307.03172)
  N21  'ignore text unrelated to valve <id>' instruction (Shi et al., 2302.00093)

    python -m jev_prompt_lab.stages.lenscan            # dry: call count + cost estimate (also an upper bound)
    python -m jev_prompt_lab.stages.lenscan --mock     # offline check, SEPARATE mock cache
    python -m jev_prompt_lab.stages.lenscan --live     # spends money
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..budget import BudgetGuard, cost_usd, estimate_tokens
from ..cache import Cache, cache_key
from ..config import CHARS_PER_TOKEN, ROOT, data_dir, load_env, models
from ..datasets import synthetic
from ..runner import Task, run_tasks
from ..types import Request
from .s0_smoke import req_hash

STAGE = "S1"
LENGTHS = (12, 150, 600, 1500)
BINS = (("0-25", 0.0, 0.25), ("25-75", 0.25, 0.75), ("75-100", 0.75, 1.0001))
OUT = ROOT / "experiments" / "results" / "lenscan_r1.csv"
VARIANTS = ("P14", "N20", "N21")      # P14 = plain long state (the control for N20/N21)


def target_valve(instructions: str) -> str:
    m = re.search(r"valve (V-\d+)", instructions)
    if not m:
        raise ValueError(f"no valve id in: {instructions!r}")
    return m.group(1)


def depth_of_target(state: str, instructions: str) -> float:
    """Relative position (0..1) of the target valve's 'closed at' sentence inside the state."""
    pos = state.find(f"Valve {target_valve(instructions)} was closed at")
    if pos < 0:
        raise ValueError("target sentence not found in state")
    return pos / max(1, len(state))


def depth_bin(d: float) -> str:
    return next(name for name, lo, hi in BINS if lo <= d < hi)


def make_variant(req: Request, variant: str) -> Request:
    if variant == "P14":
        return req
    if variant == "N20":
        return replace(req, state=f"{req.state}\n\nQuestion: {req.instructions}")
    if variant == "N21":
        v = target_valve(req.instructions)
        return replace(req, instructions=f"{req.instructions} Ignore text unrelated to valve {v}; "
                                         f"only the sentence about that valve matters.")
    raise ValueError(variant)


def build_tasks(n: int = 100, seed: int = 0, lengths=LENGTHS) -> list[Task]:
    tasks = []
    for L in lengths:
        items = synthetic.planted_facts(n, seed, "dev", distractor_sentences=L)
        for it in items:
            d = depth_of_target(it.request.state, it.request.instructions)
            for var in VARIANTS:
                if var != "P14" and L < 150:
                    continue
                rq = make_variant(it.request, var)
                tasks.append(Task(rq, {"tech": f"{var}_L{L}", "variant": var, "arm": var, "L": L, "k": 0,
                                       "item_id": it.id, "gold": it.gold, "rep": 0, "depth": d,
                                       "req": req_hash(rq)}))
    return tasks


def estimate(tasks: list[Task], cache: Cache | None, model_id: str) -> dict:
    spec = next(s for s in models().values() if s.model_id == model_id)
    seen: dict[str, Task] = {}
    for t in tasks:
        seen.setdefault(cache_key(model_id, t.request, t.rep), t)
    todo = [(k, t) for k, t in seen.items() if cache is None or cache.get(k) is None]
    fitted = sum(estimate_tokens(t.request, model_id) for _, t in todo)
    # Upper bound: the Jev wrapper (~292 tokens) plus a conservative 3.6 chars/token. The fitted formula was
    # calibrated on short states and may undercount very long ones.
    upper = sum(292 + len(__import__("json").dumps(t.request.wire(model_id))) / CHARS_PER_TOKEN for _, t in todo)
    return {"requests": len(tasks), "calls": len(todo), "tokens_fitted": fitted, "tokens_upper": int(upper),
            "usd_fitted": cost_usd(spec, fitted), "usd_upper": cost_usd(spec, upper),
            "max_chars": max((len(t.request.state) for t in tasks), default=0)}


def _ci(x, seed=0, resamples=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(resamples, len(x)))].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def analyze(cache: Cache, tasks: list[Task], model_id: str) -> list[dict]:
    recs: dict[tuple, list] = {}
    for t in tasks:
        r = cache.get(cache_key(model_id, t.request, t.rep))
        hit = float(r.argmax() == t.tag["gold"])
        recs.setdefault((t.tag["variant"], t.tag["L"]), []).append(
            (hit, r.probs.get(t.tag["gold"], 0.0), t.tag["depth"], r.input_tokens))
    rows = []
    for (var, L), lst in sorted(recs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        groups = [("all", lst)] + [(name, [x for x in lst if lo <= x[2] < hi]) for name, lo, hi in BINS]
        for bname, g in groups:
            m, lo, hi = _ci([x[0] for x in g])
            rows.append({"variant": var, "L": L, "depth_bin": bname, "n": len(g), "acc": m, "ci_lo": lo, "ci_hi": hi,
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
              lengths=LENGTHS, cap: float = 1.0) -> list[dict]:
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
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--cap", type=float, default=1.0)
    a = ap.parse_args()
    load_env()
    mid = models()["jev-1.13"].model_id
    cache = Cache(data_dir() / ("cache_mock.sqlite" if a.mock else "cache.sqlite"))   # mock never touches real cache
    if not (a.live or a.mock) or a.dry:
        e = estimate(build_tasks(a.n), cache, mid)
        print(f"LENSCAN dry run: {e['requests']} requests ({e['calls']} uncached), longest state {e['max_chars']:,} chars\n"
              f"  est ${e['usd_fitted']:.3f} (fitted formula) .. ${e['usd_upper']:.3f} (upper bound, 3.6 chars/token)")
        return
    rows = asyncio.run(run(cache, a.n, mock=a.mock, cap=a.cap))
    print(f"{'variant':<8}{'L':>6}{'bin':>8}{'n':>5}{'acc':>7}{'tokens':>9}")
    for r in rows:
        if r["depth_bin"] == "all":
            print(f"{r['variant']:<8}{r['L']:>6}{r['depth_bin']:>8}{r['n']:>5}{r['acc']:>7.3f}{r['mean_in_tokens']:>9.0f}")
    print(f"wrote {OUT}  spent so far ${cache.total_spend():.3f}")


if __name__ == "__main__":
    main()
