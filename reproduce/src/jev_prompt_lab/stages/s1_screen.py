"""S1 driver: run selected techniques on Jev 1.13 (dev), write results CSV, return summaries.

    python -m jev_prompt_lab.stages.s1_screen --round r1 --techs P1,P2 [--mock] [--dry]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

from ..cache import Cache
from ..config import ROOT, data_dir, load_env
from ..screen import STAGE, build_tasks, run_technique, summarize
from ..runner import plan
from ..backends import make_backend
from ..config import models
from .. import techniques as TQ

RESULTS = ROOT / "experiments" / "results"
FIELDS = ["round", "model", "tech", "dataset", "n", "acc_c", "acc_t", "d_acc", "d_logp", "ci90_lo", "ci90_hi", "d_p_gold",
          "d_brier", "tok_c", "tok_t", "flip", "aa_flip", "para_signs", "promote", "harm", "cost_usd", "hypothesis"]


async def main_async(args) -> list[dict]:
    load_env()
    cache = Cache(data_dir() / ("cache_mock.sqlite" if args.mock else "cache.sqlite"))   # never mix mock and real
    ctx = TQ.build_ctx()
    sel = [TQ.BY_ID[t] for t in args.techs.split(",")] if args.techs != "all" else TQ.TECHNIQUES
    if args.dry:
        be = make_backend(models()["jev-1.13"], mock=True)
        tot = 0.0
        for t in sel:
            tasks, _ = build_tasks(t, ctx, ctx[t.dataset])
            seen = {}
            from ..cache import cache_key
            for k in tasks:
                seen.setdefault(cache_key(be.spec.model_id, k.request, k.rep), k)
            _, rep = plan(list(seen.values()), be, cache)
            print(f"  {t.id:<14} calls={len(seen) - rep.cached if False else rep.total - rep.cached:>5} est=${rep.est_usd:.4f}")
            tot += rep.est_usd
        print(f"TOTAL est ${tot:.3f}")
        return []
    out, aa = [], {}
    # All techniques run CONCURRENTLY: one event loop, one global concurrency limit, one shared budget guard,
    # in-flight dedupe so shared controls are paid once. A failing technique does not stop the others.
    results = await asyncio.gather(
        *(run_technique(t, ctx, ctx[t.dataset], cache, alias=args.model, mock=args.mock, cap=args.cap) for t in sel),
        return_exceptions=True)
    done = [(t, r) for t, r in zip(sel, results) if not isinstance(r, Exception)]
    for t, r in zip(sel, results):
        if isinstance(r, Exception):
            print(f"{t.id:<14} ERROR {type(r).__name__}: {str(r)[:160]}", flush=True)
    for t, (rows, cost, _) in done:
        if t.id.startswith("AA_"):
            aa[t.dataset] = summarize(t, rows, None)["flip"]
    for t, (rows, cost, _) in done:
        s = summarize(t, rows, aa.get(t.dataset) or _s0_aa(t.dataset))
        s.update(round=args.round, model=args.model, cost_usd=round(cost, 4), hypothesis=t.hypothesis)
        out.append(s)
        print(f"{t.id:<14} n={s['n']} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} dlogp={s['d_logp']:+.3f} "
              f"[{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] flip={s['flip']:.3f} tok {s['tok_c']:.0f}->{s['tok_t']:.0f} "
              f"{'PROMOTE' if s['promote'] else ('HARM' if s['harm'] else '-')}", flush=True)
    cache.flush()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"s1_{args.round}.csv"
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for s in out:
            s = dict(s); s["para_signs"] = json.dumps(s["para_signs"]); w.writerow(s)
    print(f"spent so far ${cache.total_spend():.3f}")
    return out


def _s0_aa(dataset: str) -> float | None:
    """Fallback A/A reference from S0 when this run has no AA_ technique for the dataset."""
    return {"b77_20": 0.02, "b77_77": 0.02, "boolq": 0.01, "tickets": 0.03, "severity": 0.015}.get(dataset)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="r1")
    ap.add_argument("--techs", default="all")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--model", default="jev-1.13", help="alias: jev-1.13 | jev-1.14 | decider ...")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--cap", type=float, default=1.0)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
