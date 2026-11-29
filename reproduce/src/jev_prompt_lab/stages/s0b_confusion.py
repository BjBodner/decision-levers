"""S0b: 77-way Banking77 confusion run on Jev 1.13 (dev only) -> the 20 most confusable intents (Banking77-20).

Plan: 'the 20 intents with the highest confusion in the S0 run on Jev 1.13'. We rank intents by the
confusion mass they are involved in (errors made on the intent + errors made INTO the intent), then keep the
top 20. Deterministic given the cached responses.
"""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

from ..backends import make_backend
from ..budget import BudgetGuard
from ..cache import Cache
from ..config import ROOT, models
from ..datasets import public
from ..runner import Task, run_tasks
from .s0_smoke import req_hash

STAGE = "S0b"
OUT = ROOT / "registry" / "datasets" / "banking77_20.json"


async def run(cache: Cache, n: int = 800, seed: int = 0, alias: str = "jev-1.13") -> list[dict]:
    items = public.banking77(n, seed)
    tasks = [Task(it.request, {"dataset": "banking77", "item_id": it.id, "gold": it.gold, "rep": 0,
                               "req": req_hash(it.request)}) for it in items]
    be = make_backend(models()[alias])
    try:
        await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, cell_cap_usd=0.30)
    finally:
        await be.aclose()
    return [t.tag for t in tasks]


def select_top20(cache: Cache) -> dict:
    err_from, err_into, total, correct = Counter(), Counter(), Counter(), Counter()
    pairs = Counter()
    for _alias, _a, _b, _s, tag, rec in cache.rows(STAGE):
        g, pred = tag["gold"], rec.argmax()
        total[g] += 1
        if pred == g:
            correct[g] += 1
        else:
            err_from[g] += 1
            err_into[pred] += 1
            pairs[(g, pred)] += 1
    names = sorted(total)
    score = {k: err_from[k] + err_into[k] for k in set(total) | set(err_into)}
    top = sorted(score, key=lambda k: (-score[k], k))[:20]
    return {"intents": sorted(top), "n_items": sum(total.values()),
            "acc_77way": sum(correct.values()) / max(1, sum(total.values())),
            "confusion_score": {k: score[k] for k in sorted(top)},
            "top_pairs": [[a, b, c] for (a, b), c in pairs.most_common(15)]}


def main() -> None:
    cache = Cache(__import__("jev_prompt_lab.config", fromlist=["data_dir"]).data_dir() / "cache.sqlite")
    asyncio.run(run(cache))
    sel = select_top20(cache)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(json.dumps(sel, indent=2))
    print(f"spent ${cache.total_spend():.4f}")


if __name__ == "__main__":
    main()
