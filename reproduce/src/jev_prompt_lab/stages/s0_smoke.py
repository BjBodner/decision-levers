"""S0 smoke test (plan: ~$0.19). 6 datasets x 100 dev items, control sent twice, on Jev 1.13 and 1.14.

Decides: real token counts vs the cost model, the A/A flip rate, the paired SD that sets S1's power,
and which datasets are too easy (>97% baseline accuracy). Go/no-go thresholds are the plan's.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict

import numpy as np

from ..analysis import metrics as M
from ..backends import make_backend
from ..budget import BudgetGuard
from ..cache import Cache, cache_key
from ..config import models
from ..datasets import synthetic
from ..runner import Task, plan, run_tasks

STAGE = "S0"
SYNTHETIC = ("tickets", "severity", "planted")
PUBLIC = ("banking77", "clinc150", "boolq")


def req_hash(req) -> str:
    import hashlib
    import json
    return hashlib.sha1(json.dumps(req.wire(""), ensure_ascii=False).encode()).hexdigest()[:10]


def load_items(dataset: str, n: int, seed: int):
    if dataset == "tickets":
        return synthetic.tickets(n, seed)
    if dataset == "severity":
        return synthetic.severity(n, seed)
    if dataset == "planted":
        return synthetic.planted_facts(n, seed)
    from ..datasets import public
    return getattr(public, dataset)(n, seed)


def build_tasks(dataset: str, n: int, seed: int) -> list[Task]:
    tasks = []
    for it in load_items(dataset, n, seed):
        for rep in (0, 1):  # A/A: identical request sent twice, deliberately
            # "req" pins the observation to the exact request: generators change, ids repeat.
            tasks.append(Task(it.request, {"dataset": dataset, "item_id": it.id, "arm": "control", "gold": it.gold,
                                           "rep": rep, "license": it.license, "req": req_hash(it.request)}, rep=rep))
    return tasks


async def run(cache: Cache, aliases: list[str], datasets: list[str], n: int, seed: int, mock: bool,
              live: bool) -> dict:
    guard = BudgetGuard(cache)
    spec_all = models()
    report = {}
    for alias in aliases:
        backend = make_backend(spec_all[alias], mock=mock)
        try:
            for ds in datasets:
                tasks = build_tasks(ds, n, seed)
                if not (live or mock):
                    seen: dict = {}
                    for t in tasks:  # same dedupe as the real run, so the estimate matches what would be paid
                        seen.setdefault(cache_key(backend.spec.model_id, t.request, t.rep), t)
                    _, rep = plan(list(seen.values()), backend, cache)
                    rep.total = len(tasks)
                    report[(alias, ds)] = rep
                    continue
                report[(alias, ds)] = await run_tasks(tasks, backend, cache, guard, STAGE, cell_cap_usd=0.25)
        finally:
            await backend.aclose()
    return report


def summarize(cache: Cache) -> list[dict]:
    by: dict[tuple, dict[int, dict]] = defaultdict(lambda: defaultdict(dict))
    tok_actual: dict[tuple, int] = defaultdict(int)
    for alias, _mreq, _mret, _st, tag, rec in cache.rows(STAGE):
        if "req" not in tag:        # pre-fix rows: ids collided across generator versions
            continue
        k = (alias, tag["dataset"])
        by[k][tag["item_id"] + "|" + tag["req"]][tag["rep"]] = (rec, tag["gold"])
        tok_actual[k] += rec.input_tokens
    out = []
    for (alias, ds), items in sorted(by.items()):
        pairs = [(v[0][0].probs, v[1][0].probs, v[0][1]) for v in items.values() if 0 in v and 1 in v]
        if not pairs:
            continue
        a, b, golds = zip(*pairs)
        d = [M.gold_prob(x, g) - M.gold_prob(y, g) for x, y, g in pairs]
        acc = M.accuracy(a, golds)
        out.append({"model": alias, "dataset": ds, "n": len(pairs), "acc": acc,
                    "aa_flip": M.flip_rate(a, b), "aa_sd_gold_p": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
                    "mean_in_tokens": tok_actual[(alias, ds)] / (2 * len(pairs)),
                    "too_easy": acc > 0.97})
    return out


def go_no_go(rows: list[dict]) -> list[str]:
    """Plan thresholds: A/A flip <= 2%, paired SD of gold probability <= 0.15, no dataset above 97% accuracy."""
    flags = []
    for r in rows:
        if r["aa_flip"] > 0.02:
            flags.append(f"{r['model']}/{r['dataset']}: A/A flip {r['aa_flip']:.1%} > 2%")
        if r["aa_sd_gold_p"] > 0.15:
            flags.append(f"{r['model']}/{r['dataset']}: paired SD {r['aa_sd_gold_p']:.3f} > 0.15 (raise S1 n to 500, ~+$3.60)")
        if r["too_easy"]:
            flags.append(f"{r['model']}/{r['dataset']}: baseline accuracy {r['acc']:.1%} > 97% (swap dataset)")
    return flags


def run_sync(*a, **k):
    return asyncio.run(run(*a, **k))
