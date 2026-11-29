"""Async runner: one shuffled (interleaved) queue per model, cache-first, budget-guarded."""
from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass, field

from .backends.base import Backend
from .budget import BudgetGuard, cost_usd, estimate_tokens
from .cache import Cache, cache_key
from .types import Record, Request


# (id(cache), key) -> Future: techniques running CONCURRENTLY share controls, so a request already in flight
# is awaited instead of being sent (and paid) twice.
_INFLIGHT: dict[tuple[int, str], "asyncio.Future"] = {}


_SEMS: dict[int, asyncio.Semaphore] = {}


def _global_sem(n: int) -> asyncio.Semaphore:
    loop_id = id(asyncio.get_running_loop())
    if loop_id not in _SEMS:
        _SEMS.clear()
        _SEMS[loop_id] = asyncio.Semaphore(int(os.environ.get("JPL_CONCURRENCY", n)))
    return _SEMS[loop_id]


@dataclass
class Task:
    request: Request
    tag: dict = field(default_factory=dict)   # dataset, item_id, arm, para, order, rep, gold ...
    rep: int = 0                              # repeat index; rep>0 is a deliberate A/A resend


@dataclass
class RunReport:
    total: int = 0
    cached: int = 0
    sent: int = 0
    est_usd: float = 0.0
    est_tokens: int = 0


def plan(tasks: list[Task], backend: Backend, cache: Cache) -> tuple[list[Task], RunReport]:
    """Split into uncached work and estimate its cost (no network)."""
    spec = backend.spec
    pending, rep = [], RunReport(total=len(tasks))
    for t in tasks:
        if cache.get(cache_key(spec.model_id, t.request, t.rep)) is not None:
            rep.cached += 1
            continue
        pending.append(t)
        n = estimate_tokens(t.request, spec.model_id)
        rep.est_tokens += n
        rep.est_usd += cost_usd(spec, n)
    return pending, rep


async def run_tasks(tasks: list[Task], backend: Backend, cache: Cache, guard: BudgetGuard, stage: str,
                    concurrency: int = 16, cell_cap_usd: float | None = None, seed: int = 0) -> RunReport:
    spec = backend.spec
    keys = [cache_key(spec.model_id, t.request, t.rep) for t in tasks]
    # Dedupe identical requests (templated items collide): pay once, log every item.
    unique: dict[str, Task] = {}
    for k, t in zip(keys, tasks):
        if cache.get(k) is None:
            unique.setdefault(k, t)
    pending, report = plan(list(unique.values()), backend, cache)
    report.total = len(tasks)
    report.cached = len(tasks) - len(pending)
    # Interleave arms in time: one shuffled queue so a silent server change hits all arms equally.
    random.Random(seed).shuffle(pending)
    if cell_cap_usd is not None and report.est_usd > 1.2 * cell_cap_usd:
        from .budget import BudgetError
        raise BudgetError(f"cell estimate ${report.est_usd:.3f} exceeds cap ${cell_cap_usd:.3f} by more than 20%")
    guard.check(stage, report.est_usd)

    sem = _global_sem(concurrency)   # ONE limit shared by every concurrent run_tasks (rate limits are per org)

    async def one(t: Task) -> None:
        key = cache_key(spec.model_id, t.request, t.rep)
        slot = (id(cache), key)
        while True:
            if cache.get(key) is not None:
                return
            fut = _INFLIGHT.get(slot)
            if fut is None:
                break
            await asyncio.shield(fut)           # another task is sending this exact request
        fut = asyncio.get_running_loop().create_future()
        _INFLIGHT[slot] = fut
        try:
            async with sem:
                guard.check(stage, 0.0)
                rec: Record = await backend.send(t.request)
                cache.put(key, spec.alias, spec.model_id, stage, t.tag, rec)
                cache.add_spend(rec.ts, spec.alias, stage, rec.input_tokens, rec.output_tokens,
                                cost_usd(spec, rec.input_tokens, rec.output_tokens))
                report.sent += 1
        finally:
            _INFLIGHT.pop(slot, None)
            fut.set_result(None)

    await asyncio.gather(*(one(t) for t in pending))
    for k, t in zip(keys, tasks):
        cache.observe(stage, spec.alias, k, t.tag)
    cache.flush()
    return report
