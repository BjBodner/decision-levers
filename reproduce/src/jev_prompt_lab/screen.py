"""S1 screening engine. A technique yields, per (item, paraphrase), a control Arm and a treatment Arm.

An Arm is one or more requests plus a `combine` that turns their probability dicts into ONE dict keyed by the
ORIGINAL option names (so renames, ensembles, decompositions and post-hoc corrections all compare like-for-like).
Plan promotion rule (S1): 90% bootstrap CI on the change in gold log-probability excludes 0, flip rate exceeds the
A/A floor, and both paraphrases agree in sign.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .backends import make_backend
from .budget import BudgetGuard
from .cache import Cache, cache_key
from .config import models
from .runner import Task, run_tasks
from .stages.s0_smoke import req_hash
from .types import Request

Combine = Callable[[list[dict]], dict]
STAGE = "S1"
EFFECT_FLOOR = 0.04    # minimum |mean change in gold log-prob| for a practically meaningful effect (user decision 2026-11-08;
                       # 0.03 gave 2/30 false promotions on held-out nulls, 0.04 gave 0/30)
EQUIV_MARGIN = 0.03    # equivalence margin used by the TOST-style phrasing tests (stricter than the floor, as run)
LOGP_FLOOR = 0.005    # half a grid step: Jev returns exact 0.00 often


@dataclass
class Arm:
    reqs: list[Request]
    combine: Combine = lambda ps: ps[0]
    rep: int = 0                       # rep=1 re-sends the identical request (A/A)


@dataclass
class Technique:
    id: str
    dataset: str
    make: Callable                      # (ctx, item, para) -> (control Arm, treatment Arm)
    hypothesis: str = ""
    paras: int = 2
    acc_only: bool = False              # treatment emits hard decisions (Brier/logp meaningless)
    n: int = 300


def single(req: Request, rep: int = 0) -> Arm:
    return Arm([req], lambda ps: ps[0], rep)


def avg_arm(reqs: list[Request], maps: list[dict] | None = None) -> Arm:
    """Average probability vectors; `maps[i]` maps request-i option names back to original names."""
    def comb(ps: list[dict]) -> dict:
        out: dict[str, float] = {}
        for i, p in enumerate(ps):
            m = maps[i] if maps else None
            for k, v in p.items():
                out[m[k] if m else k] = out.get(m[k] if m else k, 0.0) + v / len(ps)
        return out
    return Arm(reqs, comb)


def rename_arm(req: Request, new_to_orig: dict) -> Arm:
    return Arm([req], lambda ps: {new_to_orig[k]: v for k, v in ps[0].items()})


def normalize(p: dict) -> dict:
    z = sum(p.values()) or 1.0
    return {k: v / z for k, v in p.items()}


def seed_of(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- running

def build_tasks(tech: Technique, ctx: dict, items: list) -> tuple[list[Task], list[dict]]:
    tasks, plan_rows = [], []
    for it in items[: tech.n]:
        for para in range(tech.paras):
            ca, ta = tech.make(ctx, it, para)
            row = {"item": it.id, "para": para, "gold": it.gold, "c": ca, "t": ta}
            plan_rows.append(row)
            for arm_name, arm in (("c", ca), ("t", ta)):
                for j, rq in enumerate(arm.reqs):
                    tasks.append(Task(rq, {"tech": tech.id, "arm": arm_name, "k": j, "item_id": it.id, "para": para,
                                           "gold": it.gold, "rep": arm.rep, "req": req_hash(rq)}, rep=arm.rep))
    return tasks, plan_rows


async def run_technique(tech: Technique, ctx: dict, items: list, cache: Cache, alias: str = "jev-1.13",
                        mock: bool = False, cap: float = 1.0, concurrency: int = 24):
    spec = models()[alias]
    be = make_backend(spec, mock=mock)
    tasks, rows = build_tasks(tech, ctx, items)
    before = cache.total_spend()
    try:
        rep = await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=concurrency, cell_cap_usd=cap)
    finally:
        await be.aclose()
    for r in rows:
        for name in ("c", "t"):
            arm: Arm = r[name]
            recs = [cache.get(cache_key(spec.model_id, rq, arm.rep)) for rq in arm.reqs]
            r["p" + name] = arm.combine([x.probs for x in recs])
            r["tok" + name] = sum(x.input_tokens for x in recs)       # billed input tokens for this arm
    return rows, cache.total_spend() - before, rep


# ----------------------------------------------------------------------------- analysis

def _logp(p: dict, g: str) -> float:
    return math.log(max(p.get(g, 0.0), LOGP_FLOOR))


def _brier(p: dict, g: str) -> float:
    return sum((v - (1.0 if k == g else 0.0)) ** 2 for k, v in p.items())


def _am(p: dict) -> str:
    return max(p, key=p.get)


def summarize(tech: Technique, rows: list[dict], aa_flip: float | None, seed: int = 0) -> dict:
    by_item: dict[str, list[dict]] = {}
    for r in rows:
        d = {"dl": _logp(r["pt"], r["gold"]) - _logp(r["pc"], r["gold"]),
             "dacc": float(_am(r["pt"]) == r["gold"]) - float(_am(r["pc"]) == r["gold"]),
             "dbr": _brier(r["pt"], r["gold"]) - _brier(r["pc"], r["gold"]),
             "dp": r["pt"].get(r["gold"], 0.0) - r["pc"].get(r["gold"], 0.0),
             "flip": float(_am(r["pt"]) != _am(r["pc"])),
             "accc": float(_am(r["pc"]) == r["gold"]), "acct": float(_am(r["pt"]) == r["gold"]),
             "para": r["para"]}
        by_item.setdefault(r["item"], []).append(d)
    items = [{k: float(np.mean([d[k] for d in v])) for k in ("dl", "dacc", "dbr", "dp", "flip", "accc", "acct")}
             for v in by_item.values()]
    dl = np.array([i["dl"] for i in items])
    rng = np.random.default_rng(seed)
    means = dl[rng.integers(0, len(dl), size=(4000, len(dl)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    para_signs = []
    for p in range(tech.paras):
        v = [d["dl"] for ds in by_item.values() for d in ds if d["para"] == p]
        para_signs.append(float(np.sign(np.mean(v))) if v else 0.0)
    flip = float(np.mean([i["flip"] for i in items]))
    sig = (lo > 0) or (hi < 0)
    agree = len(set(para_signs)) == 1 and para_signs[0] != 0
    # accuracy-only techniques: promote on an exact McNemar-style sign test over items
    if tech.acc_only:
        from scipy import stats
        b = int(sum(1 for i in items if i["dacc"] > 0)); c = int(sum(1 for i in items if i["dacc"] < 0))
        p_acc = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        sig = p_acc < 0.10
        agree = True
    return {"tech": tech.id, "dataset": tech.dataset, "n": len(items),
            "acc_c": float(np.mean([i["accc"] for i in items])), "acc_t": float(np.mean([i["acct"] for i in items])),
            "d_acc": float(np.mean([i["dacc"] for i in items])),
            "d_logp": float(dl.mean()), "ci90_lo": float(lo), "ci90_hi": float(hi),
            "d_p_gold": float(np.mean([i["dp"] for i in items])),
            "d_brier": None if tech.acc_only else float(np.mean([i["dbr"] for i in items])),
            "flip": flip, "aa_flip": aa_flip, "para_signs": para_signs,
            "tok_c": float(np.mean([r["tokc"] for r in rows])), "tok_t": float(np.mean([r["tokt"] for r in rows])),
            "promote": bool(sig and agree and (aa_flip is None or flip > aa_flip) and (dl.mean() > 0 or tech.acc_only
                                                                                       and np.mean([i['dacc'] for i in items]) > 0)),
            "harm": bool(sig and agree and dl.mean() < 0),
            # Practical-effect floor (user decision 2026-11-08, from the N59 null calibration): the original three
            # conditions plus |d_logp| >= EFFECT_FLOOR. Kept as separate keys so earlier screens stay reproducible.
            "promote_floor": bool(sig and agree and (aa_flip is None or flip > aa_flip) and dl.mean() >= EFFECT_FLOOR),
            "harm_floor": bool(sig and agree and dl.mean() <= -EFFECT_FLOOR)}
