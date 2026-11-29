"""N71: risk-coverage and abstention with out-of-scope inputs (CLINC150 'plus', Jev 1.13, dev split).

Production use of a decision model is thresholds and escalation, not argmax. 300 in-scope dev queries + 150
out-of-scope (oos) queries, 150 options. Four arms over the SAME 450 items (2 instruction paraphrases):
  bare        150 option names                           gk20      global-kNN 20 examples from 100/class
  bare+none   plus a 151st option "none of these"        gk20+none retrieval + the extra option
Measures: AUROC of max-probability separating in-scope from oos; share of oos rejected when 95% of in-scope queries
are kept (threshold on max prob); accuracy of the most confident 80% of in-scope queries; for +none arms also the oos
recall of argmax=="none of these" and the in-scope false-abstain rate.

    python -m jev_prompt_lab.stages.abstain --dry
    python -m jev_prompt_lab.stages.abstain --live
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import random
from dataclasses import replace

import numpy as np

from ..backends import make_backend
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import public
from ..datasets.base import Item
from ..runner import plan
from ..screen import Technique, build_tasks, run_technique, single
from ..types import Request
from .prodtransfer import NS, _crit, gk_arm

OUT = ROOT / "experiments" / "results" / "abstain_r6.csv"
NONE = "none of these"
NONE_DESC = "The request matches none of the other options."


def build(n_in: int = 300, n_oos: int = 150, seed: int = 0) -> dict:
    opts, pool = public.clinc_pool(per_class=100, seed=seed)
    inscope = public.clinc150(n_in, seed, "dev")
    ds = public._load("clinc/clinc_oos", "plus")["train"]
    names = ds.features["intent"].names
    oos_idx = [i for i in range(len(ds)) if names[ds[i]["intent"]] == "oos"]
    random.Random(f"clinc-oos/{seed}").shuffle(oos_idx)
    crit = {o: None for o in opts}
    oos = [Item(f"clinc-oos-{i}", Request(state=ds[i]["text"], qtype="choice", instructions="What does the user want?",
                                          criteria=dict(crit)), "oos", "CC BY 3.0", "CLINC150 (Larson et al.)")
           for i in oos_idx[:n_oos]]
    return {"name": "clinc_oos", "opts": opts, "instr": ["What does the user want?", "Which request type does the user's message match?"],
            "pool": pool, "items": inscope + oos}


def with_none(make):
    def f(ctx, item, para):
        c, t = make(ctx, item, para)
        add = lambda a: type(a)([replace(r, criteria={**r.criteria, NONE: NONE_DESC}) for r in a.reqs], a.combine, a.rep)
        return add(c), add(t)
    return f


def techniques(ns: NS) -> list[Technique]:
    return [Technique("OOS_gk20", "clinc_oos", gk_arm(ns, 20, 100), "bare vs gk20 on in-scope + oos queries"),
            Technique("OOS_none", "clinc_oos", with_none(gk_arm(ns, 20, 100)), "bare+none vs gk20+none")]


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) with ties counted half."""
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def evaluate(rows, arm: str, with_none_opt: bool) -> dict:
    key = "pc" if arm == "c" else "pt"
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["item"], []).append(r)
    ins, oos = [], []
    for it, v in by.items():
        p = {o: float(np.mean([x[key].get(o, 0.0) for x in v])) for o in v[0][key]}
        gold = v[0]["gold"]
        pn = p.pop(NONE, 0.0) if with_none_opt else 0.0
        top = max(p, key=p.get)
        conf = p[top]
        rec = {"conf": conf, "ok": top == gold, "none": pn, "abstain": with_none_opt and pn >= conf}
        (oos if gold == "oos" else ins).append(rec)
    conf_in, conf_oos = np.array([r["conf"] for r in ins]), np.array([r["conf"] for r in oos])
    thr = np.quantile(conf_in, 0.05)                    # keeps 95% of in-scope queries
    order = np.argsort(-conf_in)
    k80 = int(0.8 * len(order))
    out = {"n_in": len(ins), "n_oos": len(oos), "in_scope_acc": float(np.mean([r["ok"] for r in ins])),
           "auroc_maxprob": auroc(conf_in, conf_oos), "oos_rejected_at_95keep": float(np.mean(conf_oos < thr)),
           "sel_acc80": float(np.mean([ins[i]["ok"] for i in order[:k80]]))}
    if with_none_opt:
        out["oos_recall_none"] = float(np.mean([r["abstain"] for r in oos]))
        out["in_scope_false_abstain"] = float(np.mean([r["abstain"] for r in ins]))
        out["auroc_1_minus_pnone"] = auroc(np.array([1 - r["none"] for r in ins]), np.array([1 - r["none"] for r in oos]))
    return out


async def main_async(args):
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    ns = NS(build())
    ts = techniques(ns)
    for t in ts:
        t.n = len(ns.items)
    spec = models()["jev-1.13"]
    if args.dry:
        be = make_backend(spec, mock=True)
        tot = 0.0
        for t in ts:
            tasks, _ = build_tasks(t, {}, ns.items)
            seen = {cache_key(spec.model_id, k.request, k.rep): k for k in tasks}
            _, rep = plan(list(seen.values()), be, cache)
            tot += rep.est_usd
        print(f"{len(ns.items)} items; est ${tot:.3f}")
        return
    res = await asyncio.gather(*(run_technique(t, {}, ns.items, cache, alias="jev-1.13", cap=1.0) for t in ts), return_exceptions=True)
    out = []
    for t, r in zip(ts, res):
        if isinstance(r, Exception):
            print(t.id, "ERROR", r); continue
        rows, cost, _ = r
        for arm, label in (("c", "bare"), ("t", "gk20")):
            m = evaluate(rows, arm, t.id == "OOS_none")
            m.update({"arm": label + ("+none" if t.id == "OOS_none" else ""), "cost_usd": round(cost, 4)})
            out.append(m)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    cache.flush()
    keys = sorted({k for m in out for k in m}, key=lambda k: (k != "arm", k))
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    print(f"spent so far ${cache.total_spend():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if not (a.dry or a.live):
        a.dry = True
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
