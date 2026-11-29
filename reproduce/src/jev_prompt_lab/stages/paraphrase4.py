"""N61: do the promoted techniques survive 4 instruction paraphrases instead of 2? (Jev 1.13, dev split)

Reuses the earlier screens' techniques unchanged but with paras=4: paraphrases 0-1 are cache hits, 2-3 are new.
Banking77-20 has five authored instruction paraphrases (B77_INSTR); severity gets two new ones (SEV_INSTR4).
Reports, per technique: effect per paraphrase, sign agreement over 4, range, best-of-4 minus mean-of-4 (how much
single-best-paraphrase reporting would inflate the effect), the S1 promotion decision with 2 vs 4 paraphrases, and
Kendall's W of the technique ranking across paraphrases (Banking77-20 techniques).

    python -m jev_prompt_lab.stages.paraphrase4 --dry
    python -m jev_prompt_lab.stages.paraphrase4 --live      # ~ $0.4
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
from dataclasses import replace

import numpy as np

from .. import techniques as TQ
from ..backends import make_backend
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..runner import plan
from ..screen import Technique, _logp, _am, build_tasks, run_technique, single, summarize
from .nullcal import AA_FLOOR

OUT = ROOT / "experiments" / "results" / "paraphrase4_r5.csv"
OUT_SUM = ROOT / "experiments" / "results" / "paraphrase4_r5_summary.csv"
B77_TECHS = ("P1", "P5_k3", "F_knn3", "F_gk20", "F_gk40", "F_rg20", "K3_defs", "P7")
SEV_INSTR4 = TQ.SEV_INSTR + ["What severity level does the reported problem deserve?",
                             "How bad is the problem described by the customer?"]


def _sev4(ctx, item, para):
    return replace(item.request, instructions=SEV_INSTR4[para % 4])


def n10_anchor4(ctx, item, para):
    b = _sev4(ctx, item, para)
    return single(b), single(replace(b, criteria=list(TQ.SEV_ANCHOR)))


def p8_qual4(ctx, item, para):
    b = _sev4(ctx, item, para)
    return single(b), single(replace(b, criteria=list(TQ.SEV_QUAL)))


def techniques() -> list[Technique]:
    out = [replace(TQ.BY_ID[t], paras=4) for t in B77_TECHS]
    out += [Technique("N10_anchor4", "severity", n10_anchor4, "exact anchors, 4 paraphrases", paras=4),
            Technique("P8_qual4", "severity", p8_qual4, "qualitative situations, 4 paraphrases", paras=4)]
    return out


def para_stats(rows: list[dict], paras: int, seed: int = 0) -> list[dict]:
    """Per paraphrase: item-level mean effect with a 90% bootstrap CI (items resampled)."""
    out = []
    ids = sorted({r["item"] for r in rows})
    rng = np.random.default_rng(seed)
    for p in range(paras):
        rs = {r["item"]: r for r in rows if r["para"] == p}
        dl = np.array([_logp(rs[i]["pt"], rs[i]["gold"]) - _logp(rs[i]["pc"], rs[i]["gold"]) for i in ids if i in rs])
        da = np.array([float(_am(rs[i]["pt"]) == rs[i]["gold"]) - float(_am(rs[i]["pc"]) == rs[i]["gold"]) for i in ids if i in rs])
        ac = np.array([float(_am(rs[i]["pc"]) == rs[i]["gold"]) for i in ids if i in rs])
        m = dl[rng.integers(0, len(dl), size=(2000, len(dl)))].mean(axis=1)
        lo, hi = np.quantile(m, [0.05, 0.95])
        out.append({"para": p, "d_logp": float(dl.mean()), "lo": float(lo), "hi": float(hi), "d_acc": float(da.mean()),
                    "acc_control": float(ac.mean())})
    return out


def kendall_w(matrix: np.ndarray) -> float:
    """matrix[rater, subject] = score; Kendall's coefficient of concordance W (no tie correction)."""
    from scipy.stats import rankdata
    m, n = matrix.shape
    ranks = np.vstack([rankdata(r) for r in matrix])
    rsum = ranks.sum(axis=0)
    s = float(((rsum - rsum.mean()) ** 2).sum())
    return 12 * s / (m * m * (n ** 3 - n))


async def main_async(a) -> None:
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    ctx = TQ.build_ctx()
    techs = techniques()
    spec = models()["jev-1.13"]
    if a.dry:
        be = make_backend(spec, mock=True)
        tot = 0.0
        for t in techs:
            tasks, _ = build_tasks(t, ctx, ctx[t.dataset])
            seen = {}
            for k in tasks:
                seen.setdefault(cache_key(spec.model_id, k.request, k.rep), k)
            _, rep = plan(list(seen.values()), be, cache)
            tot += rep.est_usd
            print(f"  {t.id:<14} new calls {rep.total - rep.cached:>5} est ${rep.est_usd:.4f}")
        print(f"TOTAL est ${tot:.3f}")
        return
    results = await asyncio.gather(*(run_technique(t, ctx, ctx[t.dataset], cache, cap=1.0) for t in techs),
                                   return_exceptions=True)
    per_rows, sums = [], []
    mat: dict[str, dict[str, list[float]]] = {}
    for t, r in zip(techs, results):
        if isinstance(r, Exception):
            print(f"{t.id:<14} ERROR {type(r).__name__}: {str(r)[:160]}", flush=True)
            continue
        rows, cost, _ = r
        ps = para_stats(rows, 4)
        for s in ps:
            per_rows.append({"tech": t.id, "dataset": t.dataset, **s})
        aa = AA_FLOOR[t.dataset]
        s4 = summarize(t, rows, aa)
        t2 = replace(t, paras=2)
        s2 = summarize(t2, [x for x in rows if x["para"] < 2], aa)
        dls = [s["d_logp"] for s in ps]
        signs = [int(np.sign(x)) for x in dls]
        sums.append({"tech": t.id, "dataset": t.dataset, "mean_d_logp": float(np.mean(dls)), "min_d_logp": min(dls),
                     "max_d_logp": max(dls), "range": max(dls) - min(dls),
                     "best_minus_mean": (max(dls) if np.mean(dls) >= 0 else min(dls)) - float(np.mean(dls)),
                     "signs": json.dumps(signs), "all_same_sign": len(set(signs)) == 1 and signs[0] != 0,
                     "d_acc_mean": float(np.mean([s["d_acc"] for s in ps])),
                     "ci90_lo_4": s4["ci90_lo"], "ci90_hi_4": s4["ci90_hi"], "promote_2": s2["promote"],
                     "promote_4": s4["promote"], "harm_2": s2["harm"], "harm_4": s4["harm"],
                     "acc_control_by_para": json.dumps([round(s["acc_control"], 3) for s in ps])})
        mat.setdefault(t.dataset, {})[t.id] = dls
        print(f"{t.id:<14} dlogp by para {['%+.3f' % x for x in dls]} signs={signs} mean={np.mean(dls):+.3f} "
              f"promote 2p={int(s2['promote'])} 4p={int(s4['promote'])}", flush=True)
    cache.flush()
    w = {}
    for ds, d in mat.items():
        if len(d) >= 3:
            ids = list(d)
            w[ds] = kendall_w(np.array([[d[i][p] for i in ids] for p in range(4)]))
            print(f"Kendall W (technique ranking across 4 paraphrases) on {ds}: {w[ds]:.3f} over {len(ids)} techniques")
    for s in sums:
        s["kendall_w_dataset"] = w.get(s["dataset"], "")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((OUT, per_rows), (OUT_SUM, sums)):
        with path.open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader(); wr.writerows(rows)
    print(f"spent so far ${cache.total_spend():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if not a.live:
        a.dry = True
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
