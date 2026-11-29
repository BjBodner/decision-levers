"""Free analysis of round-1 S1 data (cache only; asserts no new API calls). RQ3 + N06 batch calibration.

Run from the project root:  python experiments/analysis_calibration.py [round]
"""
from __future__ import annotations

import asyncio
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_prompt_lab import techniques as TQ                                   # noqa: E402
from jev_prompt_lab.analysis import metrics as M                              # noqa: E402
from jev_prompt_lab.cache import Cache                                        # noqa: E402
from jev_prompt_lab.config import data_dir, load_env                          # noqa: E402
from jev_prompt_lab.screen import run_technique, normalize                    # noqa: E402

OUT = Path(__file__).with_name("results") / "calibration_r1.csv"


def batch_calibrate(ps: list[dict]) -> list[dict]:
    """Batch Calibration (Zhou et al. 2309.17249): divide each option's probability by its mean over the batch."""
    keys = list(ps[0])
    mean = {k: np.mean([p[k] for p in ps]) + 1e-3 for k in keys}
    return [normalize({k: p[k] / mean[k] for k in keys}) for p in ps]


def stats(ps: list[dict], golds: list[str]) -> dict:
    return {"acc": M.accuracy(ps, golds), "brier": M.mean_brier(ps, golds), "ece": M.ece_grid(ps, golds),
            "ece_excess": M.ece_excess(ps, golds, draws=100)}


async def main(techs: list[str]) -> None:
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    ctx = TQ.build_ctx()
    spend0 = cache.total_spend()
    rows_out = []
    for tid in techs:
        t = TQ.BY_ID[tid]
        rows, _, _ = await run_technique(t, ctx, ctx[t.dataset], cache)
        assert abs(cache.total_spend() - spend0) < 1e-9, f"{tid} made API calls; analysis must be free"
        for arm in ("c", "t"):
            ps, gs = [r["p" + arm] for r in rows if r["para"] == 0], [r["gold"] for r in rows if r["para"] == 0]
            for cal in ("raw", "batchcal"):
                p2 = ps if cal == "raw" else batch_calibrate(ps)
                s = stats(p2, gs)
                rows_out.append({"tech": tid, "arm": "control" if arm == "c" else "treatment", "cal": cal, **s})
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader(); w.writerows(rows_out)
    print(f"{'tech':<12}{'arm':<10}{'cal':<9}{'acc':>7}{'brier':>8}{'ECE':>8}{'ECE-null':>10}")
    for r in rows_out:
        print(f"{r['tech']:<12}{r['arm']:<10}{r['cal']:<9}{r['acc']:>7.3f}{r['brier']:>8.3f}{r['ece']:>8.3f}{r['ece_excess']:>10.3f}")
    cache.flush()


def rq3_table(rnd: str = "r1") -> None:
    """RQ3: do accuracy and calibration move together? Sign table from the S1 results CSV."""
    p = Path(__file__).with_name("results") / f"s1_{rnd}.csv"
    rows = [r for r in csv.DictReader(p.open(encoding="utf-8")) if r["d_brier"] not in ("", "None")]
    agree = disagree = 0
    print(f"\nRQ3 (n={len(rows)} techniques): sign(d_acc) vs sign(-d_brier)  [positive = better]")
    for r in rows:
        da, db = float(r["d_acc"]), -float(r["d_brier"])
        if abs(da) < 1e-9 or abs(db) < 1e-9:
            continue
        same = (da > 0) == (db > 0)
        agree += same; disagree += (not same)
        if not same:
            print(f"  DISAGREE {r['tech']:<14} d_acc={da:+.3f}  d_brier_better={db:+.3f}  dlogp={float(r['d_logp']):+.3f}")
    print(f"  agree={agree} disagree={disagree}")


if __name__ == "__main__":
    asyncio.run(main(["P1", "P5_k1", "P5_k3", "P5_k9", "P7", "Z7", "Z9_ids_defs", "N10_anchor"]))
    rq3_table()
