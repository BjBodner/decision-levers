"""D02/D03 (free, cache only): where do the remaining errors live, and is there option-position bias?"""
from __future__ import annotations

import asyncio
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_prompt_lab import techniques as TQ                                   # noqa: E402
from jev_prompt_lab.cache import Cache                                        # noqa: E402
from jev_prompt_lab.config import data_dir, load_env                          # noqa: E402
from jev_prompt_lab.screen import run_technique, seed_of                      # noqa: E402
from jev_prompt_lab.transforms import permute_options                         # noqa: E402


async def main() -> None:
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    ctx = TQ.build_ctx()
    spend0 = cache.total_spend()
    rows, _, _ = await run_technique(TQ.BY_ID["N02_knn3"], ctx, ctx["b77_20"], cache)
    assert abs(cache.total_spend() - spend0) < 1e-9
    for arm, name in (("c", "fixed k=3 (control)"), ("t", "kNN k=3 (treatment)")):
        pairs = Counter((r["gold"], max(r["p" + arm], key=r["p" + arm].get)) for r in rows
                        if max(r["p" + arm], key=r["p" + arm].get) != r["gold"])
        tot = sum(pairs.values())
        print(f"\n{name}: {tot} error item-paras of {len(rows)}; top confusions:")
        for (g, p), n in pairs.most_common(6):
            print(f"  {n:>3}  {g}  ->  {p}")
        top2 = sum(n for _, n in pairs.most_common(4))
        print(f"  top-4 pairs = {top2/tot:.0%} of all errors")

    # D03: position bias on the BARE control (random orders per item): does the first slot get extra mass?
    bare, _, _ = await run_technique(TQ.BY_ID["P1"], ctx, ctx["b77_20"], cache)
    slot_mass = np.zeros(20); slot_gold = np.zeros(20); slot_pred = np.zeros(20); n = 0
    by_item = {it.id: it for it in ctx["b77_20"]}
    for r in bare:
        if r["para"] != 0:
            continue
        order = list(permute_options(TQ._b77(ctx, by_item[r["item"]], 0), 0).criteria)  # same permutation the run used
        order = list(TQ._b77(ctx, by_item[r["item"]], 0).criteria)
        for pos, name in enumerate(order):
            slot_mass[pos] += r["pc"].get(name, 0.0)
        slot_gold[order.index(r["gold"])] += 1
        slot_pred[order.index(max(r["pc"], key=r["pc"].get))] += 1
        n += 1
    print(f"\nD03 position bias (bare 20-way control, n={n}, uniform = {1/20:.3f}):")
    print("  slot:        " + " ".join(f"{i+1:>5}" for i in range(0, 20, 1)))
    print("  gold share:  " + " ".join(f"{x/n:>5.2f}" for x in slot_gold))
    print("  pred share:  " + " ".join(f"{x/n:>5.2f}" for x in slot_pred))
    print(f"  first-slot pred share {slot_pred[0]/n:.3f} vs gold share {slot_gold[0]/n:.3f}; "
          f"last-slot pred {slot_pred[-1]/n:.3f} vs gold {slot_gold[-1]/n:.3f}")
    cache.flush()


if __name__ == "__main__":
    asyncio.run(main())
