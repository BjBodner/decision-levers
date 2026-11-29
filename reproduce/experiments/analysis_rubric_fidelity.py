"""N32: does Jev follow the WRITTEN rubric or its prior? Scores both arms against both rules (cache only, free)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_prompt_lab import techniques as TQ                                   # noqa: E402
from jev_prompt_lab.cache import Cache                                        # noqa: E402
from jev_prompt_lab.config import data_dir, load_env                          # noqa: E402
from jev_prompt_lab.datasets import synthetic                                 # noqa: E402
from jev_prompt_lab.screen import run_technique                               # noqa: E402


async def main() -> None:
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    ctx = TQ.build_ctx()
    spend0 = cache.total_spend()
    t = TQ.BY_ID["N32_misspec"]
    rows, _, _ = await run_technique(t, ctx, ctx["severity"], cache)
    assert abs(cache.total_spend() - spend0) < 1e-9
    meta = {it.id: it.meta for it in ctx["severity"]}
    out = {}
    for arm in ("c", "t"):
        true_hits = alt_hits = n = 0
        disagree_hits = disagree_alt = disagree_n = 0
        for r in rows:
            m = meta[r["item"]]
            true_g = str(synthetic.severity_rule(m["cosmetic"], m["share"], m["workaround"]))
            alt_g = str(synthetic.severity_rule_alt(m["cosmetic"], m["share"], m["workaround"]))
            pred = max(r["p" + arm], key=r["p" + arm].get)
            n += 1; true_hits += pred == true_g; alt_hits += pred == alt_g
            if true_g != alt_g:
                disagree_n += 1; disagree_hits += pred == true_g; disagree_alt += pred == alt_g
        out[arm] = (true_hits / n, alt_hits / n, disagree_n, disagree_hits, disagree_alt)
    for arm, name in (("c", "exact anchors (5%/50%)"), ("t", "misspecified anchors (10%/35%)")):
        a, b, dn, dh, da = out[arm]
        print(f"{name:<34} acc vs TRUE rule {a:.3f} | acc vs WRITTEN(alt) rule {b:.3f} | "
              f"on the {dn} item-paras where the rules disagree: follows true {dh/dn:.2f}, follows written {da/dn:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
