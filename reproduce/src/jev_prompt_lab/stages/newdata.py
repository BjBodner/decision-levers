"""Round 8: a LIGHT battery on 14 new production-style datasets (datasets/prod_ext.py), Jev 1.13, dev items only.

Per dataset (n = 400 dev items unless the set is small or the top class is rare, 2 instruction paraphrases, same dev
items and the same bare control for every arm; control = bare option names):

  gk20_P5 / gk20_P100   global-kNN, 20 neighbours (TF-IDF) from a labelled pool of 5 / 100 examples PER CLASS
  rg20_P100             20 RANDOM pool examples under their own labels (relevance control)
  priors                the true class shares in the instruction: 'Approximate share of past cases by option: ...'
                        (same wording as components.instr_text; shares = natural frequencies among the non-dev rows)
  defs                  option definitions as the option descriptions (FOMC, UNFAIR-ToS, MetaTool readable + cryptic)
  AA                    identical request resent (noise floor)
  fpbdial only          gk20_P100 from a clean / mid / noisy-agreement pool, and noisy-vs-clean directly (label-noise dial)

The "bare" accuracy/Brier/macro-F1 is the control side (`*_c` columns) of every row. Extras as in prodtransfer: macro-F1,
Brier, selective accuracy and, for binary tasks, precision / recall / F1 / AP of the minority class.

    python -m jev_prompt_lab.stages.newdata --datasets fomc,unfairtos --dry        # estimate only (mock backend, cache read-only)
    python -m jev_prompt_lab.stages.newdata --datasets all --live                  # PAID: launched by the owner only

--dry never calls the API and never writes the cache. Dataset keys: a dataset id selects ALL its variants (metatool =
readable + cryptic, fpb50 = main + noise dial, massive = de + he + en); a variant key (metatool_c, fpbdial, massive_de)
selects just that one; `all` selects everything.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sqlite3
from dataclasses import replace
from pathlib import Path

from ..backends import make_backend
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import prod_ext
from ..runner import plan
from ..screen import Technique, build_tasks, run_technique, single, summarize
from .prodtransfer import NS, extras, gk_arm
from .prodtransfer import techniques as standard_techniques

OUT = ROOT / "experiments" / "results" / "newdata_r8.csv"
ALIAS = "jev-1.13"
PRIORS_PHRASE = "Approximate share of past cases by option: "


# ------------------------------------------------------------------------------------------ arms

def priors_text(base: str, priors: dict[str, float]) -> str:
    """Same wording and formatting as components.instr_text(..., ('priors',), base)."""
    top = sorted(priors.items(), key=lambda kv: -kv[1])
    return base + " " + PRIORS_PHRASE + ", ".join(f"{o} {100 * v:.0f}%" for o, v in top) + "."


def priors_arm(ns: NS):
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(replace(b, instructions=priors_text(b.instructions, ns.d["priors"])))
    return make


def defs_arm(ns: NS):
    defs = ns.d["definitions"]

    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(replace(b, criteria={o: (defs.get(o) or d) for o, d in b.criteria.items()}))
    return make


def pool_pair_arm(ns_clean: NS, ns_noisy: NS, m: int = 20, P: int = 100):
    """control = kNN from the clean pool, treatment = kNN from the noisy pool (same dev items, same paraphrase)."""
    mc, mt = gk_arm(ns_clean, m, P), gk_arm(ns_noisy, m, P)

    def make(ctx, item, para):
        return mc(ctx, item, para)[1], mt(ctx, item, para)[1]
    return make


def with_pool(ns: NS, pool: dict) -> NS:
    return NS({**ns.d, "pool": pool})


def battery(ns: NS, n_items: int) -> list[Technique]:
    """The light battery for one namespace (plus the dial arms for fpbdial)."""
    n = ns.name
    T = lambda tid, make, h: Technique(f"ND_{n}_{tid}", n, make, h)
    ts = [T("gk20_P5", gk_arm(ns, 20, 5), f"{n}: global kNN 20 from 5/class vs bare"),
          T("gk20_P100", gk_arm(ns, 20, 100), f"{n}: global kNN 20 from 100/class vs bare"),
          T("rg20_P100", gk_arm(ns, 20, 100, random_ctl=True), f"{n}: 20 random pool examples vs bare"),
          T("priors", priors_arm(ns), f"{n}: true class shares in the instruction vs bare")]
    if ns.d.get("definitions"):
        ts.append(T("defs", defs_arm(ns), f"{n}: option definitions vs bare names"))
    if ns.d.get("pools_alt"):
        alt = {lvl: with_pool(ns, p) for lvl, p in ns.d["pools_alt"].items() if lvl != "clean"}
        for lvl, ns_l in alt.items():
            ts.append(T(f"gk20_P100_{lvl}", gk_arm(ns_l, 20, 100), f"{n}: kNN from the {lvl}-agreement pool vs bare"))
        ts.append(T("noisy_vs_clean", pool_pair_arm(ns, alt["noisy"]), f"{n}: noisy-agreement pool vs clean pool (kNN 20 of 100/class)"))
    ts.append(Technique(f"AA_{n}", n, lambda ctx, it, p, ns=ns: (single(ns.base(it, p)), single(ns.base(it, p), rep=1)), f"{n}: A/A floor"))
    for t in ts:
        t.n = n_items
    return ts


# ------------------------------------------------------------------------------------------ dry-run estimator

class ReadOnlyCache:
    """Just enough of Cache for runner.plan(): opens the SQLite file read-only (never creates or writes)."""

    def __init__(self, path):
        self.db = None
        p = Path(path)
        if p.exists():
            try:
                self.db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=30)
                self.db.execute("SELECT 1 FROM responses LIMIT 1")
            except sqlite3.Error:
                self.db = None

    def get(self, key: str):
        if self.db is None:
            return None
        return True if self.db.execute("SELECT 1 FROM responses WHERE key=?", (key,)).fetchone() else None

    def close(self) -> None:
        if self.db is not None:
            self.db.close()


def estimate(ns: NS, techs: list[Technique], spec, cache) -> dict:
    """Unique requests of a set of techniques (identical requests are paid once), cache hits vs new, estimated USD."""
    be = make_backend(spec, mock=True)
    seen, total = {}, 0
    for t in techs:
        tasks, _ = build_tasks(t, {}, ns.items)
        total += len(tasks)
        for k in tasks:
            seen.setdefault(cache_key(spec.model_id, k.request, k.rep), k)
    pending, rep = plan(list(seen.values()), be, cache)
    return {"requests": total, "unique": len(seen), "cached": len(seen) - len(pending), "new": len(pending),
            "usd": rep.est_usd, "tokens": rep.est_tokens}


def resolve(spec_str: str) -> list[str]:
    out: list[str] = []
    for x in [s.strip() for s in spec_str.split(",") if s.strip()]:
        if x == "all":
            ks = [k for v in prod_ext.DATASETS14.values() for k in v]
        elif x in prod_ext.DATASETS14:
            ks = prod_ext.DATASETS14[x]
        elif x in prod_ext.EXT_BUILDERS:
            ks = [x]
        else:
            raise SystemExit(f"unknown dataset '{x}'; choose from all, {', '.join(prod_ext.DATASETS14)}, "
                             f"{', '.join(k for k in prod_ext.EXT_BUILDERS if k not in prod_ext.DATASETS14)}")
        out += [k for k in ks if k not in out]
    return out


def load(keys: list[str], items: int | None) -> list[NS]:
    nss = []
    for k in keys:
        n = prod_ext.default_n(prod_ext.PARENT[k], items)
        d = prod_ext.EXT_BUILDERS[k](n_test=n)
        ns = NS(d)
        nss.append(ns)
        pools = {o: len(v) for o, v in d["pool"].items()}
        print(f"loaded {d['name']}: {len(d['opts'])} options, {len(d['items'])} dev items, pool {min(pools.values())}-{max(pools.values())}/class "
              f"({d['note'][:110]})", flush=True)
        if d.get("harmful"):
            print(f"  !! {d['note'].split(';')[0]}", flush=True)
    return nss


def dry(nss: list[NS], items: int | None) -> dict:
    spec = models()[ALIAS]
    cache = ReadOnlyCache(data_dir() / "cache.sqlite")
    rows = []
    for ns in nss:
        n = len(ns.items)
        light = estimate(ns, battery(ns, n), spec, cache)
        std_t = standard_techniques(ns)
        for t in std_t:
            t.n = n
        std = estimate(ns, std_t, spec, cache)
        rows.append({"key": ns.name, "parent": prod_ext.PARENT[ns.name], "options": len(ns.opts), "items": n,
                     "light": light, "standard": std})
    cache.close()
    hdr = f"{'variant':<12}{'opts':>5}{'items':>6}{'requests':>9}{'unique':>8}{'cached':>7}{'new':>7}{'light $':>9}{'standard $':>11}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in rows:
        L, S = r["light"], r["standard"]
        print(f"{r['key']:<12}{r['options']:>5}{r['items']:>6}{L['requests']:>9}{L['unique']:>8}{L['cached']:>7}{L['new']:>7}"
              f"{L['usd']:>9.3f}{S['usd']:>11.3f}")
    per: dict[str, list[float]] = {}
    for r in rows:
        p = per.setdefault(r["parent"], [0.0, 0.0])
        p[0] += r["light"]["usd"]; p[1] += r["standard"]["usd"]
    print("\nper dataset (variants summed):")
    for k, (a, b) in per.items():
        print(f"  {k:<10} light ${a:7.3f}   standard ${b:7.3f}")
    ta, tb = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    print(f"TOTAL est: light ${ta:.3f}   standard ${tb:.3f}   (new requests {sum(r['light']['new'] for r in rows)}, "
          f"cache hits {sum(r['light']['cached'] for r in rows)}; mock backend, no API call, cache read-only)")
    return {"rows": rows, "per_dataset": per}


# ------------------------------------------------------------------------------------------ live

FIELDS = ["tech", "dataset", "n_options", "n", "acc_c", "acc_t", "d_acc", "macro_f1_c", "macro_f1_t", "prec_c", "prec_t", "rec_c", "rec_t",
          "f1pos_c", "f1pos_t", "ap_c", "ap_t", "brier_c", "brier_t", "sel_acc80_c", "sel_acc80_t", "conf_mean_c", "conf_mean_t",
          "d_logp", "ci90_lo", "ci90_hi", "flip", "aa_flip", "para_signs", "tok_c", "tok_t", "tok_ratio", "promote", "harm",
          "promote_floor", "harm_floor", "cost_usd", "hypothesis"]


async def live(nss: list[NS], cap: float) -> list[dict]:
    cache = Cache(data_dir() / "cache.sqlite")
    sel = [(ns, t) for ns in nss for t in battery(ns, len(ns.items))]
    res = await asyncio.gather(*(run_technique(t, {}, ns.items, cache, alias=ALIAS, cap=cap) for ns, t in sel), return_exceptions=True)
    aa, done = {}, []
    for (ns, t), r in zip(sel, res):
        if isinstance(r, Exception):
            print(f"{t.id:<34} ERROR {type(r).__name__}: {str(r)[:160]}", flush=True)
        elif t.id.startswith("AA_"):
            aa[ns.name] = summarize(t, r[0], None)["flip"]
        else:
            done.append((ns, t, r[0], r[1]))
    out = []
    for ns, t, rows, cost in done:
        s = summarize(t, rows, aa.get(ns.name))
        s.update(extras(rows))
        s.update({"cost_usd": round(cost, 4), "hypothesis": t.hypothesis, "n_options": len(ns.opts), "tok_ratio": s["tok_t"] / max(s["tok_c"], 1)})
        out.append(s)
        flag = "PROMOTE+floor" if s["promote_floor"] else "HARM+floor" if s["harm_floor"] else "-"
        print(f"{t.id:<34} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} mF1 {s['macro_f1_c']:.3f}->{s['macro_f1_t']:.3f} "
              f"dlogp {s['d_logp']:+.3f} [{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] tok {s['tok_c']:.0f}->{s['tok_t']:.0f} {flag}", flush=True)
    cache.flush()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for s in out:
            s = dict(s); s["para_signs"] = json.dumps(s["para_signs"]); w.writerow(s)
    print(f"spent so far ${cache.total_spend():.3f}")
    return out


def live_commands(per: dict[str, list[float]]) -> list[str]:
    cmds = [f"python -m jev_prompt_lab.stages.newdata --datasets {k} --live    # est ${v[0]:.2f}" for k, v in per.items()]
    cmds.append("python -m jev_prompt_lab.stages.newdata --datasets all --live    # all 14 datasets")
    return cmds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", default="all", help="comma list: all | dataset ids | variant keys")
    ap.add_argument("--items", type=int, default=None, help="dev items per dataset (default 400; jigsev 1200, rjudge 250, pubmedqa 300)")
    ap.add_argument("--cap", type=float, default=2.0, help="per-technique USD cap for --live")
    ap.add_argument("--dry", action="store_true", help="estimate cost on the mock backend with the cache read-only (default)")
    ap.add_argument("--live", action="store_true", help="PAID run against the real backend")
    a = ap.parse_args()
    if a.live and a.dry:
        raise SystemExit("choose --dry or --live, not both")
    keys = resolve(a.datasets)
    if a.live:
        load_env()
    nss = load(keys, a.items)
    if a.live:
        asyncio.run(live(nss, a.cap))
        return
    res = dry(nss, a.items)
    print("\nexact --live commands (paid; not run):")
    for c in live_commands(res["per_dataset"]):
        print("  " + c)


if __name__ == "__main__":
    main()
