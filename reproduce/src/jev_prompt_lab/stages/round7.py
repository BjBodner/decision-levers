"""N78 + N82 (reviewer R1): held-out null recalibration of the FROZEN promotion rule (with the 0.04 floor), and
equivalence (TOST-style) tests for the phrasing tricks on tasks with headroom. Jev 1.13, dev split.

N78  no-op arms on datasets and controls NOT used to set the floor (tweetfin, ledgar, cfpb; control = bare names):
     whitespace, newline, lower-cased instruction, final punctuation, meaningless reference tag, content-free
     lead-in, second authored paraphrase, different option order, identical resend (fresh sampling), and
     LENGTH-MATCHED random-word padding appended to the instruction (the null the first calibration lacked).
     The rule is frozen before the run: 90% interval excludes 0 AND flip > A/A flip AND signs agree AND |d_logp| >= 0.03.
N82  persona, emphasis, politeness and statement-form instruction prefixes on the same datasets. A phrasing trick is
     called EQUIVALENT to bare if the whole 90% interval lies inside +-0.03 (a two one-sided test at 5%).

    python -m jev_prompt_lab.stages.round7 --dry
    python -m jev_prompt_lab.stages.round7 --live
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
from dataclasses import replace

from ..backends import make_backend
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import prod
from ..runner import plan
from ..screen import EQUIV_MARGIN, Technique, build_tasks, run_technique, seed_of, single, summarize
from ..transforms import permute_options
from .nullcal import clopper_pearson
from .prodtransfer import NS

OUT = ROOT / "experiments" / "results" / "round7.csv"
DATASETS = ("tweetfin", "ledgar", "cfpb")
WORDS = ("lantern walnut glacier trombone harbor cactus violet anchor pebble saddle meadow turbine mosaic pudding "
         "compass orchard velvet ladder harvest thimble cobweb marble parsley whistle quartz bonnet tundra ribbon").split()


def _edit(ns: NS, f):
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(replace(b, instructions=f(b.instructions, item, para)))
    return make


def _resend(ns: NS, rep):
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(b, rep=rep)
    return make


def _order(ns: NS):
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(permute_options(replace(item.request, instructions=b.instructions), seed_of("alt" + item.id)))
    return make


def _para(ns: NS):
    def make(ctx, item, para):
        b = ns.base(item, para)
        return single(b), single(ns.base(item, 1 - para))
    return make


def _pad(ns: NS, n_words: int):
    def f(instr, item, para):
        rng = random.Random(seed_of("pad" + item.id))
        return instr + " " + " ".join(rng.choice(WORDS) for _ in range(n_words))
    return _edit(ns, f)


def null_arms(ns: NS) -> list[Technique]:
    n = ns.name
    T = lambda s, make, h: Technique(f"R7N_{n}_{s}", n, make, f"null: {h}")
    return [
        T("ws", _edit(ns, lambda i, it, p: i + "  "), "trailing spaces"),
        T("nl", _edit(ns, lambda i, it, p: i + "\n"), "trailing newline"),
        T("lower", _edit(ns, lambda i, it, p: i.lower()), "lower-cased instruction"),
        T("punct", _edit(ns, lambda i, it, p: i.rstrip("?") + "."), "final punctuation"),
        T("nonce", _edit(ns, lambda i, it, p: i + f" [ref {seed_of('ref' + it.id) % 9000 + 1000}]"), "meaningless reference tag"),
        T("lead", _edit(ns, lambda i, it, p: "Please look at the following. " + i), "content-free lead-in"),
        T("para", _para(ns), "second authored paraphrase"),
        T("order", _order(ns), "different option order"),
        T("resend2", _resend(ns, 2), "identical resend"),
        T("pad25", _pad(ns, 25), "length-matched random words (25) appended"),
        T("pad60", _pad(ns, 60), "length-matched random words (60) appended"),
    ]


PHRASING = {
    "persona": lambda i: "You are a senior expert analyst with twenty years of experience. " + i,
    "caps": lambda i: "IMPORTANT: THINK CAREFULLY AND ANSWER CORRECTLY. " + i,
    "polite": lambda i: "Please, if you would be so kind, help me with this question. Thank you. " + i,
    "statement": lambda i: "Choose the option that best describes the situation: " + i.rstrip("?").lower(),
}


def phrasing_arms(ns: NS) -> list[Technique]:
    return [Technique(f"R7E_{ns.name}_{k}", ns.name, _edit(ns, lambda i, it, p, f=f: f(i)), f"phrasing: {k}")
            for k, f in PHRASING.items()]


def aa(ns: NS) -> Technique:
    return Technique(f"AA_{ns.name}", ns.name, lambda ctx, it, p: (single(ns.base(it, p)), single(ns.base(it, p), rep=1)), "A/A")


async def main_async(args):
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    nss = [NS(prod.BUILDERS[d](n_test=400)) for d in DATASETS]
    sel = [(ns, t) for ns in nss for t in null_arms(ns) + phrasing_arms(ns) + [aa(ns)]]
    for _, t in sel:
        t.n = 400
    spec = models()["jev-1.13"]
    if args.dry:
        be = make_backend(spec, mock=True)
        tot = 0.0
        for ns, t in sel:
            tasks, _ = build_tasks(t, {}, ns.items)
            seen = {cache_key(spec.model_id, k.request, k.rep): k for k in tasks}
            _, rep = plan(list(seen.values()), be, cache)
            tot += rep.est_usd
        print(f"{len(sel)} arms; est ${tot:.3f}")
        return
    res = await asyncio.gather(*(run_technique(t, {}, ns.items, cache, alias="jev-1.13", cap=1.0) for ns, t in sel),
                               return_exceptions=True)
    aaf, out = {}, []
    for (ns, t), r in zip(sel, res):
        if isinstance(r, Exception):
            print(t.id, "ERROR", type(r).__name__, str(r)[:150]); continue
        rows, cost, _ = r
        if t.id.startswith("AA_"):
            aaf[ns.name] = summarize(t, rows, None)["flip"]
    for (ns, t), r in zip(sel, res):
        if isinstance(r, Exception) or t.id.startswith("AA_"):
            continue
        rows, cost, _ = r
        s = summarize(t, rows, aaf.get(ns.name))
        s["kind"] = "null" if t.id.startswith("R7N_") else "phrasing"
        s["equivalent"] = bool(-EQUIV_MARGIN < s["ci90_lo"] and s["ci90_hi"] < EQUIV_MARGIN)
        out.append(s)
        tag = ("PROMOTE+floor" if s["promote_floor"] else "HARM+floor" if s["harm_floor"] else
               "equivalent" if s["equivalent"] else "inconclusive")
        print(f"{t.id:<26} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} dlogp {s['d_logp']:+.4f} [{s['ci90_lo']:+.4f},{s['ci90_hi']:+.4f}] "
              f"flip {s['flip']:.3f} {tag}", flush=True)
    cache.flush()
    nl = [s for s in out if s["kind"] == "null"]
    k_old = sum(s["promote"] or s["harm"] for s in nl)
    k_fl = sum(s["promote_floor"] or s["harm_floor"] for s in nl)
    lo, hi = clopper_pearson(k_fl, len(nl))
    print(f"\nHELD-OUT NULLS: {len(nl)} arms; original rule (either direction) {k_old}; with 0.04 floor {k_fl} "
          f"= {k_fl / len(nl):.3f} CP95 [{lo:.3f},{hi:.3f}]; largest |d_logp| {max(abs(s['d_logp']) for s in nl):.4f}")
    ph = [s for s in out if s["kind"] == "phrasing"]
    print(f"PHRASING: {len(ph)} arms; equivalent within +-{EQUIV_MARGIN}: {sum(s['equivalent'] for s in ph)}; "
          f"significant+floor: {sum(s['promote_floor'] or s['harm_floor'] for s in ph)}")
    fields = ["kind", "tech", "dataset", "n", "acc_c", "acc_t", "d_acc", "d_logp", "ci90_lo", "ci90_hi", "flip", "aa_flip",
              "para_signs", "promote", "harm", "promote_floor", "harm_floor", "equivalent", "hypothesis"]
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in out:
            s = dict(s); s["para_signs"] = json.dumps(s["para_signs"]); w.writerow(s)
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
