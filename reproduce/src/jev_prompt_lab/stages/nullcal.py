"""N59: null calibration of the S1 promotion rule + planted-label power curve (Jev 1.13, dev split).

Question: how often does the plan's S1 promotion rule (90% bootstrap CI on the gold log-prob change excludes 0,
flip rate above the A/A floor, both paraphrases agree in sign) fire on arms that change NOTHING about the meaning of
the request?  And how large a planted harm does it detect?

NULL ARMS (control = the dataset's bare baseline, shared with every earlier screen via the cache):
  * resend   : the identical request sent again (rep=2, rep=3: fresh sampling noise only)
  * ws       : trailing whitespace / trailing newline / lower-cased instruction
  * punct    : final '?' replaced by '.' (or a period added)
  * nonce    : a meaningless reference tag appended to the instruction
  * neutral  : a content-free lead-in sentence
  * paraswap : another existing paraphrase of the same instruction
  * order    : a different random option order (choice questions only)
PLANTED ARMS: k=3 fixed examples per option (control, correct) vs the same examples with a fraction of the 60
(option, slot) pairs replaced by an example of a different option (2/5/10/20% wrong labels, 2 corruption seeds each).

    python -m jev_prompt_lab.stages.nullcal --dry
    python -m jev_prompt_lab.stages.nullcal --live          # ~ $0.4
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import techniques as TQ
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..runner import plan
from ..backends import make_backend
from ..screen import Technique, build_tasks, run_technique, seed_of, single, summarize
from ..transforms import embed_examples, permute_options

OUT = ROOT / "experiments" / "results" / "nullcal_r5.csv"
AA_FLOOR = {"b77_20": 0.0117, "severity": 0.0067, "boolq": 0.0067, "tickets": 0.025}   # s1_r1 AA_* rows (flip rate)
LEVELS = (0.02, 0.05, 0.10, 0.20)
SEEDS = (1, 2)


# ----------------------------------------------------------------------------------------------- null arms

def _edit_instr(base_fn, f):
    def make(ctx, item, para):
        b = base_fn(ctx, item, para)
        return single(b), single(replace(b, instructions=f(b.instructions, item, para)))
    return make


def _resend(base_fn, rep):
    def make(ctx, item, para):
        b = base_fn(ctx, item, para)
        return single(b), single(b, rep=rep)
    return make


def _order(ctx, item, para):
    b = TQ._b77(ctx, item, para)
    return single(b), single(permute_options(replace(item.request, instructions=b.instructions),
                                             seed_of(item.id + "/null-order")))


def _paraswap(base_fn, instrs, shift):
    def make(ctx, item, para):
        b = base_fn(ctx, item, para)
        return single(b), single(replace(b, instructions=instrs[(para + shift) % len(instrs)]))
    return make


def _swap_bq(ctx, item, para):
    """BoolQ: the 'other' paraphrase template (question as-is vs 'Based on the passage: ...')."""
    q = item.request.instructions
    b = TQ._bq(ctx, item, para)
    return single(b), single(replace(b, instructions=TQ.BOOLQ_PARA[(para + 1) % 2].format(q=q)))


def _swap2(base_fn, instrs):
    def make(ctx, item, para):
        b = base_fn(ctx, item, para)
        return single(b), single(replace(b, instructions=instrs[(para + 1) % 2]))
    return make


WS = lambda s, i, p: s + "  "
NL = lambda s, i, p: s + "\n"
LOW = lambda s, i, p: s[:1].lower() + s[1:]
PUNCT = lambda s, i, p: (s[:-1] + "." if s.endswith("?") else s + ".")
NONCE = lambda s, i, p: f"{s} (ref {1000 + seed_of(i.id) % 9000})"
NEUTRAL = lambda s, i, p: f"Read the information below. {s}"


def null_arms() -> list[Technique]:
    T = Technique
    out: list[Technique] = []
    b77 = ("b77_20", TQ._b77)
    sev = ("severity", TQ._sev)
    bq = ("boolq", TQ._bq)
    tk = ("tickets", TQ._tk)
    for ds, base in (b77, sev, bq, tk):
        out.append(T(f"NUL_{ds}_ws", ds, _edit_instr(base, WS), "null: trailing whitespace"))
        out.append(T(f"NUL_{ds}_nonce", ds, _edit_instr(base, NONCE), "null: meaningless ref tag"))
        out.append(T(f"NUL_{ds}_neutral", ds, _edit_instr(base, NEUTRAL), "null: content-free lead-in"))
        out.append(T(f"NUL_{ds}_resend2", ds, _resend(base, 2), "null: identical resend (rep 2)"))
    # extra b77 arms (the dataset with headroom and the most arms in the screens)
    out += [
        T("NUL_b77_20_resend3", "b77_20", _resend(TQ._b77, 3), "null: identical resend (rep 3)"),
        T("NUL_b77_20_nl", "b77_20", _edit_instr(TQ._b77, NL), "null: trailing newline"),
        T("NUL_b77_20_lower", "b77_20", _edit_instr(TQ._b77, LOW), "null: lower-cased instruction"),
        T("NUL_b77_20_punct", "b77_20", _edit_instr(TQ._b77, PUNCT), "null: final punctuation"),
        T("NUL_b77_20_order", "b77_20", _order, "null: different random option order"),
        T("NUL_b77_20_para2", "b77_20", _paraswap(TQ._b77, TQ.B77_INSTR, 2), "null: another paraphrase (+2)"),
        T("NUL_b77_20_para3", "b77_20", _paraswap(TQ._b77, TQ.B77_INSTR, 3), "null: another paraphrase (+3)"),
        T("NUL_boolq_swap", "boolq", _swap_bq, "null: other template"),
        T("NUL_tickets_swap", "tickets", _swap2(TQ._tk, TQ.TICKET_INSTR), "null: other paraphrase"),
        T("NUL_severity_swap", "severity", _swap2(TQ._sev, TQ.SEV_INSTR), "null: other paraphrase"),
    ]
    return out


# ----------------------------------------------------------------------------------------------- planted arms

def corrupt_examples(ctx, frac: float, seed: int) -> dict[str, list[str]]:
    """k=3 examples per option with round(frac * 60) (option, slot) pairs replaced by an example of another option."""
    names = ctx["intents"]
    base = {c: list(ctx["examples"][c][:3]) for c in names}
    slots = [(c, s) for c in names for s in range(3)]
    rng = random.Random(seed_of(f"plant{frac}/{seed}"))
    rng.shuffle(slots)
    n_bad = round(frac * len(slots))
    out = {c: list(v) for c, v in base.items()}
    for c, s in slots[:n_bad]:
        donor = rng.choice([d for d in names if d != c])
        out[c][s] = ctx["examples"][donor][3 + rng.randrange(0, 6)]       # an example NOT already shown anywhere
    return out


def planted(frac: float, seed: int):
    def make(ctx, item, para):
        b = TQ._b77(ctx, item, para)
        ctl = embed_examples(b, ctx["examples"], 3, "descriptions")
        trt = embed_examples(b, corrupt_examples(ctx, frac, seed), 3, "descriptions")
        return single(ctl), single(trt)
    return make


def planted_arms() -> list[Technique]:
    return [Technique(f"PLT_{int(f * 100):02d}_s{s}", "b77_20", planted(f, s),
                      f"planted: {round(f * 60)} of 60 example labels wrong (seed {s})")
            for f in LEVELS for s in SEEDS]


# ----------------------------------------------------------------------------------------------- analysis

def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy import stats
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def verdict(s: dict) -> dict:
    """Return the three nested decisions for one arm summary (two-sided where noted)."""
    agree = len(set(s["para_signs"])) == 1 and s["para_signs"][0] != 0
    ci_sig = (s["ci90_lo"] > 0) or (s["ci90_hi"] < 0)
    flip_ok = s["aa_flip"] is None or s["flip"] > s["aa_flip"]
    return {"ci_excludes_0": bool(ci_sig), "ci_and_flip": bool(ci_sig and flip_ok),
            "detect_two_sided": bool(ci_sig and flip_ok and agree),
            "promote": bool(s["promote"]), "harm": bool(s["harm"])}


def summarize_null(rows: list[dict]) -> list[dict]:
    """False-positive rates over the null arms. The three '*_swap' arms are EXCLUDED: with two paraphrases the
    treatment of paraphrase 0 is the control of paraphrase 1 and vice versa, so the item-level effect is exactly 0
    by construction (a design flaw found after the run; they say nothing about the rule)."""
    out = []
    for ds in ("b77_20", "severity", "boolq", "tickets", "ALL"):
        sel = [r for r in rows if r["kind"] == "null" and not str(r["tech"]).endswith("_swap")
               and (ds == "ALL" or r["dataset"] == ds)]
        n = len(sel)
        if not n:
            continue
        for key in ("ci_excludes_0", "ci_and_flip", "detect_two_sided", "promote"):
            k = sum(1 for r in sel if r[key])
            lo, hi = clopper_pearson(k, n)
            out.append({"dataset": ds, "rule": key, "k": k, "n_arms": n, "rate": k / n, "cp95_lo": lo, "cp95_hi": hi})
    return out


async def main_async(args) -> list[dict]:
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    ctx = TQ.build_ctx()
    nulls, plants = null_arms(), planted_arms()
    aas = [TQ.BY_ID[t] for t in ("AA_b77_20", "AA_severity", "AA_boolq", "AA_tickets")]
    sel = nulls + plants
    spec = models()["jev-1.13"]
    if args.dry:
        be = make_backend(spec, mock=True)
        tot = 0.0
        for t in sel:
            tasks, _ = build_tasks(t, ctx, ctx[t.dataset])
            seen = {}
            for k in tasks:
                seen.setdefault(cache_key(spec.model_id, k.request, k.rep), k)
            _, rep = plan(list(seen.values()), be, cache)
            tot += rep.est_usd
        print(f"{len(nulls)} null arms + {len(plants)} planted arms; TOTAL est ${tot:.3f}")
        return []
    results = await asyncio.gather(
        *(run_technique(t, ctx, ctx[t.dataset], cache, alias="jev-1.13", cap=1.0) for t in sel + aas),
        return_exceptions=True)
    summaries: list[dict] = []
    for t, r in zip(sel + aas, results):
        if isinstance(r, Exception):
            print(f"{t.id:<24} ERROR {type(r).__name__}: {str(r)[:160]}", flush=True)
            continue
        rows, cost, _ = r
        s = summarize(t, rows, AA_FLOOR[t.dataset])
        s.update(verdict(s))
        s["kind"] = "planted" if t.id.startswith("PLT_") else ("aa" if t.id.startswith("AA_") else "null")
        s["cost_usd"] = round(cost, 4)
        s["hypothesis"] = t.hypothesis
        summaries.append(s)
    cache.flush()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "tech", "dataset", "n", "acc_c", "acc_t", "d_acc", "d_logp", "ci90_lo", "ci90_hi", "d_brier",
              "flip", "aa_flip", "para_signs", "ci_excludes_0", "ci_and_flip", "detect_two_sided", "promote", "harm",
              "cost_usd", "hypothesis"]
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in summaries:
            s = dict(s); s["para_signs"] = json.dumps(s["para_signs"]); w.writerow(s)
    for s in summaries:
        if s["kind"] == "aa":
            continue
        print(f"{s['kind']:<8}{s['tech']:<24} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} dlogp={s['d_logp']:+.4f} "
              f"[{s['ci90_lo']:+.4f},{s['ci90_hi']:+.4f}] flip={s['flip']:.3f} signs={s['para_signs']} "
              f"ci={int(s['ci_excludes_0'])} ci+flip={int(s['ci_and_flip'])} detect={int(s['detect_two_sided'])} "
              f"promote={int(s['promote'])}", flush=True)
    print("\nFALSE-POSITIVE RATES ON NULL ARMS")
    sm = summarize_null([s for s in summaries])
    for r in sm:
        print(f"  {r['dataset']:<9}{r['rule']:<18}{r['k']:>3}/{r['n_arms']:<3} = {r['rate']:.3f}  CP95 [{r['cp95_lo']:.3f}, {r['cp95_hi']:.3f}]")
    with OUT.with_name("nullcal_r5_rates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sm[0]))
        w.writeheader(); w.writerows(sm)
    print(f"spent so far ${cache.total_spend():.3f}")
    return summaries


def recompute() -> None:
    """Re-derive the false-positive rates from the saved per-arm CSV (no API calls)."""
    rows = list(csv.DictReader(OUT.open(encoding="utf-8")))
    for r in rows:
        for k in ("ci_excludes_0", "ci_and_flip", "detect_two_sided", "promote"):
            r[k] = r[k] == "True"
    sm = summarize_null(rows)
    for r in sm:
        print(f"  {r['dataset']:<9}{r['rule']:<18}{r['k']:>3}/{r['n_arms']:<3} = {r['rate']:.3f}  CP95 [{r['cp95_lo']:.3f}, {r['cp95_hi']:.3f}]")
    with OUT.with_name("nullcal_r5_rates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sm[0]))
        w.writeheader(); w.writerows(sm)
    nulls = [r for r in rows if r["kind"] == "null" and not r["tech"].endswith("_swap")]
    mx = max(abs(float(r["d_logp"])) for r in nulls)
    print(f"largest |d_logp| among {len(nulls)} informative null arms: {mx:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    if a.recompute:
        return recompute()
    if not (a.dry or a.live):
        a.dry = True
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
