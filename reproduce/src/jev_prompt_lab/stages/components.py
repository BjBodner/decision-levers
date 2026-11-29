"""N88: request-component ablations for a decision model (Jev 1.13, dev split).

Which parts of a request carry the signal? Three families on three datasets (Banking77-20, financial-news tweets,
CFPB complaints), n=400 dev items x 2 paraphrases, option descriptions authored BLIND to any item
(registry/datasets/option_components.json, four sub-fields per option):

  what      one-line definition                 when      when to select it (and how it differs from its neighbour)
  cues      typical characteristics / signals    not_for   what does NOT belong here (names the confusable neighbour)

A. OPTION DESCRIPTION SUB-FIELDS   control = bare option names
   add-one: what | when | cues | not_for ;  all four as one string ;  all four as an object (vendor-recommended form)
   leave-one-out (control = all four as a string): minus what | minus when | minus cues | minus not_for
B. INSTRUCTION-SIDE COMPONENTS     control = bare option names (instruction = the plain question)
   add-one: role (generic persona) | domain (what the text is) | rules (tie-break) | format (answer exactly one) |
            priors (past share of each option)
   all five ;  leave-one-out (control = all five)
C. PLACEMENT of the same all-four description text: criteria (control) vs instruction vs state.

    python -m jev_prompt_lab.stages.components --dry
    python -m jev_prompt_lab.stages.components --live
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
from dataclasses import replace

from ..backends import make_backend
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import prod
from ..runner import plan
from ..screen import EQUIV_MARGIN, Technique, build_tasks, run_technique, single, summarize
from .prodtransfer import NS, extras

OUT = ROOT / "experiments" / "results" / "components_r8.csv"
COMP = ROOT / "registry" / "datasets" / "option_components.json"
DATASETS = ("b77_20", "tweetfin", "cfpb")
SALT = {"b77_20": "b77reg", "tweetfin": "tweetfin", "cfpb": "cfpb"}
FIELDS = ("what", "when", "cues", "not_for")
PREFIX = {"what": "", "when": "Select when: ", "cues": "Typical cues: ", "not_for": "Not for: "}
DOMAIN = {"b77_20": "The text is a message from a customer to a banking app's support chat.",
          "tweetfin": "The text is a tweet from a financial news feed.",
          "cfpb": "The text is a consumer's complaint narrative submitted to the US Consumer Financial Protection Bureau."}
ROLE = "You are an expert classifier."
RULES = "Choose the single best option. If several apply, choose the one that describes the main subject of the text."
FORMAT = "Answer with exactly one of the listed options."
INSTR_COMPONENTS = ("role", "domain", "rules", "format", "priors")


def desc_string(comp: dict, fields) -> str:
    return " ".join(f"{PREFIX[f]}{comp[f].rstrip('.')}." for f in fields if comp.get(f))


def desc_arm(ns: NS, comps: dict, fields, as_object=False):
    def criteria(b):
        if as_object:
            return {o: {f: comps[o][f] for f in fields} for o in b.criteria}
        return {o: desc_string(comps[o], fields) for o in b.criteria}
    return criteria


def instr_text(ns: NS, which, base: str) -> str:
    pri = prod.PRIORS.get(SALT[ns.name], {})
    parts = []
    if "role" in which: parts.append(ROLE)
    if "domain" in which: parts.append(DOMAIN[ns.name])
    parts.append(base)
    if "rules" in which: parts.append(RULES)
    if "format" in which: parts.append(FORMAT)
    if "priors" in which and pri:
        top = sorted(pri.items(), key=lambda kv: -kv[1])
        parts.append("Approximate share of past cases by option: " + ", ".join(f"{o} {100 * v:.0f}%" for o, v in top) + ".")
    return " ".join(parts)


def techniques(ns: NS, comps: dict) -> list[Technique]:
    n = ns.name
    T = lambda tid, make, h: Technique(f"R8_{n}_{tid}", n, make, h)
    ts = []

    def with_desc(fields, obj=False):
        c = desc_arm(ns, comps, fields, obj)
        return lambda b: replace(b, criteria=c(b))

    def vs_bare(treat):
        def make(ctx, item, para):
            b = ns.base(item, para)
            return single(b), single(treat(b, item))
        return make

    def vs_other(ctrl, treat):
        def make(ctx, item, para):
            b = ns.base(item, para)
            return single(ctrl(b, item)), single(treat(b, item))
        return make

    desc = lambda fields, obj=False: (lambda b, it, f=with_desc(fields, obj): f(b))
    # A. option description sub-fields
    for f in FIELDS:
        ts.append(T(f"A_add_{f}", vs_bare(desc((f,))), f"description sub-field only: {f}"))
    ts.append(T("A_all_str", vs_bare(desc(FIELDS)), "all four sub-fields as one string"))
    ts.append(T("A_all_obj", vs_bare(desc(FIELDS, True)), "all four sub-fields as an object"))
    for f in FIELDS:
        rest = tuple(x for x in FIELDS if x != f)
        ts.append(T(f"A_loo_{f}", vs_other(desc(FIELDS), desc(rest)), f"leave-one-out vs all four: minus {f}"))
    # B. instruction-side components
    ins = lambda which: (lambda b, it: replace(b, instructions=instr_text(ns, which, b.instructions)))
    for c in INSTR_COMPONENTS:
        ts.append(T(f"B_add_{c}", vs_bare(ins((c,))), f"instruction component only: {c}"))
    ts.append(T("B_all", vs_bare(ins(INSTR_COMPONENTS)), "all five instruction components"))
    for c in INSTR_COMPONENTS:
        rest = tuple(x for x in INSTR_COMPONENTS if x != c)
        ts.append(T(f"B_loo_{c}", vs_other(ins(INSTR_COMPONENTS), ins(rest)), f"leave-one-out vs all five: minus {c}"))

    # C. placement of the all-four description text
    def guide(b):
        return " ".join(f"[{o}] {desc_string(comps[o], FIELDS)}" for o in b.criteria)

    place_instr = lambda b, it: replace(b, instructions=b.instructions + " Option guide: " + guide(b))
    place_state = lambda b, it: replace(b, state=str(b.state) + "\n\nOption guide: " + guide(b))
    in_criteria = lambda b, it: with_desc(FIELDS)(b)
    ts.append(T("C_instruction", vs_other(in_criteria, place_instr), "same descriptions moved from criteria to the instruction"))
    ts.append(T("C_state", vs_other(in_criteria, place_state), "same descriptions moved from criteria to the state text"))
    return ts


def aa(ns: NS) -> Technique:
    return Technique(f"AA_{ns.name}", ns.name, lambda ctx, it, p: (single(ns.base(it, p)), single(ns.base(it, p), rep=1)), "A/A")


async def main_async(args):
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    comps_all = json.load(open(COMP, encoding="utf-8"))
    nss = [NS(prod.BUILDERS[d](n_test=args.items)) for d in DATASETS]
    sel = [(ns, t) for ns in nss for t in techniques(ns, comps_all[ns.name]) + [aa(ns)]]
    for _, t in sel:
        t.n = args.items
    spec = models()["jev-1.13"]
    if args.dry:
        be = make_backend(spec, mock=True)
        per, tot = {}, 0.0
        for ns, t in sel:
            tasks, _ = build_tasks(t, {}, ns.items)
            seen = {cache_key(spec.model_id, k.request, k.rep): k for k in tasks}
            _, rep = plan(list(seen.values()), be, cache)
            tot += rep.est_usd; per[ns.name] = per.get(ns.name, 0) + rep.est_usd
        print({k: round(v, 3) for k, v in per.items()}, f"TOTAL est ${tot:.3f}; {len(sel)} arms")
        return
    res = await asyncio.gather(*(run_technique(t, {}, ns.items, cache, alias="jev-1.13", cap=2.0) for ns, t in sel),
                               return_exceptions=True)
    aaf, out = {}, []
    for (ns, t), r in zip(sel, res):
        if not isinstance(r, Exception) and t.id.startswith("AA_"):
            aaf[ns.name] = summarize(t, r[0], None)["flip"]
    for (ns, t), r in zip(sel, res):
        if isinstance(r, Exception):
            print(t.id, "ERROR", type(r).__name__, str(r)[:150]); continue
        if t.id.startswith("AA_"):
            continue
        rows, cost, _ = r
        s = summarize(t, rows, aaf.get(ns.name))
        s.update(extras(rows))
        s["family"] = t.id.split("_")[2]
        s["equivalent"] = bool(-EQUIV_MARGIN < s["ci90_lo"] and s["ci90_hi"] < EQUIV_MARGIN)
        s["tok_ratio"] = s["tok_t"] / max(s["tok_c"], 1)
        s["hypothesis"] = t.hypothesis
        out.append(s)
        tag = "PROMOTE+floor" if s["promote_floor"] else "HARM+floor" if s["harm_floor"] else ("equivalent" if s["equivalent"] else "-")
        print(f"{t.id:<26} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} dlogp {s['d_logp']:+.3f} [{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] "
              f"tok {s['tok_c']:.0f}->{s['tok_t']:.0f} {tag}", flush=True)
    cache.flush()
    fields = ["tech", "dataset", "family", "n", "acc_c", "acc_t", "d_acc", "macro_f1_c", "macro_f1_t", "brier_c", "brier_t",
              "d_logp", "ci90_lo", "ci90_hi", "flip", "aa_flip", "para_signs", "tok_c", "tok_t", "tok_ratio", "promote",
              "harm", "promote_floor", "harm_floor", "equivalent", "hypothesis"]
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in out:
            s = dict(s); s["para_signs"] = json.dumps(s["para_signs"]); w.writerow(s)
    print(f"spent so far ${cache.total_spend():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if not (a.dry or a.live):
        a.dry = True
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
