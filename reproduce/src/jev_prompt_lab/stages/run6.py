"""Run 6: a placement test of WHY wrong example labels hurt. Jev 1.13 only. Internal pre-registration, no public deposit.

Run 4 (X3) showed, with the retrieved examples written INSIDE the option descriptions (placement A, the standard kNN-20
format), that relabelling 3 shown gold examples to ONE rival costs 13.2 points more than relabelling them to three distinct
rivals. Two accounts fit that (review v8, R2 W3; round 15 free analyses section 5):

  label learning   Jev reads (text, label) pairs and sums the evidence per LABEL, wherever the pairs are written;
  description      Jev matches the query against the text inside each option's description and sums that similarity
  matching         per OPTION; the label is only "which description the text sits in".

Run 6 moves the SAME labelled examples (same items, same shown texts, same labels, same manipulations, same rivals) out of
the option descriptions into ONE separate "Labelled examples" block in the instruction field (placement B). The option
descriptions then stay exactly as in the bare request (null on all three datasets). Description matching predicts that
placement B carries no one-rival penalty (the descriptions no longer change); label learning predicts that it survives.

Arms (1,057 items = Run 4's X3 items with exactly 3 gold examples shown: MASSIVE 311, LEDGAR 380, MetaTool 366; paraphrases
0 and 1):
  bare                 cached (the Run 4 X1 bare call)
  A: clean, del k, dist k, same k (k = 1..3; same 1 = dist 1)      cached (the Run 4 X3 calls; never re-sent)
  B: clean, del k, dist k, same k (k = 1..3; same 1 = dist 1)      NEW (9 requests per item and paraphrase)
  A2: clean, dist 2/3, same 2/3 re-sent now (rep = 1), first 150 items per dataset   NEW (secondary drift control)

Family (Holm, alpha 0.05): P1 clean-B > bare (superiority); P2 one-rival-B worse than distinct-B (harm, mean over k = 2, 3);
P3 penalty(A) - penalty(B), two-sided. Pre-registration: reports/preregistration_run6.md.

    python -m jev_prompt_lab.stages.run6 --plan                 # planning values from the Run 4 cache (no API call)
    python -m jev_prompt_lab.stages.run6 --dry                  # cache read-only: items, design checks, power, cost
    python -m jev_prompt_lab.stages.run6 --dry --write-items    # also write registry_post/run6/run6_items.json
    python -m jev_prompt_lab.stages.run6 --mock --items 40      # free: mock backend, cache_mock.sqlite
    python -m jev_prompt_lab.stages.run6 --live --max-usd 2.5   # PAID (jev-1.13); refuses unless the manifests verify
    python -m jev_prompt_lab.stages.run6 --analyze              # re-score from the cache only (no backend)

Every mode verifies the Run 4 manifest chain first (Run 4, Run 3, Gate 2, first Gate): the items' labels are unsealed only
through it. --live and --analyze also need the Run 6 manifest; --live refuses unless every placement-A and bare request is
a cache hit (no A or bare call is ever paid), the item list and request digests equal the frozen ones, and the session
ceiling JPL_SPEND_CEILING_USD is set and at most ledger + 3.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..budget import cost_usd, estimate_tokens
from ..cache import cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import run4 as D4
from ..screen import Technique, build_tasks, single
from ..transforms import embed_examples
from . import gate as GS
from . import run4 as R4

ALIAS = "jev-1.13"
PARAS = 2                       # paraphrases 0 and 1, as Run 4
KEYS = D4.KEYS                  # massive, ledgar, metatool
N_X3 = R4.N_X3                  # Run 4's X3 arms used the first 400 analysed items per dataset
ALPHA = 0.05
B = 20000
B_SEC = 10000
BOOT_SEED = 20261113
EQ_MARGIN = 0.066               # secondary TOST on P3: +-6.6 points (half of Run 4's pooled one-rival penalty, 13.2)
BLOCK_CAP = 10 ** 6             # no per-label cap inside the block (a one-rival arm can give r1 up to 6 examples, as in A)
LEDGER_HEADROOM = 3.0           # --live refuses unless JPL_SPEND_CEILING_USD <= ledger + 3
RESULTS = ROOT / "experiments" / "results"
POST = ROOT / "registry_post" / "run6"
ITEMS_JSON = POST / "run6_items.json"
CALIB = {k: R4.CALIB[k] for k in KEYS}      # billed / formula tokens (Run 4's conservative ratios; --dry also measures A)

VARIANTS = (("del", 1), ("del", 2), ("del", 3), ("dist", 1), ("dist", 2), ("dist", 3), ("same", 2), ("same", 3))
CODE = {"del": "D", "dist": "R", "same": "S"}
COLS = ("bare",) + tuple(f"{p}_{c}" for p in ("A", "B") for c in ("a0", "D1", "D2", "D3", "R1", "R2", "R3", "S2", "S3"))


# ============================================================================================ placement

def place_a(b, ex: dict):
    """Placement A (Run 4, the standard kNN-20 format): 'Examples: "t1"; "t2"' replaces the description of every option that
    has shown examples (prodtransfer._crit); other options keep their (null) description."""
    from .prodtransfer import _crit
    return replace(b, criteria=_crit(b, ex))


def place_b(b, ex: dict):
    """Placement B: the SAME (text, label) pairs as one 'Labelled examples' block appended to the instruction, in the
    project's existing P6 format (transforms.embed_examples, where='instructions'):

        <instruction>

        Labelled examples:
        - "t1" -> label_x
        - "t2" -> label_x
        - "t3" -> label_y

    Lines are grouped by label in the request's own (permuted) option order and in retrieval-rank order within a label,
    exactly the order in which placement A writes them. Option descriptions are left as in the bare request."""
    return embed_examples(b, ex, BLOCK_CAP, "instructions") if ex else b


def x3_examples(pl: dict, v: str, kk: int) -> dict[str, list[str]]:
    """The example dict of one X3 arm, exactly as stages/run4.x3_arm_make builds it (v = clean | del | dist | same)."""
    from . import r8_mechanism as RM
    pool, shown, true = pl["pool"], pl["shown"], pl["true"]
    if v == "clean":
        return RM.examples_dict(pool[1], shown, true)
    ranks = pl["order"][: min(kk, len(pl["order"]))]
    if v == "del":
        keep = [r for r in range(len(shown)) if r not in set(ranks)]
        return RM.examples_dict(pool[1], [shown[r] for r in keep], [true[r] for r in keep])
    new = list(true)
    for j, r in enumerate(ranks):
        new[r] = pl["rivals"][j] if v == "dist" else pl["rivals"][0]
    return RM.examples_dict(pool[1], shown, new)


# ============================================================================================ arms

@dataclass(frozen=True)
class Arm6:
    id: str
    dataset: str
    placement: str          # A | B | A2 (placement A re-sent now, rep = 1: the drift control)
    variant: str            # clean | del | dist | same
    k: int = 0
    paid: bool = False      # True = new requests (B, A2); False = must be cached (A, bare)
    desc: str = ""
    n: int = 0              # 0 = every Run 6 item of the dataset; else the first n


# Drift control (secondary): Run 4 sent placement A; Run 6 sends placement B later. To measure any server-side change in
# between, the five A requests that P3 uses (clean, dist 2, dist 3, same 2, same 3) are re-sent now as A/A repeats
# (rep = 1, a separate cache key) on the first N_DRIFT Run 6 items of each dataset.
N_DRIFT = 150
DRIFT_VARIANTS = (("dist", 2), ("dist", 3), ("same", 2), ("same", 3))


def arm_id(key: str, placement: str, v: str, kk: int = 0) -> str:
    return f"R6_{key}_{placement}_{v}{kk if v != 'clean' else ''}"


def make_arms() -> tuple[Arm6, ...]:
    out = []
    for k in KEYS:
        for P in ("A", "B"):
            where = "option descriptions (Run 4, cached)" if P == "A" else "a separate 'Labelled examples' block (NEW)"
            out.append(Arm6(arm_id(k, P, "clean"), k, P, "clean", 0, P == "B", f"bare -> clean kNN-20 display, examples in {where}"))
            for v, kk in VARIANTS:
                out.append(Arm6(arm_id(k, P, v, kk), k, P, v, kk, P == "B",
                                f"clean -> {kk} gold examples {'deleted' if v == 'del' else 'relabelled to distinct rivals' if v == 'dist' else 'relabelled to ONE rival'}, "
                                f"examples in {where}"))
        out.append(Arm6(arm_id(k, "A2", "clean"), k, "A2", "clean", 0, True,
                        "drift: clean A as cached by Run 4 -> the same request re-sent now (rep = 1)", N_DRIFT))
        for v, kk in DRIFT_VARIANTS:
            out.append(Arm6(arm_id(k, "A2", v, kk), k, "A2", v, kk, True,
                            f"drift: clean A re-sent -> {v} {kk} A re-sent (both rep = 1)", N_DRIFT))
    return tuple(out)


def n_of(bd, a: Arm6) -> int:
    return min(a.n or 10 ** 9, len(bd.items[a.dataset]))


ARMS = make_arms()
ARM = {a.id: a for a in ARMS}


def build_tech(bd, a: Arm6) -> Technique:
    ns, plans = bd.ns[a.dataset], bd.plans[a.dataset]
    n = n_of(bd, a)
    if a.placement == "A2":
        def make2(ctx, item, para, a=a):
            b = ns.base(item, para)
            pl = plans[item.id]
            clean = place_a(b, x3_examples(pl, "clean", 0))
            if a.variant == "clean":
                return single(clean), single(clean, rep=1)
            return single(clean, rep=1), single(place_a(b, x3_examples(pl, a.variant, a.k)), rep=1)
        return Technique(a.id, a.dataset, make2, a.desc, paras=PARAS, n=n)
    if a.placement == "A" and a.variant != "clean":
        # Run 4's own builder: byte-identical requests, so every one is a cache hit
        make = R4.x3_arm_make(ns, a.variant, a.k, bd.meta.setdefault(a.id, {}))
        return Technique(a.id, a.dataset, make, a.desc, paras=PARAS, n=n)
    place = place_a if a.placement == "A" else place_b

    def make(ctx, item, para, a=a, place=place):
        b = ns.base(item, para)
        pl = plans[item.id]
        clean = single(place(b, x3_examples(pl, "clean", 0)))
        if a.variant == "clean":
            return single(b), clean
        return clean, single(place(b, x3_examples(pl, a.variant, a.k)))
    return Technique(a.id, a.dataset, make, a.desc, paras=PARAS, n=n)


# ============================================================================================ assembly

@dataclass
class Bundle:
    items: dict = field(default_factory=dict)       # key -> [Item] (the Run 6 items, Run 4 order)
    ns: dict = field(default_factory=dict)          # key -> TF-IDF NS (the Run 4 X3 namespace)
    plans: dict = field(default_factory=dict)       # key -> item id -> run4.x3_plan
    techs: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def frozen_items() -> dict:
    if not ITEMS_JSON.exists():
        raise SystemExit(f"{ITEMS_JSON.relative_to(ROOT).as_posix()} is missing: run --dry --write-items before freezing")
    return json.loads(ITEMS_JSON.read_text(encoding="utf-8"))


def assemble(n_items: int | None = None, log=print) -> Bundle:
    """The Run 6 items: Run 4's X3 items (the first 400 analysed items of each dataset's frozen Run 4 list, labels unsealed
    by Run 4's verified manifests) with exactly 3 gold-labelled examples shown. Same TF-IDF namespace, display, gold order
    and rivals as Run 4 (stages/run4.x3_plan)."""
    from ..datasets import run3 as D3
    from .r8_retrieval import make_ns
    bd = Bundle()
    fz4 = R4.frozen_items()
    for k in KEYS:
        sealed = D3.build_gate_key(k, unseal=False)
        st = D4.build_fresh(k, frozen_ids=fz4["datasets"][k]["fresh_ids"], unseal=True, manifest_ok=True, sealed=sealed)
        x3 = st.items[:N_X3]
        ns = make_ns(st.dev, "tfidf")
        ns.items = list(st.items)
        plans = {it.id: R4.x3_plan(ns, it, list(ns.opts)) for it in x3}
        gs = Counter(plans[it.id]["gold_shown"] for it in x3)
        items = [it for it in x3 if plans[it.id]["gold_shown"] == 3]
        bd.info[k] = {"x3_items": len(x3), "gold_shown_counts": {str(g): c for g, c in sorted(gs.items())},
                      "feasible": len(items), "n_options": len(ns.opts),
                      "display_only_the_3_gold": sum(plans[it.id]["S"] == 3 for it in items),
                      "r1_already_shown": sum(plans[it.id]["rivals"][0] in set(plans[it.id]["true"]) for it in items)}
        if n_items:
            items = items[:n_items]
        bd.items[k], bd.ns[k], bd.plans[k] = items, ns, {it.id: plans[it.id] for it in items}
        log(f"[{k}] Run 4 X3 items {len(x3)}; gold-shown counts {dict(sorted(gs.items()))}; Run 6 items (3 gold shown) "
            f"{bd.info[k]['feasible']}" + (f" -> first {len(items)} (mock)" if n_items else ""))
    for a in ARMS:
        bd.techs[a.id] = build_tech(bd, a)
    return bd


def all_tasks(bd: Bundle, only=None):
    for aid, t in bd.techs.items():
        if only is None or only(ARM[aid]):
            tasks, _ = build_tasks(t, {}, bd.items[ARM[aid].dataset])
            yield aid, tasks


BLOCK_HEAD = "\n\nLabelled examples:\n"


def is_b(req) -> bool:
    return bool(req.instructions) and BLOCK_HEAD in req.instructions


def request_digests(bd: Bundle) -> dict:
    """SHA-256 over the sorted cache keys of every unique request, split by content: placement-B requests (instruction
    carries the block; all new) and the rest (placement A and bare; all cached from Run 4). Label-dependent by
    construction (the manipulations follow the gold class), which is fine: the Run 6 items were unsealed by Run 4."""
    mid = models()[ALIAS].model_id
    akeys, bkeys, rkeys = set(), set(), set()
    for _aid, tasks in all_tasks(bd):
        for tk in tasks:
            (bkeys if is_b(tk.request) else rkeys if tk.rep == 1 else akeys).add(cache_key(mid, tk.request, tk.rep))
    h = lambda s: {"n": len(s), "sha256": hashlib.sha256("\n".join(sorted(s)).encode()).hexdigest()}  # noqa: E731
    return {"A_and_bare": h(akeys), "B_new": h(bkeys), "A_resend_new": h(rkeys), "_akeys": akeys, "_bkeys": bkeys, "_rkeys": rkeys}


def write_items_json(bd: Bundle, dig: dict) -> Path:
    st = R4.freeze_status()
    man4 = st["run4"][2]
    data = {"schema": 1, "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "note": "Run 6 items: the Run 4 X3 items (first 400 analysed items per dataset of the frozen Run 4 lists) with "
                    "exactly 3 gold-labelled examples shown, in Run 4 order. Labels were unsealed by Run 4's pre-registered "
                    "analysis; no placement-B request had been sent when this file was written (stages/run6.py --dry).",
            "run4_manifest": {"file": Path(man4.get("_path", "")).name, "aggregate_sha256": man4.get("aggregate_sha256")},
            "placement_b_format": "transforms.embed_examples(where='instructions'): instruction + '\\n\\nLabelled examples:\\n' "
                                  "+ lines '- \"<text>\" -> <label>', grouped by label in the request's option order, rank "
                                  "order within a label; option descriptions as in the bare request",
            "datasets": {k: {**bd.info[k], "ids": [it.id for it in bd.items[k]]} for k in KEYS},
            "request_digests": {k: v for k, v in dig.items() if not k.startswith("_")}}
    POST.mkdir(parents=True, exist_ok=True)
    ITEMS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return ITEMS_JSON


# ============================================================================================ label-free and placement checks

def design_checks(bd: Bundle, cache, log=print) -> dict:
    """(1) Every A treatment built here equals Run 4's own request (x3_arm_make) for the same item, paraphrase and arm.
    (2) Bare -> A changes only option_descriptions; bare -> B changes only instructions; B keeps the bare descriptions.
    (3) A and B carry the same multiset of (text, label) pairs, request by request. (4) The B block lists every pair once.
    (5) Cache: every A and bare request is a hit; no B request is (nothing of placement B was sent)."""
    from ..types import changed_points
    out = {"ok": True}
    mid = models()[ALIAS].model_id
    n_eq = n_pairs = n_pts = n_empty = 0
    bad = []
    for k in KEYS:
        ns = bd.ns[k]
        for it in bd.items[k]:
            pl = bd.plans[k][it.id]
            for para in range(PARAS):
                b = ns.base(it, para)
                for v, kk in (("clean", 0),) + VARIANTS:
                    ex = x3_examples(pl, v, kk)
                    ra, rb = place_a(b, ex), place_b(b, ex)
                    # Run 4's own requests: treatment of the arm (v, kk); the clean display = control of any X3 arm
                    ctl, trt = bd.techs[arm_id(k, "A", v if v != "clean" else "del", kk or 1)].make({}, it, para)
                    r4 = (trt if v != "clean" else ctl).reqs[0]
                    n_eq += r4 == ra
                    if r4 != ra:
                        bad.append(f"A != Run 4 request: {k}/{it.id}/{para}/{v}{kk}")
                    pa, pb = changed_points(b, ra), changed_points(b, rb)
                    if not ex:      # display held only the 3 gold examples: delete 3 = the bare request in BOTH placements
                        n_empty += v == "del" and kk == 3
                        n_pts += ra == b and rb == b
                        n_pairs += ra == b and rb == b
                        continue
                    n_pts += pa <= {"option_descriptions"} and pb == {"instructions"} and rb.criteria == b.criteria
                    # B block = exactly one line '- "<text>" -> <label>' per (text, label) pair of A (texts may hold newlines)
                    lines = [f'- "{t}" -> {lab}' for lab, ts in ex.items() for t in ts]
                    blk = rb.instructions.split(BLOCK_HEAD, 1)[1] if BLOCK_HEAD in rb.instructions else ""
                    n_pairs += (rb.instructions.startswith(b.instructions + BLOCK_HEAD) and len(blk) == len("\n".join(lines))
                                and all(ln in blk for ln in lines))
    n_req = sum(len(bd.items[k]) for k in KEYS) * PARAS * (1 + len(VARIANTS))
    out["a_equals_run4"] = (n_eq, n_req)
    out["points_ok"] = (n_pts, n_req)
    out["pairs_ok"] = (n_pairs, n_req)
    for nm in ("a_equals_run4", "points_ok", "pairs_ok"):
        out["ok"] &= out[nm][0] == out[nm][1]
    log(f"  A requests rebuilt here == Run 4's x3_arm_make requests: {out['a_equals_run4'][0]:,}/{out['a_equals_run4'][1]:,}")
    log(f"  bare->A changes only option_descriptions, bare->B only instructions (B descriptions == bare): "
        f"{out['points_ok'][0]:,}/{out['points_ok'][1]:,}")
    log(f"  A and B carry the same (text, label) pairs: {out['pairs_ok'][0]:,}/{out['pairs_ok'][1]:,}")
    out["del3_is_bare"] = n_empty // PARAS
    log(f"  items whose display holds only the 3 gold examples (delete 3 = the bare request in A and in B): {out['del3_is_bare']}")
    for x in bad[:5]:
        log("  " + x)
    dig = request_digests(bd)
    ha = sum(cache.get(x) is not None for x in dig["_akeys"])
    hb = sum(cache.get(x) is not None for x in dig["_bkeys"])
    hr = sum(cache.get(x) is not None for x in dig["_rkeys"])
    out["a_bare_hits"], out["b_hits"], out["resend_hits"] = (ha, len(dig["_akeys"])), (hb, len(dig["_bkeys"])), (hr, len(dig["_rkeys"]))
    log(f"  cache: A + bare unique requests that are hits {ha:,}/{len(dig['_akeys']):,} (must be all); "
        f"B unique requests already cached {hb:,}/{len(dig['_bkeys']):,} (must be 0); "
        f"A re-sends (rep = 1, drift control) already cached {hr:,}/{len(dig['_rkeys']):,} (must be 0)")
    out["ok"] &= ha == len(dig["_akeys"]) and hb == 0 and hr == 0
    out["measured_calib"] = measured_calib(bd, cache)
    for k, (m, mx) in out["measured_calib"].items():
        log(f"  [{k}] billed / formula tokens on the cached clean-A requests: mean {m:.3f}, max {mx:.3f} (cost uses {max(CALIB[k], mx):.2f})")
    out["digests"] = dig
    return out


def measured_calib(bd: Bundle, cache) -> dict:
    """Billed / formula input tokens on the cached clean-A requests of the Run 6 items: (mean, max) per dataset."""
    mid = models()[ALIAS].model_id
    ratios = defaultdict(list)
    for k in KEYS:
        tasks, _ = build_tasks(bd.techs[arm_id(k, "A", "clean")], {}, bd.items[k])
        for tk in tasks:
            if tk.tag["arm"] != "t":
                continue
            rec = cache.get(cache_key(mid, tk.request, tk.rep))
            if rec is not None:
                ratios[k].append(rec.input_tokens / estimate_tokens(tk.request, mid))
    return {k: (float(np.mean(v)), float(np.max(v))) for k, v in ratios.items() if v}


def cost_calib(bd: Bundle, cache) -> dict:
    """Per dataset: the larger of Run 4's conservative ratio and the largest ratio measured on the cached clean-A requests."""
    m = measured_calib(bd, cache)
    return {k: max(CALIB[k], m.get(k, (0.0, 0.0))[1]) for k in KEYS}


def example_requests(bd: Bundle, log=print) -> None:
    k = "massive"
    it = bd.items[k][0]
    b = bd.ns[k].base(it, 0)
    pl = bd.plans[k][it.id]
    ex = x3_examples(pl, "same", 2)
    ra, rb = place_a(b, ex), place_b(b, ex)
    shown = {o: d for o, d in ra.criteria.items() if d}
    log("  example (MASSIVE item 0, paraphrase 0, 'same 2'):")
    log("    A option descriptions with examples: " + json.dumps(shown, ensure_ascii=False)[:600])
    log("    B instruction: " + json.dumps(rb.instructions, ensure_ascii=False)[:900])
    log(f"    B option descriptions all null: {all(v is None for v in rb.criteria.values())}")


# ============================================================================================ cost

def estimate(bd: Bundle, cache, calib: dict | None = None) -> dict:
    spec = models()[ALIAS]
    cal = calib or CALIB
    rows, seen = [], set()
    for aid, tasks in all_tasks(bd):
        a = ARM[aid]
        uniq = {}
        for tk in tasks:
            uniq.setdefault(cache_key(spec.model_id, tk.request, tk.rep), tk)
        hit = new = shared = tok = 0
        usd = 0.0
        for key, tk in uniq.items():
            if key in seen:
                shared += 1
                continue
            seen.add(key)
            if cache.get(key) is not None:
                hit += 1
                continue
            n_tok = estimate_tokens(tk.request, spec.model_id)
            new += 1
            tok += n_tok
            usd += cost_usd(spec, n_tok)
        rows.append({"arm": aid, "placement": a.placement, "dataset": a.dataset, "n_items": n_of(bd, a),
                     "requests": len(tasks), "unique": len(uniq), "shared_with_earlier": shared, "cached": hit, "new": new,
                     "est_tokens": tok, "est_usd_formula": usd, "calib": cal[a.dataset], "est_usd": usd * cal[a.dataset]})
    return {"arms": rows, "total_usd": sum(r["est_usd"] for r in rows), "total_new": sum(r["new"] for r in rows),
            "total_cached": sum(r["cached"] for r in rows), "total_formula": sum(r["est_usd_formula"] for r in rows)}


def print_estimate(est: dict, log=print) -> None:
    log(f"{'arm':<28}{'items':>6}{'req':>7}{'shared':>7}{'cached':>7}{'new':>7}{'formula tok':>12}{'calib':>6}{'est $':>8}")
    for r in est["arms"]:
        log(f"{r['arm']:<28}{r['n_items']:>6}{r['requests']:>7}{r['shared_with_earlier']:>7}{r['cached']:>7}{r['new']:>7}"
            f"{r['est_tokens']:>12,}{r['calib']:>6.2f}{r['est_usd']:>8.4f}")
    by = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0.0])
    for r in est["arms"]:
        v = by[(r["placement"], r["dataset"])]
        v[0] += r["requests"]; v[1] += r["shared_with_earlier"]; v[2] += r["cached"]; v[3] += r["new"]
        v[4] += r["est_usd_formula"]; v[5] += r["est_usd"]
    log(f"{'placement / dataset':<24}{'requests':>10}{'shared':>8}{'cached':>8}{'new':>8}{'formula $':>10}{'calib $':>9}")
    for (p, d), v in sorted(by.items()):
        log(f"{p + ' / ' + d:<24}{v[0]:>10,}{v[1]:>8,}{v[2]:>8,}{v[3]:>8,}{v[4]:>10.3f}{v[5]:>9.3f}")
    log(f"TOTAL: {est['total_new']:,} new requests ({est['total_cached']:,} cached); formula ${est['total_formula']:.3f}, "
        f"calibrated ${est['total_usd']:.3f} (no API call, cache read-only)")


# ============================================================================================ analysis

def tables(rows: dict) -> dict:
    from .run3 import tables_from_rows
    return {aid: tables_from_rows(r, PARAS) for aid, r in rows.items()}


def item_matrix(bd: Bundle, tabs: dict, key: str, para: int | None = None) -> tuple[np.ndarray, list[str]]:
    """[items x 19] accuracies (COLS), paraphrase-averaged or one paraphrase; items complete in every arm of the dataset."""
    sel = (lambda v: float(np.mean(v))) if para is None else (lambda v: float(v[para]))
    arms = [a for a in ARMS if a.dataset == key and a.placement in ("A", "B")]
    rows, ids = [], []
    for it in bd.items[key]:
        i = it.id
        if not all(i in tabs.get(a.id, {}) for a in arms):
            continue
        r = [sel(tabs[arm_id(key, "A", "clean")][i]["hc"])]
        for P in ("A", "B"):
            r.append(sel(tabs[arm_id(key, P, "clean")][i]["ht"]))
            for v, kk in VARIANTS:
                r.append(sel(tabs[arm_id(key, P, v, kk)][i]["ht"]))
        rows.append(r)
        ids.append(i)
    return (np.asarray(rows, float) if rows else np.zeros((0, len(COLS)))), ids


def _pen(P: str, sign: float = 1.0) -> dict:
    """penalty(P) = mean over k = 2, 3 of [R_k - S_k] (positive = one rival costs more), times sign."""
    return {f"{P}_R2": 0.5 * sign, f"{P}_R3": 0.5 * sign, f"{P}_S2": -0.5 * sign, f"{P}_S3": -0.5 * sign}


def _add(*ds) -> dict:
    out: dict = defaultdict(float)
    for d in ds:
        for k, v in d.items():
            out[k] += v
    return dict(out)


W = {
    # family
    "P1": {"B_a0": 1, "bare": -1},
    "P2": _pen("B", -1.0),                                    # = mean_k (S_k - R_k) in B; harm: < 0
    "P3": _add(_pen("A"), _pen("B", -1.0)),                   # penalty(A) - penalty(B), two-sided
    # secondary
    "A gain: clean A - bare (cached)": {"A_a0": 1, "bare": -1},
    "clean A - clean B": {"A_a0": 1, "B_a0": -1},
    "A X3b: mean_k (S_k - R_k), k = 2, 3 (cached)": _pen("A", -1.0),
    "B one-rival k2: S2 - R2": {"B_S2": 1, "B_R2": -1}, "B one-rival k3: S3 - R3": {"B_S3": 1, "B_R3": -1},
    "B delete 3 - clean": {"B_D3": 1, "B_a0": -1}, "A delete 3 - clean (cached)": {"A_D3": 1, "A_a0": -1},
    "B X3a: mean_k (D_k - R_k)": {"B_D1": 1 / 3, "B_D2": 1 / 3, "B_D3": 1 / 3, "B_R1": -1 / 3, "B_R2": -1 / 3, "B_R3": -1 / 3},
    "B X3c: (D2 - D3) - (D1 - D2)": {"B_D1": -1, "B_D2": 2, "B_D3": -1},
    "B del-rel k1": {"B_D1": 1, "B_R1": -1}, "B del-rel k2": {"B_D2": 1, "B_R2": -1}, "B del-rel k3": {"B_D3": 1, "B_R3": -1},
    "B delete 1 - clean": {"B_D1": 1, "B_a0": -1}, "B delete 2 - clean": {"B_D2": 1, "B_a0": -1},
    "B relabel 3 distinct - clean": {"B_R3": 1, "B_a0": -1}, "B relabel 3 one rival - clean": {"B_S3": 1, "B_a0": -1},
    "B delete 3 - bare": {"B_D3": 1, "bare": -1}, "B relabel 3 one rival - bare": {"B_S3": 1, "bare": -1},
    "interaction, deletion loss: (a0 - D3)_A - (a0 - D3)_B": {"A_a0": 1, "A_D3": -1, "B_a0": -1, "B_D3": 1},
    "interaction, distinct-relabel loss: (a0 - R3)_A - (a0 - R3)_B": {"A_a0": 1, "A_R3": -1, "B_a0": -1, "B_R3": 1},
    "interaction, X3a: X3a_A - X3a_B": {"A_D1": 1 / 3, "A_D2": 1 / 3, "A_D3": 1 / 3, "A_R1": -1 / 3, "A_R2": -1 / 3, "A_R3": -1 / 3,
                                        "B_D1": -1 / 3, "B_D2": -1 / 3, "B_D3": -1 / 3, "B_R1": 1 / 3, "B_R2": 1 / 3, "B_R3": 1 / 3},
    "interaction, penalty at k = 3 only": {"A_R3": 1, "A_S3": -1, "B_R3": -1, "B_S3": 1},
}
SEC_KIND = {"A gain: clean A - bare (cached)": "sup", "clean A - clean B": "two", "A X3b: mean_k (S_k - R_k), k = 2, 3 (cached)": "harm",
            "B one-rival k2: S2 - R2": "harm", "B one-rival k3: S3 - R3": "harm", "B delete 3 - clean": "harm",
            "A delete 3 - clean (cached)": "harm", "B X3a: mean_k (D_k - R_k)": "sup", "B X3c: (D2 - D3) - (D1 - D2)": "sup"}


def contrast(bd, tabs, key, name, para=None) -> tuple[np.ndarray, list[str]]:
    A, ids = item_matrix(bd, tabs, key, para)
    w = np.array([W[name].get(c, 0.0) for c in COLS])
    return (A @ w if len(A) else np.zeros(0)), ids


def p_value(kind: str, d: np.ndarray, margin: float = 0.0) -> float:
    n = len(d)
    lo = (1 + int((d <= 0).sum())) / (n + 1)          # H0: delta <= 0
    hi = (1 + int((d >= 0).sum())) / (n + 1)          # H0: delta >= 0
    if kind == "sup":
        return lo
    if kind == "harm":
        return hi
    if kind == "two":
        return min(1.0, 2 * min(lo, hi))
    if kind == "tost":
        return max((1 + int((d <= -margin).sum())) / (n + 1), (1 + int((d >= margin).sum())) / (n + 1))
    raise ValueError(kind)


def _seed(*parts) -> int:
    return BOOT_SEED + sum(ord(c) * (j + 1) for j, c in enumerate("/".join(map(str, parts)))) % 1000003


def _ci(d: np.ndarray, a: float = 0.05) -> tuple[float, float]:
    return (float(np.quantile(d, a)), float(np.quantile(d, 1 - a))) if len(d) else (float("nan"), float("nan"))


def clusters_of(bd, key, ids, scheme) -> list[str]:
    items = {it.id: it for it in bd.items[key]}
    if scheme == "class":
        return [f"{key}:class:{items[i].gold}" for i in ids]
    return [f"{key}:{items[i].meta['cluster']}" for i in ids]


def pooled(bd, comps: dict, scheme: str, draws: int, tag: str) -> dict:
    """comps: dataset -> (values, ids). Each dataset bootstrapped within itself (clusters = gold classes or near-duplicate
    groups); a pooled draw is the mean of the datasets' draws (dataset-equal), as Run 4."""
    per, dr = {}, []
    for k, (v, ids) in comps.items():
        v = np.asarray(v, float)
        if not len(v):
            continue
        cl = clusters_of(bd, k, ids, scheme)
        d = GS.boot_means(v, cl, draws=draws, seed=_seed(tag, k, scheme))
        dr.append(d)
        per[k] = {"n": len(v), "clusters": len(set(cl)), "estimate": float(v.mean()), "ci90": _ci(d), "draws": d}
    main = np.mean(dr, axis=0) if dr else np.zeros(0)
    return {"estimate": float(np.mean([p["estimate"] for p in per.values()])) if per else float("nan"), "draws": main,
            "per": per, "n": sum(p["n"] for p in per.values()), "clusters": sum(p["clusters"] for p in per.values())}


@dataclass(frozen=True)
class Test6:
    id: str
    kind: str               # sup | harm | two
    desc: str


TESTS = (
    Test6("P1", "sup", "examples still help in placement B: acc(clean B) - acc(bare) > 0"),
    Test6("P2", "harm", "the one-rival penalty survives in placement B: mean over k = 2, 3 of acc(one rival B) - acc(distinct "
          "rivals B) < 0"),
    Test6("P3", "two", "placement interaction: penalty(A) - penalty(B) != 0, penalty = mean over k = 2, 3 of acc(distinct) - "
          "acc(one rival); A cached from Run 4"),
)
FAMILY = tuple(t.id for t in TESTS)


def _row(tid, kind, desc, res, p, scheme, analysis) -> dict:
    lo, hi = _ci(res["draws"])
    lob, hib = _ci(res["draws"], ALPHA / len(TESTS))
    return {"test": tid, "kind": kind, "scheme": scheme, "analysis": analysis, "estimate": res["estimate"], "ci90_lo": lo,
            "ci90_hi": hi, "ci_bonf_lo": lob, "ci_bonf_hi": hib, "p_raw": float(p), "n_items": res["n"],
            "n_clusters": res["clusters"], "desc": desc,
            "per_dataset": {k: {kk: (list(vv) if kk == "ci90" else vv) for kk, vv in v.items() if kk != "draws"} for k, v in res["per"].items()}}


def score(bd, tabs, name, kind, desc, scheme="class", draws=B, analysis="primary", para=None, margin=0.0) -> dict:
    res = pooled(bd, {k: contrast(bd, tabs, k, name, para) for k in KEYS}, scheme, draws, f"{name}/{para}")
    return _row(name, kind, desc, res, p_value(kind, res["draws"], margin), scheme, analysis) | {"_draws": res["draws"]}


def _side_ok(kind: str, est: float, ref: float = 0.0) -> bool:
    if kind == "sup":
        return est > 0
    if kind == "harm":
        return est < 0
    return np.sign(est) == np.sign(ref) or ref == 0      # two-sided: same sign as the pooled estimate


def primary_table(bd, tabs) -> list[dict]:
    rows = [score(bd, tabs, t.id, t.kind, t.desc) for t in TESTS]
    for t, r in zip(TESTS, rows):
        q = []
        bad = [f"{k} {100 * v['estimate']:+.2f}" for k, v in r["per_dataset"].items() if not _side_ok(t.kind, v["estimate"], r["estimate"])]
        if bad:
            q.append("not consistent across datasets: " + "; ".join(bad))
        badp = []
        for p in range(PARAS):
            rp = score(bd, tabs, t.id, t.kind, t.desc, draws=200, analysis="para", para=p)
            if not _side_ok(t.kind, rp["estimate"], r["estimate"]):
                badp.append(f"paraphrase {p} {100 * rp['estimate']:+.2f}")
        if badp:
            q.append("not consistent across paraphrases: " + "; ".join(badp))
        if t.id == "P2":
            comps = {}
            for nm in ("B one-rival k2: S2 - R2", "B one-rival k3: S3 - R3"):
                rc = pooled(bd, {k: contrast(bd, tabs, k, nm) for k in KEYS}, "class", 2000, f"P2/{nm}")
                comps[nm] = {"estimate": rc["estimate"], "ci90": list(_ci(rc["draws"]))}
            badk = [f"{nm} {100 * c['estimate']:+.2f}" for nm, c in comps.items() if not c["estimate"] < 0]
            if badk:
                q.append("not at every k: " + "; ".join(badk))
            r["components"] = comps
        r["qualifiers"] = q
    hm = GS.holm({r["test"]: r["p_raw"] for r in rows}, ALPHA)
    for r in rows:
        r.update(hm[r["test"]])
        if r["kind"] == "two":
            word = ("interaction shown: the one-rival penalty is LARGER in A (option descriptions)" if r["estimate"] > 0 else
                    "interaction shown: the one-rival penalty is LARGER in B (separate block)") if r["reject"] else "interaction not shown"
        else:
            word = "confirmed" if r["reject"] else "not confirmed"
        r["decision"] = word + ("".join(f" ({x})" for x in r["qualifiers"]) if r["reject"] else "")
    return rows


def tost_p3(bd, tabs, scheme="class") -> dict:
    res = pooled(bd, {k: contrast(bd, tabs, k, "P3") for k in KEYS}, scheme, B_SEC, "P3/tost")
    r = _row("P3 equivalence (TOST +-6.6)", "tost", f"penalty(A) - penalty(B) within +-{100 * EQ_MARGIN:.1f} points",
             res, p_value("tost", res["draws"], EQ_MARGIN), scheme, "secondary (equivalence)")
    r["equivalent"] = r["p_raw"] <= ALPHA
    return r


def normalized_penalty(bd, tabs, draws=B_SEC) -> list[dict]:
    """Penalty per unit of gold-evidence weight: penalty(P) / [acc(clean P) - acc(delete 3, P)], ratio of dataset-equal means.
    Same clusters and seed for numerator and denominator, so their bootstrap draws resample the same classes."""
    out, rd = [], {}
    for P in ("A", "B"):
        num_w, den_w = _pen(P), {f"{P}_a0": 1, f"{P}_D3": -1}
        nd, dd, nest, dest = [], [], [], []
        for k in KEYS:
            Am, ids = item_matrix(bd, tabs, k)
            if not len(Am):
                continue
            cl = clusters_of(bd, k, ids, "class")
            nv = Am @ np.array([num_w.get(c, 0.0) for c in COLS])
            dv = Am @ np.array([den_w.get(c, 0.0) for c in COLS])
            s = _seed("norm", k)
            nd.append(GS.boot_means(nv, cl, draws=draws, seed=s)); dd.append(GS.boot_means(dv, cl, draws=draws, seed=s))
            nest.append(nv.mean()); dest.append(dv.mean())
        if not nd:
            return []
        rd[P] = np.mean(nd, 0) / np.where(np.abs(np.mean(dd, 0)) < 1e-9, np.nan, np.mean(dd, 0))
        est = float(np.mean(nest) / np.mean(dest)) if abs(np.mean(dest)) > 1e-9 else float("nan")
        out.append({"test": f"normalized penalty {P}: penalty / (clean - delete 3)", "analysis": "secondary (normalized)",
                    "estimate": est, "ci90": list(_ci(rd[P][~np.isnan(rd[P])]))})
    d = rd["A"] - rd["B"]
    d = d[~np.isnan(d)]
    out.append({"test": "normalized penalty A - B", "analysis": "secondary (normalized)",
                "estimate": out[0]["estimate"] - out[1]["estimate"], "ci90": list(_ci(d)), "p_two": p_value("two", d)})
    return out


def reading(prim: list[dict], tost: dict, norm: list[dict]) -> str:
    """The pre-registered reading (preregistration_run6.md, Section 5)."""
    r = {x["test"]: x for x in prim}
    p1, p2, p3 = r["P1"]["reject"], r["P2"]["reject"], r["P3"]["reject"]
    s3 = r["P3"]["estimate"]
    nd = next((x for x in norm if x["test"] == "normalized penalty A - B"), None)
    norm_sep = nd is not None and (nd["ci90"][0] > 0 or nd["ci90"][1] < 0)
    if p2 and not p3:
        tail = " The penalty is equivalent in size across placements (TOST +-6.6)." if tost.get("equivalent") else \
            " Whether its size differs between placements is not resolved (neither the interaction nor equivalence shown)."
        out = "R-LL (label learning): the one-rival penalty survives outside the option descriptions." + tail
    elif p2 and p3 and s3 > 0:
        out = ("R-MIX (mixed): the penalty survives outside the descriptions (per-label evidence) but is larger inside them"
               + (" also per unit of gold-evidence weight: a description-specific amplification." if norm_sep else
                  "; per unit of gold-evidence weight the two placements are not separated, so the smaller penalty in B may"
                  " reflect weaker use of block examples overall."))
    elif p2 and p3 and s3 < 0:
        out = "R-LL+ (label learning): the penalty survives and is larger in the separate block than in the descriptions."
    elif not p2 and p3 and s3 > 0:
        out = ("R-DM (description matching): the one-rival penalty needs the examples inside the option descriptions."
               + (" Block examples still help (P1), so they are used as context but their labels are not summed per option."
                  if p1 else " Block examples do not help either (P1 not confirmed): the block is largely ignored."))
    elif not p2 and p3 and s3 < 0:
        out = "R-ODD: no penalty shown in B, yet the interaction points to a larger penalty in B; report, no reading."
    else:
        out = "R-NS (not separated): neither a penalty in B nor a placement interaction was shown."
    if not p1 and p2:
        out += " Note: block examples did not raise accuracy over bare (P1 not confirmed), yet their wrong labels hurt."
    return out


def drift_values(bd, tabs, key, which: str) -> tuple[np.ndarray, list[str]]:
    """Drift control on the first N_DRIFT items (complete in every A2 arm and in the A and B arms):
      clean     acc(clean A re-sent now) - acc(clean A cached by Run 4)
      penalty   penalty(A re-sent) - penalty(A cached)
      P3resent  penalty(A re-sent) - penalty(B)    (P3 with A measured at the same time as B)
      P3cached  penalty(A cached) - penalty(B)     (P3 on the same items, the pre-registered A)"""
    Am, ids = item_matrix(bd, tabs, key)
    pos = {i: j for j, i in enumerate(ids)}
    a2 = [a for a in ARMS if a.dataset == key and a.placement == "A2"]
    sel = [i for i in ids if all(i in tabs.get(a.id, {}) for a in a2)]
    if not sel:
        return np.zeros(0), []
    ci = {c: j for j, c in enumerate(COLS)}
    out = []
    for i in sel:
        row = Am[pos[i]]
        t = {(a.variant, a.k): tabs[a.id][i] for a in a2}
        if which == "clean":
            out.append(float(np.mean(t[("clean", 0)]["ht"]) - np.mean(t[("clean", 0)]["hc"])))
            continue
        pen_r = 0.5 * sum(float(np.mean(t[("dist", k)]["ht"]) - np.mean(t[("same", k)]["ht"])) for k in (2, 3))
        pen_a = 0.5 * sum(row[ci[f"A_R{k}"]] - row[ci[f"A_S{k}"]] for k in (2, 3))
        pen_b = 0.5 * sum(row[ci[f"B_R{k}"]] - row[ci[f"B_S{k}"]] for k in (2, 3))
        out.append({"penalty": pen_r - pen_a, "P3resent": pen_r - pen_b, "P3cached": pen_a - pen_b}[which])
    return np.array(out), sel


DRIFT = (("drift: clean A re-sent - cached", "clean"), ("drift: penalty(A re-sent) - penalty(A cached)", "penalty"),
         ("P3 on the drift items, A re-sent now", "P3resent"), ("P3 on the drift items, A cached (pre-registered)", "P3cached"))


def drift_rows(bd, tabs) -> list[dict]:
    out = []
    for nm, which in DRIFT:
        res = pooled(bd, {k: drift_values(bd, tabs, k, which) for k in KEYS}, "class", B_SEC, f"drift/{which}")
        if res["n"]:
            out.append(_row(nm, "two", nm, res, p_value("two", res["draws"]), "class", "secondary (drift control)"))
    return out


def secondary_rows(bd, tabs) -> list[dict]:
    out = drift_rows(bd, tabs)
    for t in TESTS:     # family under near-duplicate clusters and each paraphrase alone
        out.append({k: v for k, v in score(bd, tabs, t.id, t.kind, t.desc, "group", B_SEC, "near-dup group clusters").items() if k != "_draws"})
        for p in range(PARAS):
            out.append({k: v for k, v in score(bd, tabs, t.id, t.kind, t.desc, "class", B_SEC, f"paraphrase {p} alone", para=p).items() if k != "_draws"})
    for nm in W:
        if nm in FAMILY:
            continue
        kind = SEC_KIND.get(nm, "two")
        for scheme in ("class", "group"):
            out.append({k: v for k, v in score(bd, tabs, nm, kind, nm, scheme, B_SEC, "secondary").items() if k != "_draws"})
    for scheme in ("class", "group"):
        out.append(tost_p3(bd, tabs, scheme))
    out += normalized_penalty(bd, tabs)
    return out


def descriptive_rows(bd, tabs) -> list[dict]:
    spec = models()[ALIAS]
    out = []
    for aid, tab in tabs.items():
        if not tab:
            continue
        a = ARM[aid]
        hc = np.array([np.mean(v["hc"]) for v in tab.values()]); ht = np.array([np.mean(v["ht"]) for v in tab.values()])
        tc = np.mean([np.mean(v["tokc"]) for v in tab.values()]); tt = np.mean([np.mean(v["tokt"]) for v in tab.values()])
        out.append({"analysis": "arm", "arm": aid, "placement": a.placement, "dataset": a.dataset, "n": len(tab),
                    "acc_c": float(hc.mean()), "acc_t": float(ht.mean()), "d_acc": float((ht - hc).mean()), "tok_c": float(tc),
                    "tok_t": float(tt), "usd_per_1k_t": cost_usd(spec, tt) * 1000})
    for k in KEYS:
        A, ids = item_matrix(bd, tabs, k)
        if len(A):
            out.append({"analysis": "accuracy by column (complete items)", "dataset": k, "n": len(ids),
                        **{c: float(A[:, j].mean()) for j, c in enumerate(COLS)}})
            r1 = [bd.plans[k][i]["rivals"][0] in set(bd.plans[k][i]["true"]) for i in ids]
            for flag in (False, True):
                sel = [j for j, f in enumerate(r1) if f == flag]
                if sel:
                    out.append({"analysis": "accuracy by column, by whether rival r1 is already shown", "dataset": k,
                                "r1_already_shown": flag, "n": len(sel), **{c: float(A[sel, j].mean()) for j, c in enumerate(COLS)}})
        out.append({"analysis": "items", "dataset": k, **bd.info[k]})
    # where does the mass go in B? share of answers equal to the one rival r1 at S3, A vs B
    for k in KEYS:
        for P in ("A", "B"):
            tab = tabs.get(arm_id(k, P, "same", 3), {})
            hits = [float(max(v["pt"][p], key=v["pt"][p].get) == bd.plans[k][i]["rivals"][0]) for i, v in tab.items() for p in range(PARAS)]
            if hits:
                out.append({"analysis": "share of answers = rival r1 under 'same 3'", "dataset": k, "placement": P,
                            "share": float(np.mean(hits)), "n": len(tab)})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, default=float) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()
                        if not k.startswith("_")})


def completeness(bd, tabs) -> list[str]:
    probs = []
    for a in ARMS:
        n = n_of(bd, a)
        if len(tabs.get(a.id, {})) < 0.98 * n:
            probs.append(f"{a.id}: {len(tabs.get(a.id, {}))}/{n} complete items (< 98%)")
    return probs


def analyse(bd: Bundle, rows: dict, out_dir: Path, suffix: str = "", log=print) -> dict:
    tabs = tables(rows)
    probs = completeness(bd, tabs)
    for p_ in probs:
        log("VALIDITY: " + p_)
    prim = primary_table(bd, tabs)
    sec = secondary_rows(bd, tabs)
    tost = next(r for r in sec if r.get("test", "").startswith("P3 equivalence") and r["scheme"] == "class")
    norm = [r for r in sec if r.get("analysis") == "secondary (normalized)"]
    rd = reading(prim, tost, norm)
    dr = {r["test"]: r for r in sec if r.get("analysis") == "secondary (drift control)"}
    dp = dr.get("drift: penalty(A re-sent) - penalty(A cached)")
    if dp is not None and dp["p_raw"] < ALPHA:
        rs = dr.get("P3 on the drift items, A re-sent now", {})
        rd += (f" Drift qualifier: the A penalty re-sent now differs from Run 4's ({100 * dp['estimate']:+.2f} points, p "
               f"{dp['p_raw']:.2g}); P3 with A re-sent on the drift items is {100 * rs.get('estimate', float('nan')):+.2f}.")
    write_csv(out_dir / f"run6_primary{suffix}.csv", prim)
    write_csv(out_dir / f"run6_secondary{suffix}.csv", sec)
    write_csv(out_dir / f"run6_descriptive{suffix}.csv", descriptive_rows(bd, tabs))
    items = []
    for k in KEYS:
        A, ids = item_matrix(bd, tabs, k)
        g = {it.id: (it.gold, it.meta.get("cluster")) for it in bd.items[k]}
        items += [{"dataset": k, "item": i, "gold": g[i][0], "group": g[i][1], **dict(zip(COLS, map(float, a)))} for i, a in zip(ids, A)]
    write_csv(out_dir / f"run6_items{suffix}.csv", items)
    lines = ["| Test | Kind | Estimate (acc. points) | 90% CI (class clusters) | p raw | p Holm | Decision |", "|---|---|---|---|---|---|---|"]
    for r in prim:
        lines.append(f"| {r['test']} {r['desc']} (n={r['n_items']}, {r['n_clusters']} classes) | {r['kind']} | {100 * r['estimate']:+.2f} | "
                     f"[{100 * r['ci90_lo']:+.2f}, {100 * r['ci90_hi']:+.2f}] | {r['p_raw']:.2g} | {r['p_holm']:.2g} | {r['decision']} |")
    lines += ["", f"P3 equivalence (TOST +-{100 * EQ_MARGIN:.1f}): estimate {100 * tost['estimate']:+.2f}, p {tost['p_raw']:.2g}, "
              f"{'equivalent' if tost['equivalent'] else 'not shown equivalent'}.",
              "Normalized penalty (penalty / (clean - delete 3)): " + "; ".join(
                  f"{x['test'].split(':')[0].replace('normalized penalty ', '')} {x['estimate']:+.2f} [{x['ci90'][0]:+.2f}, {x['ci90'][1]:+.2f}]" for x in norm),
              "", "**Pre-registered reading:** " + rd]
    (out_dir / f"run6_primary{suffix}.md").write_text("# Run 6 primary results (pre-registered rule)\n\n" + "\n".join(lines) + "\n",
                                                      encoding="utf-8", newline="\n")
    for l in lines:
        log(l)
    (out_dir / f"run6_run_meta{suffix}.json").write_text(json.dumps(
        {"validity_problems": probs, "reading": rd, "items": bd.info}, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    return {"validity_problems": probs, "primary": prim, "reading": rd}


# ============================================================================================ planning and power

def _summ(bd, v, ids, key) -> dict:
    v = np.asarray(v, float)
    items = {it.id: it for it in bd.items[key]}
    cl = [items[i].gold for i in ids]
    d = GS.boot_means(v, cl, draws=4000, seed=1)
    shares = np.array(list(Counter(cl).values())) / len(v)
    geff = 1 / np.sum(shares ** 2)
    sd, se = float(v.std(ddof=1)), float(d.std())
    return {"n": len(v), "mean": 100 * float(v.mean()), "sd": 100 * sd, "se_class": 100 * se, "geff": float(geff),
            "tau": 100 * float(np.sqrt(max(se ** 2 - sd ** 2 / len(v), 0.0) * geff))}


PLAN_CONTRASTS = {
    "gain A (clean A - bare)": {"A_a0": 1, "bare": -1},
    "penalty A (mean_k R - S, k = 2, 3)": _pen("A"),
    "penalty A k = 3 (R3 - S3)": {"A_R3": 1, "A_S3": -1},
    "deletion loss A (a0 - D3)": {"A_a0": 1, "A_D3": -1},
    "X3a A": {"A_D1": 1 / 3, "A_D2": 1 / 3, "A_D3": 1 / 3, "A_R1": -1 / 3, "A_R2": -1 / 3, "A_R3": -1 / 3},
}


def plan_from_run4(bd: Bundle, out_path: Path | None = None, log=print) -> dict:
    """Planning values from the Run 4 responses already in the cache (A arms and bare, on the 1,057 Run 6 items). Reads the
    cache read-only; no API call. Placement B has never been sent, so nothing here is a B outcome."""
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    rows = rows_from_cache(bd, cache, only=lambda a: not a.paid)
    cache.close()
    tabs = tables(rows)
    cols_a = [j for j, c in enumerate(COLS) if not c.startswith("B_")]
    out = {}
    for k in KEYS:
        res = {}
        Am, ids = [], []
        for it in bd.items[k]:
            i = it.id
            arms = [a for a in ARMS if a.dataset == k and a.placement == "A"]
            if not all(i in tabs.get(a.id, {}) for a in arms):
                continue
            r = [float(np.mean(tabs[arm_id(k, "A", "clean")][i]["hc"])), float(np.mean(tabs[arm_id(k, "A", "clean")][i]["ht"]))]
            r += [float(np.mean(tabs[arm_id(k, "A", v, kk)][i]["ht"])) for v, kk in VARIANTS]
            Am.append(r); ids.append(i)
        Am = np.array(Am)
        names = [COLS[j] for j in cols_a]
        res["accuracy"] = {c: 100 * float(Am[:, j].mean()) for j, c in enumerate(names)}
        for nm, w in PLAN_CONTRASTS.items():
            res[nm] = _summ(bd, Am @ np.array([w.get(c, 0.0) for c in names]), ids, k)
        out[k] = res
        log(f"[{k}] n={len(ids)} " + json.dumps({nm: {kk: round(v, 2) for kk, v in s.items()} if isinstance(s, dict) else s
                                                for nm, s in res.items()}, default=float))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return out


# Planning values (preregistration_run6.md, Appendix C), accuracy POINTS, from `--plan` on the Run 4 cache (A arms and bare on
# the 1,057 Run 6 items). Planning rule as Run 3 / Run 4: the B effect is the A effect shrunk by 50%.
#   P1: effect 0.5 x gain(A); sd and tau of gain(A).
#   P2: effect 0.5 x penalty(A); sd and tau of penalty(A).
#   P3: against the description-matching alternative (penalty(B) = 0) the interaction equals penalty(A); shrunk by 50%.
#       sd and tau: sqrt(2) x those of penalty(A) (independent A and B components, rho = 0: conservative).
G_EFF = {"massive": 32.04, "ledgar": 17.59, "metatool": 15.41}
N_PLAN = {"massive": 311, "ledgar": 380, "metatool": 366}
A_PLAN = {   # `--plan` output (experiments/results/run6_planning_from_run4.json): mean, item sd, class tau, points
    "gain": {"mean": {"massive": 9.16, "ledgar": 2.50, "metatool": 11.07}, "sd": {"massive": 30.39, "ledgar": 17.80, "metatool": 40.30},
             "tau": {"massive": 5.31, "ledgar": 5.37, "metatool": 12.50}},
    "pen": {"mean": {"massive": 22.43, "ledgar": 4.93, "metatool": 12.23}, "sd": {"massive": 27.41, "ledgar": 19.14, "metatool": 23.61},
            "tau": {"massive": 3.61, "ledgar": 0.71, "metatool": 5.82}},
}
SHRINK = 0.5
PLAN = {
    "P1": {"effect": {k: SHRINK * A_PLAN["gain"]["mean"][k] for k in KEYS}, "sd": A_PLAN["gain"]["sd"], "tau": A_PLAN["gain"]["tau"]},
    "P2": {"effect": {k: SHRINK * A_PLAN["pen"]["mean"][k] for k in KEYS}, "sd": A_PLAN["pen"]["sd"], "tau": A_PLAN["pen"]["tau"]},
    "P3": {"effect": {k: SHRINK * A_PLAN["pen"]["mean"][k] for k in KEYS},
           "sd": {k: math.sqrt(2) * A_PLAN["pen"]["sd"][k] for k in KEYS}, "tau": {k: math.sqrt(2) * A_PLAN["pen"]["tau"][k] for k in KEYS}},
}


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _z(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _phi(mid) < 1 - p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def power_table() -> list[dict]:
    """Normal approximation under dataset-stratified class clustering, as Run 4: per-dataset SE = sqrt(sd^2/n + tau^2/G_eff),
    pooled SE = sqrt(sum SE_d^2) / 3. One-sided tests at alpha/3 (Bonferroni, a lower bound for Holm), alpha/2 and alpha;
    P3 two-sided (alpha/6, alpha/4, alpha/2 per side)."""
    m = len(TESTS)
    out = []
    for t, p in PLAN.items():
        if not p["effect"]:
            continue
        se = math.sqrt(sum(p["sd"][k] ** 2 / N_PLAN[k] + p["tau"][k] ** 2 / G_EFF[k] for k in KEYS)) / len(KEYS)
        e = float(np.mean([p["effect"][k] for k in KEYS]))
        two = t == "P3"
        levels = {"bonf": ALPHA / m, "a2": ALPHA / 2, "holm_last": ALPHA}
        row = {"test": t, "effect": e, "se": se, "z": abs(e) / se}
        for nm, a in levels.items():
            row["power_" + nm] = _phi(abs(e) / se - _z(a / 2 if two else a))
        row["mde80_bonf"] = (_z(levels["bonf"] / 2 if two else levels["bonf"]) + _z(0.2)) * se
        out.append(row)
    if "P3" in PLAN and PLAN["P3"]["effect"]:
        se3 = next(r["se"] for r in out if r["test"] == "P3")
        # TOST at +-EQ_MARGIN when the true interaction is 0 (label-learning alternative)
        out.append({"test": f"P3 TOST +-{100 * EQ_MARGIN:.1f} (if true interaction = 0)", "effect": 0.0, "se": se3,
                    "z": 100 * EQ_MARGIN / se3, "power_bonf": max(0.0, 2 * _phi(100 * EQ_MARGIN / se3 - _z(ALPHA)) - 1),
                    "power_a2": float("nan"), "power_holm_last": float("nan"), "mde80_bonf": float("nan")})
    return out


def print_power(log=print) -> None:
    log(f"{'test':<34}{'effect':>8}{'SE':>7}{'z':>6}{'pow a/3':>9}{'a/2':>6}{'a':>6}{'MDE80':>7}")
    for r in power_table():
        log(f"{r['test']:<34}{r['effect']:>+8.2f}{r['se']:>7.2f}{r['z']:>6.2f}{r['power_bonf']:>9.2f}"
            f"{r['power_a2']:>6.2f}{r['power_holm_last']:>6.2f}{r['mde80_bonf']:>7.2f}")


# ============================================================================================ freeze checks and runs

def _fm6():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest_run6 as FM6
    finally:
        sys.path.pop(0)
    return FM6


def chain_ok(log=print) -> dict:
    st = R4.freeze_status()
    ok4, pr4, man4 = st["run4"]
    log(f"Run 4 manifest: {'OK ' + Path(man4.get('_path', '')).name if ok4 else 'NOT VERIFIED (' + (pr4[0] if pr4 else '?') + ')'}")
    for nm in ("run3", "gate2"):
        log(f"{nm} manifest: {'OK' if st[nm][0] else 'NOT VERIFIED (' + (st[nm][1][0] if st[nm][1] else '?') + ')'}")
    log(f"Gate manifest: {'frozen files unchanged' if st['gate'][0] else 'FROZEN GATE FILES CHANGED: ' + '; '.join(st['gate'][1][:5])}")
    probs = []
    if not ok4:
        probs.append("the Run 4 freeze manifest does not verify:\n  " + "\n  ".join(pr4[:30]))
    for nm in ("run3", "gate2"):
        if not st[nm][0]:
            probs.append(f"the {nm} freeze manifest does not verify")
    if not st["gate"][0]:
        probs.append("a frozen Gate file changed or is missing")
    return {"ok": not probs, "problems": probs}


def rows_from_cache(bd: Bundle, cache, only=None) -> dict:
    spec = models()[ALIAS]
    out = {}
    for aid, t in bd.techs.items():
        if only is not None and not only(ARM[aid]):
            continue
        _tasks, rows = build_tasks(t, {}, bd.items[ARM[aid].dataset])
        ok = []
        for r in rows:
            rec = {}
            for side in ("c", "t"):
                arm = r[side]
                got = [cache.get(cache_key(spec.model_id, rq, arm.rep)) for rq in arm.reqs]
                if any(x is None for x in got):
                    break
                rec["p" + side] = arm.combine([x.probs for x in got])
                rec["tok" + side] = sum(x.input_tokens for x in got)
            else:
                ok.append({k: v for k, v in r.items() if k not in ("c", "t")} | rec)
        out[aid] = ok
    return out


async def _run(bd: Bundle, cap: float, mock: bool, only=None, log=print) -> None:
    from ..backends import make_backend
    from ..budget import BudgetGuard
    from ..cache import Cache
    from ..runner import run_tasks
    from ..screen import STAGE
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    before = cache.total_spend()

    async def one(aid: str, t: Technique):
        be = make_backend(models()[ALIAS], mock=mock)
        tasks, _ = build_tasks(t, {}, bd.items[ARM[aid].dataset])
        try:
            return await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=24, cell_cap_usd=cap)
        finally:
            await be.aclose()

    try:
        sel = [(aid, t) for aid, t in bd.techs.items() if only is None or only(ARM[aid])]
        res = await asyncio.gather(*(one(aid, t) for aid, t in sel), return_exceptions=True)
        for (aid, _t), r in zip(sel, res):
            if isinstance(r, Exception):
                log(f"{aid:<28} ERROR {type(r).__name__}: {str(r)[:300]}")
        cache.flush()
        log(f"spent in this run ${cache.total_spend() - before:.4f}; ledger ${cache.total_spend():.3f}" + (" (MOCK ledger)" if mock else ""))
    finally:
        cache.close()


PILOT_PER_DATASET = 3


def pilot_tasks(bd: Bundle) -> list:
    """The PILOT_PER_DATASET longest unique placement-B requests of each dataset (the instruction field carries up to 20
    examples; LEDGAR clauses are long). Sent first in --live: any failure stops the run before the full send."""
    mid = models()[ALIAS].model_id
    out = []
    for k in KEYS:
        uniq = {}
        for _aid, tasks in all_tasks(bd, lambda a, k=k: a.paid and a.dataset == k):
            for tk in tasks:
                if is_b(tk.request):
                    uniq.setdefault(cache_key(mid, tk.request, tk.rep), tk)
        out += sorted(uniq.values(), key=lambda tk: -len(tk.request.instructions))[:PILOT_PER_DATASET]
    return out


def max_instruction_chars(bd: Bundle) -> dict:
    return {k: max(len(tk.request.instructions) for tk in pilot_tasks(bd) if tk.tag["item_id"] in {it.id for it in bd.items[k]})
            for k in KEYS}


async def _pilot(bd: Bundle, mock: bool, log=print) -> bool:
    from ..backends import make_backend
    from ..budget import BudgetGuard
    from ..cache import Cache
    from ..runner import run_tasks
    from ..screen import STAGE
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    be = make_backend(models()[ALIAS], mock=mock)
    tasks = pilot_tasks(bd)
    mid = models()[ALIAS].model_id
    try:
        try:
            await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=4, cell_cap_usd=0.05)
        except Exception as e:      # noqa: BLE001
            log(f"PILOT ERROR {type(e).__name__}: {str(e)[:300]}")
        cache.flush()
        got = [cache.get(cache_key(mid, tk.request, tk.rep)) for tk in tasks]
        ok = all(r is not None and set(r.probs) == set(tk.request.criteria) for r, tk in zip(got, tasks))
        log(f"pilot: {sum(r is not None for r in got)}/{len(tasks)} longest placement-B requests answered "
            f"(instruction up to {max(len(tk.request.instructions) for tk in tasks):,} chars); "
            f"every answer covers every option: {ok}")
        return ok
    finally:
        await be.aclose()
        cache.close()


def _ledger() -> float:
    import sqlite3
    p = data_dir() / "cache.sqlite"
    db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
    try:
        return float(db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0])
    finally:
        db.close()


def live_guards(bd: Bundle, dig: dict, cache) -> list[str]:
    """Refusal reasons for --live / --analyze beyond the manifests."""
    probs = []
    fz = frozen_items()
    for k in KEYS:
        if [it.id for it in bd.items[k]] != fz["datasets"][k]["ids"]:
            probs.append(f"{k}: the Run 6 item list recomputed now differs from the frozen list")
    for nm in ("A_and_bare", "B_new", "A_resend_new"):
        if dig[nm]["sha256"] != fz["request_digests"][nm]["sha256"]:
            probs.append(f"the {nm} request digest differs from the frozen one (a request changed after the freeze)")
    miss = sum(cache.get(x) is None for x in dig["_akeys"])
    if miss:
        probs.append(f"{miss} placement-A or bare requests are not cached: Run 6 never pays for A or bare calls")
    return probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="cache read-only: items, design checks, power, cost (default)")
    g.add_argument("--plan", action="store_true", help="planning values from the Run 4 cache (no API call)")
    g.add_argument("--live", action="store_true", help="PAID: verify the freezes, send the placement-B requests, score")
    g.add_argument("--analyze", action="store_true", help="verify the freezes, score from the cache only")
    g.add_argument("--mock", action="store_true", help="free smoke test: mock backend, cache_mock.sqlite")
    ap.add_argument("--write-items", action="store_true", help="with --dry: write registry_post/run6/run6_items.json")
    ap.add_argument("--items", type=int, default=None, help="--mock only: first N items per dataset")
    ap.add_argument("--manifest", default="", help="Run 6 manifest (default: latest registry_post/freeze/manifest_run6_*.json)")
    ap.add_argument("--max-usd", type=float, default=2.5, help="--live refuses when the calibrated estimate exceeds this")
    ap.add_argument("--cap", type=float, default=0.25, help="per-arm USD cap passed to the runner (formula estimate)")
    ap.add_argument("--out-dir", default="", help="results directory (default experiments/results)")
    a = ap.parse_args(argv)
    if not (a.live or a.analyze or a.mock or a.plan):
        a.dry = True
    if a.items and not a.mock:
        ap.error("--items is only for --mock: the pre-registered run uses all 1,057 items")
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    ch = chain_ok()
    if not ch["ok"]:
        raise SystemExit("REFUSED (labels of the Run 4 items are unsealed only through the verified Run 4 chain): "
                         + "\nREFUSED: ".join(ch["problems"]))
    if a.plan:
        bd = assemble()
        plan_from_run4(bd, out_dir / "run6_planning_from_run4.json")
        return 0
    if a.dry:
        bd = assemble()
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        print("design checks (placement, identity with Run 4, cache):")
        chk = design_checks(bd, cache)
        example_requests(bd)
        print(f"  longest placement-B instruction per dataset (chars; the --live pilot sends the {PILOT_PER_DATASET} longest "
              f"per dataset first): {max_instruction_chars(bd)}")
        if a.write_items:
            print(f"wrote {write_items_json(bd, chk['digests']).relative_to(ROOT).as_posix()}")
        est = estimate(bd, cache, cost_calib(bd, cache))
        cache.close()
        print_estimate(est)
        print("power under dataset-stratified class clustering (planning values of preregistration_run6.md, Appendix C):")
        print_power()
        print(f"design checks {'OK' if chk['ok'] else 'FAILED'}; ledger now ${_ledger():.3f}")
        return 0 if chk["ok"] else 1
    if a.mock:
        bd = assemble(a.items)
        if not asyncio.run(_pilot(bd, mock=True)):
            raise SystemExit("mock pilot failed")
        asyncio.run(_run(bd, 10.0, mock=True))
        cache = GS.ROCache(data_dir() / "cache_mock.sqlite")
        rows = rows_from_cache(bd, cache)
        cache.close()
        analyse(bd, rows, out_dir, suffix="_mock")
        print("MOCK run: mock responses on the real items; the numbers mean nothing (code path check only)")
        return 0
    FM6 = _fm6()
    ok6, pr6, man6 = FM6.verify(a.manifest or None)
    print(f"Run 6 manifest: {'OK ' + Path(man6.get('_path', '')).name if ok6 else 'NOT VERIFIED (' + (pr6[0] if pr6 else '?') + ')'}")
    if not ok6:
        raise SystemExit("REFUSED: the Run 6 freeze manifest does not verify:\n  " + "\n  ".join(pr6[:30]))
    bd = assemble()
    dig = request_digests(bd)
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    probs = live_guards(bd, dig, cache)
    if a.analyze:
        for p_ in probs:
            print("WARNING " + p_)
        rows = rows_from_cache(bd, cache)
        cache.close()
        analyse(bd, rows, out_dir)
        return 0
    led = _ledger()
    ceil = os.environ.get("JPL_SPEND_CEILING_USD")
    if not ceil:
        probs.append("JPL_SPEND_CEILING_USD is not set (scripts/run_run6.sh sets it to ledger + 3)")
    elif float(ceil) > led + LEDGER_HEADROOM + 0.01:
        probs.append(f"JPL_SPEND_CEILING_USD ${float(ceil):.2f} is above ledger ${led:.2f} + {LEDGER_HEADROOM}")
    if probs:
        cache.close()
        raise SystemExit("REFUSED: " + "\nREFUSED: ".join(probs))
    load_env()
    est = estimate(bd, cache, cost_calib(bd, cache))
    cache.close()
    print_estimate(est)
    if est["total_usd"] > a.max_usd:
        raise SystemExit(f"REFUSED: estimate ${est['total_usd']:.2f} exceeds --max-usd {a.max_usd}")
    if not asyncio.run(_pilot(bd, mock=False)):
        raise SystemExit("REFUSED: the pilot (longest placement-B requests) failed; nothing else was sent")
    asyncio.run(_run(bd, a.cap, mock=False, only=lambda x: x.paid))
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    rows = rows_from_cache(bd, cache)
    cache.close()
    analyse(bd, rows, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
