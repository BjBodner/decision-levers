"""Run 7: three small pre-registered experiments on Jev 1.13 (internal freeze; never deposited). One stage, one launch.

  E6  placement confounds of Run 6's description-specific amplification (Run 6 items, MASSIVE + LEDGAR, where Run 6
      found it). New placements of the SAME (text, label) pairs, for the four requests the penalty uses (dist k, same k,
      k = 2, 3):
        Aeq  placement A with EVERY option description padded with a neutral filler to the same length L (L = the longest
             A description of that request): the rival's description is no longer longer than the others;
        Bn   placement B (the Run 6 block) with EVERY option description = the same neutral filler of length L: non-empty,
             length-matched descriptions on every option, the examples outside them;
        Bg   the A description strings moved, unchanged, into one block in the instruction ('- <option>: Examples: ...'):
             same text, same grouping, the option name written once per option (as in A), not inside the descriptions.
      A (Run 4) and B (Run 6) are cached and never re-sent.
  E5  persona and politeness prefixes (the 10 Run 3 stimuli) on HARD items: Run 4 X1 items of MASSIVE and MetaTool whose
      cached bare top-1 probability (mean over paraphrases 0, 1) is below 0.7 (label-free selection). Control = the bare
      request re-sent NOW twice (rep 1, rep 2), interleaved with the wrappers (no drift, no selection regression).
  E7  realistic share mismatch on the CFPB time split (Run 4): stated true 2026 shares vs stated stale 2025 shares (the
      previous year's window) and shares from a small labelled 2026 sample (n = 100, add-one); post hoc label-free EM
      correction of the cached bare call (free).

Family (Holm over 7 tests, alpha 0.05; E7 p-values doubled first: 8 classes, the class bootstrap runs about 2x liberal):
  E5a acc IUT-TOST +-2   E5b log p_gold IUT-TOST +-0.10   E6a pen(Aeq) - pen(Bn) > 0   E6b pen(A) - pen(Bg) > 0
  E7a S_stale - S_true < 0   E7b |S_small - S_true| < 1.5 (TOST)   E7c PH_em - S_true > -1.5 (non-inferior)
Pre-registration: reports/preregistration_run7.md (LOCAL, never deposited).

    python -m jev_prompt_lab.stages.run7 --plan                  # planning values from the cache (no API call)
    python -m jev_prompt_lab.stages.run7 --dry                   # cache read-only: items, checks, power, cost
    python -m jev_prompt_lab.stages.run7 --dry --write-items     # also write registry_post/run7/run7_items.json
    python -m jev_prompt_lab.stages.run7 --mock --items 30 --out-dir <scratch>   # free: mock backend, cache_mock.sqlite
    python -m jev_prompt_lab.stages.run7 --live --max-usd 5.0    # PAID; refuses unless every manifest verifies
    python -m jev_prompt_lab.stages.run7 --analyze               # cache-only re-score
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
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..budget import cost_usd, estimate_tokens
from ..cache import cache_key
from ..config import ROOT, data_dir, load_env, models
from ..runner import Task
from ..screen import LOGP_FLOOR
from . import gate as GS
from . import run4 as R4
from . import run6 as R6

ALIAS = "jev-1.13"
PARAS = 2
ALPHA = 0.05
B = 20000
B_SEC = 10000
BOOT_SEED = 20261115
LEDGER_HEADROOM = 6.0           # --live refuses unless JPL_SPEND_CEILING_USD <= ledger + 6
RESULTS = ROOT / "experiments" / "results"
POST = ROOT / "registry_post" / "run7"
ITEMS_JSON = POST / "run7_items.json"

# ---------------------------------------------------------------------------------------------------------- E6
E6_KEYS = ("massive", "ledgar")
E6_KS = (2, 3)
E6_NEW = ("Aeq", "Bn", "Bg")
E6_ALL = ("A", "B") + E6_NEW
FILL_UNIT = "No further notes."
GROUP_HEAD = "\n\nExamples by option:\n"
E6_EQ = 0.032                   # secondary TOST on pen(Bn) - pen(B): +-3.2 points (half of Run 6's P3, 6.4)
# ---------------------------------------------------------------------------------------------------------- E5
E5_KEYS = ("massive", "metatool")
E5_THRESH = 0.7
E5_REPS = (1, 2)
E5_ACC_M = 0.02                 # primary: +-2 accuracy points (Don't 1's margin)
E5_ACC_M1 = 0.01                # secondary: +-1 point (the margin the review asked about)
E5_LP_M = 0.10                  # primary: +-0.10 nats in mean log p_gold (floor 0.005)
# ---------------------------------------------------------------------------------------------------------- E7
TS = R4.TS
E7_N_CAL = 100
E7_CAL_SEED = "run7/e7/calibration"
E7_STATED = ("S_true", "S_stale", "S_small", "S_em")
E7_NI = 0.015
E7_SMALL_CLUSTER_FACTOR = 2.0   # p doubled for the E7 tests (8 classes; round 16: class bootstrap about 2x liberal)

PILOT_N = 20


# ============================================================================================ request builders

def filler(n: int) -> str:
    """Exactly n characters of the neutral filler 'No further notes. No further notes. ...' (cut at n, mid-word allowed)."""
    if n <= 0:
        return ""
    unit = FILL_UNIT + " "
    return (unit * (n // len(unit) + 1))[:n]


def place_aeq(b, ex: dict):
    """Placement A, then every option description padded to L = the longest A description of the request: an option with
    examples keeps 'Examples: ...' and gets ' ' + filler; an option without examples gets the filler alone."""
    crit = R6.place_a(b, ex).criteria
    L = max(len(d or "") for d in crit.values())
    out = {}
    for o, d in crit.items():
        d = d or ""
        if not d:
            out[o] = filler(L)
        elif len(d) < L:
            out[o] = d + " " + filler(L - len(d) - 1)
        else:
            out[o] = d
    return replace(b, criteria=out), L


def place_bn(b, ex: dict, L: int):
    """Placement B (Run 6's block), with every option description = the same filler of length L (the Aeq length)."""
    rb = R6.place_b(b, ex)
    return replace(rb, criteria={o: filler(L) for o in rb.criteria})


def place_bg(b, ex: dict):
    """The A description strings, unchanged, as one block in the instruction; option descriptions as in the bare request:

        <instruction>

        Examples by option:
        - <option>: Examples: "t1"; "t2"; "t3"

    Options in the request's own order (A's order); one line per option with examples."""
    if not ex:
        return b
    crit = R6.place_a(b, ex).criteria
    lines = [f"- {o}: {crit[o]}" for o in b.criteria if ex.get(o)]
    return replace(b, instructions=f"{b.instructions}{GROUP_HEAD}" + "\n".join(lines))


def wrap(b, prefix: str):
    """Run 3's wrapper: prefix + ' ' + instruction (stages/run3.phr_arm)."""
    return replace(b, instructions=f"{prefix} {b.instructions}")


def with_shares(b, shares: dict):
    from .r8_retrieval import prior_sentence, with_sentence
    return replace(b, instructions=with_sentence(b.instructions, prior_sentence(shares)))


def levers() -> dict:
    from . import run3 as R3
    return R3._levers()


def em_prior(P: np.ndarray, base: np.ndarray, iters: int = 500, tol: float = 1e-10) -> np.ndarray:
    """Saerens et al. (2002) EM, as experiments/analysis_r15.em_prior (label-free)."""
    q = base.copy()
    for _ in range(iters):
        post = P * (q / np.maximum(base, 1e-12))[None, :]
        post = post / np.maximum(post.sum(1, keepdims=True), 1e-300)
        qn = post.mean(0)
        if np.abs(qn - q).max() < tol:
            q = qn
            break
        q = qn
    return q


def post_hoc(p: dict, shares: dict) -> dict:
    """The paper's 'apply the shares after the call': p(o) * share(o), renormalised (uniform base)."""
    q = {o: p.get(o, 0.0) * shares.get(o, 0.0) for o in p}
    z = sum(q.values())
    return {o: v / z for o, v in q.items()} if z > 0 else dict(p)


# ============================================================================================ assembly

@dataclass
class Cell:
    exp: str
    key: str
    item: str
    para: int
    name: str
    rep: int
    paid: bool
    gold: str
    ck: str = ""
    tok: int = 0


@dataclass
class Bundle7:
    bd6: object = None
    e6_items: dict = field(default_factory=dict)
    e5_items: dict = field(default_factory=dict)
    e5_margin: dict = field(default_factory=dict)
    e7_ns: object = None
    e7_items: list = field(default_factory=list)       # evaluation items
    e7_cal: list = field(default_factory=list)         # calibration ids (labels used for S_small only)
    shares: dict = field(default_factory=dict)
    items_by: dict = field(default_factory=dict)       # (exp, key) -> {id: Item}
    cells: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


def _cfpbt(log=print):
    """The Run 4 time-split items and namespace without a stream pass (the sealed memo), with the gold labels that Run 4
    recorded on its own observations (unsealed by Run 4's pre-registered analysis), exactly as analysis_r15.cmd_ts."""
    from ..datasets import run4 as D4
    from .r8_retrieval import make_ns
    meta = json.loads((RESULTS / "run4_run_meta.json").read_text(encoding="utf-8"))["datasets"][TS]
    D4._DEV_OPTS[:] = sorted(meta["pool_window_counts"])        # prod.cfpb's opts are sorted(keep): the same list
    fz = R4.frozen_items()["datasets"][TS]
    st = D4.build_cfpbt(frozen_ids=fz["fresh_ids"], unseal=False)
    c = GS.ROCache(data_dir() / "cache.sqlite")
    gold = {}
    for (tag,) in c.db.execute("SELECT tag FROM obs WHERE stage='S1' AND alias=? AND tag LIKE ?",
                               (ALIAS, '%"tech": "R4_cfpbt_dense"%')):
        d = json.loads(tag)
        gold[d["item_id"]] = d["gold"]
    items = [replace(it, gold=gold[it.id]) for it in st.items if it.id in gold][: R4.N_TS]
    ns = make_ns(st.dev, "tfidf")
    ns.items = list(items)
    tot = sum(meta["pool_window_counts"].values())
    stale = {o: meta["pool_window_counts"].get(o, 0) / tot for o in st.dev["opts"]}
    log(f"[{TS}] Run 4 time-split items with cached Run 4 labels: {len(items)}; options {len(st.dev['opts'])}")
    return ns, items, stale, c


def assemble(n_items: int | None = None, log=print, cache=None) -> Bundle7:
    b7 = Bundle7()
    bd6 = R6.assemble(log=log)
    b7.bd6 = bd6
    mid = models()[ALIAS].model_id
    own = cache is None
    cache = cache or GS.ROCache(data_dir() / "cache.sqlite")
    # E6: the Run 6 items of the E6 datasets
    for k in E6_KEYS:
        b7.e6_items[k] = list(bd6.items[k])[: (n_items or 10 ** 9)]
    # E5: Run 4 fresh items with both cached bare calls; cached bare top-1 (mean over paraphrases) < 0.7. Label-free.
    for k in E5_KEYS:
        ns = bd6.ns[k]
        sel, tops, n_cached = [], {}, 0
        for it in ns.items:
            recs = [cache.get(cache_key(mid, ns.base(it, p), 0)) for p in range(PARAS)]
            if any(r is None for r in recs):
                continue
            n_cached += 1
            t = float(np.mean([max(r.probs.values()) for r in recs]))
            tops[it.id] = t
            if t < E5_THRESH:
                sel.append(it)
        b7.e5_items[k] = sel[: (n_items or 10 ** 9)]
        b7.e5_margin[k] = {it.id: tops[it.id] for it in b7.e5_items[k]}
        b7.info[f"e5_{k}"] = {"run4_items": len(ns.items), "bare_cached_both_paras": n_cached, "selected": len(sel),
                              "classes_selected": len({it.gold for it in sel})}
        log(f"[E5 {k}] Run 4 items {len(ns.items)}, bare cached on both paraphrases {n_cached}, bare top-1 < {E5_THRESH}: "
            f"{len(sel)} ({len({it.gold for it in sel})} classes)" + (f" -> first {len(b7.e5_items[k])}" if n_items else ""))
    # E7: the CFPB time split; 100 seeded calibration items (their labels give S_small); the rest are evaluated
    ns7, items7, stale, c7 = _cfpbt(log)
    c7.db.close()
    ids = [it.id for it in items7]
    cal = set(random.Random(E7_CAL_SEED).sample(ids, E7_N_CAL))
    ev = [it for it in items7 if it.id not in cal]
    b7.e7_ns, b7.e7_cal = ns7, sorted(cal, key=ids.index)
    b7.e7_items = ev[: (n_items or 10 ** 9)]
    opts = list(ns7.opts)
    gold_ev = Counter(it.gold for it in ev)
    true = {o: gold_ev.get(o, 0) / len(ev) for o in opts}
    gc = Counter(it.gold for it in items7 if it.id in cal)
    small = {o: (gc.get(o, 0) + 1) / (E7_N_CAL + len(opts)) for o in opts}
    P = []
    for it in ev:
        recs = [cache.get(cache_key(mid, ns7.base(it, p), 0)) for p in range(PARAS)]
        if all(r is not None for r in recs):
            P.append(np.mean([[r.probs.get(o, 0.0) for o in opts] for r in recs], 0))
    q = em_prior(np.array(P), np.full(len(opts), 1 / len(opts))) if P else np.full(len(opts), 1 / len(opts))
    b7.shares = {"S_true": true, "S_stale": stale, "S_small": small, "S_em": {o: float(x) for o, x in zip(opts, q)}}
    tv = lambda s: 0.5 * sum(abs(s[o] - true[o]) for o in opts)  # noqa: E731
    b7.info["e7"] = {"items": len(items7), "calibration": len(cal), "evaluated": len(ev),
                     "tv_to_true": {nm: round(tv(s), 4) for nm, s in b7.shares.items()}, "em_on_items": len(P)}
    log(f"[E7 {TS}] items {len(items7)}: calibration {len(cal)}, evaluated {len(ev)}; TV distance to the true shares: "
        + ", ".join(f"{nm} {tv(s):.3f}" for nm, s in b7.shares.items()))
    if own:
        cache.db.close()
    b7.items_by = {("E6", k): {it.id: it for it in b7.e6_items[k]} for k in E6_KEYS}
    b7.items_by.update({("E5", k): {it.id: it for it in b7.e5_items[k]} for k in E5_KEYS})
    b7.items_by[("E7", TS)] = {it.id: it for it in b7.e7_items}
    for g in groups():
        for c, rq in gen_cells(b7, *g):
            c.ck, c.tok = cache_key(mid, rq, c.rep), estimate_tokens(rq, mid)
            b7.cells.append(c)
    return b7


def groups() -> list[tuple[str, str]]:
    return [("E6", k) for k in E6_KEYS] + [("E5", k) for k in E5_KEYS] + [("E7", TS)]


def gen_cells(b7: Bundle7, exp: str, key: str):
    """Yield (Cell, Request) for one (experiment, dataset). Requests are rebuilt on demand (LEDGAR padded ones are long)."""
    if exp == "E6":
        ns, plans = b7.bd6.ns[key], b7.bd6.plans[key]
        for it in b7.e6_items[key]:
            pl = plans[it.id]
            for para in range(PARAS):
                b = ns.base(it, para)
                for kk in E6_KS:
                    for v in ("dist", "same"):
                        ex = R6.x3_examples(pl, v, kk)
                        raeq, L = place_aeq(b, ex)
                        reqs = {"A": R6.place_a(b, ex), "B": R6.place_b(b, ex), "Aeq": raeq, "Bn": place_bn(b, ex, L),
                                "Bg": place_bg(b, ex)}
                        for P in E6_ALL:
                            yield Cell("E6", key, it.id, para, f"{P}_{v}{kk}", 0, P in E6_NEW, it.gold), reqs[P]
    elif exp == "E5":
        ns, lev = b7.bd6.ns[key], levers()
        for it in b7.e5_items[key]:
            for para in range(PARAS):
                b = ns.base(it, para)
                yield Cell("E5", key, it.id, para, "bare0", 0, False, it.gold), b
                for r in E5_REPS:
                    yield Cell("E5", key, it.id, para, f"bare{r}", r, True, it.gold), b
                for _lever, stims in lev.items():
                    for sid, text in stims.items():
                        yield Cell("E5", key, it.id, para, f"W_{sid}", 0, True, it.gold), wrap(b, text)
    elif exp == "E7":
        ns = b7.e7_ns
        for it in b7.e7_items:
            for para in range(PARAS):
                b = ns.base(it, para)
                yield Cell("E7", key, it.id, para, "bare", 0, False, it.gold), b
                for nm in E7_STATED:
                    yield Cell("E7", key, it.id, para, nm, 0, True, it.gold), with_shares(b, b7.shares[nm])
    else:
        raise ValueError(exp)


def tag_of(c: Cell, rq) -> dict:
    from .s0_smoke import req_hash
    return {"tech": f"R7_{c.exp}_{c.key}_{c.name}", "arm": "t", "k": 0, "item_id": c.item, "para": c.para, "gold": c.gold,
            "rep": c.rep, "req": req_hash(rq)}


def request_digests(b7: Bundle7) -> dict:
    out = {}
    for exp in ("E5", "E6", "E7"):
        cached = {c.ck for c in b7.cells if c.exp == exp and not c.paid}
        new = {c.ck for c in b7.cells if c.exp == exp and c.paid}
        h = lambda s: {"n": len(s), "sha256": hashlib.sha256("\n".join(sorted(s)).encode()).hexdigest()}  # noqa: E731
        out[f"{exp}_cached"], out[f"{exp}_new"] = h(cached), h(new)
    return out


def frozen_items() -> dict:
    if not ITEMS_JSON.exists():
        raise SystemExit(f"{ITEMS_JSON.relative_to(ROOT).as_posix()} is missing: run --dry --write-items before freezing")
    return json.loads(ITEMS_JSON.read_text(encoding="utf-8"))


def write_items_json(b7: Bundle7) -> Path:
    from .r8_retrieval import prior_sentence
    st6 = R6._fm6().verify(None)
    data = {"schema": 1, "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "note": "Run 7 items, stimuli and request digests, written by stages/run7.py --dry before any Run 7 request.",
            "run6_manifest": {"file": Path(st6[2].get("_path", "")).name, "aggregate_sha256": st6[2].get("aggregate_sha256")},
            "e6": {k: [it.id for it in b7.e6_items[k]] for k in E6_KEYS},
            "e5": {k: [it.id for it in b7.e5_items[k]] for k in E5_KEYS},
            "e5_bare_top1": {k: {i: round(v, 4) for i, v in b7.e5_margin[k].items()} for k in E5_KEYS},
            "e7_eval": [it.id for it in b7.e7_items], "e7_calibration": list(b7.e7_cal),
            "e7_shares": {nm: {o: round(v, 6) for o, v in s.items()} for nm, s in b7.shares.items()},
            "e7_share_sentences": {nm: prior_sentence(s) for nm, s in b7.shares.items()},
            "filler_unit": FILL_UNIT, "group_head": GROUP_HEAD, "stimuli": levers(), "info": b7.info,
            "request_digests": request_digests(b7)}
    POST.mkdir(parents=True, exist_ok=True)
    ITEMS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return ITEMS_JSON


# ============================================================================================ checks and cost

def design_checks(b7: Bundle7, cache, log=print) -> dict:
    from ..types import changed_points
    out = {"ok": True}
    n = Counter()
    for g in groups():
        exp, key = g
        bare = None
        for c, rq in gen_cells(b7, exp, key):
            n[(exp, "cells")] += 1
            if exp == "E6":
                if c.name.startswith("A_"):
                    a_req, bare = rq, b7.bd6.ns[key].base(b7.items_by[("E6", key)][c.item], c.para)
                elif c.name.startswith("B_"):
                    b_req = rq
                elif c.name.startswith("Aeq_"):
                    Ls = {len(d) for d in rq.criteria.values()}
                    n[("E6", "aeq_equal_len")] += len(Ls) == 1
                    n[("E6", "aeq_keeps_A_text")] += all((rq.criteria[o] or "").startswith(d) for o, d in a_req.criteria.items() if d)
                    n[("E6", "aeq_points")] += changed_points(bare, rq) <= {"option_descriptions"}
                    L_aeq = Ls.pop() if len(Ls) == 1 else -1
                    n[("E6", "aeq_n")] += 1
                elif c.name.startswith("Bn_"):
                    n[("E6", "bn_len_eq_aeq")] += {len(d) for d in rq.criteria.values()} == {L_aeq}
                    n[("E6", "bn_block_eq_B")] += rq.instructions == b_req.instructions and rq.state == b_req.state \
                        and list(rq.criteria) == list(b_req.criteria) and len(set(rq.criteria.values())) == 1
                elif c.name.startswith("Bg_"):
                    lines = [f"- {o}: {d}" for o, d in a_req.criteria.items() if d]
                    n[("E6", "bg_lines_eq_A")] += rq.instructions == bare.instructions + GROUP_HEAD + "\n".join(lines)
                    n[("E6", "bg_points")] += changed_points(bare, rq) == {"instructions"}
            elif exp == "E5" and c.name.startswith("W_"):
                bb = b7.bd6.ns[key].base(b7.items_by[("E5", key)][c.item], c.para)
                n[("E5", "wrap_points")] += changed_points(bb, rq) == {"instructions"} and rq.instructions.endswith(" " + bb.instructions)
                n[("E5", "wrap_n")] += 1
            elif exp == "E7" and c.name.startswith("S_"):
                bb = b7.e7_ns.base(b7.items_by[("E7", key)][c.item], c.para)
                n[("E7", "shares_points")] += changed_points(bb, rq) == {"instructions"}
                n[("E7", "shares_n")] += 1
    m = n[("E6", "aeq_n")]
    for nm in ("aeq_equal_len", "aeq_keeps_A_text", "aeq_points", "bn_len_eq_aeq", "bn_block_eq_B", "bg_lines_eq_A", "bg_points"):
        out[nm] = (n[("E6", nm)], m)
        out["ok"] &= n[("E6", nm)] == m
        log(f"  E6 {nm}: {n[('E6', nm)]:,}/{m:,}")
    out["wrap_points"] = (n[("E5", "wrap_points")], n[("E5", "wrap_n")])
    out["shares_points"] = (n[("E7", "shares_points")], n[("E7", "shares_n")])
    out["ok"] &= out["wrap_points"][0] == out["wrap_points"][1] and out["shares_points"][0] == out["shares_points"][1]
    log(f"  E5 wrapper requests differ from bare only in the instruction (prefix + ' ' + instruction): {out['wrap_points'][0]:,}/{out['wrap_points'][1]:,}")
    log(f"  E7 share requests differ from bare only in the instruction: {out['shares_points'][0]:,}/{out['shares_points'][1]:,}")
    # cache: every cached cell is a hit, no new cell is
    for exp in ("E5", "E6", "E7"):
        ca = {c.ck for c in b7.cells if c.exp == exp and not c.paid}
        nw = {c.ck for c in b7.cells if c.exp == exp and c.paid}
        hc = sum(cache.get(x) is not None for x in ca)
        hn = sum(cache.get(x) is not None for x in nw)
        out[f"{exp}_cached_hits"], out[f"{exp}_new_hits"] = (hc, len(ca)), (hn, len(nw))
        out["ok"] &= hc == len(ca) and hn == 0 and not (ca & nw)
        log(f"  {exp}: cached unique requests that are hits {hc:,}/{len(ca):,} (must be all); new unique requests already "
            f"cached {hn:,}/{len(nw):,} (must be 0)")
    return out


def calib(b7: Bundle7, cache) -> dict:
    """Per dataset: the larger of Run 4's conservative ratio and the largest billed / formula ratio on the cached cells."""
    mx = defaultdict(float)
    seen = set()
    for c in b7.cells:
        if c.paid or c.ck in seen:
            continue
        seen.add(c.ck)
        rec = cache.get(c.ck)
        if rec is not None and c.tok:
            mx[c.key] = max(mx[c.key], rec.input_tokens / c.tok)
    return {k: max(R4.CALIB.get(k, 1.84), mx.get(k, 0.0)) for k in set(c.key for c in b7.cells)}


def cell_type(c: Cell) -> str:
    if c.exp == "E6":
        return c.name.split("_")[0]
    if c.exp == "E5":
        return "bare re-send" if c.name.startswith("bare") and c.rep else "bare (cached)" if c.name.startswith("bare") else "wrapper"
    return c.name


def estimate(b7: Bundle7, cache, cal: dict) -> dict:
    spec = models()[ALIAS]
    rows, seen = {}, set()
    for c in b7.cells:
        r = rows.setdefault((c.exp, c.key, cell_type(c)), {"exp": c.exp, "dataset": c.key, "cells": cell_type(c), "requests": 0,
                                                           "shared": 0, "cached": 0, "new": 0, "tok": 0, "usd_formula": 0.0,
                                                           "calib": cal[c.key], "usd": 0.0})
        r["requests"] += 1
        if c.ck in seen:
            r["shared"] += 1
            continue
        seen.add(c.ck)
        if not c.paid:
            r["cached"] += 1
            continue
        r["new"] += 1
        r["tok"] += c.tok
        u = cost_usd(spec, c.tok)
        r["usd_formula"] += u
        r["usd"] += u * cal[c.key]
    rows = list(rows.values())
    return {"rows": rows, "total_usd": sum(r["usd"] for r in rows), "total_new": sum(r["new"] for r in rows),
            "total_formula": sum(r["usd_formula"] for r in rows),
            "by_exp": {e: sum(r["usd"] for r in rows if r["exp"] == e) for e in ("E5", "E6", "E7")}}


def print_estimate(est: dict, log=print) -> None:
    log(f"{'exp':<4}{'dataset':<10}{'cells':<15}{'requests':>9}{'shared':>8}{'cached':>8}{'new':>8}{'formula tok':>13}{'calib':>7}{'est $':>8}")
    for r in est["rows"]:
        log(f"{r['exp']:<4}{r['dataset']:<10}{r['cells']:<15}{r['requests']:>9,}{r['shared']:>8,}{r['cached']:>8,}{r['new']:>8,}"
            f"{r['tok']:>13,}{r['calib']:>7.2f}{r['usd']:>8.3f}")
    log("by experiment: " + ", ".join(f"{e} ${v:.3f}" for e, v in est["by_exp"].items()))
    log(f"TOTAL: {est['total_new']:,} new requests; formula ${est['total_formula']:.3f}, calibrated ${est['total_usd']:.3f} "
        "(no API call, cache read-only)")


# ============================================================================================ analysis

def fetch(b7: Bundle7, cache) -> dict:
    out = {}
    for c in b7.cells:
        rec = cache.get(c.ck)
        if rec is not None:
            out[(c.exp, c.key, c.item, c.para, c.name)] = rec.probs
    return out


def _hit(p: dict, g: str) -> float:
    return float(max(p, key=p.get) == g)          # first maximum in the response's own option order (stages/gate._hit)


def _lp(p: dict, g: str) -> float:
    return math.log(max(p.get(g, 0.0), LOGP_FLOOR))


def names_of(exp: str) -> list[str]:
    if exp == "E6":
        return [f"{P}_{v}{k}" for P in E6_ALL for k in E6_KS for v in ("dist", "same")]
    if exp == "E5":
        return ["bare0"] + [f"bare{r}" for r in E5_REPS] + [f"W_{s}" for st in levers().values() for s in st]
    return ["bare"] + list(E7_STATED)


def item_cells(b7, R, exp, key, para=None) -> tuple[dict, list[str]]:
    """item -> name -> list over paraphrases of probs; only items complete in every cell of the group."""
    want = names_of(exp)
    paras = range(PARAS) if para is None else [para]
    out, ids = {}, []
    for i in b7.items_by[(exp, key)]:
        d = {}
        ok = True
        for nm in want:
            ps = [R.get((exp, key, i, p, nm)) for p in paras]
            if any(x is None for x in ps):
                ok = False
                break
            d[nm] = ps
        if ok:
            out[i] = d
            ids.append(i)
    return out, ids


def acc(ps: list, g: str) -> float:
    return float(np.mean([_hit(p, g) for p in ps]))


def lpm(ps: list, g: str) -> float:
    return float(np.mean([_lp(p, g) for p in ps]))


# ---- per-experiment item values

def e6_pen(d: dict, g: str, P: str) -> float:
    return float(np.mean([acc(d[f"{P}_dist{k}"], g) - acc(d[f"{P}_same{k}"], g) for k in E6_KS]))


E6_CONTRASTS = {   # name -> (P plus, P minus): pen(plus) - pen(minus)
    "E6a": ("Aeq", "Bn"), "E6b": ("A", "Bg"),
    "length within A: pen(A) - pen(Aeq)": ("A", "Aeq"), "descriptions present within B: pen(Bn) - pen(B)": ("Bn", "B"),
    "name once, grouped: pen(Bg) - pen(B)": ("Bg", "B"), "pen(Aeq) - pen(B)": ("Aeq", "B"), "pen(A) - pen(Bn)": ("A", "Bn"),
    "Run 6 P3 on these items: pen(A) - pen(B)": ("A", "B"), "pen(Aeq) - pen(Bg)": ("Aeq", "Bg"), "pen(Bn) - pen(Bg)": ("Bn", "Bg"),
}


def e6_values(b7, R, key, name, para=None):
    tab, ids = item_cells(b7, R, "E6", key, para)
    its = b7.items_by[("E6", key)]
    if name.startswith("penalty "):
        P = name.split()[1]
        return np.array([e6_pen(tab[i], its[i].gold, P) for i in ids]), ids
    a, b = E6_CONTRASTS[name]
    return np.array([e6_pen(tab[i], its[i].gold, a) - e6_pen(tab[i], its[i].gold, b) for i in ids]), ids


def e5_values(b7, R, key, lever, metric="acc", control="resend", para=None, stim=None):
    """Per item: mean over the lever's stimuli (or one stimulus) and paraphrases of the wrapper minus the control; control =
    mean over the two concurrent re-sends ('resend'), the cached bare call ('cached'), or A/A quantities."""
    tab, ids = item_cells(b7, R, "E5", key, para)
    its = b7.items_by[("E5", key)]
    f = acc if metric == "acc" else lpm
    sids = [stim] if stim else list(levers()[lever]) if lever in ("persona", "polite") else []
    out = []
    for i in ids:
        d, g = tab[i], its[i].gold
        ctl = np.mean([f(d[f"bare{r}"], g) for r in E5_REPS]) if control == "resend" else f(d["bare0"], g)
        if lever == "aa_resend1_vs_cached":
            out.append(f(d["bare1"], g) - f(d["bare0"], g))
        elif lever == "aa_resend2_vs_resend1":
            out.append(f(d["bare2"], g) - f(d["bare1"], g))
        else:
            out.append(float(np.mean([f(d[f"W_{s}"], g) for s in sids])) - ctl)
    return np.array(out), ids


def e7_systems(b7, d: dict) -> dict:
    """System -> list over paraphrases of probs: stated arms as sent, post hoc arms = the bare call times the shares."""
    s = {nm: d[nm] for nm in ("bare",) + E7_STATED}
    for nm in E7_STATED:
        s["PH" + nm[1:]] = [post_hoc(p, b7.shares[nm]) for p in d["bare"]]
    return s


E7_CONTRASTS = {
    "E7a": ("S_stale", "S_true"), "E7b": ("S_small", "S_true"), "E7c": ("PH_em", "S_true"),
    "S_true - bare": ("S_true", "bare"), "S_stale - bare": ("S_stale", "bare"), "S_small - bare": ("S_small", "bare"),
    "S_em - bare": ("S_em", "bare"), "S_em - S_true": ("S_em", "S_true"), "PH_true - S_true": ("PH_true", "S_true"),
    "PH_stale - S_stale": ("PH_stale", "S_stale"), "PH_small - S_small": ("PH_small", "S_small"),
    "PH_em - S_stale": ("PH_em", "S_stale"), "PH_em - bare": ("PH_em", "bare"), "PH_em - S_em": ("PH_em", "S_em"),
    "PH_true - bare": ("PH_true", "bare"), "PH_stale - bare": ("PH_stale", "bare"),
}


def e7_values(b7, R, name, para=None):
    tab, ids = item_cells(b7, R, "E7", TS, para)
    its = b7.items_by[("E7", TS)]
    a, b = E7_CONTRASTS[name]
    out = []
    for i in ids:
        s = e7_systems(b7, tab[i])
        out.append(acc(s[a], its[i].gold) - acc(s[b], its[i].gold))
    return np.array(out), ids


# ---- bootstrap, p-values

def _seed(*parts) -> int:
    return BOOT_SEED + sum(ord(c) * (j + 1) for j, c in enumerate("/".join(map(str, parts)))) % 1000003


def _ci(d, a=0.05):
    return (float(np.quantile(d, a)), float(np.quantile(d, 1 - a))) if len(d) else (float("nan"), float("nan"))


def clusters(b7, exp, key, ids, scheme):
    its = b7.items_by[(exp, key)]
    if scheme == "class":
        return [f"{key}:class:{its[i].gold}" for i in ids]
    return [f"{key}:{its[i].meta.get('cluster', i)}" for i in ids]


def pooled(b7, exp, comps: dict, scheme: str, draws: int, tag: str) -> dict:
    per, dr = {}, []
    for k, (v, ids) in comps.items():
        v = np.asarray(v, float)
        if not len(v):
            continue
        cl = clusters(b7, exp, k, ids, scheme)
        d = GS.boot_means(v, cl, draws=draws, seed=_seed(tag, k, scheme))
        dr.append(d)
        per[k] = {"n": len(v), "clusters": len(set(cl)), "estimate": float(v.mean()), "ci90": _ci(d), "draws": d}
    main = np.mean(dr, axis=0) if dr else np.zeros(0)
    return {"estimate": float(np.mean([p["estimate"] for p in per.values()])) if per else float("nan"), "draws": main,
            "per": per, "n": sum(p["n"] for p in per.values()), "clusters": sum(p["clusters"] for p in per.values())}


def p_value(kind: str, d: np.ndarray, margin: float = 0.0) -> float:
    n = len(d)
    if not n:
        return float("nan")
    lo = (1 + int((d <= 0).sum())) / (n + 1)
    hi = (1 + int((d >= 0).sum())) / (n + 1)
    if kind == "sup":
        return lo
    if kind == "harm":
        return hi
    if kind == "two":
        return min(1.0, 2 * min(lo, hi))
    if kind == "tost":
        return max((1 + int((d <= -margin).sum())) / (n + 1), (1 + int((d >= margin).sum())) / (n + 1))
    if kind == "noninf":
        return (1 + int((d <= -margin).sum())) / (n + 1)
    raise ValueError(kind)


def _strip(res: dict) -> dict:
    return {k: {kk: (list(vv) if kk == "ci90" else vv) for kk, vv in v.items() if kk != "draws"} for k, v in res["per"].items()}


def comps_for(b7, R, test: str, para=None, extra=None) -> tuple[str, dict]:
    """(experiment, dataset -> (values, ids)) of a named estimand."""
    if test in E6_CONTRASTS or test.startswith("penalty "):
        return "E6", {k: e6_values(b7, R, k, test, para) for k in E6_KEYS}
    if test in E7_CONTRASTS:
        return "E7", {TS: e7_values(b7, R, test, para)}
    raise KeyError(test)


TESTS = (   # id, kind, margin, description
    ("E5a", "iut_tost", E5_ACC_M, "hard items: persona AND politeness prefixes each equivalent to the concurrent bare re-send "
     "within +-2 accuracy points (IUT), MASSIVE + MetaTool"),
    ("E5b", "iut_tost", E5_LP_M, "hard items: persona AND politeness each equivalent to the re-send within +-0.10 nats of mean "
     "log p_gold (floor 0.005; IUT)"),
    ("E6a", "sup", 0.0, "the excess one-rival penalty of A survives with non-empty, length-matched descriptions on every option "
     "in both placements: pen(Aeq) - pen(Bn) > 0, MASSIVE + LEDGAR"),
    ("E6b", "sup", 0.0, "the excess needs the option-description field: the same grouped text in the instruction gives a smaller "
     "penalty, pen(A) - pen(Bg) > 0"),
    ("E7a", "harm", 0.0, "stale (2025-window) shares stated cost accuracy against true 2026 shares stated: S_stale - S_true < 0 "
     "(CFPB time split)"),
    ("E7b", "tost", E7_NI, "shares from a 100-item labelled 2026 sample, stated, are equivalent within +-1.5 to the true "
     "shares stated: |S_small - S_true| < 1.5"),
    ("E7c", "noninf", E7_NI, "post hoc label-free EM correction of the bare call is non-inferior (-1.5) to stating the true "
     "shares: PH_em - S_true > -1.5"),
)
FAMILY = tuple(t[0] for t in TESTS)


def score(b7, R, tid, kind, margin, scheme="class", draws=B, para=None) -> dict:
    """One test under one cluster scheme. For the E5 IUT tests the row carries both levers; p = the larger TOST p."""
    if kind == "iut_tost":
        metric = "acc" if tid.startswith("E5a") else "lp"
        levs = {}
        for lev in ("persona", "polite"):
            comps = {k: e5_values(b7, R, k, lev, metric, para=para) for k in E5_KEYS}
            res = pooled(b7, "E5", comps, scheme, draws, f"{tid}/{lev}/{para}")
            levs[lev] = {"estimate": res["estimate"], "ci90": _ci(res["draws"]), "p": p_value("tost", res["draws"], margin),
                         "n": res["n"], "clusters": res["clusters"], "per": _strip(res), "_draws": res["draws"]}
        dec = max(levs, key=lambda l: levs[l]["p"])
        L = levs[dec]
        return {"test": tid, "kind": kind, "margin": margin, "scheme": scheme, "estimate": L["estimate"], "ci90_lo": L["ci90"][0],
                "ci90_hi": L["ci90"][1], "p_raw": L["p"], "n_items": L["n"], "n_clusters": L["clusters"], "deciding_lever": dec,
                "levers": {l: {k: v for k, v in x.items() if k != "_draws"} for l, x in levs.items()}, "per_dataset": L["per"],
                "_draws": L["_draws"]}
    exp, comps = comps_for(b7, R, tid, para)
    res = pooled(b7, exp, comps, scheme, draws, f"{tid}/{para}")
    lo, hi = _ci(res["draws"])
    return {"test": tid, "kind": kind, "margin": margin, "scheme": scheme, "estimate": res["estimate"], "ci90_lo": lo, "ci90_hi": hi,
            "p_raw": p_value(kind, res["draws"], margin), "n_items": res["n"], "n_clusters": res["clusters"],
            "per_dataset": _strip(res), "_draws": res["draws"]}


def _side_ok(kind: str, est: float, margin: float) -> bool:
    if kind == "sup":
        return est > 0
    if kind == "harm":
        return est < 0
    if kind == "noninf":
        return est > -margin
    return abs(est) < margin


def primary_table(b7, R) -> list[dict]:
    rows = []
    for tid, kind, margin, desc in TESTS:
        r = score(b7, R, tid, kind, margin)
        r["desc"] = desc
        r["p_used"] = min(1.0, r["p_raw"] * (E7_SMALL_CLUSTER_FACTOR if tid.startswith("E7") else 1.0))
        g = score(b7, R, tid, kind, margin, scheme="group", draws=B_SEC)
        r["p_group"] = g["p_raw"] * (E7_SMALL_CLUSTER_FACTOR if tid.startswith("E7") else 1.0)
        r["ci90_group"] = [g["ci90_lo"], g["ci90_hi"]]
        q = []
        if kind == "iut_tost":
            bad = [f"{lev} {k} {100 * v['estimate'] if tid == 'E5a' else v['estimate']:+.2f}" for lev, L in r["levers"].items()
                   for k, v in L["per"].items() if not _side_ok("tost", v["estimate"], margin)]
        else:
            bad = [f"{k} {100 * v['estimate']:+.2f}" for k, v in r["per_dataset"].items() if not _side_ok(kind, v["estimate"], margin)]
        if bad and len(r["per_dataset"]) > 1 or (bad and kind == "iut_tost"):
            q.append("not consistent across datasets: " + "; ".join(bad))
        badp = []
        for p in range(PARAS):
            rp = score(b7, R, tid, kind, margin, draws=200, para=p)
            if not _side_ok(kind if kind != "iut_tost" else "tost", rp["estimate"], margin):
                badp.append(f"paraphrase {p} {rp['estimate'] * (100 if tid != 'E5b' else 1):+.2f}")
        if badp:
            q.append("not consistent across paraphrases: " + "; ".join(badp))
        r["qualifiers"] = q
        rows.append(r)
    hm = GS.holm({r["test"]: r["p_used"] for r in rows}, ALPHA)
    for r in rows:
        r.update(hm[r["test"]])
        if r["reject"]:
            word = "equivalent" if r["kind"] in ("iut_tost", "tost") else "confirmed"
        elif r["p_group"] <= r["threshold"]:
            word = "observed (item-level only)"
        else:
            word = "not shown"
        r["decision"] = word + ("".join(f" ({x})" for x in r["qualifiers"]) if r["reject"] and r["qualifiers"] else "")
    return rows


def secondary_rows(b7, R) -> list[dict]:
    out = []
    for tid, kind, margin, desc in TESTS:          # each paraphrase alone (class clusters)
        for p in range(PARAS):
            r = score(b7, R, tid, kind, margin, draws=B_SEC, para=p)
            out.append({**{k: v for k, v in r.items() if not k.startswith("_")}, "analysis": f"paraphrase {p} alone"})
    # E5: the +-1 margin, each stimulus, cached-bare control, A/A
    for scheme in ("class", "group"):
        r = score(b7, R, "E5a", "iut_tost", E5_ACC_M1, scheme=scheme, draws=B_SEC)
        out.append({**{k: v for k, v in r.items() if not k.startswith("_")}, "test": "E5a at +-1 point (secondary)",
                    "analysis": "secondary", "equivalent": r["p_raw"] <= ALPHA})
    for metric in ("acc", "lp"):
        for lev in ("persona", "polite"):
            for ctl in ("resend", "cached"):
                res = pooled(b7, "E5", {k: e5_values(b7, R, k, lev, metric, ctl) for k in E5_KEYS}, "class", B_SEC, f"e5/{metric}/{lev}/{ctl}")
                out.append({"test": f"E5 {lev} - {'re-sent' if ctl == 'resend' else 'cached'} bare ({metric})", "analysis": "secondary",
                            "kind": "two", "estimate": res["estimate"], "ci90_lo": _ci(res["draws"])[0], "ci90_hi": _ci(res["draws"])[1],
                            "p_raw": p_value("two", res["draws"]), "n_items": res["n"], "per_dataset": _strip(res)})
            for sid in levers()[lev]:
                res = pooled(b7, "E5", {k: e5_values(b7, R, k, lev, metric, stim=sid) for k in E5_KEYS}, "class", B_SEC, f"e5/{metric}/{sid}")
                out.append({"test": f"E5 stimulus {sid} ({lev}) - re-sent bare ({metric})", "analysis": "secondary (per stimulus)",
                            "kind": "two", "estimate": res["estimate"], "ci90_lo": _ci(res["draws"])[0], "ci90_hi": _ci(res["draws"])[1],
                            "p_raw": p_value("two", res["draws"]), "n_items": res["n"], "per_dataset": _strip(res)})
        for aa in ("aa_resend1_vs_cached", "aa_resend2_vs_resend1"):
            res = pooled(b7, "E5", {k: e5_values(b7, R, k, aa, metric) for k in E5_KEYS}, "class", B_SEC, f"e5/{metric}/{aa}")
            out.append({"test": f"E5 A/A {aa} ({metric})", "analysis": "secondary (A/A)", "kind": "two", "estimate": res["estimate"],
                        "ci90_lo": _ci(res["draws"])[0], "ci90_hi": _ci(res["draws"])[1], "p_raw": p_value("two", res["draws"]),
                        "n_items": res["n"], "per_dataset": _strip(res)})
    # E6 and E7 secondary contrasts, both cluster schemes
    for nm in list(E6_CONTRASTS) + [f"penalty {P}" for P in E6_ALL] + list(E7_CONTRASTS):
        if nm in FAMILY:
            continue
        for scheme in ("class", "group"):
            exp, comps = comps_for(b7, R, nm)
            res = pooled(b7, exp, comps, scheme, B_SEC, f"sec/{nm}")
            row = {"test": nm, "analysis": "secondary", "scheme": scheme, "kind": "two", "estimate": res["estimate"],
                   "ci90_lo": _ci(res["draws"])[0], "ci90_hi": _ci(res["draws"])[1], "p_raw": p_value("two", res["draws"]),
                   "n_items": res["n"], "n_clusters": res["clusters"], "per_dataset": _strip(res)}
            if nm == "descriptions present within B: pen(Bn) - pen(B)":
                row["tost_p"] = p_value("tost", res["draws"], E6_EQ)
                row["equivalent_pm3.2"] = row["tost_p"] <= ALPHA
            out.append(row)
    return out


def e7_f1(b7, R) -> list[dict]:
    tab, ids = item_cells(b7, R, "E7", TS)
    its = b7.items_by[("E7", TS)]
    opts = list(b7.e7_ns.opts)
    out = []
    systems = ("bare",) + E7_STATED + tuple("PH" + s[1:] for s in E7_STATED)
    for sname in systems:
        f1s, rec_w, accs = [], [], []
        for p in range(PARAS):
            pred = [max(e7_systems(b7, tab[i])[sname][p], key=e7_systems(b7, tab[i])[sname][p].get) for i in ids]
            gold = [its[i].gold for i in ids]
            accs.append(np.mean([a == g for a, g in zip(pred, gold)]))
            f1c, rc = [], {}
            for o in opts:
                tp = sum(a == o and g == o for a, g in zip(pred, gold))
                fp = sum(a == o and g != o for a, g in zip(pred, gold))
                fn = sum(a != o and g == o for a, g in zip(pred, gold))
                f1c.append(2 * tp / max(2 * tp + fp + fn, 1))
                if tp + fn:
                    rc[o] = tp / (tp + fn)
            f1s.append(np.mean(f1c))
            rec_w.append(min(rc.items(), key=lambda kv: kv[1]))
        out.append({"analysis": "E7 system (descriptive)", "system": sname, "n": len(ids), "accuracy": float(np.mean(accs)),
                    "macro_f1": float(np.mean(f1s)), "worst_class_recall": float(np.mean([r for _o, r in rec_w])),
                    "worst_class": rec_w[0][0],
                    "share_credit_reporting_predicted": float(np.mean([max(e7_systems(b7, tab[i])[sname][p], key=e7_systems(b7, tab[i])[sname][p].get).startswith("Credit reporting") for i in ids for p in range(PARAS)]))})
    return out


def descriptive_rows(b7, R) -> list[dict]:
    out = []
    for k in E6_KEYS:
        tab, ids = item_cells(b7, R, "E6", k)
        its = b7.items_by[("E6", k)]
        row = {"analysis": "E6 accuracy by cell (complete items)", "dataset": k, "n": len(ids)}
        for nm in names_of("E6"):
            row[nm] = float(np.mean([acc(tab[i][nm], its[i].gold) for i in ids])) if ids else float("nan")
        out.append(row)
        for P in E6_ALL:
            r1 = [float(max(p, key=p.get) == b7.bd6.plans[k][i]["rivals"][0]) for i in ids for p in tab[i][f"{P}_same3"]]
            if r1:
                out.append({"analysis": "E6 share of answers = rival r1 under same 3", "dataset": k, "placement": P,
                            "share": float(np.mean(r1)), "n": len(ids)})
    for k in E5_KEYS:
        tab, ids = item_cells(b7, R, "E5", k)
        its = b7.items_by[("E5", k)]
        row = {"analysis": "E5 accuracy by cell (complete items)", "dataset": k, "n": len(ids),
               "mean_bare_top1_cached": float(np.mean([b7.e5_margin[k][i] for i in ids])) if ids else float("nan")}
        for nm in names_of("E5"):
            row[nm] = float(np.mean([acc(tab[i][nm], its[i].gold) for i in ids])) if ids else float("nan")
            row["lp_" + nm] = float(np.mean([lpm(tab[i][nm], its[i].gold) for i in ids])) if ids else float("nan")
        out.append(row)
        agree = [float(max(tab[i]["bare1"][p], key=tab[i]["bare1"][p].get) == max(tab[i]["bare0"][p], key=tab[i]["bare0"][p].get))
                 for i in ids for p in range(PARAS)]
        out.append({"analysis": "E5 top option agreement, re-send 1 vs cached bare", "dataset": k, "share": float(np.mean(agree)) if agree else float("nan")})
    out += e7_f1(b7, R)
    out.append({"analysis": "E7 shares stated", **{nm: json.dumps({o: round(v, 4) for o, v in s.items()}) for nm, s in b7.shares.items()}})
    out.append({"analysis": "items", **{k: json.dumps(v, default=str) for k, v in b7.info.items()}})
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


def completeness(b7, R) -> list[str]:
    probs = []
    for exp, key in groups():
        _tab, ids = item_cells(b7, R, exp, key)
        n = len(b7.items_by[(exp, key)])
        if n and len(ids) < 0.98 * n:
            probs.append(f"{exp} {key}: {len(ids)}/{n} complete items (< 98%)")
    return probs


def _fmt(r) -> str:
    s = 1 if r["test"] == "E5b" else 100
    u = "nats" if r["test"] == "E5b" else "points"
    return f"{s * r['estimate']:+.2f} {u} [{s * r['ci90_lo']:+.2f}, {s * r['ci90_hi']:+.2f}]"


def analyse(b7: Bundle7, R: dict, out_dir: Path, suffix: str = "", log=print) -> dict:
    probs = completeness(b7, R)
    for p_ in probs:
        log("VALIDITY: " + p_)
    prim = primary_table(b7, R)
    sec = secondary_rows(b7, R)
    write_csv(out_dir / f"run7_primary{suffix}.csv", prim)
    write_csv(out_dir / f"run7_secondary{suffix}.csv", sec)
    write_csv(out_dir / f"run7_descriptive{suffix}.csv", descriptive_rows(b7, R))
    lines = ["| Test | Kind | Estimate [90% CI, class clusters] | p raw | p used | p Holm | Decision |", "|---|---|---|---|---|---|---|"]
    for r in prim:
        extra = ""
        if r["kind"] == "iut_tost":
            s = 1 if r["test"] == "E5b" else 100
            extra = " — " + "; ".join(f"{l} {s * x['estimate']:+.2f} [{s * x['ci90'][0]:+.2f}, {s * x['ci90'][1]:+.2f}]"
                                       for l, x in r["levers"].items())
        lines.append(f"| {r['test']} {r['desc']} (n={r['n_items']}, {r['n_clusters']} classes){extra} | {r['kind']} | {_fmt(r)} | "
                     f"{r['p_raw']:.2g} | {r['p_used']:.2g} | {r['p_holm']:.2g} | {r['decision']} |")
    sd = {(x["test"], x.get("scheme", "class")): x for x in sec if x.get("analysis") == "secondary"}
    keyrows = ["length within A: pen(A) - pen(Aeq)", "descriptions present within B: pen(Bn) - pen(B)",
               "name once, grouped: pen(Bg) - pen(B)", "Run 6 P3 on these items: pen(A) - pen(B)"] + \
              [f"penalty {P}" for P in E6_ALL] + ["S_true - bare", "S_stale - bare", "PH_em - S_stale", "PH_true - S_true", "PH_em - bare"]
    lines += ["", "Key secondary estimates (class clusters, 90% CI, accuracy points):"]
    for nm in keyrows:
        x = sd.get((nm, "class"))
        if x:
            lines.append(f"- {nm}: {100 * x['estimate']:+.2f} [{100 * x['ci90_lo']:+.2f}, {100 * x['ci90_hi']:+.2f}]"
                         + (f"; TOST +-3.2 p {x['tost_p']:.2g}" if "tost_p" in x else ""))
    e1 = next((x for x in sec if x.get("test") == "E5a at +-1 point (secondary)" and x.get("scheme") == "class"), None)
    if e1:
        lines.append(f"- E5a at +-1 point (secondary): p {e1['p_raw']:.2g} ({'equivalent' if e1['equivalent'] else 'not shown'})")
    (out_dir / f"run7_primary{suffix}.md").write_text("# Run 7 primary results (pre-registered rule)\n\n" + "\n".join(lines) + "\n",
                                                      encoding="utf-8", newline="\n")
    for l in lines:
        log(l)
    (out_dir / f"run7_run_meta{suffix}.json").write_text(json.dumps({"validity_problems": probs, "info": b7.info},
                                                                    indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    return {"validity_problems": probs, "primary": prim}


# ============================================================================================ planning and power

def _summ(v, cl) -> dict:
    v = np.asarray(v, float)
    d = GS.boot_means(v, cl, draws=4000, seed=1)
    shares = np.array(list(Counter(cl).values())) / len(v)
    geff = 1 / np.sum(shares ** 2)
    sd, se = float(v.std(ddof=1)), float(d.std())
    return {"n": len(v), "mean": float(v.mean()), "sd": sd, "se_class": se, "geff": float(geff),
            "tau": float(np.sqrt(max(se ** 2 - sd ** 2 / len(v), 0.0) * geff))}


def plan(b7: Bundle7, out_path: Path | None, log=print) -> dict:
    """Planning values, read-only, no API call: E6 from the cached Run 6 A and B responses (P3 on these items and k); E5 from
    Run 3's cached wrapper responses on ITS low-margin items (one paraphrase per item); E7 from post hoc analogues on the
    cached bare responses of the evaluated items. None of it is a Run 7 outcome."""
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    R = fetch(b7, cache)
    out = {"E6": {}, "E5": {}, "E7": {}}
    for k in E6_KEYS:
        tab, ids = item_cells_subset(b7, R, "E6", k, [f"{P}_{v}{kk}" for P in ("A", "B") for kk in E6_KS for v in ("dist", "same")])
        its = b7.items_by[("E6", k)]
        v = [e6_pen(tab[i], its[i].gold, "A") - e6_pen(tab[i], its[i].gold, "B") for i in ids]
        out["E6"][k] = _summ(v, [its[i].gold for i in ids])
    # E5: Run 3 phr arms on items with bare top-1 < 0.7 (Run 3's own bare control, the assigned paraphrase)
    c = cache.db
    for k in E5_KEYS:
        for lev, stims in levers().items():
            per, lp, gold, top = defaultdict(list), defaultdict(list), {}, {}
            for sid in stims:
                q = ("SELECT o.tag, r.record FROM obs o JOIN responses r ON r.key = o.key WHERE o.stage='S1' AND o.alias=? "
                     "AND o.tag LIKE ?")
                cell = defaultdict(dict)
                for tag, rec in c.execute(q, (ALIAS, f'%"tech": "R3_{k}_phr_{lev}_{sid}"%')):
                    t, r = json.loads(tag), json.loads(rec)
                    cell[t["item_id"]][t["arm"]] = r["probs"]
                    gold[t["item_id"]] = t["gold"]
                for i, d in cell.items():
                    if "c" in d and "t" in d:
                        top[i] = max(d["c"].values())
                        per[i].append(_hit(d["t"], gold[i]) - _hit(d["c"], gold[i]))
                        lp[i].append(_lp(d["t"], gold[i]) - _lp(d["c"], gold[i]))
            ids = [i for i in per if top[i] < E5_THRESH and len(per[i]) == len(stims)]
            cl = [gold[i] for i in ids]
            out["E5"][f"{k}/{lev}/acc"] = _summ([np.mean(per[i]) for i in ids], cl)
            out["E5"][f"{k}/{lev}/lp"] = _summ([np.mean(lp[i]) for i in ids], cl)
    # E7: post hoc analogues on the cached bare call
    its = b7.items_by[("E7", TS)]
    ids = [i for i in its if all(R.get(("E7", TS, i, p, "bare")) is not None for p in range(PARAS))]
    cl = [its[i].gold for i in ids]

    def ph(i, nm):
        return acc([post_hoc(R[("E7", TS, i, p, "bare")], b7.shares[nm]) for p in range(PARAS)], its[i].gold)
    bare = {i: acc([R[("E7", TS, i, p, "bare")] for p in range(PARAS)], its[i].gold) for i in ids}
    for nm, f in (("E7a analogue: PH_stale - PH_true", lambda i: ph(i, "S_stale") - ph(i, "S_true")),
                  ("E7b analogue: PH_small - PH_true", lambda i: ph(i, "S_small") - ph(i, "S_true")),
                  ("E7c analogue: PH_em - (bare + 0.5 (PH_true - bare))", lambda i: ph(i, "S_em") - (bare[i] + 0.5 * (ph(i, "S_true") - bare[i]))),
                  ("PH_true - bare", lambda i: ph(i, "S_true") - bare[i]), ("PH_em - bare", lambda i: ph(i, "S_em") - bare[i]),
                  ("PH_stale - bare", lambda i: ph(i, "S_stale") - bare[i])):
        out["E7"][nm] = _summ([f(i) for i in ids], cl)
    cache.close()
    for e, d in out.items():
        for nm, s in d.items():
            log(f"[{e}] {nm}: " + ", ".join(f"{kk} {v:.4g}" for kk, v in s.items()))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return out


def item_cells_subset(b7, R, exp, key, want):
    out, ids = {}, []
    for i in b7.items_by[(exp, key)]:
        d = {}
        for nm in want:
            ps = [R.get((exp, key, i, p, nm)) for p in range(PARAS)]
            if any(x is None for x in ps):
                break
            d[nm] = ps
        else:
            out[i] = d
            ids.append(i)
    return out, ids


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


# Planning values (fractions; preregistration_run7.md, Section 5), from `--plan` (experiments/results/run7_planning.json,
# 2026-11-10). n = the Run 7 sample. Planning rule as Runs 3, 4, 6: effects shrunk by 50% from their source.
#   E5: Run 3's wrapper responses on ITS items with bare top-1 < 0.7 (one paraphrase, one control draw: conservative);
#       equivalence planned at a true effect of 0; G_eff of Run 3's low-margin items.
#   E6: Run 6's P3 on these items (A, B cached); effect 0.5 x P3, sd and tau of P3.
#   E7: post hoc analogues on the cached bare call: E7a 0.5 x (PH_stale - PH_true); E7b (TOST) at 0, sd and tau of
#       (PH_small - PH_true) x sqrt(2) (two stated requests); E7c the analogue PH_em - (bare + 0.5 (PH_true - bare)).
def _part(n, sd, tau, geff, effect=0.0):
    return {"n": n, "sd": sd, "tau": tau, "geff": geff, "effect": effect}


PLAN: dict = {
    "E5a": {"levers": {"persona": [_part(331, .3113, 0.0, 14.26), _part(535, .2948, .05732, 12.34)],
                       "polite": [_part(331, .2335, .03236, 14.26), _part(535, .2062, 0.0, 12.34)]}},
    "E5b": {"levers": {"persona": [_part(331, .3289, .0721, 14.26), _part(535, .3762, .1322, 12.34)],
                       "polite": [_part(331, .2459, 0.0, 14.26), _part(535, .1611, .04457, 12.34)]}},
    "E6a": {"parts": [_part(311, .3302, .05652, 32.04, .5 * .1391), _part(380, .1975, .01336, 17.59, .5 * .04539)]},
    "E6b": {"parts": [_part(311, .3302, .05652, 32.04, .5 * .1391), _part(380, .1975, .01336, 17.59, .5 * .04539)]},
    "E7a": {"parts": [_part(1900, .2940, .1102, 5.362, .5 * -.07737)]},
    "E7b": {"parts": [_part(1900, .0716 * math.sqrt(2), .005534 * math.sqrt(2), 5.362, 0.0)]},
    "E7c": {"parts": [_part(1900, .1127, .01216, 5.362, -.001842)]},
}


def _se(parts):
    return math.sqrt(sum(d["sd"] ** 2 / d["n"] + d["tau"] ** 2 / d["geff"] for d in parts)) / len(parts)


def power_table(m: int = len(TESTS)) -> list[dict]:
    """Normal approximation, dataset-stratified class clustering: SE_d = sqrt(sd^2/n + tau^2/G_eff), pooled SE =
    sqrt(sum SE_d^2) / K. Bonferroni alpha/m is the lower bound for Holm; E7 tests at half alpha (p doubled). IUT: the
    product of the two levers' TOST powers (independence)."""
    out = []
    for tid, kind, margin, _desc in TESTS:
        p = PLAN.get(tid)
        if not p:
            continue
        f = 2.0 if tid.startswith("E7") else 1.0
        tost = lambda e, se, za: max(0.0, _phi((margin - e) / se - za) + _phi((margin + e) / se - za) - 1)  # noqa: E731
        if kind == "iut_tost":
            ses = {l: _se(parts) for l, parts in p["levers"].items()}
            row = {"test": tid, "effect": 0.0, "se": max(ses.values()), "se_levers": ses}
            for nm, a in (("bonf", ALPHA / m), ("alpha", ALPHA)):
                row["power_" + nm] = float(np.prod([tost(0.0, s, _z(a)) for s in ses.values()]))
                row["power_levers_" + nm] = {l: tost(0.0, s, _z(a)) for l, s in ses.items()}
            out.append(row)
            continue
        se = _se(p["parts"])
        e = float(np.mean([d["effect"] for d in p["parts"]]))
        row = {"test": tid, "effect": e, "se": se}
        for nm, a in (("bonf", ALPHA / m / f), ("alpha", ALPHA / f)):
            za = _z(a)
            if kind == "tost":
                row["power_" + nm] = tost(e, se, za)
            elif kind == "noninf":
                row["power_" + nm] = _phi((e + margin) / se - za)
            else:
                row["power_" + nm] = _phi(abs(e) / se - za)
        mde = (_z(ALPHA / m / f) + _z(0.2)) * se
        row["mde80_bonf"] = mde
        out.append(row)
    return out


def print_power(log=print) -> None:
    log(f"{'test':<6}{'effect':>9}{'SE':>8}{'power a/7':>11}{'power a':>9}   notes")
    for r in power_table():
        s = 1 if r["test"] == "E5b" else 100
        note = ("levers: " + ", ".join(f"{l} SE {s * v:.2f} power {r['power_levers_bonf'][l]:.2f}/{r['power_levers_alpha'][l]:.2f}"
                                       for l, v in r["se_levers"].items())) if "se_levers" in r else f"MDE80 at a/7 {s * r['mde80_bonf']:.2f}"
        log(f"{r['test']:<6}{s * r['effect']:>+9.2f}{s * r['se']:>8.2f}{r['power_bonf']:>11.2f}{r['power_alpha']:>9.2f}   {note}")


# ============================================================================================ freeze checks and runs

def _fm7():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest_run7 as FM7
    finally:
        sys.path.pop(0)
    return FM7


def chain_ok(log=print) -> dict:
    ch = R6.chain_ok(log)
    ok6, pr6, man6 = R6._fm6().verify(None)
    log(f"Run 6 manifest: {'OK ' + Path(man6.get('_path', '')).name if ok6 else 'NOT VERIFIED (' + (pr6[0] if pr6 else '?') + ')'}")
    probs = list(ch["problems"]) + ([] if ok6 else ["the Run 6 freeze manifest does not verify"])
    return {"ok": not probs, "problems": probs}


def _ledger() -> float:
    return R6._ledger()


def live_guards(b7: Bundle7, cache) -> list[str]:
    probs = []
    fz = frozen_items()
    if {k: [it.id for it in b7.e6_items[k]] for k in E6_KEYS} != fz["e6"]:
        probs.append("E6 item list differs from the frozen list")
    if {k: [it.id for it in b7.e5_items[k]] for k in E5_KEYS} != fz["e5"]:
        probs.append("E5 item list differs from the frozen list")
    if [it.id for it in b7.e7_items] != fz["e7_eval"] or list(b7.e7_cal) != fz["e7_calibration"]:
        probs.append("E7 item lists differ from the frozen lists")
    dig = request_digests(b7)
    for nm, v in dig.items():
        if v["sha256"] != fz["request_digests"][nm]["sha256"]:
            probs.append(f"the {nm} request digest differs from the frozen one")
    miss = sum(cache.get(c.ck) is None for c in b7.cells if not c.paid)
    if miss:
        probs.append(f"{miss} cached cells (Run 4 / Run 6 A, B, bare) are not in the cache: Run 7 never pays for them")
    return probs


def tasks_for(b7: Bundle7, exp: str, key: str, only_paid: bool = True, keys: set | None = None) -> list[Task]:
    out, seen = [], set()
    mid = models()[ALIAS].model_id
    for c, rq in gen_cells(b7, exp, key):
        if only_paid and not c.paid:
            continue
        ck = c.ck or cache_key(mid, rq, c.rep)
        if keys is not None and ck not in keys:
            continue
        out.append(Task(rq, tag_of(c, rq), rep=c.rep))
        seen.add(ck)
    return out


def pilot_keys(b7: Bundle7) -> list[str]:
    """PILOT_N new requests: the longest ones of each (experiment, dataset), spread as E6 4 + 4, E5 3 + 3, E7 6."""
    quota = {("E6", "massive"): 4, ("E6", "ledgar"): 4, ("E5", "massive"): 3, ("E5", "metatool"): 3, ("E7", TS): 6}
    out = []
    for g, q in quota.items():
        cs = {}
        for c in b7.cells:
            if (c.exp, c.key) == g and c.paid:
                cs.setdefault(c.ck, c)
        # for E6, take the longest of each new placement first (Aeq, Bn, Bg), then the longest overall
        ranked = sorted(cs.values(), key=lambda c: -c.tok)
        pick = []
        if g[0] == "E6":
            for P in E6_NEW:
                x = next((c for c in ranked if c.name.startswith(P + "_") and c.ck not in pick), None)
                if x:
                    pick.append(x.ck)
        for c in ranked:
            if len(pick) >= q:
                break
            if c.ck not in pick:
                pick.append(c.ck)
        out += pick[:q]
    return out[:PILOT_N]


async def _send(b7: Bundle7, mock: bool, cap: float, keys: set | None = None, only_paid: bool = True, log=print) -> None:
    from ..backends import make_backend
    from ..budget import BudgetGuard
    from ..cache import Cache
    from ..runner import run_tasks
    from ..screen import STAGE
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    before = cache.total_spend()

    async def one(g):
        be = make_backend(models()[ALIAS], mock=mock)
        try:
            tasks = tasks_for(b7, *g, only_paid=only_paid, keys=keys)
            if tasks:
                return await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=24, cell_cap_usd=cap)
        finally:
            await be.aclose()

    try:
        res = await asyncio.gather(*(one(g) for g in groups()), return_exceptions=True)
        for g, r in zip(groups(), res):
            if isinstance(r, Exception):
                log(f"{g} ERROR {type(r).__name__}: {str(r)[:300]}")
        cache.flush()
        log(f"spent in this pass ${cache.total_spend() - before:.4f}; ledger ${cache.total_spend():.4f}" + (" (MOCK ledger)" if mock else ""))
    finally:
        cache.close()


def pilot_check(b7: Bundle7, keys: list[str], cal: dict, mock: bool, log=print) -> tuple[bool, dict]:
    cache = GS.ROCache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    by = {c.ck: c for c in b7.cells}
    mid = models()[ALIAS].model_id
    ok, ratio = True, defaultdict(float)
    opts = {}
    want = set(keys)
    for g in groups():
        for c, rq in gen_cells(b7, *g):
            if c.paid:
                ck = cache_key(mid, rq, c.rep)
                if ck in want:
                    opts[ck] = set(rq.criteria)
    for k in keys:
        rec = cache.get(k)
        c = by[k]
        if rec is None or set(rec.probs) != opts[k] or (not mock and rec.model_returned != mid):
            ok = False
            log(f"  pilot FAILED on {c.exp} {c.key} {c.name} ({'no answer' if rec is None else 'options or model id'})")
            continue
        ratio[c.key] = max(ratio[c.key], rec.input_tokens / c.tok)
    cache.db and cache.db.close()
    log(f"pilot: {sum(1 for k in keys if by[k])}/{len(keys)} sent; all answered with every option and model id {mid}: {ok}; "
        "billed / formula on the pilot: " + ", ".join(f"{k} {v:.2f} (calib {cal[k]:.2f})" for k, v in ratio.items()))
    return ok, dict(ratio)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true")
    g.add_argument("--plan", action="store_true")
    g.add_argument("--live", action="store_true")
    g.add_argument("--analyze", action="store_true")
    g.add_argument("--mock", action="store_true")
    ap.add_argument("--write-items", action="store_true")
    ap.add_argument("--items", type=int, default=None, help="--mock only: first N items per group")
    ap.add_argument("--max-usd", type=float, default=5.0)
    ap.add_argument("--cap", type=float, default=2.5, help="per-group USD cap passed to the runner (formula estimate)")
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args(argv)
    if not (a.live or a.analyze or a.mock or a.plan):
        a.dry = True
    if a.items and not a.mock:
        ap.error("--items is only for --mock")
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    ch = chain_ok()
    if not ch["ok"]:
        raise SystemExit("REFUSED: " + "\nREFUSED: ".join(ch["problems"]))
    if a.plan:
        b7 = assemble()
        plan(b7, out_dir / "run7_planning.json")
        return 0
    if a.dry:
        b7 = assemble()
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        print("design checks:")
        chk = design_checks(b7, cache)
        if a.write_items:
            print(f"wrote {write_items_json(b7).relative_to(ROOT).as_posix()}")
        cal = calib(b7, cache)
        est = estimate(b7, cache, cal)
        cache.db.close()
        print_estimate(est)
        print("power (planning values of preregistration_run7.md):")
        print_power()
        print(f"pilot: {len(pilot_keys(b7))} requests; design checks {'OK' if chk['ok'] else 'FAILED'}; ledger now ${_ledger():.4f}")
        return 0 if chk["ok"] else 1
    if a.mock:
        b7 = assemble(a.items)
        asyncio.run(_send(b7, True, 50.0, keys=set(pilot_keys(b7))))
        pilot_check(b7, pilot_keys(b7), {k: 1.0 for k in set(c.key for c in b7.cells)}, True)
        asyncio.run(_send(b7, True, 50.0, only_paid=False))
        cache = GS.ROCache(data_dir() / "cache_mock.sqlite")
        R = fetch(b7, cache)
        cache.db.close()
        analyse(b7, R, out_dir, suffix="_mock")
        print("MOCK run: the numbers mean nothing (code path check only)")
        return 0
    FM7 = _fm7()
    ok7, pr7, man7 = FM7.verify(None)
    print(f"Run 7 manifest: {'OK ' + Path(man7.get('_path', '')).name if ok7 else 'NOT VERIFIED (' + (pr7[0] if pr7 else '?') + ')'}")
    if not ok7:
        raise SystemExit("REFUSED: the Run 7 freeze manifest does not verify:\n  " + "\n  ".join(pr7[:30]))
    b7 = assemble()
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    probs = live_guards(b7, cache)
    if a.analyze:
        for p_ in probs:
            print("WARNING " + p_)
        R = fetch(b7, cache)
        cache.db.close()
        analyse(b7, R, out_dir)
        return 0
    led = _ledger()
    ceil = os.environ.get("JPL_SPEND_CEILING_USD")
    if not ceil:
        probs.append("JPL_SPEND_CEILING_USD is not set (scripts/run_run7.sh sets it to ledger + 6)")
    elif float(ceil) > led + LEDGER_HEADROOM + 0.01:
        probs.append(f"JPL_SPEND_CEILING_USD ${float(ceil):.2f} is above ledger ${led:.2f} + {LEDGER_HEADROOM}")
    if probs:
        cache.db.close()
        raise SystemExit("REFUSED: " + "\nREFUSED: ".join(probs))
    load_env()
    cal = calib(b7, cache)
    est = estimate(b7, cache, cal)
    cache.db.close()
    print_estimate(est)
    if est["total_usd"] > a.max_usd:
        raise SystemExit(f"REFUSED: estimate ${est['total_usd']:.2f} exceeds --max-usd {a.max_usd}")
    pk = pilot_keys(b7)
    asyncio.run(_send(b7, False, 0.05, keys=set(pk)))
    ok, ratio = pilot_check(b7, pk, cal, False)
    if not ok:
        raise SystemExit("REFUSED: the pilot failed; nothing but the pilot was sent")
    cal2 = {k: max(cal[k], ratio.get(k, 0.0)) for k in cal}
    if cal2 != cal:
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        est2 = estimate(b7, cache, cal2)
        cache.db.close()
        print(f"re-priced with the pilot's billed / formula ratios: ${est2['total_usd']:.3f}")
        if est2["total_usd"] > a.max_usd:
            raise SystemExit(f"REFUSED: re-priced estimate ${est2['total_usd']:.2f} exceeds --max-usd {a.max_usd}")
    for pass_ in range(4):                        # the full send, then up to 3 retry passes (only failed requests are uncached)
        asyncio.run(_send(b7, False, a.cap))
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        left = len({c.ck for c in b7.cells if c.paid and cache.get(c.ck) is None})
        cache.db.close()
        print(f"after pass {pass_ + 1}: {left:,} new requests still unanswered")
        if not left:
            break
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    R = fetch(b7, cache)
    cache.db.close()
    analyse(b7, R, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
