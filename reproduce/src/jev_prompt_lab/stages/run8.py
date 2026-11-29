"""Run 8: the experiments demanded in review round 3 (paper reviews v10, R1-R4), on FRESH items. LOCAL pre-registration
(reports/preregistration_run8.md), internal freeze only.

Arms (priority order; the pre-registration's Section 3 is the authority):
  1  realistic pool noise: wrong labels in the retrieval pool (10/30/50%, uniform and confusable-class), an audit-first arm;
     Jev 1.13 (primary) and the 0/30% confusable cell on the six Run 5 vendor models
  2  informative cross-model transfer: ids+defs vs names+defs (NI -2), one rival vs distinct rivals (k = 2, 3), kNN-20 vs
     bare; Jev 1.13 + six vendor models; joint-correction transfer rule
  2b generative-LLM control: gpt-6-luna via chat, option-letter log-probabilities (backends/openai_logprob.py), MetaTool
     (the only fresh dataset with <= 20 options), the same information arms plus persona / politeness
  3  label budget 5 / 20 / 100 per class with pool redraws as a design factor; local combinations from the same bare call
  4  baselines: label-matched random examples, fixed 1-shot per class, contextual and batch calibration (local)
  5  natural-share vs class-balanced retrieval pool (LEDGAR)
  6  a second time split (CFPB: 2023 pool, 2024 traffic) for share re-estimation
  7  small controls: capitals, packed questions (5 wordings), true / shuffled shares, neutral padding vs persona /
     politeness, MetaTool blind definitions
  8  tail latency (Jev): sequential and concurrent, bare vs examples prompt

    python -m jev_prompt_lab.stages.run8 --cfpb-scan            # label-free stream pass for arm 6 (memoised); no API call
    python -m jev_prompt_lab.stages.run8 --dry [--write-items]  # sealed labels, cache read-only: fresh proof, checks, power, cost
    python -m jev_prompt_lab.stages.run8 --mock --items 40 --out-dir D   # free: mock backends, pseudo labels
    python -m jev_prompt_lab.stages.run8 --live --models jev-1.13        # PAID; refuses unless the Run 8 freeze verifies
    python -m jev_prompt_lab.stages.run8 --analyze                       # cache only
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import model_registry as MR
from ..backends.base import LogprobsUnavailable, ModelIdMismatch
from ..backends.checks import Fatal
from ..budget import BudgetError, BudgetGuard, estimate_tokens
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env
from ..datasets import gate as G
from ..datasets import run3 as D3
from ..datasets import run4 as D4
from ..datasets.base import Item
from ..screen import Arm, rename_arm, seed_of, single
from ..types import Record, Request
from . import gate as GS

STAGE = "RUN8"
TAG = "RUN8_"   # NOT "R8_": round 8 stages already logged techs named R8_*
REF = "jev-1.13"
VENDORS = ("decider", "decider-flash", "luna-decisions", "ms-decision-1", "d1-ultra", "kev-4b")
CHAT = "luna-logprob"
MODELS = (REF,) + VENDORS + (CHAT,)
KEYS = ("clinc_v", "ledgar", "metatool")
TS2 = "cfpb2"
P, P_LOW, P_MID, M = 100, 5, 20, 20
BUDGETS = (P_LOW, P_MID, P)
DRAWS = (0, 1, 2)
NOISE = (0.10, 0.30, 0.50)
AUDIT = 0.10
N_RIVALS = 3                      # confusable noise: the wrong label is one of the 3 classes nearest to the true class
PARAS = 2
ALPHA = 0.05
B, B_SEC = 20000, 10000
BOOT_SEED = 20261120
EPS = 1e-3
DEFS_NI, DEFS_SUP, EQ_W, EQ_L1, NI_L2 = 0.02, 0.10, 0.02, 0.01, 0.015
RESULTS = ROOT / "experiments" / "results"
POST = ROOT / "registry_post" / "run8"
ITEMS_JSON = POST / "run8_items.json"
SPEND_LOG = RESULTS / "run8_spend.jsonl"
CLINC_INSTR = ["What does the user want?", "Which request type does the user's message match?"]
# billed / formula token ratio for Jev (largest per-dataset value measured in earlier runs; Run 6 Section 10)
CALIB = {"clinc_v": 1.84, "ledgar": 1.69, "metatool": 1.45, TS2: 1.41}
LEDGAR_SCOPE = 0.525              # Run 3's label-free estimate of the in-scope share of LEDGAR Gate items (dry-run proxy)
N_ALL = {"clinc_v": 1500, "ledgar": 800, "metatool": None}     # Jev / chat items per dataset (None = every fresh item)
N_VEN = {"clinc_v": 600, "ledgar": 400, "metatool": 400}        # items per dataset for the six vendor models
N_WRAP = {"clinc_v": 400, "metatool": 400}                      # arm 7 wrapper / packed cells (paraphrase 0)
N_TS2 = 2000
# ---- ADDENDUM (2026-11-10, coordinator; pre-registered before any of these requests): H1 placement, H2 stale shares
H2K = "cfpbt"                     # Run 4's CFPB time split (2025 pool -> 2026 traffic), Run 7 E7's items and shares
N_H1 = {"clinc_v": 200, "metatool": None}     # first n fresh items, then the X3-feasible ones (3 gold shown); paraphrase 0
N_H2 = 1000                       # first 1,000 of Run 7's 1,900 E7 evaluation items; paraphrase 0
H1C = tuple(f"{P}_{v}{kk}" for P in ("aeq", "bn") for v in ("dist", "same") for kk in (2, 3))
H2C = ("bare", "sh_true", "sh_stale")
H2_P_FACTOR = 2.0                 # Run 7 rule: p doubled (8 classes; the class bootstrap runs about 2x liberal)
OPENROUTER_CAP_USD, OPENROUTER_MARGIN_USD = 8.0, 2.0
# vendor billed input tokens per request = Jev's calibrated estimate x 1.25 x the LARGEST billed / Jev 1.13 ratio the model
# showed in Run 5 (experiments/results/run5_descriptive.csv, billed_over_jev113, over MASSIVE / MetaTool / Banking77); the
# 20-request pilot measures the real ratio and stops the model if the projection passes its cap.
VRATIO = {"decider": 1.25 * 0.610, "decider-flash": 1.25 * 0.610, "luna-decisions": 1.25 * 0.648, "ms-decision-1": 1.25 * 0.578,
          "d1-ultra": 1.25 * 0.468, "kev-4b": 1.25 * 0.492}
CHAT_CAP_USD = 5.0
TARGET_USD = 25.0
RATE_LIMIT_RPS = {"perplexity": 8.0}
PILOT = 20
CF_INPUTS = ("N/A", "[MASK]", "None")                           # content-free inputs (Zhao et al. 2021)
LAT_N = 200


# ============================================================================================ arm 7: packed-question wordings
def _q(t, i, c=None):
    from .r8_mechanism import qd
    return qd(t, i, c)


def packed_sets():
    """Five wordings of the 7 unrelated companion questions (W0 = r8_mechanism.GENERIC_QS, the T8 set). Same types and
    answer sets in every wording; only the wording changes. Written before any Run 8 request, without looking at items."""
    from .r8_mechanism import GENERIC_QS
    w = [list(GENERIC_QS)]
    alt = [
        ("Is there a question anywhere in the text?", "Is the tone of the text formal?", "How time-critical is the text?",
         "Does the text include a particular number or quantity?", "Which sentiment does the text express?",
         "Does the text run to more than two sentences?", "How strongly emotional is the wording of the text?"),
        ("Does this text ask something?", "Would you call the writing style of this text formal?", "How pressing is this text?",
         "Is any specific figure or amount mentioned in this text?", "What is the overall sentiment of this text?",
         "Is this text more than two sentences long?", "How much emotion does the language of this text carry?"),
        ("Does the message contain at least one question?", "Is the message phrased formally?",
         "How urgent does the message sound?", "Does the message state a specific number or sum?",
         "What sentiment does the message convey?", "Is the message longer than two sentences?",
         "How emotional is the language used in the message?"),
        ("Is a question being asked in the text?", "Is the text's register formal rather than casual?",
         "What is the level of urgency of the text?", "Is a concrete number or amount given in the text?",
         "How would you rate the sentiment of the text?", "Does the text contain more than two sentences?",
         "To what degree is the text's language emotional?"),
    ]
    for texts in alt:
        qs = []
        for (name, q0), t in zip(GENERIC_QS, texts):
            qs.append((name, _q(q0["type"], t, q0.get("criteria"))))
        w.append(qs)
    return w


# ============================================================================================ datasets
@dataclass
class DS:
    key: str
    dev: dict
    items: list
    info: dict = field(default_factory=dict)
    nt: object = None              # TF-IDF NS (x3 displays)
    nd: object = None              # dense NS (retrieval)
    defs: dict | None = None
    blind: dict | None = None
    prior: dict | None = None
    pools: dict = field(default_factory=dict)       # (P, draw) -> (labels, texts, mat)
    noisy: dict = field(default_factory=dict)       # cond -> (labels, texts, mat)
    natural: tuple | None = None
    fixed: dict | None = None                       # label -> [one text]
    freq: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def clinc_dev() -> dict:
    """CLINC150 'plus': 150 in-scope intents; pool = EVERY in-scope train row (100 per class), in a seeded order per class
    (draw 0); items = the validation split (never built as items by any earlier code)."""
    from ..datasets import public
    ds = public._load("clinc/clinc_oos", "plus")
    tr = ds["train"]
    names = tr.features["intent"].names
    opts = [x for x in names if x != "oos"]
    by = {o: [] for o in opts}
    for t, l in zip(tr["text"], tr["intent"]):
        if names[l] != "oos":
            by[names[l]].append(t)
    for o in opts:
        random.Random(f"run8pool/clinc_v/0/{o}").shuffle(by[o])
    return {"name": "clinc_v", "opts": opts, "instr": CLINC_INSTR, "pool": by, "items": [], "license": "CC BY 3.0",
            "note": "CLINC150 plus: 150 in-scope intents, pool = all in-scope train rows, items = validation (Run 8)"}


def clinc_sent_texts() -> list[str]:
    """SENT(CLINC): every CLINC text any earlier code could have sent: the whole test split (4,443 in-scope + oos rows were
    sent) and the whole train split (dev items were sent; pool texts were sent as examples)."""
    from ..datasets import public
    ds = public._load("clinc/clinc_oos", "plus")
    return list(ds["test"]["text"]) + list(ds["train"]["text"])


def build_clinc_v(scan: dict, unseal: bool) -> tuple[G.GateSet, dict]:
    from ..datasets import public
    dev = clinc_dev()
    ds = public._load("clinc/clinc_oos", "plus")
    va = ds["validation"]
    names = va.features["intent"].names
    golds = [names[x] for x in va["intent"]] if unseal else [None] * len(va)
    cands = [(i, t, g) for i, (t, g) in enumerate(zip(va["text"], golds))]
    gs = G.finish("clinc_v", dev, cands, unseal=unseal, label_ok=lambda g: g != "oos", lic="CC BY 3.0",
                  attr="CLINC150 by Larson et al., CC BY 3.0", src="clinc/clinc_oos plus validation (in-scope)")
    logged = {p: len(v) for p, v in scan["by_prefix"].items() if p.startswith(("clinc_v", "clinc-validation"))}
    sent = clinc_sent_texts()
    tw = D3.twins([str(it.request.state) for it in gs.items], sent)
    keep = [it for it, t in zip(gs.items, tw) if not t]
    info = {"key": "clinc_v", "src": gs.info["src"], "candidates_gate_rules": gs.info["candidates"],
            "gate_removed_pool_twins": gs.info["removed_twins"], "sent_r1": sum(logged.values()), "logged_prefixes": logged,
            "sent_texts": len(sent), "removed_r2_sent_twins": len(gs.items) - len(keep), "fresh": len(keep),
            "label_filtered": gs.info.get("label_filtered"), "n_options": len(dev["opts"]),
            "fresh_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in keep)}
    gs.items = D3.with_fresh_clusters(keep)
    return gs, info


def run8_scan() -> dict:
    """Every logged item id (D3.sent_scan), with Run 8's own tags ('RUN8_') ignored: Run 3's, Run 4's ... tags all COUNT."""
    return D3.sent_scan(data_dir() / "cache.sqlite", own_prefix=TAG)


# ---------------------------------------------------------------------------------------------- arm 6: CFPB 2023 -> 2024
TS2_TEST_FROM, TS2_TEST_BEFORE = "2024-01-01", "2025-01-01"
TS2_POOL_FROM, TS2_POOL_BEFORE = "2023-01-01", "2024-01-01"
TS2_ROW_MIN = 400000               # rows below this were read by the dev / Gate / Run 3 code; every narrative there is SENT
TS2_CAND, TS2_POOL_N, TS2_POOL_SPARE = 6000, 800, 400


def _ts2_memo(unseal: bool) -> Path:
    h = hashlib.sha256(json.dumps([TS2_TEST_FROM, TS2_TEST_BEFORE, TS2_POOL_FROM, TS2_POOL_BEFORE, TS2_ROW_MIN, TS2_CAND,
                                   TS2_POOL_N, TS2_POOL_SPARE, G.SEED, "v1"]).encode()).hexdigest()[:16]
    return data_dir() / "run8_cfpb2" / f"stream_{'unsealed' if unseal else 'sealed'}_{h}.json"


def cfpb2_stream(unseal: bool, opts: list[str], log=print) -> dict:
    """ONE pass over the CFPB mirror. test: the TS2_CAND rows at stream row >= TS2_ROW_MIN, with a narrative, received in
    2024, with the smallest label-free key G.order_key('cfpb2', row); their product is kept only when unsealed. pool: the
    TS2_POOL_N + spare rows received in 2023 (any row) whose product is one of the 8 dev products, smallest key
    sha1('run8/cfpb2/pool/<row>'): a uniform sample at natural shares (dev-side labels). Counts of the whole 2023 in-scope
    window by product and month (dev-side) are kept; 2024 products are never counted when sealed."""
    import heapq
    memo = _ts2_memo(unseal)
    if memo.exists():
        return json.loads(memo.read_text(encoding="utf-8"))
    if not unseal and _ts2_memo(True).exists():
        d = json.loads(_ts2_memo(True).read_text(encoding="utf-8"))
        d["test"] = [[r, x, None] for r, x, _g in d["test"]]
        return d
    from datasets import load_dataset
    from ..datasets import prod
    keep = set(opts)
    ds = load_dataset("Mouwiya/cfpb-consumer-complaints", split="train", streaming=True).select_columns(
        ["date_received", "consumer_complaint_narrative", "product"])
    th, ph = [], []
    pc, pm = Counter(), Counter()
    n_rows = n_test_window = n_pool_window = 0
    t0 = time.time()
    for i, r in enumerate(ds):
        n_rows += 1
        if i % 1000000 == 0 and i:
            log(f"  cfpb2 stream: {i:,} rows ({time.time() - t0:.0f}s)")
        t = r["consumer_complaint_narrative"]
        if not t or str(t) == "None":
            continue
        d = r["date_received"]
        ds_ = str(d)[:10] if d is not None else ""
        if i >= TS2_ROW_MIN and TS2_TEST_FROM <= ds_ < TS2_TEST_BEFORE:
            n_test_window += 1
            k = G.order_key("cfpb2", i)
            if len(th) < TS2_CAND or k < th[0][1]:
                g = str(r["product"]) if unseal and r.get("product") else None
                item = (D4._neg(k), k, i, prod._clean(t, D4.CFPB_CAP), g)
                (heapq.heappush if len(th) < TS2_CAND else heapq.heapreplace)(th, item)
        elif TS2_POOL_FROM <= ds_ < TS2_POOL_BEFORE:
            g = str(r["product"]) if r.get("product") else None
            if g in keep:
                n_pool_window += 1
                pc[g] += 1
                pm[(ds_[:7], g)] += 1
                k = hashlib.sha1(f"run8/cfpb2/pool/{i}".encode()).hexdigest()
                cap = TS2_POOL_N + TS2_POOL_SPARE
                if len(ph) < cap or k < ph[0][1]:
                    item = (D4._neg(k), k, i, prod._clean(t, D4.CFPB_CAP), g, ds_)
                    (heapq.heappush if len(ph) < cap else heapq.heapreplace)(ph, item)
    out = {"test": [[i, x, g] for _n, _k, i, x, g in sorted(th, key=lambda z: z[1])],
           "pool": [[i, x, g, dd] for _n, _k, i, x, g, dd in sorted(ph, key=lambda z: z[1])],
           "info": {"stream_rows": n_rows, "test_window_rows": n_test_window, "pool_window_rows_in_scope": n_pool_window,
                    "pool_window_counts": dict(sorted(pc.items())),
                    "pool_window_month_counts": {f"{m}|{g}": v for (m, g), v in sorted(pm.items())},
                    "test_window": [TS2_TEST_FROM, TS2_TEST_BEFORE], "pool_window": [TS2_POOL_FROM, TS2_POOL_BEFORE],
                    "row_min": TS2_ROW_MIN}}
    memo.parent.mkdir(parents=True, exist_ok=True)
    memo.write_text(json.dumps(out), encoding="utf-8")
    log(f"cfpb2 stream done: {n_rows:,} rows in {time.time() - t0:.0f}s; test window {n_test_window:,}; pool window {n_pool_window:,}")
    return out


def build_cfpb2(scan: dict, unseal: bool, log=print) -> tuple[G.GateSet, dict]:
    """Gate rules on the 2024 candidates (twins of the natural 2023 pool removed, one label-free order), then R1 (no id
    logged) and R2 (no twin among: every narrative of stream rows 0..399,999 and every text Run 4's time split sent: its
    2025 pool sample and its 2026 test items)."""
    opts = D4.cfpb_dev_opts()
    st = cfpb2_stream(unseal, opts, log)
    seen, rows = set(), []
    for i, t, g, d in st["pool"]:
        k = G.norm_key(t)
        if k not in seen:
            seen.add(k)
            rows.append((i, t, g, d))
        if len(rows) >= TS2_POOL_N:
            break
    rows.sort(key=lambda r: r[0])
    pool = {o: [] for o in opts}
    for _i, t, g, _d in rows:
        pool[g].append(t)
    tot = sum(st["info"]["pool_window_counts"].values()) or 1
    shares = {o: st["info"]["pool_window_counts"].get(o, 0) / tot for o in opts}
    dev = {"name": "cfpb2", "opts": list(opts), "instr": ["Which financial product is this complaint about?",
                                                         "What product does the consumer's complaint concern?"],
           "pool": pool, "items": [], "license": "CC0", "note": "CFPB second time split: natural 2023 pool, 2024 test"}
    keepo = set(opts)
    gs = G.finish("cfpb2", dev, [tuple(x) for x in st["test"]], unseal=unseal, label_ok=lambda g: g in keepo, lic="CC0",
                  attr="CFPB Consumer Complaint Database (public domain)",
                  src=f"Mouwiya/cfpb-consumer-complaints rows >= {TS2_ROW_MIN} received in 2024 (pool received in 2023)")
    m4 = json.loads(D4._sealed_memo_path().read_text(encoding="utf-8")) if D4._sealed_memo_path().exists() else None
    sent = list(m4["sent"]) if m4 else []
    sent += [x[1] for x in (m4["pool"] if m4 else [])] + [x[1] for x in (m4["test"] if m4 else [])]
    logged = {p: len(v) for p, v in scan["by_prefix"].items() if p.startswith("cfpb2")}
    tw = D3.twins([str(it.request.state) for it in gs.items], sent) if sent else [False] * len(gs.items)
    keep = [it for it, t in zip(gs.items, tw) if not t]
    info = {"key": TS2, "src": gs.info["src"], "candidates_gate_rules": gs.info["candidates"],
            "gate_removed_pool_twins": gs.info["removed_twins"], "sent_r1": sum(logged.values()),
            "sent_texts": len(sent), "run4_memo_found": m4 is not None, "removed_r2_sent_twins": len(gs.items) - len(keep),
            "fresh": len(keep), "label_filtered": gs.info.get("label_filtered"), "n_options": len(opts),
            "pool_counts": {o: len(v) for o, v in pool.items()}, "pool_window_shares": shares,
            "pool_dates": [min(r[3] for r in rows), max(r[3] for r in rows)] if rows else None,
            **{k: st["info"][k] for k in ("stream_rows", "test_window_rows", "pool_window_rows_in_scope",
                                          "pool_window_month_counts", "test_window", "pool_window")},
            "fresh_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in keep)}
    gs.items = D3.with_fresh_clusters(keep)
    return gs, info


# ============================================================================================ bundle
@dataclass
class Bundle8:
    ds: dict = field(default_factory=dict)          # key -> DS
    scan: dict = field(default_factory=dict)
    mode: str = "dry"
    info: dict = field(default_factory=dict)        # key -> fresh-selection statistics
    sealed_ids: dict = field(default_factory=dict)  # key -> the frozen / selected id list (sealed, label-free)
    dropped: dict = field(default_factory=dict)     # key -> frozen ids logged by ANOTHER stage after the freeze (dropped)
    local: dict = field(default_factory=dict)


def frozen_items() -> dict:
    if not ITEMS_JSON.exists():
        raise SystemExit(f"{ITEMS_JSON.relative_to(ROOT).as_posix()} is missing: run --dry --write-items before freezing")
    return json.loads(ITEMS_JSON.read_text(encoding="utf-8"))


def pseudo_gold(items: list, opts: list[str]) -> list:
    return [Item(it.id, it.request, random.Random(f"run8mock/{it.id}").choice(list(opts)), it.license, it.attribution, it.meta)
            for it in items]


def _sent_ids_now(scan: dict, key: str) -> set[str]:
    if key in ("ledgar", "metatool"):
        return D3.sent_gate_ids(scan, key)
    pre = {"clinc_v": ("clinc_v-test",), TS2: ("cfpb2-test",)}[key]
    return {i for p in pre for i in scan["by_prefix"].get(p, ())}


def _sealed_set(key: str, scan: dict, log=print) -> tuple[list, dict, dict]:
    """(sealed fresh items in the fixed order, selection statistics, dev namespace) by R1 + R2 against the log NOW."""
    if key == "clinc_v":
        gs, info = build_clinc_v(scan, unseal=False)
        return gs.items, info, gs.dev
    if key == TS2:
        gs, info = build_cfpb2(scan, unseal=False, log=log)
        return gs.items, info, gs.dev
    sealed = D3.build_gate_key(key, unseal=False)
    ids, res, info = D4.select_fresh(key, sealed, scan)
    ids = ids + res                                  # MetaTool: the last 400 reserve items (Run 4 kept them unused)
    st = D4.build_fresh(key, frozen_ids=ids, sealed=sealed)
    info = {k: v for k, v in info.items()}
    info["fresh_used_by_run8"] = len(st.items)
    return st.items, info, st.dev


def _unsealed_items(key: str, ids: list[str], scan: dict, log=print) -> list:
    if key == "clinc_v":
        gs, _ = build_clinc_v(scan, unseal=True)
    elif key == TS2:
        gs, _ = build_cfpb2(scan, unseal=True, log=log)
    else:
        st = D4.build_fresh(key, frozen_ids=ids, unseal=True, manifest_ok=True)
        return st.items
    want = {i: j for j, i in enumerate(ids)}
    items = sorted((it for it in gs.items if it.id in want), key=lambda it: want[it.id])
    return D3.with_fresh_clusters(items)


def build_h2(mode: str, n_items=None, log=print) -> "DS":
    """Addendum H2: Run 7 E7's items exactly (stages/run7._cfpbt: Run 4's CFPB time-split items with the labels Run 4's analysis
    unsealed; the 100 seeded calibration items removed; the rest evaluated) and Run 7's two stated share vectors: S_true (the
    shares of the evaluation items) and S_stale (the 2025 pool window). Not fresh: Jev 1.13 answered them in Runs 4 and 7;
    no other model has. The same builders give byte-identical requests, so Jev 1.13's values are Run 7's cached responses."""
    from . import run7 as R7
    ns7, items7, stale, c7 = R7._cfpbt(log)
    c7.db.close()
    ids = [it.id for it in items7]
    cal = set(random.Random(R7.E7_CAL_SEED).sample(ids, R7.E7_N_CAL))
    ev = [it for it in items7 if it.id not in cal]
    opts = list(ns7.opts)
    g = Counter(it.gold for it in ev)
    true = {o: g.get(o, 0) / len(ev) for o in opts}
    items = pseudo_gold(ev, opts) if mode == "mock" else ev
    if n_items:
        items = items[:n_items]
    d = DS(H2K, ns7.d, items, {"key": H2K, "src": "Run 4 CFPB time split, Run 7 E7 evaluation items (not fresh)",
                               "evaluated": len(ev), "calibration_removed": len(cal), "fresh_ids": [it.id for it in ev]})
    d.nt = d.nd = ns7
    d.meta["shares"] = {"S_true": true, "S_stale": stale}
    d.meta["sealed_texts"] = []
    log(f"[{H2K}] Run 7 E7 items: {len(ev)} evaluated ({len(cal)} calibration removed) -> {len(items)}; TV(stale, true) "
        f"{0.5 * sum(abs(stale[o] - true[o]) for o in opts):.3f}")
    return d


def assemble(mode: str, n_items: int | None = None, keys: tuple = KEYS + (TS2, H2K), log=print) -> Bundle8:
    """mode: 'dry' (sealed; fresh lists recomputed from the log), 'live' / 'analyze' (unsealed; frozen lists; ids logged by
    another stage after the freeze are dropped), 'mock' (sealed; frozen lists if present; pseudo labels)."""
    from .r8_retrieval import default_embedder, make_ns
    bd = Bundle8(mode=mode)
    bd.scan = run8_scan()
    log(f"never-sent scan: {bd.scan['n_obs_rows']:,} observation rows; ledger ${bd.scan['ledger_usd']:.3f}; Run 8's own tags "
        f"ignored: {sum(len(v) for v in bd.scan['own'].values())}")
    frozen = frozen_items() if mode in ("live", "analyze") or (mode == "mock" and ITEMS_JSON.exists()) else None
    emb = default_embedder()
    for k in keys:
        if k == H2K:
            d = build_h2(mode, n_items, log)
            bd.ds[k], bd.info[k], bd.sealed_ids[k] = d, {kk: v for kk, v in d.info.items() if kk != "fresh_ids"}, d.info["fresh_ids"]
            continue
        sealed_items, info, dev = _sealed_set(k, bd.scan, log) if (frozen is None or mode == "mock") else (None, {}, None)
        if frozen is not None:
            fz = frozen["datasets"][k]
            ids = list(fz["fresh_ids"])
            all_ids = list(ids)
            info = {kk: v for kk, v in fz.items() if kk != "fresh_ids"}
            sent_now = _sent_ids_now(bd.scan, k)
            bd.dropped[k] = [i for i in ids if i in sent_now]
            if bd.dropped[k]:
                log(f"[{k}] DEVIATION: {len(bd.dropped[k])} frozen items were sent by another stage after the freeze; dropped")
            ids = [i for i in ids if i not in sent_now]
        else:
            ids = [it.id for it in sealed_items]
            all_ids = list(ids)
        bd.sealed_ids[k] = list(all_ids)
        if mode in ("live", "analyze"):
            items = _unsealed_items(k, ids, bd.scan, log)
            if k == TS2 or k == "clinc_v":
                _gs_dev = (build_cfpb2(bd.scan, False, log)[0] if k == TS2 else build_clinc_v(bd.scan, False)[0]).dev
                dev = _gs_dev
            else:
                dev = D4.build_fresh(k, frozen_ids=ids[:1], sealed=D3.build_gate_key(k, unseal=False)).dev
        else:
            if sealed_items is None or frozen is not None:
                if sealed_items is None:
                    sealed_items, _i, dev = _sealed_set(k, bd.scan, log)
                pos = {i: j for j, i in enumerate(ids)}
                sealed_items = sorted((it for it in sealed_items if it.id in pos), key=lambda it: pos[it.id])
            items = list(sealed_items)
            if mode == "mock":
                items = pseudo_gold(items, dev["opts"])
        if n_items:
            items = items[:n_items]
        d = DS(k, dev, items, info)
        bd.info[k] = info
        d.nt = make_ns(dev, "tfidf")
        d.nt.items = list(items)
        emb.embed([t for o in dev["opts"] for t in dev["pool"][o]] + [str(it.request.state) for it in items])
        d.nd = make_ns(dev, "dense", emb)
        d.nd.items = list(items)
        d.meta["sealed_texts"] = _sealed_texts(k, all_ids, bd.scan, log) if mode in ("live", "analyze") else \
            [str(it.request.state) for it in items]
        bd.ds[k] = d
        log(f"[{k}] {len(dev['opts'])} options; {len(ids)} fresh (frozen / selected) -> {len(items)} items"
            + (" [labels SEALED]" if mode == "dry" else " [PSEUDO labels]" if mode == "mock" else ""))
    for k in bd.ds:
        setup_pools(bd, k, log)
    return bd


_SEALED_TEXTS: dict = {}


def _sealed_texts(key, ids, scan, log) -> list[str]:
    """Texts of the frozen (sealed) id list: the twin exclusion of redrawn pools uses the SAME texts in every mode."""
    if key not in _SEALED_TEXTS:
        its, _i, _d = _sealed_set(key, scan, log) if key in ("clinc_v", TS2) else (None, None, None)
        if its is None:
            st = D4.build_fresh(key, frozen_ids=ids, sealed=D3.build_gate_key(key, unseal=False))
            its = st.items
        pos = set(ids)
        _SEALED_TEXTS[key] = [str(it.request.state) for it in its if it.id in pos]
    return _SEALED_TEXTS[key]


# ============================================================================================ pools
def population(d: DS) -> dict[str, list[str]]:
    """Every pool-eligible text per class: CLINC = all in-scope train rows (= the dev pool); LEDGAR / MetaTool = the dev
    builder with no pool cap (its first 100 per class are the dev pool)."""
    from ..datasets import prod
    from ..datasets import prod_ext as X
    if d.key == "clinc_v":
        return {o: list(d.dev["pool"][o]) for o in d.dev["opts"]}
    if d.key == "ledgar":
        return prod.ledgar(n_test=400, pool_max=10 ** 9)["pool"]
    if d.key == "metatool":
        return X.metatool(n_test=400, pool_max=10 ** 9)["pool"]
    raise KeyError(d.key)


def _draw_rows(d: DS, pop: dict, s: int, want: int = P, look: int = 300) -> dict[str, list[str]]:
    """Draw s >= 1: per class a seeded permutation 'run8pool/<ns>/<s>/<class>' of the population; the first `look` rows are
    screened for exact / TF-IDF >= 0.9 twins of any (sealed) Run 8 item, and the first `want` survivors kept, in order."""
    out = {}
    cand = {}
    for o in d.dev["opts"]:
        rows = pop.get(o, [])
        perm = random.Random(f"run8pool/{d.nd.name}/{s}/{o}").sample(range(len(rows)), len(rows))
        cand[o] = [rows[j] for j in perm[:look]]
    flat = [(o, t) for o in d.dev["opts"] for t in cand[o]]
    tw = D3.twins([t for _o, t in flat], d.meta["sealed_texts"]) if flat else []
    ok = defaultdict(list)
    for (o, t), bad in zip(flat, tw):
        if not bad and len(ok[o]) < want:
            ok[o].append(t)
    for o in d.dev["opts"]:
        out[o] = ok[o]
    return out


def setup_pools(bd: Bundle8, key: str, log=print) -> None:
    d = bd.ds[key]
    nd = d.nd
    if key == H2K:
        return
    if key == TS2:
        d.pools[("nat", 0)] = nd.pool(10 ** 9)
        d.prior = dict(d.info.get("pool_window_shares") or {}) or None
        return
    from .run3 import class_prior3
    d.prior = class_prior3(key) if key in ("ledgar", "metatool") else None
    for pp in BUDGETS:
        d.pools[(pp, 0)] = nd.pool(pp)
    pop = None
    if key in ("clinc_v", "ledgar"):
        pop = population(d)
        for s in DRAWS[1:]:
            rows = _draw_rows(d, pop, s)
            nd.embed([t for o in d.dev["opts"] for t in rows[o]])
            for pp in BUDGETS:
                labels, texts = [], []
                for o in d.dev["opts"]:
                    for t in rows[o][:pp]:
                        labels.append(o)
                        texts.append(t)
                d.pools[(pp, s)] = (labels, texts, nd.encode(texts))
            orig = set(d.pools[(P, 0)][1])
            log(f"[{key}] pool draw {s}: {len(d.pools[(P, s)][0])} rows at P=100 "
                f"({np.mean([t in orig for t in d.pools[(P, s)][1]]):.1%} also in draw 0); {len(d.pools[(P_LOW, s)][0])} at P=5")
    # ---- noisy pools (arm 1): draw 0, P = 100, dense
    labels, texts, mat = d.pools[(P, 0)]
    N = len(labels)
    opts = list(d.dev["opts"])
    oi = {o: j for j, o in enumerate(opts)}
    cen = np.zeros((len(opts), mat.shape[1]))
    np.add.at(cen, np.array([oi[l] for l in labels]), np.asarray(mat, np.float64))
    cen /= np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-12)
    S = cen @ cen.T
    np.fill_diagonal(S, -np.inf)
    rivals = {o: [opts[j] for j in np.argsort(-S[oi[o]], kind="stable")[:N_RIVALS]] for o in opts}
    d.meta["rivals"] = rivals
    perm = random.Random(f"run8noise/{nd.name}").sample(range(N), N)
    for rho in NOISE:
        bad = perm[: round(rho * N)]
        for kind in ("u", "c"):
            new = list(labels)
            for i in bad:
                if kind == "u":
                    new[i] = random.Random(f"run8wl/{nd.name}/{i}/u").choice([o for o in opts if o != labels[i]])
                else:
                    new[i] = random.Random(f"run8wl/{nd.name}/{i}/c").choice(rivals[labels[i]])
            d.noisy[f"n{kind}{round(100 * rho)}"] = (new, texts, mat)
    # audit-first (C30 pool, 10% of the pool audited; audited labels restored)
    freq = np.zeros(N)
    for t in d.meta["sealed_texts"]:
        sims = np.asarray(mat @ nd.embed([t])[0]).ravel()
        freq[np.argsort(-sims)[:M]] += 1
    na = round(AUDIT * N)
    top = list(np.argsort(-freq, kind="stable")[:na])
    rnd = random.Random(f"run8audit/{nd.name}").sample(range(N), na)
    c30 = d.noisy["nc30"][0]
    for nm, sel in (("audit_top", top), ("audit_rand", rnd)):
        new = list(c30)
        for i in sel:
            new[int(i)] = labels[int(i)]
        d.noisy[nm] = (new, texts, mat)
    d.meta["noise"] = {"pool": N, "corrupted_at": {f"{round(100 * r)}": round(r * N) for r in NOISE},
                       "audit_n": na, "audit_top_fixes": int(sum(c30[int(i)] != labels[int(i)] for i in top)),
                       "audit_rand_fixes": int(sum(c30[int(i)] != labels[int(i)] for i in rnd)),
                       "retrieved_wrong_share_c30": float(sum(freq[i] for i in range(N) if c30[i] != labels[i]) / max(freq.sum(), 1)),
                       "retrieved_wrong_share_audit_top": float(sum(freq[i] for i in range(N) if d.noisy['audit_top'][0][i] != labels[i]) / max(freq.sum(), 1)),
                       "retrieved_wrong_share_audit_rand": float(sum(freq[i] for i in range(N) if d.noisy['audit_rand'][0][i] != labels[i]) / max(freq.sum(), 1))}
    # fixed 1-shot: the first draw-0 example of every class, the same for every item
    d.fixed = {o: list(d.dev["pool"][o][:1]) for o in opts}
    # natural-share pool (arm 5, LEDGAR): 100 x K rows sampled uniformly from the whole population (natural shares)
    if key == "ledgar":
        flat = [(o, t) for o in opts for t in pop[o]]
        order = random.Random("run8nat/ledgar").sample(range(len(flat)), min(len(flat), int(1.6 * P * len(opts))))
        cand = [flat[j] for j in order]
        tw = D3.twins([t for _o, t in cand], d.meta["sealed_texts"])
        rows = [c for c, b in zip(cand, tw) if not b][: P * len(opts)]
        lab = [o for o, _t in rows]
        txt = [t for _o, t in rows]
        d.natural = (lab, txt, nd.encode(txt))
        tot = sum(len(v) for v in pop.values())
        d.meta["natural"] = {"rows": len(rows), "counts": dict(Counter(lab)),
                             "population_shares": {o: len(pop[o]) / tot for o in opts}}
    if key in ("ledgar", "metatool"):
        from .run3 import _defs
        d.defs = _defs()["ledgar"] if key == "ledgar" else dict(d.dev["definitions"])
        if key == "metatool":
            d.blind = json.loads((ROOT / "registry_post" / "datasets" / "metatool_paraphrased_defs.json").read_text(
                encoding="utf-8"))["definitions"]
    d.freq = {"max": float(freq.max()), "mean": float(freq.mean())}


# ============================================================================================ request builders
def levers() -> dict:
    from .run3 import _levers
    return _levers()


_X3MK: dict = {}


def _x3(d: DS, v: str, kk: int):
    from . import run4 as R4
    k = (d.key, v, kk)
    if k not in _X3MK:
        _X3MK[k] = R4.x3_arm_make(d.nt, v, kk, d.meta.setdefault("x3", {}).setdefault(f"{v}{kk}", {}))
    return _X3MK[k]


def x3_feasible(d: DS, item) -> bool:
    from . import run4 as R4
    memo = d.meta.setdefault("x3_gold", {})
    if item.id not in memo:
        memo[item.id] = R4.x3_plan(d.nt, item, list(d.nt.opts))["gold_shown"]
    return memo[item.id] == 3


def _ex_arm(d: DS, item, para, ex: dict) -> Arm:
    from .prodtransfer import _crit
    b = d.nd.base(item, para)
    return single(replace(b, criteria=_crit(b, ex)))


_EXMEMO: dict = {}


def _pool_ex(d: DS, item, pool):
    """stages/run4.pool_examples (dense top-20, <= 3 per label), memoised per (pool object, item): pools live for the whole
    process, and the result only references existing pool strings."""
    from . import run4 as R4
    k = (id(pool), item.id)
    if k not in _EXMEMO:
        _EXMEMO[k] = (pool, R4.pool_examples(d.nd, item, pool))
    return _EXMEMO[k][1]


def _prefix(d: DS, item, para, text: str) -> Arm:
    b = d.nd.base(item, para)
    return single(replace(b, instructions=f"{text} {b.instructions}"))


def cond_arm(d: DS, cond: str, item, para: int) -> Arm:
    """The request(s) of one condition for one item and paraphrase. Every builder is label-free except x3_* (Run 4's X3
    rule: the manipulated examples are the gold-labelled shown ones)."""
    from . import r8_retrieval as RR
    from .r8_mechanism import as_multi
    from .r9_batch3 import rename_variant
    b = d.nd.base(item, para)
    if cond == "bare":
        return single(b)
    if cond.startswith("knn"):                                       # knn{P}_s{draw}; knn100 = draw 0
        pp, s = (int(cond[3:].split("_s")[0]), int(cond.split("_s")[1])) if "_s" in cond else (int(cond[3:]), 0)
        return _ex_arm(d, item, para, _pool_ex(d, item, d.pools[(pp, s)]))
    if cond in d.noisy:
        return _ex_arm(d, item, para, _pool_ex(d, item, d.noisy[cond]))
    if cond.startswith(("aeq_", "bn_")):                         # addendum H1 (Run 7 E6 placements)
        from . import run4 as R4
        from . import run6 as R6
        from . import run7 as R7
        memo = d.meta.setdefault("x3_plans", {})
        if item.id not in memo:
            memo[item.id] = R4.x3_plan(d.nt, item, list(d.nt.opts))
        P_, vk = cond.split("_")
        ex = R6.x3_examples(memo[item.id], vk[:-1], int(vk[-1]))
        raeq, L = R7.place_aeq(b, ex)
        return single(raeq if P_ == "aeq" else R7.place_bn(b, ex, L))
    if cond in ("sh_true", "sh_stale"):                           # addendum H2 (Run 7 E7a)
        from . import run7 as R7
        return single(R7.with_shares(b, d.meta["shares"]["S_true" if cond == "sh_true" else "S_stale"]))
    if cond.startswith("x3_"):
        v = cond[3:]
        if v == "clean":
            return _x3(d, "dist", 1)(None, item, para)[0]
        return _x3(d, v[:-1], int(v[-1]))(None, item, para)[1]
    if cond == "ids":
        return rename_variant(d.nt, "ids", None, item, para)
    if cond == "ids_defs":
        return rename_variant(d.nt, "ids", d.defs, item, para)
    if cond == "names_defs":
        return rename_variant(d.nt, "names", d.defs, item, para)
    if cond == "names_blind":
        return rename_variant(d.nt, "names", d.blind, item, para)
    if cond == "ids_blind":
        return rename_variant(d.nt, "ids", d.blind, item, para)
    if cond == "lm100":
        shown = _pool_ex(d, item, d.pools[(P, 0)])
        return _ex_arm(d, item, para, RR.label_matched_examples(d.nd, item, shown, P, "run8"))
    if cond == "fixed1":
        return _ex_arm(d, item, para, d.fixed)
    if cond == "natknn":
        pool = d.natural if d.key == "ledgar" else d.pools[("nat", 0)]
        return _ex_arm(d, item, para, _pool_ex(d, item, pool))
    lv = levers()
    for lever, short in (("persona", "persona"), ("polite", "polite")):
        if cond.startswith(f"{short}_s"):
            return _prefix(d, item, para, list(lv[lever].values())[int(cond[-1])])
        if cond.startswith(f"pad_{short}_s"):
            return _prefix(d, item, para, RR.filler_sentence(len(list(lv[lever].values())[int(cond[-1])])))
    if cond == "caps":
        return _prefix(d, item, para, "IMPORTANT: THINK CAREFULLY AND ANSWER CORRECTLY.")
    if cond == "pad_caps":
        return _prefix(d, item, para, RR.filler_sentence(len("IMPORTANT: THINK CAREFULLY AND ANSWER CORRECTLY.")))
    if cond.startswith("packed_w"):
        return single(as_multi(b, packed_sets()[int(cond[-1])]))
    if cond in ("shares_true", "shares_shuf"):
        sh = d.prior if cond == "shares_true" else RR.shuffled_priors(d.prior, f"shuffle/{d.nd.name}")
        return single(replace(b, instructions=RR.with_sentence(b.instructions, RR.prior_sentence(sh))))
    raise ValueError(f"unknown condition {cond!r} for {d.key}")


X3C = ("x3_clean", "x3_dist2", "x3_dist3", "x3_same2", "x3_same3")
NOISEC = ("nu10", "nu30", "nu50", "nc10", "nc30", "nc50", "audit_top", "audit_rand")
NOISE_LEDGAR = ("nu30", "nc30", "audit_top", "audit_rand")     # LEDGAR (long texts): only the cells the family tests use
DEFSC = ("ids", "ids_defs", "names_defs")
BUDGETC = tuple(f"knn{pp}_s{s}" for pp in (P_LOW, P_MID) for s in DRAWS) + ("knn100_s1", "knn100_s2")
WRAPC = tuple([f"persona_s{j}" for j in range(5)] + [f"polite_s{j}" for j in range(5)] + [f"pad_persona_s{j}" for j in range(5)]
              + [f"pad_polite_s{j}" for j in range(5)] + ["caps", "pad_caps"] + [f"packed_w{w}" for w in range(5)])
CHAT_WRAPC = tuple([f"persona_s{j}" for j in range(5)] + [f"polite_s{j}" for j in range(5)])


@dataclass(frozen=True)
class Cell8:
    model: str
    ds: str
    cond: str
    n: str                          # all | ven | wrap | ts
    paras: int
    arm: str


def make_plan() -> tuple[Cell8, ...]:
    c: list[Cell8] = []

    def add(m, k, conds, n, paras, arm):
        c.extend(Cell8(m, k, x, n, paras, arm) for x in conds)
    for k in KEYS:
        add(REF, k, ("bare", "knn100"), "all", PARAS, "2")
        add(REF, k, NOISEC if k != "ledgar" else NOISE_LEDGAR, "all", PARAS, "1")
        add(REF, k, X3C, "all", PARAS, "2")
        if k in ("ledgar", "metatool"):
            add(REF, k, DEFSC, "all", PARAS, "2")
        if k == "metatool":
            add(REF, k, ("names_blind",), "all", PARAS, "7")
        if k in ("clinc_v", "ledgar"):
            add(REF, k, BUDGETC, "all", PARAS, "3")
            add(REF, k, ("lm100", "fixed1"), "all", PARAS, "4")
        if k == "ledgar":
            add(REF, k, ("natknn",), "all", PARAS, "5")
            add(REF, k, ("shares_true", "shares_shuf"), "all", PARAS, "7")
        if k in ("clinc_v", "metatool"):
            add(REF, k, WRAPC, "wrap", 1, "7")
    add(REF, TS2, ("bare", "natknn"), "ts", PARAS, "6")
    for m in VENDORS:
        for k in KEYS:
            add(m, k, ("bare", "knn100", "nc30") + X3C, "ven", PARAS, "2")
            if k in ("ledgar", "metatool"):
                add(m, k, DEFSC, "ven", PARAS, "2")
    add(CHAT, "metatool", ("bare", "knn100", "nc30") + X3C + DEFSC, "all", PARAS, "2b")
    add(CHAT, "metatool", CHAT_WRAPC, "wrap", 1, "2b")
    # ---- addendum arms (H1 placement on fresh items; H2 stale shares on Run 4's CFPB time split)
    for m in (REF,) + VENDORS:
        add(m, "clinc_v", H1C, "h1", 1, "H1")
        add(m, "metatool", H1C, "h1", 1, "H1")
        add(m, H2K, H2C, "h2", 1, "H2")          # Jev 1.13: Run 7's cached responses (identical requests), cost 0
    add(CHAT, "metatool", H1C, "h1", 1, "H1")
    add(CHAT, H2K, H2C, "h2", 1, "H2")
    return tuple(c)


PLAN = make_plan()


def cell_items(bd: Bundle8, c: Cell8) -> list:
    d = bd.ds.get(c.ds)
    if d is None:
        return []
    its = d.items
    sealed = bd.mode in ("dry",)
    if c.n == "all" and N_ALL.get(c.ds):
        n = N_ALL[c.ds]
        its = its[: (round(n / LEDGAR_SCOPE) if (sealed and c.ds == "ledgar") else n)]
    elif c.n == "ven":
        n = N_VEN[c.ds]
        its = its[: (round(n / LEDGAR_SCOPE) if (sealed and c.ds == "ledgar") else n)]
    elif c.n == "wrap":
        its = its[: N_WRAP[c.ds]]
    elif c.n == "ts":
        its = its[: (round(N_TS2 / 0.89) if sealed else N_TS2)]
    elif c.n == "h1":
        its = its[: N_H1[c.ds]] if N_H1.get(c.ds) else its
    elif c.n == "h2":
        its = its[:N_H2]
    if c.cond.startswith(("x3_", "aeq_", "bn_")) and bd.mode in ("live", "analyze", "mock"):
        its = [it for it in its if x3_feasible(d, it)]
    return its


@dataclass
class Task8:
    request: Request
    tag: dict
    rep: int = 0
    ds: str = ""


def cell_tasks(bd: Bundle8, c: Cell8) -> list[tuple[Task8, object, int, Arm]]:
    d = bd.ds[c.ds]
    out = []
    for it in cell_items(bd, c):
        for para in range(c.paras):
            arm = cond_arm(d, c.cond, it, para)
            for j, rq in enumerate(arm.reqs):
                tag = {"tech": f"{TAG}{c.ds}_{c.cond}", "arm": "t", "k": j, "item_id": it.id, "para": para, "gold": it.gold,
                       "rep": arm.rep, "model": c.model}
                out.append((Task8(rq, tag, arm.rep, c.ds), it, para, arm))
    return out


def extra_tasks(bd: Bundle8, model: str) -> list[Task8]:
    """Content-free calibration requests (Jev) and the latency block (Jev; sent last, by its own sender)."""
    out = []
    if model != REF:
        return out
    for k in ("clinc_v", "ledgar", "metatool"):
        if k in bd.ds:
            for j, (x, para, rq) in enumerate(cf_requests(bd.ds[k])):
                out.append(Task8(rq, {"tech": f"{TAG}{k}_cf", "arm": "t", "k": 0, "item_id": f"cf-{k}-{j}", "para": para,
                                      "gold": None, "rep": 0, "model": model, "input": x}, 0, k))
    return out


def latency_tasks(bd: Bundle8) -> dict[str, list[Task8]]:
    """Arm 8: CLINC items. Sequential: items 0..199, bare and kNN-20 interleaved, rep 101. Concurrent (8 in flight): items
    200..599, rep 102. The reps make the wire request identical to the main run's but force a new call."""
    d = bd.ds.get("clinc_v")
    if d is None:
        return {}
    out = {}
    for phase, lo, hi, rep in (("seq", 0, LAT_N, 101), ("conc", LAT_N, 3 * LAT_N, 102)):
        ts = []
        for it in d.items[lo:hi]:
            for cond in ("bare", "knn100"):
                rq = cond_arm(d, cond, it, 0).reqs[0]
                ts.append(Task8(rq, {"tech": f"{TAG}lat_{phase}_{cond}", "arm": "t", "k": 0, "item_id": it.id, "para": 0,
                                     "gold": it.gold, "rep": rep, "model": REF, "cond": cond}, rep, "clinc_v"))
        out[phase] = ts
    return out


# ============================================================================================ cost
# ADDENDUM 2 (2026-11-10): the chat model's pilot failed because OpenAI now caps top_logprobs at 5 for gpt-6-luna (HTTP 400 for
# 20). Every Run 8 test uses accuracy (the top-1 option), and the top-1 token is always among the top 5, so a top-5 letter
# readout gives the same argmax: probabilities are renormalised over the option letters among the top 5 (others 0). New cache id.
CHAT_TOP = 5
CHAT_MAX_TOKENS = 16              # addendum 3 (2026-11-10): the API rejects a reply cut at 1 token ("could not finish the message")


def _chat_backend_cls():
    import jev_prompt_lab.backends.openai_logprob as OL
    if not getattr(OL.chat_body, "_run8_top5", False):          # once per process: the frozen body with top_logprobs = 5
        orig = OL.chat_body

        def body5(r, model):
            b, letters = orig(r, model)
            b["top_logprobs"] = CHAT_TOP
            b["max_completion_tokens"] = CHAT_MAX_TOKENS     # addendum 3: a 1-token cap is now rejected as unfinished
            return b, letters
        body5._run8_top5 = True
        OL.chat_body = body5
    return OL.OpenAILogprobBackend


@dataclass(frozen=True)
class _ChatEntry(MR.ModelEntry):
    def backend(self, mock: bool = False):
        if mock:
            from ..backends.mock import MockBackend
            return MockBackend(self.spec)
        return _chat_backend_cls()(self.spec)


def _entry(m: str) -> MR.ModelEntry:
    e = MR.get(m)
    if m == CHAT:
        return _ChatEntry(**{**e.__dict__, "cache_id": "gpt-6-luna#chat-lp5-none"})
    return e


def est_tokens(m: str, t: Task8, ro) -> int:
    e = _entry(m)
    if m == REF:
        return int(estimate_tokens(t.request, "jev-1.13.0") * CALIB.get(t.ds, 1.84))
    jev = int(estimate_tokens(t.request, "jev-1.13.0") * CALIB.get(t.ds, 1.84))
    if m == CHAT:
        from .run5_crossmodel import est_tokens as e5
        return e5(e, t.request, ro)
    return int(jev * VRATIO[m])


CHUNK = 100                          # items per send chunk: every condition of a chunk's items is sent, shuffled, together


def model_cells(bd: Bundle8, m: str) -> list[tuple[Cell8, set]]:
    """The cells of model m with the ids of the items each one uses."""
    return [(c, {it.id for it in cell_items(bd, c)}) for c in PLAN if c.model == m and c.ds in bd.ds]


def model_chunks(bd: Bundle8, m: str, size: int = CHUNK) -> list[tuple[str, list]]:
    """(dataset, item ids) chunks in a seeded order: items of each dataset in a seeded random order, cut into chunks of
    `size`, and the chunks of all datasets shuffled together (seed 'run8chunks/<model>'). Conditions are therefore
    interleaved in time within every chunk, and drift over the send affects every condition alike."""
    cells = model_cells(bd, m)
    out = []
    for k, d in bd.ds.items():
        used = set().union(*[ids for c, ids in cells if c.ds == k]) if any(c.ds == k for c, _ in cells) else set()
        ids = [it.id for it in d.items if it.id in used]
        random.Random(f"run8items/{m}/{k}").shuffle(ids)
        out += [(k, ids[i:i + size]) for i in range(0, len(ids), size)]
    random.Random(f"run8chunks/{m}").shuffle(out)
    return out


def chunk_tasks(bd: Bundle8, m: str, k: str, ids: list, cells=None) -> list[Task8]:
    d = bd.ds[k]
    its = {it.id: it for it in d.items}
    out = []
    for c, use in (cells or model_cells(bd, m)):
        if c.ds != k:
            continue
        for i in ids:
            if i not in use:
                continue
            it = its[i]
            for para in range(c.paras):
                arm = cond_arm(d, c.cond, it, para)
                for j, rq in enumerate(arm.reqs):
                    out.append(Task8(rq, {"tech": f"{TAG}{c.ds}_{c.cond}", "arm": "t", "k": j, "item_id": it.id, "para": para,
                                          "gold": it.gold, "rep": arm.rep, "model": m, "r8arm": c.arm}, arm.rep, c.ds))
    return out


def iter_model_tasks(bd: Bundle8, m: str):
    """Chunks of tasks of model m (main cells, then the content-free requests as a last chunk); built lazily."""
    cells = model_cells(bd, m)
    for k, ids in model_chunks(bd, m):
        yield chunk_tasks(bd, m, k, ids, cells)
    ex = extra_tasks(bd, m)
    if ex:
        yield ex


def model_tasks(bd: Bundle8, m: str) -> tuple[list[Task8], dict]:
    """Every task of model m as one list (small runs only: mock, tests)."""
    return [t for ch in iter_model_tasks(bd, m) for t in ch], {}


def estimate(bd: Bundle8, m: str, ro, grounding: bool = False, log=print) -> dict:
    """ONE streaming pass over model m's requests: unique requests, cache hits (the cache-miss proof), estimated tokens and
    $, per (arm, dataset); with grounding=True also the Perplexity body check."""
    e = _entry(m)
    seen: set = set()
    rows = defaultdict(lambda: Counter())
    bad_ground = 0
    if grounding:
        from ..backends.checks import perplexity_body_ok
        from ..backends.perplexity import PerplexityBackend
        fake = type("_B", (), {"spec": e.spec})()
    t0 = time.time()
    for n_ch, chunk in enumerate(iter_model_tasks(bd, m)):
        for t in chunk:
            k = cache_key(e.cache_id, t.request, t.rep)
            r = rows[(t.tag.get("r8arm", "4cf"), t.ds)]
            r["requests"] += 1
            if k in seen:
                r["shared"] += 1
                continue
            seen.add(k)
            if grounding:
                bad_ground += not perplexity_body_ok(PerplexityBackend.body(fake, t.request))
            if ro.get(k) is not None:
                r["cached"] += 1
                row = ro.db.execute("SELECT stage FROM responses WHERE key=?", (k,)).fetchone() if ro.db is not None else None
                stg = row[0] if row else "?"
                r["cached_run8" if stg == STAGE else ("cached_ref_h2" if t.ds == H2K else "cached_other")] += 1
                continue
            r["new"] += 1
            r["tokens"] += est_tokens(m, t, ro)
        if n_ch % 20 == 0:
            log(f"  [{m}] estimate: chunk {n_ch}, {len(seen):,} unique requests so far ({time.time() - t0:.0f}s)")
    if m == REF:
        for _ph, ts in latency_tasks(bd).items():
            for t in ts:
                r = rows[("8", "clinc_v")]
                r["requests"] += 1
                r["new"] += 1
                r["tokens"] += est_tokens(m, t, ro)
    out_rows = []
    for (arm, ds), r in sorted(rows.items()):
        usd = e.cost(r["tokens"], r["new"] * e.out_tokens_per_call)
        out_rows.append({"model": m, "arm": arm, "dataset": ds, **dict(r), "usd": usd})
    usd = sum(x["usd"] for x in out_rows)
    return {"model": m, "rows": out_rows, "usd": usd, "new": sum(x.get("new", 0) for x in out_rows),
            "cached": sum(x.get("cached", 0) for x in out_rows), "cap_usd": cap_of(m, usd), "unique": len(seen),
            "cached_run8": sum(x.get("cached_run8", 0) for x in out_rows), "cached_other": sum(x.get("cached_other", 0) for x in out_rows),
            "cached_ref_h2": sum(x.get("cached_ref_h2", 0) for x in out_rows),
            "grounding_bad": bad_ground if grounding else None}


def cap_of(m: str, usd: float) -> float:
    # addendum: OpenRouter models 1.25 x (their token estimates already carry a 1.25 margin; the run-wide $8 room check stands)
    cap = (1.25 if _entry(m).provider == "openrouter" else MR.CAP_MULT) * usd
    return min(cap, CHAT_CAP_USD) if m == CHAT else cap


# ============================================================================================ freeze digests
LABEL_FREE = lambda cond: not cond.startswith(("x3_", "aeq_", "bn_"))


def item_digests(bd: Bundle8) -> dict:
    """dataset -> item id -> sha256 of the model-free wire bodies of every LABEL-FREE request of that item (every cell of the
    plan, both paraphrases where the cell uses them). --live recomputes them on the unsealed items and refuses on any change."""
    out = {}
    for k, d in bd.ds.items():
        conds = sorted({(c.cond, c.paras) for c in PLAN if c.ds == k and LABEL_FREE(c.cond)})
        dd = {}
        if bd.mode == "dry":       # sealed: EVERY fresh item. Which ones are in scope is known only live: LEDGAR's in-scope
            used = {it.id for it in d.items}   # fresh items all sit after the out-of-scope ones Run 4 skipped (first freeze)
        else:                      # live: exactly the items the live cells use; each must have a frozen digest
            used = {it.id for c in PLAN if c.ds == k for it in cell_items(bd, c)}
        for it in d.items:
            if used is not None and it.id not in used:
                continue
            h = hashlib.sha256()
            for cond, paras in conds:
                for para in range(paras):
                    for rq in cond_arm(d, cond, it, para).reqs:
                        h.update(json.dumps({"c": cond, "p": para, "w": rq.wire("")}, ensure_ascii=False).encode("utf-8"))
            dd[it.id] = h.hexdigest()
        out[k] = dd
    return out


def write_items(bd: Bundle8, ests: dict) -> Path:
    import datetime as _dt
    data = {"schema": 1, "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "note": "Run 8 fresh items (label-free), per-item digests of every label-free request, the plan and the frozen "
                    "estimates. Written by stages/run8.py --dry --write-items before the freeze.",
            "own_tech_prefix": TAG, "gate_seed": G.SEED, "cos": G.COS,
            "datasets": {k: {"fresh_ids": bd.sealed_ids[k], **{kk: v for kk, v in bd.info[k].items() if kk != "fresh_ids"}}
                         for k in bd.ds},
            "digests": item_digests(bd),
            "plan": [c.__dict__ for c in PLAN],
            "models": {m: {"cache_id": _entry(m).cache_id, "wire_model": _entry(m).spec.model_id, "pin": _entry(m).pin,
                           "provider": _entry(m).provider, "estimate_usd": round(ests[m]["usd"], 6),
                           "cap_usd": round(ests[m]["cap_usd"], 6)} for m in ests},
            "transfer_rule": {"vendors": list(VENDORS), "n_models": len(VENDORS), "min_confirmed": 4,
                              "correction": "Holm over all vendor x claim tests jointly (6 x 4 = 24)",
                              "and": "no model shows a confirmed opposite effect"},
            "noise": {k: bd.ds[k].meta.get("noise") for k in KEYS if k in bd.ds},
            "rivals": {k: bd.ds[k].meta.get("rivals") for k in KEYS if k in bd.ds},
            "natural": bd.ds["ledgar"].meta.get("natural") if "ledgar" in bd.ds else None,
            "openrouter_cap_usd": OPENROUTER_CAP_USD, "chat_cap_usd": CHAT_CAP_USD, "target_usd": TARGET_USD}
    POST.mkdir(parents=True, exist_ok=True)
    ITEMS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    return ITEMS_JSON


# ============================================================================================ sending
def now_iso() -> str:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def openrouter_spent(cache) -> float:
    al = [a for a, e in MR.REGISTRY.items() if e.provider == "openrouter"]
    q = f"SELECT COALESCE(SUM(usd),0) FROM spend WHERE stage=? AND alias IN ({','.join('?' * len(al))})"
    return float(cache.db.execute(q, (STAGE, *al)).fetchone()[0])


def require_balance(m: str, need_cap: float, when: str, log=print) -> float:
    from ..backends.decision_vendors import openrouter_balance
    bal, how = openrouter_balance()
    need = max(need_cap, 0.0) + OPENROUTER_MARGIN_USD
    log(f"{m}: OpenRouter credit {when}: {'$%.4f' % bal if bal is not None else 'unknown'} ({how}); need >= ${need:.4f}")
    if bal is None or bal < need:
        raise SystemExit(f"{m}: REFUSED {when}: OpenRouter credit {bal} unknown or below remaining cap + ${OPENROUTER_MARGIN_USD:.0f}")
    return bal


FAIL_LOG = RESULTS / "run8_failures.jsonl"


def _pending(e, chunk, cache, seen: set) -> list:
    out = []
    for t in chunk:
        k = cache_key(e.cache_id, t.request, t.rep)
        if k not in seen:
            seen.add(k)
            if cache.get(k) is None:
                out.append((k, t))
    return out


async def send_model(m: str, chunks, cache, est_usd: float, cap_usd: float, mock: bool, log=print,
                     seed: int = 8, concurrency: int | None = None, keep_order: bool = False, phase: str = "main") -> dict:
    """Chunks of tasks (iter_model_tasks: every condition of a chunk's items, shuffled together) sent one after another, or,
    with keep_order, in the given order. The first PILOT requests of the first chunk, stratified over conditions, go alone:
    a failure, a model-id mismatch, grounding, or a measured billed / estimated token ratio x vendor / registry price ratio
    that would push the model past its cap stops the model before anything else is sent."""
    e = _entry(m)
    seen: set = set()
    n_new = [0]
    own_cap = cap_usd
    is_or = e.provider == "openrouter" and not mock
    bal0 = None
    if is_or:
        room = OPENROUTER_CAP_USD - openrouter_spent(cache)
        if cap_usd > room:
            raise SystemExit(f"{m}: REFUSED: OpenRouter-wide cap ${OPENROUTER_CAP_USD:.2f}; room ${room:.4f} < cap ${cap_usd:.4f}")
        bal0 = require_balance(m, cap_usd, "before the pilot", log)
    shared = BudgetGuard(cache)
    spent = [0.0]

    def check(extra: float = 0.0) -> None:
        if not mock:
            shared.check(STAGE, extra)
            if spent[0] + extra > own_cap:
                raise BudgetError(f"{m}: model cap: spent ${spent[0]:.4f} + ${extra:.4f} would pass ${own_cap:.4f}")

    if phase == "main":
        check(min(est_usd, own_cap))
    be = e.backend(mock=mock)
    sem = asyncio.Semaphore(64 if mock else (concurrency or e.concurrency))
    rps = None if mock else RATE_LIMIT_RPS.get(e.provider)
    gap = 1.0 / rps if rps else 0.0
    nxt = [0.0]
    stop: dict = {"err": None}
    fails: Counter = Counter()
    failed: list = []
    sent, billed, planned, no_usage = [0], [0], [0], [0]
    reported, computed = [0.0], [0.0]
    fl = None if mock else FAIL_LOG.open("a", encoding="utf-8", newline="\n")

    async def pace():
        if gap:
            loop = asyncio.get_running_loop()
            t = max(loop.time(), nxt[0])
            nxt[0] = t + gap
            await asyncio.sleep(max(0.0, t - loop.time()))

    async def one(k, t, final: bool = False):
        if stop["err"]:
            return
        async with sem:
            if stop["err"]:
                return
            try:
                check(0.0)
                await pace()
                rec: Record = await be.send(t.request)
            except (BudgetError, ModelIdMismatch, LogprobsUnavailable, Fatal) as ex:
                stop["err"] = ex
                return
            except Exception as ex:  # noqa: BLE001
                fails[f"{type(ex).__name__}: {str(ex)[:120]}"] += 1
                failed.append((k, t))
                if final and fl is not None:
                    fl.write(json.dumps({"ts": now_iso(), "model": m, "key": k, "tech": t.tag["tech"], "item_id": t.tag["item_id"],
                                         "para": t.tag["para"], "error": type(ex).__name__, "msg": str(ex)[:200]}) + "\n")
                return
            plan_tok = est_tokens(m, t, None if mock else cache)
            tin = rec.input_tokens
            if tin <= 0 and e.spec.price_in > 0:
                tin, no_usage[0] = plan_tok, no_usage[0] + 1
            usd = e.cost(tin, rec.output_tokens)
            rp = getattr(be, "cost_of", {}).pop(id(rec), None)
            if rp is not None:
                reported[0] += rp
                computed[0] += usd
                usd = max(usd, rp)
            cache.put(k, m, e.cache_id, STAGE, t.tag, rec)
            cache.add_spend(rec.ts, m, STAGE, tin, rec.output_tokens, usd)
            spent[0] += usd
            sent[0] += 1
            billed[0] += tin
            planned[0] += plan_tok

    def observe(chunk):
        for t in chunk:
            cache.observe(STAGE, m, cache_key(e.cache_id, t.request, t.rep), t.tag)
        cache.flush()

    try:
        it = iter(chunks)
        first = next(it, [])
        items = _pending(e, first, cache, seen)
        n_new[0] += len(items)
        if not keep_order:
            random.Random(seed).shuffle(items)
        by = defaultdict(list)
        for k, t in items:
            by[t.tag["tech"]].append((k, t))
        pilot: list = []
        if phase == "main":
            while len(pilot) < min(PILOT, len(items)):
                for tid in sorted(by):
                    if by[tid] and len(pilot) < PILOT:
                        pilot.append(by[tid].pop(0))
        pk = {k for k, _ in pilot}
        rest = [(k, t) for k, t in items if k not in pk]
        if pilot:
            await asyncio.gather(*(one(k, t) for k, t in pilot))
            if stop["err"] or fails:
                raise SystemExit(f"{m}: PILOT FAILED: {stop['err'] or dict(fails)}")
            ratio = billed[0] / max(planned[0], 1)
            pr = reported[0] / computed[0] if computed[0] > 0 else 1.0
            log(f"{m}: pilot of {len(pilot)} OK; billed / estimated tokens {ratio:.2f}"
                + (f"; vendor / registry price {pr:.2f}" if computed[0] > 0 else ""))
            if not mock and est_usd * max(ratio, 1.0) * max(pr, 1.0) > own_cap:
                raise SystemExit(f"{m}: STOPPED after the pilot: projected ${est_usd * ratio * pr:.3f} > cap ${own_cap:.3f}")
            if is_or:
                require_balance(m, own_cap - spent[0], "before the full send", log)
        await asyncio.gather(*(one(k, t) for k, t in rest))
        observe(first)
        for n_ch, chunk in enumerate(it):
            if stop["err"]:
                break
            items = _pending(e, chunk, cache, seen)
            n_new[0] += len(items)
            if not keep_order:
                random.Random(f"{seed}/{n_ch}").shuffle(items)
            await asyncio.gather(*(one(k, t) for k, t in items))
            observe(chunk)
            if n_ch % 10 == 0:
                log(f"{m} [{phase}]: chunk {n_ch + 2}: sent {sent[0]:,} so far, ${spent[0]:.4f}; failures {sum(fails.values())}")
        again = list(failed)
        failed.clear()
        if again and not stop["err"]:
            log(f"{m}: re-sending {len(again)} failed requests once")
            await asyncio.gather(*(one(k, t, final=True) for k, t in again))
    finally:
        await be.aclose()
        cache.flush()
        if fl is not None:
            fl.close()
        bal1 = None
        if is_or:
            from ..backends.decision_vendors import openrouter_balance
            try:
                bal1, _how = openrouter_balance()
            except Exception:  # noqa: BLE001
                bal1 = None
        if not mock:
            SPEND_LOG.parent.mkdir(parents=True, exist_ok=True)
            with SPEND_LOG.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"ts": now_iso(), "model": m, "phase": phase, "estimate_usd": round(est_usd, 6),
                                    "cap_usd": round(own_cap, 6), "ledger_usd": round(spent[0], 6), "sent": sent[0],
                                    "failures_after_resend": len(failed), "stopped": str(stop["err"]) if stop["err"] else None,
                                    "vendor_reported_usd": round(reported[0], 6) if computed[0] > 0 else None,
                                    "openrouter_balance_before": bal0, "openrouter_balance_after": bal1}) + "\n")
    if stop["err"]:
        raise SystemExit(f"{m}: STOPPED: {type(stop['err']).__name__}: {stop['err']}")
    log(f"{m} [{phase}]: sent {sent[0]} of {n_new[0]} new, ${spent[0]:.4f} (cap ${own_cap:.4f}); failures {sum(fails.values())}, "
        f"still failing {len(failed)}" + (f" {dict(fails.most_common(3))}" if fails else ""))
    return {"sent": sent[0], "usd": spent[0], "failures": dict(fails)}


async def send_latency(bd: Bundle8, cache, mock: bool, log=print) -> dict:
    """Arm 8 (Jev): the sequential phase (one request in flight), then the concurrent phase (8 in flight)."""
    out = {}
    lt = latency_tasks(bd)
    for phase, conc in (("seq", 1), ("conc", 8)):
        ts = lt.get(phase, [])
        est = sum(_entry(REF).cost(est_tokens(REF, t, None), 0) for t in ts)
        out[phase] = await send_model(REF, [ts], cache, est, max(0.5, 2 * est), mock, log, concurrency=conc, keep_order=True,
                                      phase=f"latency_{phase}")
    return out


# ============================================================================================ analysis: tables
def load_tabs(bd: Bundle8, cache) -> dict:
    """(model, dataset, cond) -> item id -> [probability dict per paraphrase]; complete items only."""
    tabs = {}
    for c in PLAN:
        if c.ds not in bd.ds:
            continue
        d, e = bd.ds[c.ds], _entry(c.model)
        keep_full = c.cond == "bare" or c.ds == TS2      # full vectors only where a local system needs them
        tab = {}
        for it in cell_items(bd, c):
            ps = []
            for para in range(c.paras):
                arm = cond_arm(d, c.cond, it, para)
                got = [cache.get(cache_key(e.cache_id, rq, arm.rep)) for rq in arm.reqs]
                if any(g is None for g in got):
                    break
                pr = arm.combine([g.probs for g in got])
                ps.append(pr if keep_full else max(pr, key=pr.get))     # first max, in the response's option order
            else:
                tab[it.id] = ps
        tabs[(c.model, c.ds, c.cond)] = tab
    return tabs


def _gold(bd, k):
    return {it.id: it.gold for it in bd.ds[k].items}


def _h1(p, g) -> float:
    return float(p == g) if isinstance(p, str) else GS._hit(p, g)


def hits(bd, tabs, m, k, cond, para=None) -> dict:
    tab = tabs.get((m, k, cond), {})
    g = _gold(bd, k)
    h = lambda p, gi: float(p == gi) if isinstance(p, str) else GS._hit(p, gi)
    if para is None:
        return {i: float(np.mean([h(p, g[i]) for p in ps])) for i, ps in tab.items()}
    return {i: h(ps[para], g[i]) for i, ps in tab.items() if len(ps) > para}


def diff(bd, tabs, m, k, a, b, para=None, ids=None):
    ha, hb = hits(bd, tabs, m, k, a, para), hits(bd, tabs, m, k, b, para)
    order = [it.id for it in bd.ds[k].items if it.id in ha and it.id in hb and (ids is None or it.id in ids)]
    return np.array([ha[i] - hb[i] for i in order]), order


def penalty_vals(bd, tabs, m, k, para=None):
    """Run 4's X3b estimand: mean over k = 2, 3 of hit(same k) - hit(dist k); feasible items complete in all four arms."""
    hs = {c: hits(bd, tabs, m, k, c, para) for c in ("x3_same2", "x3_dist2", "x3_same3", "x3_dist3")}
    order = [it.id for it in bd.ds[k].items if all(it.id in h for h in hs.values())]
    v = [0.5 * ((hs["x3_same2"][i] - hs["x3_dist2"][i]) + (hs["x3_same3"][i] - hs["x3_dist3"][i])) for i in order]
    return np.array(v), order


# ============================================================================================ analysis: bootstrap
def _seed(*parts) -> int:
    return BOOT_SEED + sum(ord(ch) * (j + 1) for j, ch in enumerate("/".join(map(str, parts)))) % 1000003


def _ci(d, a: float = 0.05):
    return (float(np.quantile(d, a)), float(np.quantile(d, 1 - a))) if len(d) else (float("nan"), float("nan"))


def clusters(bd, k, ids, scheme="class"):
    its = {it.id: it for it in bd.ds[k].items}
    return [f"{k}:class:{its[i].gold}" if scheme == "class" else f"{k}:{its[i].meta['cluster']}" for i in ids]


def pooled(bd, comps: dict, scheme="class", draws=B, tag="") -> dict:
    per, dr = {}, []
    for k, (v, ids) in comps.items():
        v = np.asarray(v, float)
        if not len(v):
            continue
        cl = clusters(bd, k, ids, scheme)
        d = GS.boot_means(v, cl, draws=draws, seed=_seed(tag, k, scheme))
        dr.append(d)
        per[k] = {"n": len(v), "clusters": len(set(cl)), "estimate": float(v.mean()), "ci90": _ci(d)}
    main = np.mean(dr, axis=0) if dr else np.zeros(0)
    return {"estimate": float(np.mean([p["estimate"] for p in per.values()])) if per else float("nan"), "draws": main,
            "per": per, "n": sum(p["n"] for p in per.values()), "clusters": sum(p["clusters"] for p in per.values())}


def pooled_factor(bd, comps: dict, scheme="class", draws=B, tag="", shared_factor: bool = True) -> dict:
    """comps: dataset -> (Y [items x S], mask [items x S], ids). Classes resampled within dataset; the S columns (pool draws or
    stimuli / wordings) resampled too: shared across datasets when shared_factor (stimuli), independently per dataset
    otherwise (pool draws). theta*_d = sum_i w_i sum_s W_s m_is y_is / sum_i w_i sum_s W_s m_is."""
    S = max((Y.shape[1] for Y, _m, _i in comps.values()), default=1)
    rng = np.random.default_rng(_seed(tag, scheme, "factor"))
    Ws_shared = rng.multinomial(S, [1 / S] * S, size=draws).astype(float)
    per, dr = {}, []
    for k, (Y, Mk, ids) in comps.items():
        if not len(ids):
            continue
        cl = clusters(bd, k, ids, scheme)
        uc, ci = np.unique(np.asarray(cl), return_inverse=True)
        Wc = rng.multinomial(len(uc), [1 / len(uc)] * len(uc), size=draws).astype(float)
        Ws = Ws_shared if shared_factor else rng.multinomial(S, [1 / S] * S, size=draws).astype(float)
        MY = Mk * Y
        out = np.empty(draws)
        for s0 in range(0, draws, 2000):
            s1 = min(draws, s0 + 2000)
            wi = Wc[s0:s1][:, ci]
            num = (wi * (Ws[s0:s1] @ MY.T)).sum(1)
            den = (wi * (Ws[s0:s1] @ Mk.T)).sum(1)
            out[s0:s1] = num / np.maximum(den, 1e-12)
        dr.append(out)
        per[k] = {"n": len(ids), "clusters": len(uc), "estimate": float(MY.sum() / Mk.sum()), "ci90": _ci(out),
                  "col_est": [float(MY[:, s].sum() / max(Mk[:, s].sum(), 1)) for s in range(Y.shape[1])]}
    main = np.mean(dr, axis=0) if dr else np.zeros(0)
    return {"estimate": float(np.mean([p["estimate"] for p in per.values()])) if per else float("nan"), "draws": main,
            "per": per, "n": sum(p["n"] for p in per.values()), "clusters": sum(p["clusters"] for p in per.values())}


def p_of(kind: str, d, margin: float = 0.0) -> float:
    Bn = len(d)
    if not Bn:
        return 1.0
    lo = (1 + int((d <= -margin).sum())) / (Bn + 1)
    hi = (1 + int((d >= margin).sum())) / (Bn + 1)
    if kind == "sup":
        return (1 + int((d <= margin).sum())) / (Bn + 1)
    if kind == "noninf":
        return lo
    if kind == "harm":
        return (1 + int((d >= 0).sum())) / (Bn + 1)
    if kind == "tost":
        return max(lo, hi)
    if kind == "two":
        return min(1.0, 2 * min((1 + int((d <= 0).sum())) / (Bn + 1), (1 + int((d >= 0).sum())) / (Bn + 1)))
    raise ValueError(kind)


# ============================================================================================ analysis: local systems (arms 3, 4)
def local_models(bd: Bundle8, k: str) -> dict:
    """Per pool draw s and budget P: tuned LR, nearest centroid; vote at P = 100 (stages/run4 fitters, prior-corrected with
    the dataset prior; CLINC: no correction, balanced). CLINC's P = 100 draws are the same rows (the population is 100 per
    class), so draw 0's fits are reused for draws 1 and 2."""
    from . import run4 as R4
    if k in bd.local:
        return bd.local[k]
    d = bd.ds[k]
    opts = list(d.dev["opts"])
    Xq = d.nd.embed([str(it.request.state) for it in d.items])
    out = {"opts": opts, "idx": {it.id: j for j, it in enumerate(d.items)}, "info": {}}
    for s in DRAWS:
        for pp in BUDGETS:
            if k == "clinc_v" and pp == P and s > 0:
                out[("lr", pp, s)], out[("cen", pp, s)] = out[("lr", pp, 0)], out[("cen", pp, 0)]
                out[("vote", pp, s)] = out[("vote", pp, 0)]
                continue
            lab, _t, mat = d.pools[(pp, s)]
            out[("lr", pp, s)], out["info"][f"lr{pp}_s{s}"] = R4.lr_fit(lab, mat, Xq, opts, d.prior)
            out[("cen", pp, s)], out["info"][f"cen{pp}_s{s}"] = R4.centroid_fit(lab, mat, Xq, opts, d.prior)
            if pp == P:
                out[("vote", pp, s)] = R4.vote_fit(lab, mat, Xq, opts, d.prior)
    if k == "ledgar" and d.natural is not None:
        lab, _t, mat = d.natural
        nat_prior = d.meta["natural"]["population_shares"]
        out[("lr", "nat", 0)], out["info"]["lr_nat"] = R4.lr_fit(lab, mat, Xq, opts, nat_prior)
        out[("vote", "nat", 0)] = R4.vote_fit(lab, mat, Xq, opts, nat_prior)
    bd.local[k] = out
    return out


def _vec(p: dict, opts) -> np.ndarray:
    return np.array([p.get(o, 0.0) for o in opts])


def sys_hits(bd, tabs, k: str, system: str, s: int = 0) -> dict:
    """item -> paraphrase-averaged hit of a (local or combined) system, from the cached Jev bare / prompt calls of draw s.
    Systems: prompt{P}, lr{P}, cen{P}, bxlr{P}, bxcen{P}, g5 (bare x vote100 x lr100), bare."""
    L = local_models(bd, k)
    opts, idx = L["opts"], L["idx"]
    g = _gold(bd, k)
    gi = {o: j for j, o in enumerate(opts)}
    if system.startswith("prompt"):
        pp = int(system[6:])
        return hits(bd, tabs, REF, k, "knn100" if (pp == P and s == 0) else f"knn{pp}_s{s}")
    if system == "bare":                     # the frozen first-max rule in the request's own option order (as every arm)
        return hits(bd, tabs, REF, k, "bare")
    bare = tabs.get((REF, k, "bare"), {})
    out = {}
    for i, ps in bare.items():
        j = idx[i]
        hs = []
        for p in ps:
            b = _vec(p, opts)
            if system == "bare":
                sc = b
            elif system.startswith("lr"):
                sc = L[("lr", int(system[2:]), s)][j]
            elif system.startswith("cen"):
                sc = L[("cen", int(system[3:]), s)][j]
            elif system.startswith("bxlr"):
                sc = (b + EPS) * (L[("lr", int(system[4:]), s)][j] + EPS)
            elif system.startswith("bxcen"):
                sc = (b + EPS) * (L[("cen", int(system[5:]), s)][j] + EPS)
            elif system == "g5":
                sc = (b + EPS) * (L[("vote", P, s)][j] + EPS) * (L[("lr", P, s)][j] + EPS)
            elif system == "g5nat":
                sc = (b + EPS) * (L[("vote", "nat", 0)][j] + EPS) * (L[("lr", "nat", 0)][j] + EPS)
            else:
                raise ValueError(system)
            hs.append(float(int(np.argmax(sc)) == gi[g[i]]))
        out[i] = float(np.mean(hs))
    return out


def draws_comp(bd, tabs, k, sys_a, sys_b, draws=DRAWS):
    """(Y [items x S], mask, ids) of hit(sys_a) - hit(sys_b) per pool draw."""
    H = [(sys_hits(bd, tabs, k, sys_a, s), sys_hits(bd, tabs, k, sys_b, s)) for s in draws]
    ids = [it.id for it in bd.ds[k].items if all(it.id in ha and it.id in hb for ha, hb in H)]
    Y = np.array([[ha[i] - hb[i] for ha, hb in H] for i in ids]) if ids else np.zeros((0, len(draws)))
    return Y, np.ones_like(Y), ids


def stim_comp(bd, tabs, m, k, conds_t, conds_c):
    """(Y [items x S], mask, ids): hit(conds_t[s]) - hit(conds_c[s]) on paraphrase 0 (conds_c may be one condition)."""
    if isinstance(conds_c, str):
        conds_c = [conds_c] * len(conds_t)
    H = [(hits(bd, tabs, m, k, a, 0), hits(bd, tabs, m, k, b, 0)) for a, b in zip(conds_t, conds_c)]
    ids = [it.id for it in bd.ds[k].items if all(it.id in ha and it.id in hb for ha, hb in H)]
    Y = np.array([[ha[i] - hb[i] for ha, hb in H] for i in ids]) if ids else np.zeros((0, len(conds_t)))
    return Y, np.ones_like(Y), ids


# ============================================================================================ analysis: the tests
@dataclass(frozen=True)
class T8:
    id: str
    family: str
    kind: str                     # sup | harm | noninf | tost | two | iut
    margin: float
    keys: tuple
    spec: tuple                   # how to compute (see compute())
    desc: str = ""


J_TESTS = (
    T8("N1", "J", "harm", 0.0, KEYS, ("diff", "nc30", "knn100"), "30% confusable wrong pool labels cost accuracy vs the clean pool"),
    T8("N2", "J", "harm", 0.0, KEYS, ("diff", "nu30", "knn100"), "30% uniform wrong pool labels cost accuracy vs the clean pool"),
    T8("N3", "J", "harm", 0.0, KEYS, ("diff", "nc30", "nu30"), "confusable noise costs more than uniform noise at 30%"),
    T8("N4", "J", "two", 0.0, KEYS, ("diff", "nc30", "bare"), "a 30%-confusable pool vs the bare call (two-sided)"),
    T8("N5", "J", "sup", 0.0, KEYS, ("diff", "audit_top", "audit_rand"), "auditing the 10% most-retrieved pool examples beats "
       "auditing a random 10% (C30 pool)"),
    T8("T1", "J", "noninf", DEFS_NI, ("ledgar", "metatool"), ("diff", "ids_defs", "names_defs"), "ids + definitions non-inferior "
       "(-2) to names + definitions"),
    T8("T2", "J", "harm", 0.0, KEYS, ("penalty",), "relabelling to ONE rival costs more than to distinct rivals (k = 2, 3)"),
    T8("T3", "J", "sup", 0.0, KEYS, ("diff", "knn100", "bare"), "dense kNN-20 (100 per class) beats bare"),
    T8("L1", "J", "tost", EQ_L1, ("clinc_v", "ledgar"), ("draws", "g5", "prompt100"), "at 100 per class, bare x vote x LR "
       "equivalent (+-1) to the prompt, pool draws resampled"),
    T8("L2", "J", "noninf", NI_L2, ("clinc_v", "ledgar"), ("draws", "bxcen5", "prompt5"), "at 5 per class, bare x centroid "
       "non-inferior (-1.5) to the prompt, pool draws resampled"),
    T8("L3", "J", "sup", 0.0, ("clinc_v", "ledgar"), ("draws", "prompt5", "bare"), "at 5 per class the prompt beats bare, "
       "pool draws resampled"),
    T8("S1", "J", "sup", 0.0, ("ledgar",), ("diff", "natknn", "bare"), "kNN-20 from a natural-share pool beats bare (LEDGAR)"),
)
W_TESTS = (
    T8("W1", "W", "tost", EQ_W, ("clinc_v", "metatool"), ("stim", ("caps",), "bare"), "capitals line equivalent (+-2) to bare"),
    T8("W2", "W", "tost", EQ_W, ("clinc_v", "metatool"), ("stim", tuple(f"packed_w{w}" for w in range(5)), "bare"),
       "probe packed with 7 unrelated questions equivalent (+-2) to the probe alone, 5 wordings resampled"),
    T8("W3", "W", "sup", 0.0, ("ledgar",), ("diff", "shares_true", "bare"), "stating true class shares beats bare"),
    T8("W4", "W", "harm", 0.0, ("ledgar",), ("diff", "shares_shuf", "bare"), "stating shuffled class shares costs accuracy"),
    T8("W5", "W", "iut", EQ_W, ("clinc_v", "metatool"), ("iut", ("persona", "polite"), "pad"), "persona and politeness "
       "prefixes each equivalent (+-2) to a length-matched neutral prefix, 5 stimuli resampled"),
    T8("W6", "W", "sup", 0.0, ("metatool",), ("diff", "names_blind", "bare"), "readable names + BLIND definitions beat names "
       "alone (T7a without the query-echo confound)"),
)
V_TESTS = tuple(T8(t, "V", kind, mg, keys, spec, desc) for t, kind, mg, keys, spec, desc in (
    ("T1", "noninf", DEFS_NI, ("ledgar", "metatool"), ("diff", "ids_defs", "names_defs"), "ids + defs NI (-2) to names + defs"),
    ("T2", "harm", 0.0, KEYS, ("penalty",), "one rival costs more than distinct rivals"),
    ("T3", "sup", 0.0, KEYS, ("diff", "knn100", "bare"), "kNN-20 beats bare"),
    ("N1", "harm", 0.0, KEYS, ("diff", "nc30", "knn100"), "30% confusable pool noise costs accuracy")))
C_TESTS = tuple(T8(t, "C", kind, mg, ("metatool",), spec, desc) for t, kind, mg, spec, desc in (
    ("T1", "noninf", DEFS_NI, ("diff", "ids_defs", "names_defs"), "ids + defs NI (-2) to names + defs"),
    ("T2", "harm", 0.0, ("penalty",), "one rival costs more than distinct rivals"),
    ("T3", "sup", 0.0, ("diff", "knn100", "bare"), "kNN-20 beats bare"),
    ("N1", "harm", 0.0, ("diff", "nc30", "knn100"), "30% confusable pool noise costs accuracy"),
    ("D", "sup", DEFS_SUP, ("diff", "ids_defs", "ids"), "ids + definitions beat ids alone by more than 10 points"),
    ("W", "iut", EQ_W, ("iut", ("persona", "polite"), "bare"), "persona and politeness each equivalent (+-2) to bare")))


def h1_pen_vals(bd, tabs, m, k, plus="aeq", minus="bn", para=None):
    """Addendum H1 (Run 7 E6a on fresh items): pen(plus) - pen(minus), pen(P) = mean over k = 2, 3 of hit(P dist k) -
    hit(P same k) (positive = one rival costs more). plus / minus in {aeq, bn, a}; "a" = the x3_* cells (placement A),
    read on paraphrase 0 (the H1 cells use paraphrase 0 only)."""
    nm = lambda P, v, kk: (f"x3_{v}{kk}" if P == "a" else f"{P}_{v}{kk}")
    p_ = 0 if para is None else para
    H = {(P, v, kk): hits(bd, tabs, m, k, nm(P, v, kk), p_) for P in (plus, minus) for v in ("dist", "same") for kk in (2, 3)}
    order = [it.id for it in bd.ds[k].items if all(it.id in h for h in H.values())]
    pen = lambda P, i: 0.5 * sum(H[(P, "dist", kk)][i] - H[(P, "same", kk)][i] for kk in (2, 3))
    return np.array([pen(plus, i) - pen(minus, i) for i in order]), order


A_TESTS = (
    T8("H1", "A", "sup", 0.0, ("clinc_v", "metatool"), ("h1pen", "aeq", "bn"), "one-rival penalty larger with the examples in the "
       "option descriptions than in a labelled block, every description length-matched: pen(Aeq) - pen(Bn) > 0"),
    T8("H2", "A", "harm", 0.0, (H2K,), ("diff", "sh_stale", "sh_true"), "stating stale (2025) class shares costs accuracy against "
       "stating the true current shares (CFPB 2025 -> 2026; p doubled, 8 classes: observed-level)"),
)


def compute(bd, tabs, m: str, t: T8, scheme="class", draws=B, para=None, keys=None) -> dict:
    keys = tuple(k for k in (keys or t.keys) if k in bd.ds)
    sp = t.spec
    tag = f"{m}/{t.family}/{t.id}/{para}"
    if sp[0] == "diff":
        res = pooled(bd, {k: diff(bd, tabs, m, k, sp[1], sp[2], para) for k in keys}, scheme, draws, tag)
    elif sp[0] == "penalty":
        res = pooled(bd, {k: penalty_vals(bd, tabs, m, k, para) for k in keys}, scheme, draws, tag)
    elif sp[0] == "h1pen":
        res = pooled(bd, {k: h1_pen_vals(bd, tabs, m, k, sp[1], sp[2], para) for k in keys}, scheme, draws, tag)
    elif sp[0] == "draws":
        res = pooled_factor(bd, {k: draws_comp(bd, tabs, k, sp[1], sp[2]) for k in keys}, scheme, draws, tag, shared_factor=False)
    elif sp[0] == "stim":
        res = pooled_factor(bd, {k: stim_comp(bd, tabs, m, k, sp[1], sp[2]) for k in keys}, scheme, draws, tag)
    elif sp[0] == "iut":
        comps = {}
        for lever in sp[1]:
            tc = [f"{lever}_s{j}" for j in range(5)]
            cc = [f"pad_{lever}_s{j}" for j in range(5)] if sp[2] == "pad" else "bare"
            r = pooled_factor(bd, {k: stim_comp(bd, tabs, m, k, tc, cc) for k in keys}, scheme, draws, tag + lever)
            comps[lever] = {"res": r, "p": p_of("tost", r["draws"], t.margin)}
        worst = max(comps, key=lambda L: comps[L]["p"])
        res = dict(comps[worst]["res"])
        res["components"] = {L: {"estimate": v["res"]["estimate"], "ci90": list(_ci(v["res"]["draws"])), "p": v["p"],
                                 "per_dataset": {kk: x["estimate"] for kk, x in v["res"]["per"].items()}} for L, v in comps.items()}
        res["p"] = comps[worst]["p"]
    else:
        raise ValueError(sp)
    if "p" not in res:
        res["p"] = p_of(t.kind if t.kind != "iut" else "tost", res["draws"], t.margin)
    if t.id == "H2":                       # addendum H2: Run 7's rule, p doubled (8 classes)
        res["p"] = min(1.0, H2_P_FACTOR * res["p"])
    return res


def decide(t: T8, rej: bool, lo: float, hi: float) -> str:
    if t.kind in ("tost", "iut"):
        if rej:
            return "equivalent"
        return "not equivalent" if (lo >= t.margin or hi <= -t.margin) else "not shown equivalent"
    if t.kind == "noninf":
        return "non-inferior" if rej else "not shown non-inferior"
    if t.kind == "harm":
        return "confirmed (harm)" if rej else "not confirmed"
    if t.kind == "two":
        return ("shown: higher than the comparator" if lo > 0 else "shown: lower than the comparator") if rej else "not separated"
    return "confirmed" if rej else "not confirmed"


def opposite(t: T8, lo: float, hi: float) -> bool:
    if t.kind == "harm":
        return lo > 0
    if t.kind == "noninf":
        return hi < -t.margin
    if t.kind == "sup":
        return hi < 0
    return False


def _row(m, t: T8, res, scheme, analysis="primary") -> dict:
    lo, hi = _ci(res["draws"])
    lo_b, hi_b = _ci(res["draws"], ALPHA / 12)
    return {"model": m, "family": t.family, "test": t.id, "kind": t.kind, "margin": t.margin, "analysis": analysis,
            "scheme": scheme, "estimate": res["estimate"], "ci90_lo": lo, "ci90_hi": hi, "ci_bonf_lo": lo_b, "ci_bonf_hi": hi_b,
            "p_raw": float(res["p"]), "n_items": res["n"], "n_clusters": res["clusters"],
            "per_dataset": {k: {"estimate": v["estimate"], "ci90": list(v["ci90"]), "n": v["n"], **({"col_est": v["col_est"]} if "col_est" in v else {})}
                            for k, v in res["per"].items()},
            "components": res.get("components", {}), "desc": t.desc, "_draws": res["draws"]}


def family_rows(bd, tabs, m, tests, scheme="class", draws=B) -> list[dict]:
    rows = [_row(m, t, compute(bd, tabs, m, t, scheme, draws), scheme) for t in tests]
    hm = GS.holm({r["test"]: r["p_raw"] for r in rows})
    for r, t in zip(rows, tests):
        r["p_holm"], r["reject"] = hm[r["test"]]["p_holm"], bool(hm[r["test"]]["reject"])
        r["decision"] = decide(t, r["reject"], r["ci90_lo"], r["ci90_hi"])
        r["opposite"] = opposite(t, r["ci90_lo"], r["ci90_hi"])
        r["qualifiers"] = qualifiers(bd, tabs, m, t, r)
    return rows


def qualifiers(bd, tabs, m, t: T8, r) -> list[str]:
    q = []
    bad_side = lambda e: (e >= 0 if t.kind == "harm" else e <= -t.margin if t.kind == "noninf" else
                          abs(e) >= t.margin if t.kind in ("tost", "iut") else e <= 0 if t.kind == "sup" else False)
    bad = [k for k, v in r["per_dataset"].items() if bad_side(v["estimate"])]
    if bad:
        q.append("not consistent across datasets (" + ", ".join(bad) + ")")
    if t.spec[0] in ("diff", "penalty") and t.family != "A" and m in (REF,) + VENDORS + (CHAT,):
        pb = []
        for para in range(PARAS):
            try:
                rr = compute(bd, tabs, m, t, "class", 2000, para)
                if bad_side(rr["estimate"]):
                    pb.append(str(para))
            except Exception:  # noqa: BLE001
                pass
        if pb:
            q.append("not consistent across paraphrases (" + ", ".join(pb) + ")")
    return q


def transfer(vrows: list[dict], jev_rows: list[dict], tests=None) -> tuple[list[dict], list[dict]]:
    """Joint correction: Holm over every vendor x claim test (6 x 4). A claim TRANSFERS if jointly confirmed on >= 4 of the
    6 vendor models and no model is opposite (90% interval wholly on the wrong side); PARTIALLY if jointly confirmed on 1 to
    3, or on >= 4 with an opposite model; else DOES NOT. A model without results counts as not confirmed."""
    hw = GS.holm({f"{r['model']}:{r['test']}": r["p_raw"] for r in vrows})
    for r in vrows:
        h = hw[f"{r['model']}:{r['test']}"]
        r["p_holm_joint"], r["reject_joint"] = h["p_holm"], bool(h["reject"])
    out = []
    for t in (tests or V_TESTS):
        rs = [r for r in vrows if r["test"] == t.id]
        conf = [r["model"] for r in rs if r["reject_joint"]]
        conf_pm = [r["model"] for r in rs if r["reject"]]
        opp = [r["model"] for r in rs if r["opposite"]]
        side = [r["model"] for r in rs if (r["estimate"] < 0 if t.kind == "harm" else r["estimate"] > (-t.margin if t.kind == "noninf" else 0))]
        verdict = "transfers" if len(conf) >= 4 and not opp else "partially transfers" if conf else "does not transfer"
        jr = next((r for r in jev_rows if r["test"] == t.id), None)
        out.append({"claim": t.id, "desc": t.desc, "N_models": len(VENDORS), "threshold": 4, "confirmed_joint": conf,
                    "confirmed_per_model_holm": conf_pm, "opposite": opp, "point_estimate_on_jev_side": side,
                    "verdict": verdict, "verdict_per_model_holm": "transfers" if len(conf_pm) >= 4 and not opp else
                    "partially transfers" if conf_pm else "does not transfer",
                    "jev113_estimate": jr["estimate"] if jr else None, "jev113_decision": jr["decision"] if jr else None})
    return vrows, out


def chat_reading(crows, jrows, trs) -> list[dict]:
    """Per rule: does it hold for the general chat model? holds = confirmed in the chat family; contradicted = opposite
    (90% interval wholly on the wrong side; for W: 'not equivalent'); else not resolved. The typed-API reading combines it with
    the Jev decision and the vendor transfer verdict."""
    out = []
    tv = {x["claim"]: x["verdict"] for x in trs}
    for r in crows:
        t = next(x for x in C_TESTS if x.id == r["test"])
        st = ("holds" if r["reject"] else "contradicted" if (r["opposite"] or r["decision"] == "not equivalent") else "not resolved")
        jr = next((x for x in jrows if x["test"] == r["test"]), None)
        decision_api = (jr["decision"] if jr else "-") + (f"; vendors: {tv[r['test']]}" if r["test"] in tv else "")
        reading = ("not specific to typed decision APIs (holds on the chat model too)" if st == "holds" else
                   "specific to typed decision APIs on this evidence (contradicted on the chat model)" if st == "contradicted"
                   else "not resolved on the chat model")
        out.append({"rule": r["test"], "desc": t.desc, "chat_estimate": r["estimate"], "chat_ci90": [r["ci90_lo"], r["ci90_hi"]],
                    "chat_status": st, "typed_api_evidence": decision_api, "reading": reading})
    return out


# ============================================================================================ analysis: secondary
def srow(m, test, kind, margin, res, scheme="class", desc="") -> dict:
    t = T8(test, "S", kind, margin, (), ("x",), desc)
    res = dict(res)
    res.setdefault("p", p_of(kind if kind != "iut" else "tost", res["draws"], margin))
    r = _row(m, t, res, scheme, "secondary")
    r["p_raw"] = p_of(kind if kind != "iut" else "tost", res["draws"], margin) if "p" not in res else res["p"]
    return r


def sec_diff(bd, tabs, m, a, b, keys, kind="two", margin=0.0, scheme="class", para=None, test=None, ids_of=None) -> dict:
    keys = tuple(k for k in keys if k in bd.ds)
    comps = {k: diff(bd, tabs, m, k, a, b, para, ids_of.get(k) if ids_of else None) for k in keys}
    res = pooled(bd, comps, scheme, B_SEC, f"sec/{m}/{a}/{b}/{para}/{test}")
    return srow(m, test or f"{a} - {b}", kind, margin, res, scheme)


def bare_top1(bd, tabs, k) -> dict:
    tab = tabs.get((REF, k, "bare"), {})
    return {i: float(np.mean([max(p.values()) for p in ps])) for i, ps in tab.items()}


def calibrated_hits(bd, tabs, cache, k, how: str) -> dict:
    """Jev bare call, contextually calibrated (divide by the mean content-free probability vector of the same paraphrase;
    Zhao et al. 2021) or batch calibrated (divide by the mean bare probability vector over this dataset's items; Zhou et al.
    2023). Label-free, local."""
    d = bd.ds[k]
    opts = list(d.dev["opts"])
    g = _gold(bd, k)
    bare = tabs.get((REF, k, "bare"), {})
    if not bare:
        return {}
    ref = {}
    for para in range(PARAS):
        if how == "ccal":
            vs = []
            for x, pa, rq in cf_requests(d):
                if pa != para:
                    continue
                rec = cache.get(cache_key("jev-1.13.0", rq, 0))
                if rec is not None:
                    vs.append(_vec(rec.probs, opts))
            if not vs:
                return {}
            ref[para] = np.mean(vs, axis=0)
        else:
            ref[para] = np.mean([_vec(ps[para], opts) for ps in bare.values()], axis=0)
    gi = {o: j for j, o in enumerate(opts)}
    return {i: float(np.mean([int(np.argmax(_vec(p, opts) / np.maximum(ref[pa], 1e-6))) == gi[g[i]] for pa, p in enumerate(ps)]))
            for i, ps in bare.items()}


def secondary_rows(bd, tabs, cache) -> list[dict]:
    out = []
    J = REF
    # --- family tests under group clusters and per paraphrase
    for fam, tests, models in (("J", J_TESTS, (REF,)), ("W", W_TESTS, (REF,)), ("V", V_TESTS, VENDORS), ("C", C_TESTS, (CHAT,))):
        for m in models:
            for t in tests:
                try:
                    r = _row(m, t, compute(bd, tabs, m, t, "group", B_SEC), "group", "secondary: near-duplicate groups")
                    out.append(r)
                    if t.spec[0] in ("diff", "penalty") and fam != "W":
                        for para in range(PARAS):
                            rr = _row(m, t, compute(bd, tabs, m, t, "class", B_SEC, para), "class", f"secondary: paraphrase {para}")
                            out.append(rr)
                except Exception as ex:  # noqa: BLE001
                    out.append({"model": m, "family": fam, "test": t.id, "analysis": f"secondary FAILED: {type(ex).__name__}: {ex}"})
    # --- arm 1: dose curves, audit, strata
    for kind in ("u", "c"):
        for rho in (10, 30, 50):
            c = f"n{kind}{rho}"
            out.append(sec_diff(bd, tabs, J, c, "knn100", KEYS, "harm", test=f"noise {kind}{rho} - clean"))
            out.append(sec_diff(bd, tabs, J, c, "bare", KEYS, "two", test=f"noise {kind}{rho} - bare"))
    out.append(sec_diff(bd, tabs, J, "knn100", "bare", KEYS, "sup", test="clean kNN-20 - bare (arm 1 reference)"))
    for c in ("audit_top", "audit_rand"):
        out.append(sec_diff(bd, tabs, J, c, "nc30", KEYS, "sup", test=f"{c} - C30 (gain from auditing)"))
    for lo, hi, lab in ((0.8, 1.01, "bare top-1 > 0.8"), (0.5, 0.8, "0.5 to 0.8"), (0.0, 0.5, "< 0.5")):
        for c in ("nc30", "nu30"):
            ids_of = {}
            for k in KEYS:
                bt = bare_top1(bd, tabs, k)
                sel = {i for i, v in bt.items() if lo <= v < hi}
                if len(sel) >= 10:
                    ids_of[k] = sel
            if ids_of:
                r = sec_diff(bd, tabs, J, c, "knn100", tuple(ids_of), "harm", test=f"{c} - clean | {lab}", ids_of=ids_of)
                r["datasets_pooled"] = sorted(ids_of)
                out.append(r)
    for m in VENDORS + (CHAT,):
        out.append(sec_diff(bd, tabs, m, "nc30", "bare", KEYS if m != CHAT else ("metatool",), "two", test="C30 - bare"))
    # --- arm 2: components, interactions with Jev
    for m in (REF,) + VENDORS + (CHAT,):
        keys = KEYS if m != CHAT else ("metatool",)
        for kk in (2, 3):
            out.append(sec_diff(bd, tabs, m, f"x3_same{kk}", f"x3_dist{kk}", keys, "harm", test=f"same{kk} - dist{kk}"))
        out.append(sec_diff(bd, tabs, m, "x3_dist3", "x3_clean", keys, "harm", test="dist3 - clean"))
        out.append(sec_diff(bd, tabs, m, "x3_same3", "x3_clean", keys, "harm", test="same3 - clean"))
        dk = tuple(k for k in ("ledgar", "metatool") if m != CHAT or k == "metatool")
        out.append(sec_diff(bd, tabs, m, "ids_defs", "ids", dk, "sup", DEFS_SUP, test="ids+defs - ids (rescue, > 10)"))
        out.append(sec_diff(bd, tabs, m, "ids", "bare", dk, "two", test="ids - names (what names carry)"))
    for m in VENDORS + (CHAT,):
        for t in (V_TESTS if m != CHAT else C_TESTS[:4]):
            keys = tuple(k for k in t.keys if k in bd.ds)
            comps = {}
            for k in keys:
                if t.spec[0] == "penalty":
                    vm, im = penalty_vals(bd, tabs, m, k)
                    vr, ir = penalty_vals(bd, tabs, REF, k)
                else:
                    vm, im = diff(bd, tabs, m, k, t.spec[1], t.spec[2])
                    vr, ir = diff(bd, tabs, REF, k, t.spec[1], t.spec[2])
                dr = dict(zip(ir, vr))
                ids = [i for i in im if i in dr]
                dm = dict(zip(im, vm))
                comps[k] = (np.array([dm[i] - dr[i] for i in ids]), ids)
            out.append(srow(m, f"X_{t.id} (model - Jev 1.13, same items)", "two", 0.0, pooled(bd, comps, "class", B_SEC, f"x/{m}/{t.id}")))
    # OpenAI refusals scored as errors (sensitivity for the definitions cells)
    ref = refusals()
    if ref:
        for t in V_TESTS:
            if t.spec[0] != "diff":
                continue
            comps = {}
            for k in t.keys:
                if k not in bd.ds:
                    continue
                g = _gold(bd, k)
                ha, hb = {}, {}
                for cond, h in ((t.spec[1], ha), (t.spec[2], hb)):
                    tab = tabs.get(("luna-decisions", k, cond), {})
                    for it in cell_items(bd, Cell8("luna-decisions", k, cond, "ven", PARAS, "2")):
                        vals = []
                        for para in range(PARAS):
                            if (f"{TAG}{k}_{cond}", it.id, para) in ref:
                                vals.append(0.0)
                            elif it.id in tab:
                                vals.append(_h1(tab[it.id][para], g[it.id]))
                        if len(vals) == PARAS:
                            h[it.id] = float(np.mean(vals))
                ids = [i for i in ha if i in hb]
                comps[k] = (np.array([ha[i] - hb[i] for i in ids]), ids)
            r = srow("luna-decisions", f"{t.id} with refusals scored as errors", t.kind, t.margin,
                     pooled(bd, comps, "class", B_SEC, f"refusal/{t.id}"))
            out.append(r)
    # --- arm 3: label-budget curve (draws resampled)
    for k in ("clinc_v", "ledgar"):
        if k not in bd.ds:
            continue
        for pp in BUDGETS:
            for a, b_ in ((f"prompt{pp}", "bare"), (f"bxlr{pp}", f"prompt{pp}"), (f"bxcen{pp}", f"prompt{pp}"),
                          (f"lr{pp}", f"prompt{pp}"), (f"cen{pp}", f"prompt{pp}")) + ((("g5", "prompt100"), ("g5", "bare"))
                                                                                      if pp == P else ()):
                res = pooled_factor(bd, {k: draws_comp(bd, tabs, k, a, b_)}, "class", B_SEC, f"curve/{k}/{a}/{b_}", False)
                r = srow(REF, f"curve {k}: {a} - {b_}", "two", 0.0, res)
                r["dataset"] = k
                out.append(r)
    for a, b_, kind, mg in (("bxlr5", "prompt5", "noninf", NI_L2), ("bxlr100", "prompt100", "noninf", NI_L2),
                            ("g5", "prompt100", "noninf", NI_L2), ("prompt100", "bare", "sup", 0.0), ("prompt20", "bare", "sup", 0.0)):
        keys = tuple(k for k in ("clinc_v", "ledgar") if k in bd.ds)
        res = pooled_factor(bd, {k: draws_comp(bd, tabs, k, a, b_) for k in keys}, "class", B_SEC, f"l/{a}/{b_}", False)
        out.append(srow(REF, f"label budget (pooled): {a} - {b_}", kind, mg, res))
    for a, b_ in (("g5", "prompt100"), ("bxcen5", "prompt5")):                   # draw 0 only: pool-draw variance excluded
        keys = tuple(k for k in ("clinc_v", "ledgar") if k in bd.ds)
        res = pooled_factor(bd, {k: draws_comp(bd, tabs, k, a, b_, (0,)) for k in keys}, "class", B_SEC, f"l0/{a}/{b_}", False)
        out.append(srow(REF, f"label budget, draw 0 only: {a} - {b_}", "two", 0.0, res))
    # --- arm 4: baselines
    bk = tuple(k for k in ("clinc_v", "ledgar") if k in bd.ds)
    for a, b_, kind in (("knn100", "lm100", "sup"), ("lm100", "bare", "sup"), ("fixed1", "bare", "two"), ("knn100", "fixed1", "sup")):
        out.append(sec_diff(bd, tabs, J, a, b_, bk, kind, test=f"baseline: {a} - {b_}"))
    for how in ("ccal", "bcal"):
        comps, comps2 = {}, {}
        for k in bk + ("metatool",):
            if k not in bd.ds:
                continue
            hc = calibrated_hits(bd, tabs, cache, k, how)
            hb = hits(bd, tabs, J, k, "bare")
            hk = hits(bd, tabs, J, k, "knn100")
            ids = [it.id for it in bd.ds[k].items if it.id in hc and it.id in hb]
            comps[k] = (np.array([hc[i] - hb[i] for i in ids]), ids)
            ids2 = [i for i in ids if i in hk]
            comps2[k] = (np.array([hk[i] - hc[i] for i in ids2]), ids2)
        out.append(srow(J, f"baseline: {how}(bare) - bare", "two", 0.0, pooled(bd, comps, "class", B_SEC, f"cal/{how}")))
        out.append(srow(J, f"baseline: knn100 - {how}(bare)", "sup", 0.0, pooled(bd, comps2, "class", B_SEC, f"cal2/{how}")))
    # --- arm 5: natural vs balanced
    if "ledgar" in bd.ds:
        out.append(sec_diff(bd, tabs, J, "natknn", "knn100", ("ledgar",), "two", test="natural-share pool kNN - balanced kNN"))
        for a, b_ in (("g5nat", "bare"), ("g5nat", "g5")):
            hn = sys_hits(bd, tabs, "ledgar", a, 0)
            hb = sys_hits(bd, tabs, "ledgar", b_, 0)
            ids = [i for i in hn if i in hb]
            res = pooled(bd, {"ledgar": (np.array([hn[i] - hb[i] for i in ids]), ids)}, "class", B_SEC, f"nat/{a}/{b_}")
            out.append(srow(J, f"natural pool: {a} - {b_}", "two", 0.0, res))
        hn, hk = sys_hits(bd, tabs, "ledgar", "g5nat", 0), hits(bd, tabs, J, "ledgar", "natknn")
        ids = [i for i in hn if i in hk]
        out.append(srow(J, "natural pool: g5nat - natknn", "two", 0.0,
                        pooled(bd, {"ledgar": (np.array([hn[i] - hk[i] for i in ids]), ids)}, "class", B_SEC, "nat/g5nat/natknn")))
    # --- arm 7 extras
    wk = tuple(k for k in ("clinc_v", "metatool") if k in bd.ds)
    for lever in ("persona", "polite"):
        tc = [f"{lever}_s{j}" for j in range(5)]
        res = pooled_factor(bd, {k: stim_comp(bd, tabs, J, k, tc, "bare") for k in wk}, "class", B_SEC, f"w/{lever}")
        out.append(srow(J, f"{lever} - bare (Don't 1 on fresh items, 5 stimuli)", "tost", EQ_W, res))
        res = pooled_factor(bd, {k: stim_comp(bd, tabs, J, k, [f"pad_{lever}_s{j}" for j in range(5)], "bare") for k in wk},
                            "class", B_SEC, f"w/pad/{lever}")
        out.append(srow(J, f"neutral padding ({lever} length) - bare", "tost", EQ_W, res))
    res = pooled_factor(bd, {k: stim_comp(bd, tabs, J, k, ["caps"], ["pad_caps"]) for k in wk}, "class", B_SEC, "w/capspad")
    out.append(srow(J, "caps - length-matched neutral padding", "tost", EQ_W, res))
    if "metatool" in bd.ds:
        out.append(sec_diff(bd, tabs, J, "names_defs", "names_blind", ("metatool",), "two",
                            test="MetaTool own descriptions - blind definitions (query-echo size)"))
        out.append(sec_diff(bd, tabs, J, "names_defs", "bare", ("metatool",), "sup", test="MetaTool names + own descriptions - names"))
    # --- addendum secondary: the length effect within A (pen(A) - pen(Aeq), paraphrase 0) and H1 under group clusters; shares vs bare
    for m in (REF,) + VENDORS + (CHAT,):
        keys = ("metatool",) if m == CHAT else ("clinc_v", "metatool")
        keys = tuple(k for k in keys if k in bd.ds)
        for plus, minus, lab in (("a", "aeq", "length within A: pen(A) - pen(Aeq)"), ("aeq", "bn", "H1 per dataset / groups: pen(Aeq) - pen(Bn)")):
            for scheme in ("class", "group"):
                res = pooled(bd, {k: h1_pen_vals(bd, tabs, m, k, plus, minus) for k in keys}, scheme, B_SEC, f"h1s/{m}/{plus}/{scheme}")
                out.append(srow(m, f"addendum {lab} ({scheme})", "two", 0.0, res, scheme))
        if H2K in bd.ds:
            for a_, b_ in (("sh_true", "bare"), ("sh_stale", "bare")):
                out.append(sec_diff(bd, tabs, m, a_, b_, (H2K,), "two", test=f"addendum H2: {a_} - bare"))
            out.append(sec_diff(bd, tabs, m, "sh_stale", "sh_true", (H2K,), "harm", scheme="group", test="addendum H2 (group clusters)"))
    return out


def refusals() -> set:
    out = set()
    if FAIL_LOG.exists():
        for line in FAIL_LOG.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("model") == "luna-decisions" and d.get("error") == "DecisionRefused":
                    out.add((d["tech"], d["item_id"], int(d["para"])))
    return out


# ============================================================================================ analysis: arm 6 (time split)
def ts2_rows(bd, tabs) -> list[dict]:
    from . import run4 as R4
    from ..transforms import permute_options  # noqa: F401
    if TS2 not in bd.ds:
        return []
    d = bd.ds[TS2]
    opts = list(d.dev["opts"])
    K = len(opts)
    gi = {o: j for j, o in enumerate(opts)}
    bare, prm = tabs.get((REF, TS2, "bare"), {}), tabs.get((REF, TS2, "natknn"), {})
    ids = [it.id for it in d.items if it.id in bare and it.id in prm]
    if not ids:
        return []
    g = _gold(bd, TS2)
    G_ = np.array([gi[g[i]] for i in ids])
    Xq = d.nd.embed([str(it.request.state) for it in d.items if it.id in set(ids)])
    lab, _t, mat = d.pools[("nat", 0)]
    pc = Counter(lab)
    pshare = np.array([pc.get(o, 0) / len(lab) for o in opts])
    lr_raw, _info = R4.lr_fit(lab, mat, Xq, opts, None)
    vote_raw = R4.vote_fit(lab, mat, Xq, opts, None)
    pw = np.array([(d.prior or {}).get(o, 1.0 / K) for o in opts])
    PC = np.array([[_vec(bare[i][p], opts) for p in range(PARAS)] for i in ids])
    PT = np.array([[_vec(prm[i][p], opts) for p in range(PARAS)] for i in ids])
    norm = lambda X: X / np.maximum(X.sum(-1, keepdims=True), 1e-300)
    retarget = lambda Pm, tgt: norm(Pm * (tgt / np.maximum(pshare, 1e-9))[None, :])

    def em(Pm, base, iters=500):
        q = base.copy()
        for _ in range(iters):
            qn = norm(Pm * (q / np.maximum(base, 1e-12))[None, :]).mean(0)
            if np.abs(qn - q).max() < 1e-10:
                return qn
            q = qn
        return q
    uni = np.full(K, 1.0 / K)
    q_hat = em(PC.mean(1), uni)
    true = np.bincount(G_, minlength=K) / len(G_)
    tv = lambda x: 0.5 * float(np.abs(x - true).sum())
    prod_ = lambda pcm, tgt: (pcm + EPS) * (retarget(vote_raw, tgt) + EPS) * (retarget(lr_raw, tgt) + EPS)
    systems = {"bare": lambda p: PC[:, p], "prompt": lambda p: PT[:, p], "product_old_shares": lambda p: prod_(PC[:, p], pw),
               "product_em_shares": lambda p: prod_(PC[:, p], q_hat), "lr_old_shares": lambda p: retarget(lr_raw, pw),
               "bare_x_em_shares": lambda p: norm(PC[:, p] * q_hat[None, :])}
    H = {nm: np.mean([(np.argmax(f(p), 1) == G_).astype(float) for p in range(PARAS)], axis=0) for nm, f in systems.items()}
    out = []
    for nm, h in H.items():
        preds = [np.argmax(systems[nm](p), 1) for p in range(PARAS)]
        rec = [np.mean([float(np.mean(pr[G_ == c] == c)) for pr in preds]) for c in range(K) if (G_ == c).any()]
        f1 = np.mean([R4.macro_f1(pr, G_) for pr in preds]) if hasattr(R4, "macro_f1") else float("nan")
        out.append({"model": REF, "analysis": "arm 6 system", "test": nm, "accuracy": float(h.mean()), "macro_f1": float(f1),
                    "worst_class_recall": float(min(rec)), "n_items": len(ids)})
    for a, b_, kind in (("prompt", "bare", "sup"), ("product_em_shares", "product_old_shares", "sup"),
                        ("product_old_shares", "prompt", "two"), ("product_em_shares", "prompt", "two"),
                        ("bare_x_em_shares", "bare", "two")):
        for scheme in ("group", "class"):
            res = pooled(bd, {TS2: (H[a] - H[b_], ids)}, scheme, B_SEC, f"ts2/{a}/{b_}")
            r = srow(REF, f"time split 2: {a} - {b_}", kind, 0.0, res, scheme)
            r["analysis"] = "arm 6 (secondary; group clusters primary for 8 classes)"
            out.append(r)
    out.append({"model": REF, "analysis": "arm 6 shares", "test": "TV distance to the true 2024 test shares",
                "old_2023_shares": tv(pw), "em_from_bare": tv(q_hat), "pool_sample": tv(pshare),
                "true_shares": {o: float(x) for o, x in zip(opts, true)}, "old_shares": {o: float(x) for o, x in zip(opts, pw)},
                "em_shares": {o: float(x) for o, x in zip(opts, q_hat)}})
    return out


# ============================================================================================ analysis: arm 8 (latency)
def latency_rows(bd, cache) -> list[dict]:
    out = []
    lt = latency_tasks(bd)
    rng = np.random.default_rng(BOOT_SEED)
    lat = {}
    for phase, ts in lt.items():
        for cond in ("bare", "knn100"):
            v = []
            for t in ts:
                if t.tag["cond"] != cond:
                    continue
                rec = cache.get(cache_key("jev-1.13.0", t.request, t.rep))
                if rec is not None and rec.latency_s:
                    v.append(float(rec.latency_s))
            lat[(phase, cond)] = np.array(v)
    for (phase, cond), v in lat.items():
        if not len(v):
            continue
        row = {"model": REF, "analysis": "arm 8 latency", "phase": phase, "cond": cond, "n": len(v), "mean_s": float(v.mean())}
        for q in (50, 95, 99):
            bs = [np.percentile(rng.choice(v, len(v)), q) for _ in range(2000)]
            row[f"p{q}_s"] = float(np.percentile(v, q))
            row[f"p{q}_ci90"] = [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))]
        out.append(row)
    for phase in ("seq", "conc"):
        a, b_ = lat.get((phase, "knn100"), np.zeros(0)), lat.get((phase, "bare"), np.zeros(0))
        if len(a) and len(b_):
            row = {"model": REF, "analysis": "arm 8 latency difference", "phase": phase, "cond": "knn100 - bare"}
            for q in (50, 95, 99):
                bs = [np.percentile(rng.choice(a, len(a)), q) - np.percentile(rng.choice(b_, len(b_)), q) for _ in range(2000)]
                row[f"p{q}_s"] = float(np.percentile(a, q) - np.percentile(b_, q))
                row[f"p{q}_ci90"] = [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))]
            out.append(row)
    # local compute (CPU): query embedding (uncached) + dense top-20 over the P=100 pool, and the tuned-LR / vote predictions
    d = bd.ds.get("clinc_v")
    if d is not None and lat:
        texts = [str(it.request.state) for it in d.items[:LAT_N]]
        emb = d.nd.embedder
        lab, _t, mat = d.pools[(P, 0)]
        ts_ = []
        for t in texts:
            t0 = time.perf_counter()
            v = emb._compute([t])[0]
            v = v / max(np.linalg.norm(v), 1e-9)
            np.argsort(-(np.asarray(mat) @ v))[:M]
            ts_.append(time.perf_counter() - t0)
        ts_ = np.array(ts_)
        out.append({"model": "local CPU", "analysis": "arm 8 local compute", "phase": "seq", "cond": "embed query + dense top-20",
                    "n": len(ts_), "mean_s": float(ts_.mean()), "p50_s": float(np.percentile(ts_, 50)),
                    "p95_s": float(np.percentile(ts_, 95)), "p99_s": float(np.percentile(ts_, 99))})
    return out


# ============================================================================================ analysis: descriptive, outputs
def descriptive_rows(bd, tabs, cache) -> list[dict]:
    out = []
    for (m, k, cond), tab in sorted(tabs.items()):
        if not tab:
            continue
        g = _gold(bd, k)
        out.append({"model": m, "dataset": k, "cond": cond, "n_items": len(tab),
                    "accuracy": float(np.mean([np.mean([_h1(p, g[i]) for p in ps]) for i, ps in tab.items()]))})
    try:
        rows = cache.db.execute("SELECT alias, model_ret, COUNT(*) FROM responses WHERE stage=? GROUP BY alias, model_ret",
                                (STAGE,)).fetchall()
        for a, mr, n in rows:
            out.append({"model": a, "dataset": "-", "cond": "returned model id", "value": str(mr), "n_items": int(n)})
        for a, tin, usd, n in cache.db.execute("SELECT alias, SUM(input_tokens), SUM(usd), COUNT(*) FROM spend WHERE stage=? "
                                               "GROUP BY alias", (STAGE,)).fetchall():
            out.append({"model": a, "dataset": "-", "cond": "spend", "n_items": int(n), "usd": float(usd or 0),
                        "billed_in_tokens_per_request": float(tin or 0) / max(int(n), 1),
                        "usd_per_1000_decisions": 1000 * float(usd or 0) / max(int(n), 1)})
    except Exception:  # noqa: BLE001
        pass
    for k, d in bd.ds.items():
        if k == TS2:
            continue
        fe = d.meta.get("x3_gold", {})
        out.append({"model": "-", "dataset": k, "cond": "x3 gold shown (0/1/2/3)",
                    "value": dict(Counter(v for v in fe.values())), "n_items": len(fe)})
        out.append({"model": "-", "dataset": k, "cond": "noise / audit bookkeeping", "value": d.meta.get("noise")})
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
    for c in PLAN:
        if c.ds not in bd.ds:
            continue
        n = len(cell_items(bd, c))
        got = len(tabs.get((c.model, c.ds, c.cond), {}))
        if n and got < 0.98 * n:
            probs.append(f"{c.model} {c.ds} {c.cond}: {got}/{n} complete items (< 98%)")
    return probs


def _fmt(r):
    pc = lambda x: f"{100 * x:+.2f}"
    return (f"| {r['model']} | {r['test']} | {r['desc'][:90]} | {r['n_items']} | {pc(r['estimate'])} | [{pc(r['ci90_lo'])}, "
            f"{pc(r['ci90_hi'])}] | {r['p_raw']:.2g} | {r.get('p_holm', float('nan')):.2g} | {r['decision']}"
            + ("; " + "; ".join(r["qualifiers"]) if r.get("qualifiers") else "") + " |")


def analyse(bd: Bundle8, cache, out_dir: Path, suffix: str = "", log=print, models=MODELS) -> dict:
    tabs = load_tabs(bd, cache)
    probs = completeness(bd, tabs)
    jrows = family_rows(bd, tabs, REF, J_TESTS)
    wrows = family_rows(bd, tabs, REF, W_TESTS)
    vrows = []
    for m in VENDORS:
        vrows += family_rows(bd, tabs, m, V_TESTS)
    vrows, trs = transfer(vrows, jrows)
    crows = family_rows(bd, tabs, CHAT, C_TESTS)
    reading = chat_reading(crows, jrows, trs)
    # ---- addendum (H1 placement, H2 stale shares): Jev H1 alone; Jev H2 = Run 7's cached responses (reference, no decision);
    # each vendor {H1, H2} Holm within the model, and the joint Holm over 6 x 2 = 12 for the transfer rule; the chat model {H1, H2}
    ajrows = family_rows(bd, tabs, REF, A_TESTS[:1])
    jh2 = _row(REF, A_TESTS[1], compute(bd, tabs, REF, A_TESTS[1]), "class", "reference (Run 7 E7a items, cached; no decision)")
    jh2.update(p_holm=jh2["p_raw"], reject=False, decision="reference only", opposite=False, qualifiers=[])
    avrows = []
    for m in VENDORS:
        avrows += family_rows(bd, tabs, m, A_TESTS)
    avrows, atrs = transfer(avrows, ajrows + [jh2], A_TESTS)
    acrows = family_rows(bd, tabs, CHAT, A_TESTS)
    for x in atrs:
        cr = next((r for r in acrows if r["test"] == x["claim"]), None)
        if cr:
            x["chat_estimate"], x["chat_decision"] = cr["estimate"], cr["decision"]
    write_csv(out_dir / f"run8_addendum_transfer{suffix}.csv", atrs)
    prim = jrows + wrows + vrows + crows + ajrows + [jh2] + avrows + acrows
    sec = secondary_rows(bd, tabs, cache)
    ts = ts2_rows(bd, tabs)
    lat = latency_rows(bd, cache)
    desc = descriptive_rows(bd, tabs, cache)
    write_csv(out_dir / f"run8_primary{suffix}.csv", prim)
    write_csv(out_dir / f"run8_secondary{suffix}.csv", sec)
    write_csv(out_dir / f"run8_transfer{suffix}.csv", trs)
    write_csv(out_dir / f"run8_chat_reading{suffix}.csv", reading)
    write_csv(out_dir / f"run8_timesplit{suffix}.csv", ts)
    write_csv(out_dir / f"run8_latency{suffix}.csv", lat)
    write_csv(out_dir / f"run8_descriptive{suffix}.csv", desc)
    hdr = ["| Model | Test | Claim | n | Estimate (points) | 90% CI (class clusters) | p raw | p Holm | Decision |",
           "|---|---|---|---|---|---|---|---|---|"]
    L = ["# Run 8 primary results (pre-registered rule; internal pre-registration)", ""]
    for title, rows in (("Family J (Jev 1.13; Holm over 12)", jrows), ("Family W (Jev 1.13, small controls; Holm over 6)", wrows),
                        ("Families V (six vendor models; Holm per model over 4; joint Holm over 24 in the transfer table)", vrows),
                        ("Family C (gpt-6-luna chat, letter log-probabilities, MetaTool; Holm over 6)", crows)):
        L += [f"## {title}", ""] + hdr + [_fmt(r) for r in rows] + [""]
    L += ["## Transfer (joint correction: Holm over 24 vendor tests; >= 4 of 6, none opposite)", "",
          "| Claim | Jointly confirmed on | Per-model Holm | Opposite | Verdict (joint) | Verdict (per-model Holm) | Jev 1.13 |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {x['claim']} | {', '.join(x['confirmed_joint']) or '-'} | {', '.join(x['confirmed_per_model_holm']) or '-'} | "
          f"{', '.join(x['opposite']) or '-'} | {x['verdict']} | {x['verdict_per_model_holm']} | "
          f"{100 * (x['jev113_estimate'] or 0):+.2f} ({x['jev113_decision']}) |" for x in trs]
    L += ["", "## Chat-model reading (is the rule specific to typed decision APIs?)", "",
          "| Rule | Chat estimate [90% CI] | Chat status | Typed-API evidence | Reading |", "|---|---|---|---|---|"]
    L += [f"| {x['rule']} | {100 * x['chat_estimate']:+.2f} [{100 * x['chat_ci90'][0]:+.2f}, {100 * x['chat_ci90'][1]:+.2f}] | "
          f"{x['chat_status']} | {x['typed_api_evidence']} | {x['reading']} |" for x in reading]
    L += ["", "## ADDENDUM (2026-11-10): H1 placement and H2 stale shares on every model", ""] + hdr + \
        [_fmt(r) for r in ajrows + [jh2] + avrows + acrows]
    L += ["", "| Claim | Jointly confirmed on (Holm over 12) | Per-model Holm | Opposite | Verdict (joint) | Jev 1.13 | Chat model |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {x['claim']} | {', '.join(x['confirmed_joint']) or '-'} | {', '.join(x['confirmed_per_model_holm']) or '-'} | "
          f"{', '.join(x['opposite']) or '-'} | {x['verdict']} | {100 * (x['jev113_estimate'] or 0):+.2f} ({x['jev113_decision']}) | "
          f"{100 * x.get('chat_estimate', float('nan')):+.2f} ({x.get('chat_decision', '-')}) |" for x in atrs]
    if probs:
        L += ["", "## Validity problems", ""] + [f"* {p_}" for p_ in probs]
    if any(bd.dropped.values()):
        L += ["", "## Items dropped (sent by another stage after the freeze)", ""] + [f"* {k}: {len(v)}" for k, v in bd.dropped.items() if v]
    (out_dir / f"run8_primary{suffix}.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    (out_dir / f"run8_run_meta{suffix}.json").write_text(json.dumps(
        {"validity_problems": probs, "dropped": {k: len(v) for k, v in bd.dropped.items()}, "transfer": trs,
         "datasets": {k: {"items": len(d.items), **{kk: v for kk, v in bd.info.get(k, {}).items() if not isinstance(v, (list,))}}
                      for k, d in bd.ds.items()},
         "local_info": {k: v.get("info") for k, v in bd.local.items()}}, indent=1, default=str) + "\n",
        encoding="utf-8", newline="\n")
    for l_ in L:
        log(l_)
    return {"primary": prim, "transfer": trs, "validity_problems": probs}


# ============================================================================================ planning
def _phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _z(a):
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 1 - _phi(mid) > a:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# planning values (accuracy points): (per-dataset effect, item sd, between-class tau, G_eff) and the source; the effect is the
# earlier estimate shrunk by 50% (superiority / harm) or the full earlier difference (non-inferiority / equivalence).
PLANNING = {
    "N1": ({"clinc_v": -1.5, "ledgar": -1.0, "metatool": -1.5}, 15.0, 1.5, "dev N110 / round-6 30% wrong pool labels -1.8 to -4.9, halved"),
    "N2": ({"clinc_v": -1.2, "ledgar": -0.8, "metatool": -1.2}, 14.0, 1.5, "dev 30% uniform -0.5 to -3.5, halved"),
    "N3": ({"clinc_v": -0.4, "ledgar": -0.3, "metatool": -0.4}, 12.0, 1.0, "N110: confusable 1.3-1.5x uniform, halved"),
    "T1": ({"ledgar": -1.2, "metatool": -0.5}, 16.0, 1.2, "Run 3 H3b (ids+defs - names+defs; LEDGAR -2.4), full difference"),
    "T2": ({"clinc_v": -6.0, "ledgar": -2.5, "metatool": -6.1}, 25.0, 4.0, "Run 4 X3b per dataset, halved (CLINC: MASSIVE-like)"),
    "T3": ({"clinc_v": 3.0, "ledgar": 1.2, "metatool": 4.0}, 25.0, 4.0, "Gate T1 / Run 4 X1 retrieval gains, halved"),
    "L1": ({"clinc_v": -0.4, "ledgar": -0.3}, 13.0, 1.0, "Run 4 X1b -0.7 pooled (full difference); draws averaged"),
    "L2": ({"clinc_v": 0.5, "ledgar": -0.8}, 22.0, 3.0, "Run 4 X1a_cent (+1.0 MASSIVE, -0.8 LEDGAR), full difference"),
    "L3": ({"clinc_v": 1.5, "ledgar": 0.4}, 22.0, 3.0, "Run 3 H4 prompt5 - bare (+3.3 MASSIVE, +0.7 LEDGAR), halved"),
    "N5": ({"clinc_v": 0.4, "ledgar": 0.3, "metatool": 0.4}, 10.0, 1.0, "assumption: audit-top fixes ~2x the retrieved wrong labels"),
}
G_EFF = {"clinc_v": 150.0, "ledgar": 17.6, "metatool": 15.4}


def power_table(n: dict, log=print, tests: tuple | None = None) -> list[dict]:
    out = []
    for t in J_TESTS:
        if t.id not in PLANNING or (tests and t.id not in tests):
            continue
        eff, sd, tau, src = PLANNING[t.id]
        keys = [k for k in t.keys if k in eff and n.get(k)]
        if not keys:
            continue
        se = math.sqrt(sum(sd ** 2 / n[k] + tau ** 2 / G_EFF[k] for k in keys)) / len(keys) / 100
        e = np.mean([eff[k] for k in keys]) / 100
        dist = {"sup": e, "harm": -e, "noninf": e + t.margin, "tost": t.margin - abs(e), "two": abs(e)}[t.kind]
        pw = {}
        for lab, a in (("a/12", ALPHA / 12), ("a/4", ALPHA / 4), ("a", ALPHA)):
            z = _z(a / (2 if t.kind == "two" else 1))
            pw[lab] = (max(0.0, _phi((t.margin - abs(e)) / se - z) + _phi((t.margin + abs(e)) / se - z) - 1)
                       if t.kind == "tost" else _phi(dist / se - z))
        out.append({"test": t.id, "planned_effect_pts": 100 * e, "se_pts": 100 * se, "power_a12": pw["a/12"],
                    "power_a4": pw["a/4"], "power_a": pw["a"], "source": src})
    log(f"{'test':<5}{'effect':>8}{'SE':>7}{'pw a/12':>9}{'a/4':>6}{'a':>6}  source")
    for r in out:
        log(f"{r['test']:<5}{r['planned_effect_pts']:>+8.2f}{r['se_pts']:>7.2f}{r['power_a12']:>9.2f}{r['power_a4']:>6.2f}"
            f"{r['power_a']:>6.2f}  {r['source']}")
    return out


def cf_requests(d: DS) -> list[tuple[str, int, Request]]:
    """Content-free requests (contextual calibration): (input, paraphrase, request); options in a fixed seeded order."""
    from ..transforms import permute_options
    out = []
    for j, x in enumerate(CF_INPUTS):
        for para in range(PARAS):
            r = Request(state=x, qtype="choice", instructions=d.dev["instr"][para], criteria={o: None for o in d.dev["opts"]})
            out.append((x, para, permute_options(r, seed_of(f"run8cf/{d.key}/{j}"))))
    return out


# ============================================================================================ checks (dry)
def design_checks(bd: Bundle8, log=print) -> dict:
    """Label-free: each lever changes only the field it is meant to change (types.changed_points), on the first 30 items."""
    from ..types import changed_points
    D_, I_ = {"option_descriptions"}, {"instructions"}
    want = {"knn100": D_, "nc30": D_, "audit_top": D_, "knn5_s1": D_, "lm100": D_, "fixed1": D_, "natknn": D_, "names_defs": D_,
            "persona_s0": I_, "pad_persona_s0": I_, "caps": I_, "shares_true": I_}
    out = {}
    for k, d in bd.ds.items():
        conds = {c.cond for c in PLAN if c.ds == k and LABEL_FREE(c.cond)}
        for cond, field_ in want.items():
            if cond not in conds:
                continue
            bad = 0
            for it in d.items[:30]:
                b = cond_arm(d, "bare", it, 0).reqs[0]
                t = cond_arm(d, cond, it, 0).reqs[0]
                bad += changed_points(b, t) != field_
            out[f"{k}:{cond}"] = bad
    log("label-free placement checks (requests failing / 30): " + ", ".join(f"{k} {v}" for k, v in out.items()))
    return out


def cache_miss_check(bd: Bundle8, ro, log=print) -> dict:
    """Proof that no Run 8 request has been answered by any model: every cache key lookup must miss."""
    out = {}
    for m in MODELS:
        e = _entry(m)
        tasks, _ = model_tasks(bd, m)
        keys = {cache_key(e.cache_id, t.request, t.rep) for t in tasks}
        hit = sum(ro.get(k) is not None for k in keys)
        jev_hit = sum(ro.get(cache_key("jev-1.13.0", t.request, t.rep)) is not None for t in tasks) if m != REF else hit
        out[m] = {"unique_requests": len(keys), "cached": hit, "jev113_cached": jev_hit}
    log("cache-miss proof (unique Run 8 requests; cached must be 0): " +
        "; ".join(f"{m} {v['unique_requests']:,} / {v['cached']}" for m, v in out.items()))
    return out


def grounding_check(bd: Bundle8, log=print) -> bool:
    from ..backends.checks import perplexity_body_ok
    from ..backends.perplexity import PerplexityBackend
    e = _entry("decider")
    tasks, _ = model_tasks(bd, "decider")
    bad = sum(not perplexity_body_ok(PerplexityBackend.body(type("_B", (), {"spec": e.spec})(), t.request)) for t in tasks)
    log(f"Perplexity web grounding: {'OFF' if not bad else 'ON IN ' + str(bad)} -- {len(tasks):,} bodies carry exactly "
        "{model, state, questions}")
    return bad == 0


def _fm8():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest_run8 as FM8
    finally:
        sys.path.pop(0)
    return FM8


def print_estimates(ests: dict, log=print) -> None:
    log(f"{'model':<16}{'arm':<5}{'dataset':<10}{'requests':>10}{'shared':>8}{'cached':>8}{'new':>9}{'tokens':>13}{'est $':>9}")
    for m, e in ests.items():
        for r in e["rows"]:
            log(f"{m:<16}{r['arm']:<5}{r['dataset']:<10}{r.get('requests', 0):>10,}{r.get('shared', 0):>8,}{r.get('cached', 0):>8,}"
                f"{r.get('new', 0):>9,}{r.get('tokens', 0):>13,}{r['usd']:>9.4f}")
        log(f"{m:<16}{'ALL':<15}{'':>10}{'':>8}{e['cached']:>8,}{e['new']:>9,}{'':>13}{e['usd']:>9.4f}  cap ${e['cap_usd']:.4f}")
    tot = sum(e["usd"] for e in ests.values())
    orx = sum(e["usd"] for m, e in ests.items() if _entry(m).provider == "openrouter")
    orc = sum(e["cap_usd"] for m, e in ests.items() if _entry(m).provider == "openrouter")
    log(f"TOTAL estimate ${tot:.4f} (target <= ${TARGET_USD:.0f}); caps ${sum(e['cap_usd'] for e in ests.values()):.4f}; "
        f"OpenRouter estimate ${orx:.4f}, caps ${orc:.4f} (<= ${OPENROUTER_CAP_USD:.0f}: {'OK' if orc <= OPENROUTER_CAP_USD else 'EXCEEDED'}); "
        f"chat ${ests.get(CHAT, {}).get('usd', 0):.4f} (cap ${CHAT_CAP_USD:.0f})")


# ============================================================================================ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true")
    g.add_argument("--live", action="store_true")
    g.add_argument("--analyze", action="store_true")
    g.add_argument("--mock", action="store_true")
    g.add_argument("--cfpb-scan", action="store_true")
    ap.add_argument("--models", default="", help="comma list (live): models this worker sends, in order")
    ap.add_argument("--write-items", action="store_true")
    ap.add_argument("--items", type=int, default=None, help="--mock only")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--keys", default="", help="--dry / --mock only: comma list of datasets (default: all)")
    a = ap.parse_args(argv)
    keys = tuple(x for x in a.keys.split(",") if x) or KEYS + (TS2, H2K)
    if not (a.live or a.analyze or a.mock or a.cfpb_scan):
        a.dry = True
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    if a.cfpb_scan:
        st = cfpb2_stream(False, D4.cfpb_dev_opts())
        print(json.dumps(st["info"], indent=1)[:3000])
        return 0
    if a.mock:
        bd = assemble("mock", a.items, keys)
        cache = Cache(data_dir() / "cache_mock.sqlite")
        try:
            for m in MODELS:
                asyncio.run(send_model(m, iter_model_tasks(bd, m), cache, 0.0, 1e9, mock=True))
            asyncio.run(send_latency(bd, cache, mock=True))
            analyse(bd, cache, out_dir, suffix="_mock")
        finally:
            cache.close()
        print("MOCK run: pseudo labels, mock responses, cache_mock.sqlite; the numbers mean nothing (code path check only)")
        return 0
    if a.dry:
        bd = assemble("dry", None, keys)
        ro = GS.ROCache(data_dir() / "cache.sqlite")
        try:
            for k, inf in bd.info.items():
                print(f"[{k}] fresh-item proof: " + json.dumps({kk: v for kk, v in inf.items() if not isinstance(v, (list, dict))
                                                               or kk in ("logged_prefixes",)}, default=str)[:900])
            design_checks(bd)
            ests = {m: estimate(bd, m, ro, grounding=(m == "decider")) for m in MODELS}
            miss = {m: {"unique_requests": e["unique"], "cached": e["cached"], "cached_other": e["cached_other"]} for m, e in ests.items()}
            print("cache-miss proof (unique Run 8 requests / already answered in Run 8 / Run 7's cached H2 reference / cached by "
                  "ANY OTHER stage, must be 0): " + "; ".join(f"{m} {e['unique']:,} / {e['cached_run8']:,} / {e['cached_ref_h2']:,} / "
                                                             f"{e['cached_other']}" for m, e in ests.items()))
            print(f"Perplexity web grounding: {'OFF' if not ests['decider']['grounding_bad'] else 'ON IN ' + str(ests['decider']['grounding_bad'])} "
                  f"({ests['decider']['unique']:,} unique bodies carry exactly {{model, state, questions}})")
            print_estimates(ests)
            n = {k: min(len(d.items) * (LEDGAR_SCOPE if k == "ledgar" else 1.0), N_ALL.get(k) or 10 ** 9) for k, d in bd.ds.items()}
            print("power, Jev 1.13 (family J, 12 tests):")
            power_table(n)
            print("power, each vendor model (4 tests; the same planning effects; joint Holm over 24: use the a/12 column as a "
                  "conservative guide):")
            power_table({k: N_VEN[k] for k in KEYS}, tests=("N1", "T1", "T2", "T3"))
            for k in KEYS:
                if k in bd.ds:
                    print(f"[{k}] noise bookkeeping: {bd.ds[k].meta.get('noise')}")
            if a.write_items:
                if any(v["cached_other"] for v in miss.values()):
                    raise SystemExit("REFUSED: some Run 8 requests were answered by another stage (items not fresh)")
                print(f"wrote {write_items(bd, ests).relative_to(ROOT).as_posix()} (draft until the freeze)")
            if a.json_out:
                Path(a.json_out).write_text(json.dumps({m: {"usd": e["usd"], "cap": e["cap_usd"], "new": e["new"]}
                                                        for m, e in ests.items()}, indent=1), encoding="utf-8")
            ok, probs, man = _fm8().verify(None)
            print(f"Run 8 manifest: {'OK ' + man.get('_path', '') if ok else 'NOT VERIFIED (' + (probs[0] if probs else '?') + ')'}")
        finally:
            ro.close()
        return 0
    ok, probs = _fm8().verify_chain()
    if not ok:
        raise SystemExit("REFUSED: the Run 8 freeze chain does not verify:\n  " + "\n  ".join(probs[:20]))
    fz = frozen_items()
    if a.analyze:
        bd = assemble("analyze")
        ro = GS.ROCache(data_dir() / "cache.sqlite")
        try:
            analyse(bd, ro, out_dir)
        finally:
            ro.close()
        return 0
    # ---- live
    models = [x.strip() for x in a.models.split(",") if x.strip()] or list(MODELS)
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"{m} is not a Run 8 model")
    env_ceiling = __import__("os").environ.get("JPL_SPEND_CEILING_USD")
    if not env_ceiling:
        raise SystemExit("REFUSED: JPL_SPEND_CEILING_USD is not set (the launcher sets it to ledger + 30)")
    # addendum budget rule: Run 8 spend so far + the frozen (remaining) estimates of THIS launch's models <= the $25 target
    import sqlite3 as _sq
    _db = _sq.connect((data_dir() / "cache.sqlite").as_uri() + "?mode=ro", uri=True)
    spent8 = float(_db.execute("SELECT COALESCE(SUM(usd),0) FROM spend WHERE stage=?", (STAGE,)).fetchone()[0])
    _db.close()
    tot = spent8 + sum(float(fz["models"][m]["estimate_usd"]) for m in models)
    if tot > TARGET_USD:
        raise SystemExit(f"REFUSED: Run 8 spent ${spent8:.2f} + this launch's frozen estimates = ${tot:.2f} > ${TARGET_USD:.0f}")
    need = {c.ds for c in PLAN if c.model in models}    # only the Jev worker needs (and streams) the CFPB time split
    bd = assemble("live", None, tuple(k for k in KEYS + (TS2, H2K) if k in need))
    for k, d in bd.ds.items():                          # per-item digests of every label-free request
        dig = item_digests(Bundle8(ds={k: d}, mode="live"))[k]
        want = fz["digests"].get(k, {})
        bad = [i for i, h in dig.items() if want.get(i) != h]
        if bad:
            raise SystemExit(f"REFUSED: {k}: {len(bad)} items' label-free requests differ from the frozen digests (e.g. {bad[:3]})")
    orx = [_entry(m) for m in models if _entry(m).provider == "openrouter"]
    if orx:
        from ..backends.decision_vendors import check_pins, openrouter_catalogue
        badp = check_pins(orx, openrouter_catalogue())
        if badp:
            raise SystemExit("REFUSED: OpenRouter catalogue differs from the pins:\n  " + "\n  ".join(badp))
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    failed = []
    try:
        for m in models:
            fm = fz["models"][m]
            try:
                asyncio.run(send_model(m, iter_model_tasks(bd, m), cache, float(fm["estimate_usd"]), float(fm["cap_usd"]), mock=False))
                if m == REF and not a.no_latency:
                    asyncio.run(send_latency(bd, cache, mock=False))
            except SystemExit as ex:
                print(f"MODEL FAILED: {m}: {ex}")
                failed.append(m)
        print(f"ledger ${cache.total_spend():.3f}" + (f"; failed models: {', '.join(failed)}" if failed else ""))
    finally:
        cache.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
