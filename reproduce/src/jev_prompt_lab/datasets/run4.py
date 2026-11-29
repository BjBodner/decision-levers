"""Run 4: items (reports/preregistration_run4.md). No model call happens here; the response cache is opened read-only.

Three item sources:

  fresh sets   massive, ledgar, metatool: the Run 3 candidate sets (datasets/run3.py, Gate rules unchanged) RE-SCANNED
               against the whole observation log as it stands now, so every Run 3 item that was sent is no longer fresh.
               Run 3's two label-free rules, with one change: tags of Run 3 ('R3_') now COUNT; only Run 4's own tags
               ('R4_') are ignored.
                 R1  never sent: the item id appears in no tag of the log (MetaTool readable and cryptic ids count as one).
                 R2  no sent twin: normalised text not equal to, and TF-IDF cosine < 0.9 to, every text in SENT(d) = the
                     texts of every logged Gate-type item of d, plus EVERY dev-side text of d when any dev-side id of d is
                     logged (datasets/run3.dev_side_texts).
               MetaTool: of the 1,000 ids that Run 3 froze as its RESERVE (registry_post/run3/run3_items.json), the LAST
               400 in the fixed order are removed from the usable list and never used by Run 4; the reserve's first
               600 follow the non-reserve fresh items in the usable order.
  time split   cfpbt: CFPB complaints from the Mouwiya mirror with a narrative, split by DATE RECEIVED (year Y = 2025 for
               the pool, Y + 1 = 2026 for the test). Test candidates are rows at or beyond stream row CFPBT_ROW_MIN (no
               earlier code read them) received on or after TEST_FROM (a label-free seeded sample of CFPBT_CAND of them);
               the pool is a natural (unbalanced) uniform random sample of in-scope complaints received in 2025. Gate rules
               (pool twins removed, one seeded order), R1 and R2 (SENT = every narrative of stream rows 0..399,999, a
               superset of every CFPB text ever sent). The label filter (one of the 8 dev products) is applied after
               unsealing. Test products are read only when unsealed; pool products are dev-side labels and are read in --dry.
  Run 2 items  tweetfin, cfpb: the frozen Gate 2 fresh lists (registry_post/gate2/gate2_items.json), already unsealed and
               analysed by Gate 2. Used ONLY by the X2 pool-redraw block, which is secondary / descriptive for that reason.
               Redrawn pools come from the full non-dev population of each class (the dev builder run with no pool cap),
               minus every population text that is an exact or TF-IDF >= 0.9 twin of an X2 item.

R1 and R2 run on SEALED candidates (gold '<sealed>'), so the fresh lists are label-free; they are frozen in
registry_post/run4/run4_items.json before the run. Labels are unsealed only from stages/run4.py after the freeze manifests verify.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from ..config import ROOT
from . import gate as G
from . import run3 as D3
from .base import Item

KEYS = ("massive", "ledgar", "metatool")            # fresh sets: X1, X3, SuperICL
TS_KEY = "cfpbt"                                    # CFPB time split
X2_KEYS = ("tweetfin", "cfpb")                      # Run 2 items: X2 pool redraws (secondary / descriptive)
KIND = {"massive": "intent", "ledgar": "topical", "metatool": "tool", "cfpbt": "topical", "tweetfin": "topical", "cfpb": "topical"}
OWN_TECH_PREFIX = "R4_"
METATOOL_KEEP_UNUSED = 400           # the LAST 400 items of Run 3's MetaTool reserve (fixed order) are never used by Run 4
RUN3_ITEMS = ROOT / "registry_post" / "run3" / "run3_items.json"
GATE2_ITEMS = ROOT / "registry_post" / "gate2" / "gate2_items.json"

# ---- CFPB time split (values fixed from the label-free date scan of 2026-11-09; preregistration_run4.md, Section 2.4)
CFPBT_ROW_MIN = 400000               # no code before Run 4 read stream rows >= 400,000 (Run 3 stopped at 399,999)
CFPBT_ROW_END = 10 ** 9              # stream to the end of the file (16,558,052 rows on 2026-11-09)
TEST_FROM = "2026-01-01"             # test window: received in 2026 (year Y + 1), at stream rows >= CFPBT_ROW_MIN
POOL_FROM = "2025-01-01"             # pool window: received in 2025 (year Y) ...
POOL_BEFORE = "2026-01-01"           # ... strictly before the test window
CFPBT_CAND = 6000                    # test candidates kept: the 6,000 test-window rows with the smallest Gate order key
N_POOL_T = 800                       # natural pool size = the label budget of a balanced 100-per-class pool over 8 classes
POOL_SPARE = 400                     # extra pool-sample rows kept so that exact duplicates can be dropped
CFPB_CAP = 900
SENT_ROWS_END = 400000               # SENT(cfpbt) = every narrative of stream rows 0..399,999


class SealedError(RuntimeError):
    pass


def _guard(unseal: bool, manifest_ok: bool) -> None:
    if unseal and not manifest_ok:
        raise SealedError("Run 4 labels are sealed: unseal only from stages/run4.py after the freeze manifests verify")


@dataclass
class Run4Set:
    key: str
    dev: dict                       # dev namespace dict (pool, options, paraphrases)
    items: list                     # Items in the fixed order (near-duplicate groups recomputed on these items)
    info: dict = field(default_factory=dict)
    sealed: bool = True
    reserved_ids: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------ the never-sent scan (R1)

def sent_scan(cache_path) -> dict:
    """Every logged item id by id prefix (datasets/run3.sent_scan with Run 4's own prefix): Run 3's tags now count."""
    return D3.sent_scan(cache_path, own_prefix=OWN_TECH_PREFIX)


def run3_reserve() -> list[str]:
    return list(json.loads(RUN3_ITEMS.read_text(encoding="utf-8"))["datasets"]["metatool"]["reserved_ids"])


# ------------------------------------------------------------------------------------------ fresh sets (R1 + R2)

def select_fresh(key: str, sealed: G.GateSet, scan: dict) -> tuple[list[str], list[str], dict]:
    """(usable fresh ids, reserve ids that are still fresh, statistics), from the SEALED Gate-rule candidates."""
    if not sealed.sealed:
        raise ValueError("select_fresh must run on the sealed set (the fresh list is label-free by construction)")
    items = list(sealed.items)
    sent_ids = D3.sent_gate_ids(scan, key)
    sent_items = [it for it in items if it.id in sent_ids]
    cand = [it for it in items if it.id not in sent_ids]
    n_dev_logged = D3.dev_side_logged(scan, key)
    sent_texts = [str(s.request.state) for s in sent_items]
    dev_txt = D3.dev_side_texts(key) if n_dev_logged else []
    tw = D3.twins([str(c.request.state) for c in cand], sent_texts + dev_txt)
    fresh = [c for c, t in zip(cand, tw) if not t]
    reserve = set(run3_reserve()) if key == "metatool" else set()
    res_fresh = [c for c in fresh if c.id in reserve]
    keep = {c.id for c in res_fresh[len(res_fresh) - METATOOL_KEEP_UNUSED:]} if key == "metatool" else set()
    usable = [c for c in fresh if c.id not in keep]           # fixed order: non-reserve items first, then the reserve's head
    res_fresh = [c for c in res_fresh if c.id in keep]
    info = {"key": key, "src": sealed.info.get("src"), "candidates_gate_rules": len(items), "sent_r1": len(sent_items),
            "sent_gate_ids_digest": G.digest(sorted(sent_ids)),
            "sealed_candidates_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in items),
            "after_r1": len(cand), "dev_side_ids_logged": n_dev_logged, "sent_texts_gate_items": len(sent_texts),
            "sent_texts_dev_side": len(dev_txt), "removed_r2_sent_twins": len(cand) - len(fresh),
            "run3_reserve_size": len(reserve), "run3_reserve_fresh_now": sum(1 for c in fresh if c.id in reserve),
            "run3_reserve_used_by_run4": sum(1 for c in usable if c.id in reserve), "kept_unused": len(res_fresh),
            "fresh_sealed": len(usable),
            "fresh_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in usable),
            "n_options": len(sealed.dev["opts"]), "kind": KIND[key]}
    return [it.id for it in usable], [it.id for it in res_fresh], info


def log_unchanged(key: str, scan: dict, frozen: dict) -> bool:
    """R1 / R2 inputs exactly as at the freeze (same logged Gate-type ids, same number of dev-side ids): the fresh list stands."""
    return (G.digest(sorted(D3.sent_gate_ids(scan, key))) == frozen.get("sent_gate_ids_digest")
            and D3.dev_side_logged(scan, key) == frozen.get("dev_side_ids_logged"))


def build_fresh(key: str, scan: dict | None = None, frozen_ids: list[str] | None = None, unseal: bool = False,
                manifest_ok: bool = False, sealed: G.GateSet | None = None) -> Run4Set:
    if key not in KEYS:
        raise KeyError(f"unknown Run 4 fresh dataset {key!r}")
    _guard(unseal, manifest_ok)
    sealed = sealed or D3.build_gate_key(key, unseal=False)
    reserved: list = []
    if scan is not None:
        ids, reserved, info = select_fresh(key, sealed, scan)
    elif frozen_ids is not None:
        ids, info = list(frozen_ids), {"fresh_sealed": len(frozen_ids), "from": "frozen list", "kind": KIND[key],
                                       "n_options": len(sealed.dev["opts"])}
    else:
        raise ValueError("give scan (selection) or frozen_ids (frozen list)")
    want, pos = set(ids), {i: j for j, i in enumerate(ids)}
    if unseal:
        full = D3.build_gate_key(key, unseal=True, manifest_ok=manifest_ok)
        items = sorted((it for it in full.items if it.id in want), key=lambda it: pos[it.id])
        info["label_filtered"] = len(ids) - len(items)
        base = full
    else:
        items = sorted((it for it in sealed.items if it.id in want), key=lambda it: pos[it.id])
        base = sealed
    items = D3.with_fresh_clusters(items)
    info.update(items=len(items), groups=len({it.meta["cluster"] for it in items}), sealed=not unseal)
    return Run4Set(key, base.dev, items, info, sealed=not unseal, reserved_ids=reserved)


# ------------------------------------------------------------------------------------------ CFPB time split

_STREAM: dict = {}


def _key(tag: str, row: int) -> str:
    import hashlib
    return hashlib.sha1(f"{tag}/{row}".encode()).hexdigest()


def cfpbt_stream(unseal: bool, opts: list[str]) -> tuple[list, list, list, dict]:
    """ONE pass over the whole CFPB mirror (columns date_received, narrative, product). Returns
         test   the CFPBT_CAND test-window rows (row >= CFPBT_ROW_MIN, a narrative, date >= TEST_FROM) with the smallest
                label-free order key G.order_key('cfpbt', row), as (row, text, product or None); the product is kept only
                when unsealed (when sealed it is decoded by the parquet reader and discarded, never stored or compared);
         pool   the N_POOL_T + POOL_SPARE pool-window rows (a narrative, POOL_FROM <= date < POOL_BEFORE, product among the 8
                dev options: dev-side labels) with the smallest key sha1('run4/cfpbt/pool/<row>'), as (row, text, product,
                date): a uniform random sample of the in-scope pool window;
         sent   the narratives of rows < SENT_ROWS_END (R2);
         info   counts, including the class counts of the WHOLE in-scope pool window (the natural shares)."""
    import heapq
    key = bool(unseal)
    if key in _STREAM:
        return _STREAM[key]
    if not unseal and True in _STREAM:                 # an unsealed pass already ran (after the freeze checks): blank test labels
        t, p, s, i = _STREAM[True]
        _STREAM[False] = ([(r, x, None) for r, x, _g in t], p, s, i)
        return _STREAM[False]
    memo = _sealed_memo_path()
    if not unseal and memo.exists():                   # label-free memo of a previous SEALED pass (no test-window product in it)
        d = json.loads(memo.read_text(encoding="utf-8"))
        _STREAM[False] = ([(r, x, None) for r, x in d["test"]], [tuple(x) for x in d["pool"]], d["sent"], d["info"])
        return _STREAM[False]
    from datasets import load_dataset
    from . import prod
    keep = set(opts)
    ds = load_dataset("Mouwiya/cfpb-consumer-complaints", split="train", streaming=True).select_columns(
        ["date_received", "consumer_complaint_narrative", "product"])
    th, ph, sent = [], [], []                           # max-heaps by negated key
    n_rows = n_narr = n_test_window = n_pool_window = 0
    pool_counts: dict = {}
    dmin = dmax = pmin = pmax = None
    for i, r in enumerate(ds):
        if i >= CFPBT_ROW_END:
            break
        n_rows += 1
        t = r["consumer_complaint_narrative"]
        if not t or str(t) == "None":
            continue
        n_narr += 1
        d = r["date_received"]
        ds_ = str(d)[:10] if d is not None else ""
        if i < SENT_ROWS_END:
            sent.append(prod._clean(t, CFPB_CAP))
        if i >= CFPBT_ROW_MIN and ds_ >= TEST_FROM:
            n_test_window += 1
            dmin = ds_ if dmin is None or ds_ < dmin else dmin
            dmax = ds_ if dmax is None or ds_ > dmax else dmax
            k = G.order_key("cfpbt", i)
            if len(th) < CFPBT_CAND or k < th[0][1]:
                g = str(r["product"]) if unseal and r.get("product") else None
                item = (_neg(k), k, i, prod._clean(t, CFPB_CAP), g)
                (heapq.heappush if len(th) < CFPBT_CAND else heapq.heapreplace)(th, item)
        elif POOL_FROM <= ds_ < POOL_BEFORE and ds_ < TEST_FROM:
            g = str(r["product"]) if r.get("product") else None
            if g in keep:
                n_pool_window += 1
                pool_counts[g] = pool_counts.get(g, 0) + 1
                pmin = ds_ if pmin is None or ds_ < pmin else pmin
                pmax = ds_ if pmax is None or ds_ > pmax else pmax
                k = _key("run4/cfpbt/pool", i)
                cap = N_POOL_T + POOL_SPARE
                if len(ph) < cap or k < ph[0][1]:
                    item = (_neg(k), k, i, prod._clean(t, CFPB_CAP), g, ds_)
                    (heapq.heappush if len(ph) < cap else heapq.heapreplace)(ph, item)
    test = [(i, x, g) for _n, _k, i, x, g in sorted(th, key=lambda z: z[1])]
    pool = [(i, x, g, dd) for _n, _k, i, x, g, dd in sorted(ph, key=lambda z: z[1])]
    info = {"stream_rows": n_rows, "with_narrative": n_narr, "test_window_rows": n_test_window, "test_candidates_kept": len(test),
            "test_date_range": [dmin, dmax], "pool_window_rows_in_scope": n_pool_window, "pool_window_dates": [pmin, pmax],
            "pool_window_counts": dict(sorted(pool_counts.items())), "sent_texts": len(sent), "test_from": TEST_FROM,
            "pool_window": [POOL_FROM, POOL_BEFORE], "row_min": CFPBT_ROW_MIN}
    _STREAM[key] = (test, pool, sent, info)
    if not unseal:
        memo.parent.mkdir(parents=True, exist_ok=True)
        memo.write_text(json.dumps({"test": [[i, x] for i, x, _g in test], "pool": pool, "sent": sent, "info": info}),
                        encoding="utf-8")
    return _STREAM[key]


def _neg(hexkey: str) -> str:
    """A string whose order is the reverse of the hex key's (heapq is a min-heap; the root must be the LARGEST key kept)."""
    return "".join("0123456789abcdef"[15 - int(c, 16)] for c in hexkey)


def _sealed_memo_path() -> Path:
    import hashlib
    from ..config import data_dir
    h = hashlib.sha256(json.dumps([CFPBT_ROW_MIN, CFPBT_ROW_END, TEST_FROM, POOL_FROM, POOL_BEFORE, SENT_ROWS_END, CFPB_CAP,
                                   CFPBT_CAND, N_POOL_T, POOL_SPARE, G.SEED]).encode()).hexdigest()[:16]
    return data_dir() / "run4_cfpbt" / f"sealed_stream_{h}.json"


def cfpbt_namespace(pool_rows: list, opts: list[str], info: dict) -> tuple[dict, dict]:
    """The time-split dev namespace: the 8 dev options and paraphrases of prod.cfpb, and a NATURAL pool: the first N_POOL_T
    rows of the pool sample (key order) after dropping exact duplicates (normalised text). Class counts are whatever the
    sample gives (no balancing). The natural shares are those of the whole in-scope pool window."""
    seen, rows = set(), []
    for i, t, g, d in pool_rows:
        k = G.norm_key(t)
        if k not in seen:
            seen.add(k)
            rows.append((i, t, g, d))
        if len(rows) >= N_POOL_T:
            break
    rows.sort(key=lambda r: r[0])                      # stream order inside each class
    pool = {o: [] for o in opts}
    for _i, t, g, _d in rows:
        pool[g].append(t)
    tot = sum(info["pool_window_counts"].values()) or 1
    shares = {o: info["pool_window_counts"].get(o, 0) / tot for o in opts}
    instr = ["Which financial product is this complaint about?", "What product does the consumer's complaint concern?"]
    d = {"name": "cfpbt", "opts": list(opts), "instr": instr, "pool": pool, "items": [], "license": "CC0",
         "note": f"CFPB time split: natural pool of {len(rows)} complaints received {POOL_FROM}..{POOL_BEFORE}"}
    meta = {"pool_counts": {o: len(v) for o, v in pool.items()}, "pool_window_shares": shares,
            "pool_window_rows_in_scope": info["pool_window_rows_in_scope"], "pool_rows": [r[0] for r in rows],
            "pool_dates": [min(r[3] for r in rows), max(r[3] for r in rows)] if rows else None}
    return d, meta


_DEV_OPTS: list = []


def cfpb_dev_opts() -> list[str]:
    """The 8 dev products of prod.cfpb (top 8 of stream rows 0..79,999), in the dev option order."""
    from . import prod
    if not _DEV_OPTS:
        _DEV_OPTS.extend(prod.cfpb(n_test=400)["opts"])
    return list(_DEV_OPTS)


def build_cfpbt_candidates(unseal: bool = False, manifest_ok: bool = False) -> tuple[G.GateSet, dict]:
    _guard(unseal, manifest_ok)
    opts = cfpb_dev_opts()
    test, pool_rows, _sent, sinfo = cfpbt_stream(unseal, opts)
    dev, pmeta = cfpbt_namespace(pool_rows, opts, sinfo)
    keep = set(opts)
    gs = G.finish("cfpbt", dev, test, unseal=unseal, label_ok=lambda g: g in keep, lic="CC0",
                  attr="CFPB Consumer Complaint Database (public domain)",
                  src=f"Mouwiya/cfpb-consumer-complaints rows >= {CFPBT_ROW_MIN} received on or after {TEST_FROM} (time split; "
                      f"pool received {POOL_FROM}..{POOL_BEFORE})")
    gs.info.update(sinfo)
    gs.info["pool"] = {k: v for k, v in pmeta.items() if k != "pool_rows"}
    gs.info["pool_rows_digest"] = G.digest(str(r) for r in pmeta["pool_rows"])
    return gs, pmeta


def cfpbt_sent_ids(scan: dict) -> set[str]:
    return {i.replace("cfpb-test-", "cfpbt-test-") for i in scan["by_prefix"].get("cfpb-test", ())} | \
        set(scan["by_prefix"].get("cfpbt-test", ()))


def select_fresh_cfpbt(sealed: G.GateSet, scan: dict) -> tuple[list[str], dict]:
    """R1 (no id cfpb-test-<row> / cfpbt-test-<row> logged) and R2 (no twin among the narratives of rows 0..399,999)."""
    items = list(sealed.items)
    sent_ids = cfpbt_sent_ids(scan)
    cand = [it for it in items if it.id not in sent_ids]
    _t, _p, sent_txt, _i = cfpbt_stream(False, cfpb_dev_opts())
    tw = D3.twins([str(c.request.state) for c in cand], list(sent_txt))
    fresh = [c for c, t in zip(cand, tw) if not t]
    info = {"key": TS_KEY, "src": sealed.info.get("src"), "candidates_gate_rules": len(items),
            "gate_removed_pool_twins": sealed.info.get("removed_twins"), "sent_r1": len(items) - len(cand),
            "sent_gate_ids_digest": G.digest(sorted(sent_ids)),
            "sealed_candidates_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in items),
            "sent_texts_rows_0_399999": len(sent_txt), "removed_r2_sent_twins": len(cand) - len(fresh),
            "fresh_sealed": len(fresh), "fresh_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in fresh),
            "n_options": len(sealed.dev["opts"]), "kind": "topical",
            **{k: sealed.info[k] for k in ("test_date_range", "pool_window", "test_from", "test_window_rows", "test_candidates_kept",
                                           "pool_window_rows_in_scope", "pool_window_dates", "pool_window_counts", "stream_rows",
                                           "with_narrative", "pool", "pool_rows_digest") if k in sealed.info}}
    return [it.id for it in fresh], info


def build_cfpbt(scan: dict | None = None, frozen_ids: list[str] | None = None, unseal: bool = False,
                manifest_ok: bool = False) -> Run4Set:
    _guard(unseal, manifest_ok)
    sealed, pmeta = build_cfpbt_candidates(unseal=False)
    if scan is not None:
        ids, info = select_fresh_cfpbt(sealed, scan)
    elif frozen_ids is not None:
        ids, info = list(frozen_ids), {"fresh_sealed": len(frozen_ids), "from": "frozen list", "kind": "topical",
                                       "n_options": len(sealed.dev["opts"]), "pool": sealed.info.get("pool"),
                                       "pool_rows_digest": sealed.info.get("pool_rows_digest")}
    else:
        raise ValueError("give scan or frozen_ids")
    want, pos = set(ids), {i: j for j, i in enumerate(ids)}
    if unseal:
        full, _ = build_cfpbt_candidates(unseal=True, manifest_ok=manifest_ok)
        items = sorted((it for it in full.items if it.id in want), key=lambda it: pos[it.id])
        info["label_filtered"] = len(ids) - len(items)
        base = full
    else:
        items = sorted((it for it in sealed.items if it.id in want), key=lambda it: pos[it.id])
        base = sealed
    items = D3.with_fresh_clusters(items)
    info.update(items=len(items), groups=len({it.meta["cluster"] for it in items}), sealed=not unseal)
    return Run4Set(TS_KEY, base.dev, items, info, sealed=not unseal)


# ------------------------------------------------------------------------------------------ Run 2 items (X2)

def gate2_frozen() -> dict:
    return json.loads(GATE2_ITEMS.read_text(encoding="utf-8"))


def build_x2(key: str, unseal: bool = False, manifest_ok: bool = False):
    """The frozen Gate 2 fresh items of `key` (Gate 2 order). Returns a datasets/gate2.Gate2Set."""
    from . import gate2 as G2D
    if key not in X2_KEYS:
        raise KeyError(key)
    _guard(unseal, manifest_ok)
    fz = gate2_frozen()["datasets"][key]
    return G2D.build(key, frozen_ids=fz["fresh_ids"], unseal=unseal, manifest_ok=manifest_ok)


_POP: dict = {}


def population(key: str, item_texts: list[str]) -> tuple[dict, dict]:
    """The full non-dev population of every class of the Gate dev namespace (the dev builder run with no pool cap, so the
    first 100 rows per class are the usual pool), minus every row that is an exact or TF-IDF >= 0.9 twin of an X2 item."""
    from . import prod
    if key not in _POP:
        big = {"tweetfin": prod.tweetfin, "cfpb": prod.cfpb}[key](n_test=400, pool_max=10 ** 9)
        rows = [(o, t) for o in big["opts"] for t in big["pool"][o]]
        tw = D3.twins([t for _o, t in rows], list(item_texts))
        pop = {o: [] for o in big["opts"]}
        for (o, t), bad in zip(rows, tw):
            if not bad:
                pop[o].append(t)
        _POP[key] = (pop, {"population_rows": len(rows), "removed_item_twins": int(sum(tw)),
                           "per_class": {o: len(v) for o, v in pop.items()}})
    return _POP[key]
