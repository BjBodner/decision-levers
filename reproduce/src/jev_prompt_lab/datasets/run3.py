"""Run 3: FRESH confirmatory items on four datasets (reports/preregistration_run3.md). No model call happens here; the
response cache is opened read-only (SQLite mode=ro).

    key       fresh-item source                                              dev namespace (pool, options, paraphrases)
    massive   MASSIVE en `test` split (mteb/amazon_massive_intent, 2,974     prod_ext.massive('en') (60 intents; train only)
              rows; no MASSIVE text of any split was ever sent)
    ledgar    the Gate LEDGAR test items (datasets/gate.build_ledgar)         prod.ledgar (25 clause types)
    metatool  the Gate MetaTool holdout (datasets/gate.build_metatool),       prod_ext.metatool (20 tools, readable names)
              minus a RESERVE of the last 1,000 fresh items in the fixed
              order, which Run 3 never uses
    cfpb3     CFPB stream rows 240,000-399,999 with a narrative (a block no   prod.cfpb (8 products; reads rows 0-79,999)
              dev, Gate or Gate 2 code ever read), Gate rules

Every candidate first passes the Gate rules of datasets/gate.finish (pool and dev-item twins removed, one fixed seeded
order, label-defined filter only after unsealing). Then two label-free rules, the Run 2 method:

  R1  never sent: its item id appears in no tag of the cache's observation log (table `obs`), except tags written by
      Run 3 itself (technique ids starting 'R3_'). MetaTool readable and cryptic ids of the same row count as one.
  R2  no sent twin: its normalised text is not equal to, and its TF-IDF cosine (word 1-2-grams, sublinear tf;
      gate.pool_twins, threshold 0.9) is below 0.9 to, every text in SENT(d), where SENT(d) is
        * the texts of every Gate item of d whose id is in the observation log (Run 2's rule), and
        * when any dev-side id of d is in the observation log, EVERY dev-side text of d (a superset of every dev item and
          pool example ever sent at any size or seed, so it needs no reconstruction of which dev rows were sent):
          LEDGAR all train texts; MetaTool every dev-universe query (top-20 tools, clusters outside the holdout);
          CFPB every narrative of stream rows 0-239,999 (dev scan and the Gate window). MASSIVE: no MASSIVE id was ever
          logged, so SENT(massive) is empty and only the Gate rule applies.

R1 and R2 run on SEALED candidates (gold '<sealed>', no label column read), so the fresh list is label-free; it is frozen in
registry_post/run3/run3_items.json before the run. After unsealing (only with manifest_ok, i.e. after all three freeze
manifests verify), the Gate's label-defined filter is applied (LEDGAR: one of the 25 dev classes; CFPB: one of the dev
top-8 products) and near-duplicate groups are recomputed on the fresh items alone (secondary cluster unit).
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from . import gate as G
from .base import Item

KEYS = ("massive", "ledgar", "metatool", "cfpb3")
# Pre-classification for H5 (preregistration_run3.md, Section 2): TOPICAL = the label names what a document written for a
# human reader is about (its subject or document category); INTENT/TOOL = the text is a request addressed to an assistant
# and the label names the action or tool that should serve it. Fixed from each dataset's construction, before any call.
KIND = {"massive": "intent", "ledgar": "topical", "metatool": "tool", "cfpb3": "topical"}
TOPICAL = tuple(k for k in KEYS if KIND[k] == "topical")
INTENT_TOOL = tuple(k for k in KEYS if KIND[k] != "topical")
OWN_TECH_PREFIX = "R3_"
METATOOL_RESERVE = 1000            # the last 1,000 fresh MetaTool items in the fixed order are kept unused for future checks
CFPB3_START, CFPB3_END = 240000, 400000
CFPB_CAP = 900                     # prod.cfpb / gate.cfpb_window text cap
LEDGAR_CAP = 700                   # prod.ledgar / gate.build_ledgar text cap
MASSIVE_REPO = "mteb/amazon_massive_intent"
# id prefixes in the observation log: Gate-type (test) prefix and dev-side prefixes of each dataset
GATE_PREFIX = {"massive": ("massive-test",), "ledgar": ("ledgar-test",), "metatool": ("metatool-test", "metatool_c-test"),
               "cfpb3": ("cfpb-test",)}
DEV_PREFIX = {"massive": ("massive_en", "massive_de", "massive_he"), "ledgar": ("ledgar",),
              "metatool": ("metatool", "metatool_c"), "cfpb3": ("cfpb",)}
_ID_RE = re.compile(r"^(.*?)-(test-)?(\d+)$")


class SealedError(RuntimeError):
    pass


@dataclass
class Run3Set:
    key: str
    dev: dict                       # dev namespace dict (the dev builder's, unchanged)
    items: list                     # fresh Items (Gate order; clusters recomputed on the fresh items)
    info: dict = field(default_factory=dict)
    sealed: bool = True
    reserved_ids: list = field(default_factory=list)     # MetaTool reserve (never used by Run 3)


def _guard(unseal: bool, manifest_ok: bool) -> None:
    if unseal and not manifest_ok:
        raise SealedError("Run 3 labels are sealed: unseal only from stages/run3.py after the three freeze manifests verify")


def id_prefix(iid: str) -> str | None:
    m = _ID_RE.match(str(iid))
    return (m.group(1) + ("-test" if m.group(2) else "")) if m else None


# ------------------------------------------------------------------------------------------ the never-sent scan (R1)

def sent_scan(cache_path: Path | str, own_prefix: str = OWN_TECH_PREFIX) -> dict:
    """Every logged item id, by id prefix, from the observation log (read-only). Tags of Run 3's own techniques are
    skipped, so the rule gives the same answer before and after the Run 3 run."""
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError(f"response cache not found: {p}")
    db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=60)
    by_prefix: dict[str, set] = {}
    own: dict[str, set] = {}
    n_rows = 0
    try:
        for (tag,) in db.execute("SELECT tag FROM obs"):
            try:
                d = json.loads(tag)
            except (TypeError, ValueError):
                continue
            iid = str(d.get("item_id") or d.get("item") or "")
            pre = id_prefix(iid)
            if pre is None:
                continue
            n_rows += 1
            if str(d.get("tech", "")).startswith(own_prefix):
                own.setdefault(pre, set()).add(iid)
                continue
            by_prefix.setdefault(pre, set()).add(iid)
        n_obs = db.execute("SELECT COUNT(*) FROM obs").fetchone()[0]
        ledger = db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0]
    finally:
        db.close()
    return {"by_prefix": by_prefix, "own": own, "n_id_rows": n_rows, "n_obs_rows": n_obs, "ledger_usd": ledger}


def sent_gate_ids(scan: dict, key: str) -> set[str]:
    """Logged Gate-type ids of dataset `key`, normalised to the Run 3 id form (metatool_c-test-i -> metatool-test-i)."""
    out = set()
    for pre in GATE_PREFIX[key]:
        for iid in scan["by_prefix"].get(pre, ()):
            out.add(iid.replace("metatool_c-test-", "metatool-test-"))
    return out


def dev_side_logged(scan: dict, key: str) -> int:
    return sum(len(scan["by_prefix"].get(p, ())) for p in DEV_PREFIX[key])


# ------------------------------------------------------------------------------------------ candidate builders (Gate rules)

def _massive_test_rows(unseal: bool) -> list[tuple[int, str, str | None]]:
    import gzip
    from . import prod
    from . import prod_ext as X
    path = X._hub_file(MASSIVE_REPO, "test/en.json.gz")             # pinned revision (prod_ext.HF_REV); cached locally
    with gzip.open(path, "rt", encoding="utf-8") as f:
        txt = f.read()
    try:
        recs = json.loads(txt)
    except ValueError:
        recs = [json.loads(l) for l in txt.splitlines() if l.strip()]
    return [(i, prod._clean(r["text"], 300), (str(r["label"]) if unseal else None)) for i, r in enumerate(recs)]


def build_massive(unseal: bool = False, manifest_ok: bool = False) -> G.GateSet:
    from . import prod_ext as X
    _guard(unseal, manifest_ok)
    dev = X.massive("en", n_test=400)
    cands = _massive_test_rows(unseal)
    return G.finish("massive", dev, cands, unseal=unseal, label_ok=None, lic="CC-BY-4.0", attr="MASSIVE (Amazon), CC-BY-4.0",
                    src="mteb/amazon_massive_intent test/en.json.gz (MASSIVE en test)")


def cfpb_stream(unseal: bool, end: int = CFPB3_END, label_from: int = CFPB3_START) -> tuple[list, dict]:
    """ONE pass over stream rows [0, end) of the CFPB file: (row, text) of every row with a narrative, plus the product of
    rows >= label_from when unsealed (the product of earlier rows is never kept). Text cleaning = gate.cfpb_window."""
    from datasets import load_dataset
    from . import prod
    cols = ["date_received", "consumer_complaint_narrative"] + (["product"] if unseal else [])
    ds = load_dataset("Mouwiya/cfpb-consumer-complaints", split="train", streaming=True).select_columns(cols)
    out, n_window, dmin, dmax = [], 0, None, None
    for i, r in enumerate(ds):
        if i >= end:
            break
        t = r["consumer_complaint_narrative"]
        if i >= label_from:
            n_window += 1
        if not t or str(t) == "None":
            continue
        g = None
        if i >= label_from:
            d = r["date_received"]
            if d is not None:
                dmin = d if dmin is None or d < dmin else dmin
                dmax = d if dmax is None or d > dmax else dmax
            g = str(r["product"]) if unseal and r.get("product") else None
        out.append((i, prod._clean(t, CFPB_CAP), g))
    return out, {"window": [label_from, end - 1], "window_rows": n_window,
                 "with_narrative": sum(1 for o in out if o[0] >= label_from), "date_received_range": [str(dmin), str(dmax)]}


_CFPB_MEMO: dict = {}


def _cfpb_rows(unseal: bool) -> tuple[list, dict]:
    if unseal not in _CFPB_MEMO:
        _CFPB_MEMO[unseal] = cfpb_stream(unseal)
    return _CFPB_MEMO[unseal]


def build_cfpb3(unseal: bool = False, manifest_ok: bool = False) -> G.GateSet:
    from . import prod
    _guard(unseal, manifest_ok)
    dev = prod.cfpb(n_test=400)
    rows, winfo = _cfpb_rows(unseal)
    cands = [r for r in rows if r[0] >= CFPB3_START]
    keep = set(dev["opts"])
    # item ids stay 'cfpb-test-<stream row>' (rows >= 240,000 cannot collide with the Gate's rows 80,000-239,999)
    gs = G.finish("cfpb", dev, cands, unseal=unseal, label_ok=lambda g: g in keep, lic="CC0",
                  attr="CFPB Consumer Complaint Database (public domain)",
                  src=f"Mouwiya/cfpb-consumer-complaints stream rows {CFPB3_START}-{CFPB3_END - 1} with a narrative "
                      "(never read by any dev, Gate or Gate 2 code; not a time split)")
    gs.key = "cfpb3"
    gs.info.update(winfo)
    return gs


def build_gate_key(key: str, unseal: bool = False, manifest_ok: bool = False) -> G.GateSet:
    _guard(unseal, manifest_ok)
    if key == "massive":
        return build_massive(unseal, manifest_ok)
    if key == "cfpb3":
        return build_cfpb3(unseal, manifest_ok)
    return G.build(key, unseal=unseal, manifest_ok=manifest_ok)       # ledgar, metatool: the Gate sets themselves


# ------------------------------------------------------------------------------------------ SENT(d): texts that may have been sent

def dev_side_texts(key: str) -> list[str]:
    """Every dev-side text of dataset `key` (label-free). Used for R2 only when a dev-side id of `key` is in the log."""
    from . import prod
    from . import prod_ext as X
    if key == "ledgar":
        ds = prod._load("coastalcph/lex_glue", "ledgar", split="train")
        return [prod._clean(t, LEDGAR_CAP) for t in ds["text"]]
    if key == "metatool":
        X.metatool(n_test=400)                                       # runs the registered reservation (fills X.HOLDOUT)
        hold = X.HOLDOUT["metatool"]
        raw, _des, keep = X._raw_metatool(20)
        kset = set(keep)
        recs = X._dedup_rec([(t, g, t, None) for t, g in raw if g in kset])
        cl = X._clusters([r[2] for r in recs])
        return [r[0] for c, r in zip(cl, recs) if c not in hold["clusters"]]
    if key == "cfpb3":
        rows, _ = _cfpb_rows(False)
        return [t for i, t, _g in rows if i < CFPB3_START]
    if key == "massive":
        allx = X._massive_all()
        return [prod._clean(v[0], 300) for v in allx["en"].values()]
    raise KeyError(key)


# ------------------------------------------------------------------------------------------ selection (R1 + R2)

def twins(cands: list[str], sent: list[str]) -> list[bool]:
    """gate.pool_twins(cands, sent) (exact or TF-IDF cos >= 0.9), memoised on disk by the SHA-256 of its exact inputs
    (data_dir()/run3_twins/), because the LEDGAR search (8.6k candidates x 60k train texts) takes tens of minutes. A memo hit
    returns the very list a recomputation would; delete the folder to force recomputation."""
    import hashlib
    from ..config import data_dir
    h = hashlib.sha256(json.dumps([G.COS, list(cands), list(sent)], ensure_ascii=False).encode("utf-8")).hexdigest()
    p = data_dir() / "run3_twins" / f"{h}.json"
    if p.exists():
        out = json.loads(p.read_text(encoding="utf-8"))
        if len(out) == len(cands):
            return [bool(x) for x in out]
    out = G.pool_twins(list(cands), list(sent), block=250) if (cands and sent) else [False] * len(cands)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([bool(x) for x in out]), encoding="utf-8")
    return [bool(x) for x in out]



def select_fresh(key: str, sealed: G.GateSet, scan: dict) -> tuple[list[str], list[str], dict]:
    """(fresh ids used by Run 3, reserved ids, statistics), from the SEALED set (label-free)."""
    if not sealed.sealed:
        raise ValueError("select_fresh must run on the sealed set (the fresh list is label-free by construction)")
    items = list(sealed.items)
    sent_ids = sent_gate_ids(scan, key)
    sent_items = [it for it in items if it.id in sent_ids]
    cand = [it for it in items if it.id not in sent_ids]
    n_dev_logged = dev_side_logged(scan, key)
    sent_texts = [str(s.request.state) for s in sent_items]
    dev_txt = dev_side_texts(key) if n_dev_logged else []
    S = sent_texts + dev_txt
    tw = twins([str(c.request.state) for c in cand], S)
    fresh = [c for c, t in zip(cand, tw) if not t]
    reserved: list = []
    if key == "metatool":
        reserved, fresh = fresh[len(fresh) - METATOOL_RESERVE:], fresh[: len(fresh) - METATOOL_RESERVE]
    info = {"key": key, "src": sealed.info.get("src"), "candidates_gate_rules": len(items),
            "gate_removed_pool_dev_twins": sealed.info.get("removed_twins"), "sent_r1": len(sent_items),
            "sent_gate_ids_digest": G.digest(sorted(sent_ids)),
            "sealed_candidates_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in items),
            "sent_ids_not_in_candidates": len(sent_ids - {it.id for it in items}), "after_r1": len(cand),
            "dev_side_ids_logged": n_dev_logged, "sent_texts_gate_items": len(sent_texts), "sent_texts_dev_side": len(dev_txt),
            "removed_r2_sent_twins": len(cand) - len(fresh) - len(reserved), "reserved": len(reserved), "fresh_sealed": len(fresh),
            "fresh_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in fresh),
            "reserved_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in reserved),
            "n_options": len(sealed.dev["opts"]), "kind": KIND[key]}
    info.update({k: sealed.info[k] for k in ("window", "window_rows", "with_narrative", "date_received_range") if k in sealed.info})
    return [it.id for it in fresh], [it.id for it in reserved], info


def log_unchanged(key: str, scan: dict, frozen: dict) -> bool:
    """True when the inputs of R1 and R2 are exactly as at the freeze: the same set of logged Gate-type ids of `key` (same
    digest) and no new dev-side id. The log only grows, so then no fresh item can have been sent and SENT(key) is unchanged,
    hence the fresh list is unchanged; select_fresh need not be recomputed (its twin search is slow on LEDGAR)."""
    return (G.digest(sorted(sent_gate_ids(scan, key))) == frozen.get("sent_gate_ids_digest")
            and dev_side_logged(scan, key) == frozen.get("dev_side_ids_logged"))


def with_fresh_clusters(items: list) -> list:
    groups = G.internal_groups([str(it.request.state) for it in items]) if items else []
    out = []
    for it, g in zip(items, groups):
        m = dict(it.meta)
        m["gate_cluster"] = m.get("cluster")
        m["cluster"] = "f" + g
        out.append(Item(it.id, it.request, it.gold, it.license, it.attribution, m))
    return out


def build(key: str, scan: dict | None = None, frozen_ids: list[str] | None = None, unseal: bool = False,
          manifest_ok: bool = False, sealed: G.GateSet | None = None) -> Run3Set:
    """The Run 3 set of one dataset: fresh ids by R1 + R2 on the sealed set (`scan` given) or the frozen list."""
    if key not in KEYS:
        raise KeyError(f"unknown Run 3 dataset {key!r}; choose from {', '.join(KEYS)}")
    _guard(unseal, manifest_ok)
    sealed = sealed or build_gate_key(key, unseal=False)
    reserved: list = []
    if scan is not None:
        fresh_ids, reserved, info = select_fresh(key, sealed, scan)
    elif frozen_ids is not None:
        fresh_ids, info = list(frozen_ids), {"fresh_sealed": len(frozen_ids), "from": "frozen list", "kind": KIND[key],
                                             "n_options": len(sealed.dev["opts"])}
    else:
        raise ValueError("give scan (selection) or frozen_ids (frozen list)")
    want = set(fresh_ids)
    if unseal:
        full = build_gate_key(key, unseal=True, manifest_ok=manifest_ok)
        pos = {i: j for j, i in enumerate(fresh_ids)}
        items = sorted((it for it in full.items if it.id in want), key=lambda it: pos[it.id])
        info["label_filtered"] = len(fresh_ids) - len(items)
        base = full
    else:
        pos = {i: j for j, i in enumerate(fresh_ids)}
        items = sorted((it for it in sealed.items if it.id in want), key=lambda it: pos[it.id])
        base = sealed
    info["items"] = len(items)
    items = with_fresh_clusters(items)
    info["groups"] = len({it.meta["cluster"] for it in items})
    info["sealed"] = not unseal
    return Run3Set(key, base.dev, items, info, sealed=not unseal, reserved_ids=reserved)
