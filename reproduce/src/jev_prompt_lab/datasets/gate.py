"""Confirmatory (Gate) items for the pre-registered run (reports/preregistration.md). No model call happens here.

Every Gate dataset pairs
  * the DEV namespace dict produced by the dev builder that the earlier rounds used, UNCHANGED (option names and order,
    instruction paraphrases, the example pool drawn from the TRAIN side only, priors, definitions), with
  * a list of confirmatory items drawn from a split or row set that no dev stage ever opened:

    key          confirmatory source                                             dev builder (pool, options, paraphrases)
    b77full      PolyAI/banking77 test (3,080)                                   prod.b77_subset(None)
    clinc        clinc/clinc_oos 'plus' test, in-scope rows only                 stages.r8_retrieval.clinc_namespace
    tweetfin     zeroshot/twitter-financial-news-topic validation (held out)     prod.tweetfin
    ledgar       coastalcph/lex_glue ledgar test, rows of the 25 dev classes     prod.ledgar
    toxicchat    lmsys/toxic-chat toxicchat0124 test                             prod.toxicchat
    cfpb         Mouwiya/cfpb-consumer-complaints stream rows 80,000-239,999      prod.cfpb (reads rows 0-79,999 only)
                 with a narrative (never scanned by the dev builder; NOT a time
                 split, see cfpb_window), products of the dev top 8
    metatool     MetaTool Gate holdout reserved in registry/datasets/gate_holdout.json (60% of clusters), readable names
    metatool_c   the same holdout rows under the cryptic ids tool_01..tool_20

Rules (pre-registered):
  * Pools are never touched: they are the dev pools (train only).
  * A candidate whose normalised text equals a pool text or a dev item's text, or whose TF-IDF cosine (word 1-2-grams,
    sublinear tf) to its nearest pool or dev-item text is >= 0.9, is REMOVED (never reassigned). Label-agnostic.
  * The remaining candidates are put in one seeded order (`gate/<key>/<SEED>`); every arm uses the first n of that order,
    so smaller arms are nested in larger ones. No stratification: natural prevalence.
  * Near-duplicate groups INSIDE the confirmatory items (exact or cosine >= 0.9, transitive) are the bootstrap clusters for
    datasets with fewer than 50 options (the stage uses the gold class as the cluster for 50+ options).
  * Labels are SEALED by default: items carry gold = SEALED and label-defined filters (CLINC in-scope, LEDGAR / CFPB classes)
    are not applied. `unseal=True` is refused unless the caller has verified the freeze manifest (`manifest_ok=True`);
    only stages/gate.py does that, and only after scripts/freeze_manifest.py --verify passes.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Callable

from ..types import Request
from .base import Item

SEED = "2026-11-08"
SEALED = "<sealed>"
COS = 0.9
CFPB_DEV_SCAN = 80000            # prod.cfpb(scan=80000) reads stream rows 0..79,999
CFPB_GATE_END = 240000           # Gate window: rows 80,000..239,999 (3,595 rows with a narrative)
KEYS = ("b77full", "clinc", "tweetfin", "ledgar", "toxicchat", "cfpb", "metatool", "metatool_c")


class SealedError(RuntimeError):
    pass


@dataclass
class GateSet:
    key: str
    dev: dict                                   # dev namespace dict, exactly as the dev builder returned it
    items: list                                 # confirmatory Items in the fixed order
    info: dict = field(default_factory=dict)    # source, counts, removal statistics, digests
    sealed: bool = True


# ------------------------------------------------------------------------------------------ text-level helpers

def norm_key(t: str) -> str:
    from .prod import normalize_text
    return normalize_text(t) or str(t).lower()


def pool_texts(dev: dict) -> list[str]:
    return [t for o in dev["opts"] for t in dev["pool"].get(o, [])]


def dev_item_texts(dev: dict) -> list[str]:
    """Texts of the dev items the dev runs scored with this namespace: a confirmatory twin of one was already answered."""
    return [str(it.request.state) for it in dev.get("items", [])]


def pool_twins(cands: list[str], pool: list[str], thresh: float = COS, block: int = 2000) -> list[bool]:
    """True for every candidate with an exact (normalised) or near (TF-IDF cosine >= thresh) twin in the pool."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    pk = {norm_key(t) for t in pool}
    exact = [norm_key(t) in pk for t in cands]
    if not cands or not pool:
        return exact
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    vec.fit(list(pool) + list(cands))
    P = vec.transform(pool).tocsr()
    PT = P.T.tocsc()
    near = np.zeros(len(cands), dtype=bool)
    for s in range(0, len(cands), block):
        C = vec.transform(cands[s:s + block]).tocsr()
        S = (C @ PT).tocsr()
        mx = np.asarray(S.max(axis=1).todense()).ravel() if S.nnz else np.zeros(C.shape[0])
        near[s:s + block] = mx >= thresh - 1e-6
    return [bool(a or b) for a, b in zip(exact, near)]


def internal_groups(texts: list[str], thresh: float = COS) -> list[str]:
    """Near-duplicate group per confirmatory item (exact or cosine >= thresh, transitive): the bootstrap cluster id."""
    from .prod import dedup_clusters
    cid = dedup_clusters(list(texts), thresh, cache=False)
    return [f"g{c}" for c in cid]


def order_key(key: str, orig: int) -> str:
    return hashlib.sha1(f"gate/{key}/{SEED}/{orig}".encode()).hexdigest()


def digest(lines) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def finish(key: str, dev: dict, cands: list[tuple[int, str, str | None]], *, unseal: bool, label_ok: Callable | None,
           lic: str, attr: str, src: str, gold_map: Callable | None = None, order_name: str | None = None) -> GateSet:
    """cands = [(original row index, text, gold or None when sealed)] in source order. Applies the pre-registered rules.
    `order_name` lets two variants of one dataset (metatool / metatool_c) share one item order."""
    texts = [t for _, t, _ in cands]
    twin = pool_twins(texts, pool_texts(dev) + dev_item_texts(dev))
    kept = [c for c, tw in zip(cands, twin) if not tw]
    kept.sort(key=lambda c: order_key(order_name or key, c[0]))       # one fixed, label-free order
    n_removed = len(cands) - len(kept)
    cand_digest = digest(f"{o}\t{norm_key(t)}" for o, t, _ in kept)   # label-free; frozen before the run
    n_filtered = 0
    if unseal and label_ok is not None:
        k2 = [c for c in kept if label_ok(c[2])]
        n_filtered = len(kept) - len(k2)
        kept = k2
    groups = internal_groups([t for _, t, _ in kept])
    crit = {o: None for o in dev["opts"]}
    items = []
    for (orig, t, g), grp in zip(kept, groups):
        gold = (gold_map(g) if gold_map else g) if unseal else SEALED
        items.append(Item(f"{key}-test-{orig}", Request(state=t, qtype="choice", instructions=dev["instr"][0], criteria=dict(crit)),
                          gold, lic, attr, {"orig_idx": orig, "cluster": grp, "src": src}))
    info = {"key": key, "src": src, "candidates": len(cands), "removed_twins": n_removed,
            "removed_share": n_removed / max(len(cands), 1), "label_filtered": n_filtered if unseal else None,
            "items": len(items), "groups": len(set(groups)), "sealed": not unseal, "pool_size": len(pool_texts(dev)),
            "candidates_after_dedup": len(cands) - n_removed, "candidates_digest": cand_digest,
            "items_digest": digest(f"{i.id}\t{norm_key(i.request.state)}" for i in items)}
    return GateSet(key, dev, items, info, sealed=not unseal)


def _guard(unseal: bool, manifest_ok: bool) -> None:
    if unseal and not manifest_ok:
        raise SealedError("Gate labels are sealed: unseal only from stages/gate.py after the freeze manifest verifies")


def _hf(name: str, config: str | None, split: str):
    from datasets import load_dataset
    return load_dataset(name, config, split=split) if config else load_dataset(name, split=split)


# ------------------------------------------------------------------------------------------ builders

def build_b77full(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    from . import prod
    _guard(unseal, manifest_ok)
    dev = prod.b77_subset(None, n_test=400)
    ds = _hf("PolyAI/banking77", None, "test")
    names = ds.features["label"].names
    texts = ds["text"]
    golds = [names[x] for x in ds["label"]] if unseal else [None] * len(texts)
    cands = [(i, prod._clean(t, 400), g) for i, (t, g) in enumerate(zip(texts, golds))]
    return finish("b77full", dev, cands, unseal=unseal, label_ok=None, lic="CC-BY-4.0", attr="BANKING77 by PolyAI, CC BY 4.0",
                  src="PolyAI/banking77 test")


def build_clinc(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    from ..stages.r8_retrieval import clinc_namespace
    _guard(unseal, manifest_ok)
    dev = clinc_namespace(n_test=300)
    ds = _hf("clinc/clinc_oos", "plus", "test")
    names = ds.features["intent"].names
    texts = ds["text"]
    golds = [names[x] for x in ds["intent"]] if unseal else [None] * len(texts)
    cands = [(i, t, g) for i, (t, g) in enumerate(zip(texts, golds))]
    return finish("clinc", dev, cands, unseal=unseal, label_ok=lambda g: g != "oos", lic="CC BY 3.0",
                  attr="CLINC150 by Larson et al., CC BY 3.0", src="clinc/clinc_oos plus test (in-scope)")


def build_tweetfin(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    from . import prod
    _guard(unseal, manifest_ok)
    dev = prod.tweetfin(n_test=400)
    ds = _hf("zeroshot/twitter-financial-news-topic", None, "validation")
    texts = [prod._clean(" ".join(w for w in t.split() if not w.startswith("https://t.co")), 400) for t in ds["text"]]
    golds = [prod.TWEETFIN_NAMES[x] for x in ds["label"]] if unseal else [None] * len(texts)
    cands = [(i, t, g) for i, (t, g) in enumerate(zip(texts, golds))]
    return finish("tweetfin", dev, cands, unseal=unseal, label_ok=None, lic="MIT", attr="zeroshot/twitter-financial-news-topic",
                  src="zeroshot/twitter-financial-news-topic validation")


def build_ledgar(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    from . import prod
    _guard(unseal, manifest_ok)
    dev = prod.ledgar(n_test=400)
    ds = _hf("coastalcph/lex_glue", "ledgar", "test")
    names = ds.features["label"].names
    texts = [prod._clean(t, 700) for t in ds["text"]]
    golds = [names[x] for x in ds["label"]] if unseal else [None] * len(texts)
    keep = set(dev["opts"])
    cands = [(i, t, g) for i, (t, g) in enumerate(zip(texts, golds))]
    return finish("ledgar", dev, cands, unseal=unseal, label_ok=lambda g: g in keep, lic="CC-BY-4.0",
                  attr="LexGLUE LEDGAR (Chalkidis et al.), CC-BY-4.0", src="coastalcph/lex_glue ledgar test (25 dev classes)")


def build_toxicchat(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    from . import prod
    _guard(unseal, manifest_ok)
    dev = prod.toxicchat(n_test=1200)
    ds = _hf("lmsys/toxic-chat", "toxicchat0124", "test")
    texts = [prod._clean(t, 600) for t in ds["user_input"]]
    golds = (["toxic" if str(x) == "1" else "not toxic" for x in ds["toxicity"]] if unseal else [None] * len(texts))
    cands = [(i, t, g) for i, (t, g) in enumerate(zip(texts, golds))]
    return finish("toxicchat", dev, cands, unseal=unseal, label_ok=None, lic="CC-BY-NC-4.0",
                  attr="ToxicChat (Lin et al.), CC-BY-NC-4.0", src="lmsys/toxic-chat toxicchat0124 test")


def cfpb_window(unseal: bool, start: int = CFPB_DEV_SCAN, end: int = CFPB_GATE_END) -> tuple[list, dict]:
    """Stream rows [start, end) of the CFPB file, which the dev builder never reads (it stops at row `start`), keeping rows
    with a narrative. A strict time split is not possible: on 2026-11-08 the 10,641 rows of 80,000-239,999 received after
    the dev scan's latest date carried no narrative (CFPB publishes narratives with a delay), so the Gate set is this
    never-scanned row block and is NOT a contamination-free (post-cutoff) set. The product column is read only when unsealed."""
    from datasets import load_dataset
    from . import prod
    cols = ["date_received", "consumer_complaint_narrative"] + (["product"] if unseal else [])
    ds = load_dataset("Mouwiya/cfpb-consumer-complaints", split="train", streaming=True).select_columns(cols)
    out, n_window, dmin, dmax = [], 0, None, None
    for i, r in enumerate(ds):
        if i >= end:
            break
        if i < start:
            continue
        n_window += 1
        t = r["consumer_complaint_narrative"]
        if not t or str(t) == "None":
            continue
        d = r["date_received"]
        if d is not None:
            dmin = d if dmin is None or d < dmin else dmin
            dmax = d if dmax is None or d > dmax else dmax
        out.append((i, prod._clean(t, 900), str(r["product"]) if unseal and r.get("product") else None))
    return out, {"window": [start, end - 1], "window_rows": n_window, "with_narrative": len(out),
                 "date_received_range": [str(dmin), str(dmax)]}


def build_cfpb(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    from . import prod
    _guard(unseal, manifest_ok)
    dev = prod.cfpb(n_test=400)
    cands, winfo = cfpb_window(unseal)
    keep = set(dev["opts"])
    gs = finish("cfpb", dev, cands, unseal=unseal, label_ok=lambda g: g in keep, lic="CC0",
                attr="CFPB Consumer Complaint Database (public domain)",
                src=f"Mouwiya/cfpb-consumer-complaints stream rows {CFPB_DEV_SCAN}-{CFPB_GATE_END - 1} with a narrative "
                    "(never read by the dev builder; not a time split)")
    gs.info.update(winfo)
    return gs


def metatool_holdout_rows() -> tuple[list[tuple[str, str]], dict]:
    """(text, readable gold) of the MetaTool rows RESERVED as Gate holdout, rebuilt with prod_ext's own helpers and checked
    against the registered digest (registry/datasets/gate_holdout.json: metatool.gate.holdout_keys_sha1)."""
    from . import prod_ext as X
    X.metatool(n_test=400)                                   # runs the registered reservation (fills X.HOLDOUT)
    hold = X.HOLDOUT["metatool"]
    raw, _des, keep = X._raw_metatool(20)
    kset = set(keep)
    recs = X._dedup_rec([(t, g, t, None) for t, g in raw if g in kset])
    cl = X._clusters([r[2] for r in recs])
    rows = [(r[0], r[1]) for c, r in zip(cl, recs) if c in hold["clusters"]]
    keys = {X._h(X._norm(t)) for t, _ in rows}
    reg = json.load(open(X.GATE_JSON, encoding="utf-8"))["datasets"]["metatool"]["gate"]
    ok = X._digest(keys) == reg["holdout_keys_sha1"] and len(rows) == reg["n_holdout_rows"]
    if not ok:
        raise RuntimeError("MetaTool holdout does not match registry/datasets/gate_holdout.json (keys digest or row count)")
    return rows, {"n_holdout_rows": len(rows), "holdout_keys_sha1": reg["holdout_keys_sha1"], "registry_match": ok}


def _build_metatool(cryptic: bool, unseal: bool, manifest_ok: bool) -> GateSet:
    from . import prod_ext as X
    _guard(unseal, manifest_ok)
    dev = X.metatool(n_test=400, cryptic=cryptic)
    rows, hinfo = metatool_holdout_rows()
    ren = dev["rename"]
    cands = [(i, t, g if unseal else None) for i, (t, g) in enumerate(rows)]
    key = "metatool_c" if cryptic else "metatool"
    gs = finish(key, dev, cands, unseal=unseal, label_ok=None, lic="MIT", attr="MetaTool ToolE (Huang et al. 2023), MIT",
                src="MetaTool Gate holdout (registry/datasets/gate_holdout.json)", gold_map=lambda g: ren[g],
                order_name="metatool")
    gs.info.update(hinfo)
    return gs


def build_metatool(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    return _build_metatool(False, unseal, manifest_ok)


def build_metatool_c(unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    return _build_metatool(True, unseal, manifest_ok)


BUILDERS: dict[str, Callable[..., GateSet]] = {
    "b77full": build_b77full, "clinc": build_clinc, "tweetfin": build_tweetfin, "ledgar": build_ledgar,
    "toxicchat": build_toxicchat, "cfpb": build_cfpb, "metatool": build_metatool, "metatool_c": build_metatool_c}


def build(key: str, unseal: bool = False, manifest_ok: bool = False) -> GateSet:
    if key not in BUILDERS:
        raise KeyError(f"unknown Gate dataset {key!r}; choose from {', '.join(BUILDERS)}")
    return BUILDERS[key](unseal=unseal, manifest_ok=manifest_ok)
