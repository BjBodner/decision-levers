"""Run 4: the fourth pre-registered confirmatory run. Jev 1.13 only. Five experiments, one launch:

  X1   a pre-registered LOCAL PRODUCT vs the kNN-20 prompt on fresh items (MASSIVE, LEDGAR, MetaTool), at 5 and at 100
       labelled examples per class (confirmatory: X1a, X1b);
  X3   is the H2 'last correct example' effect about evidence or about a rival? Deletion vs relabel-to-distinct-rivals vs
       relabel-to-one-rival, k = 1..3, at the fixed H2 display, fresh items (confirmatory: X3a, X3b, X3c);
  SI   a SuperICL baseline (Xu et al. 2023): the tuned local classifier's label and confidence stated in the request
       (secondary);
  TS   a CFPB time split with natural (unbalanced) pools: bare, kNN-20 prompt, local product, tuned LR (secondary);
  X2   pool-draw robustness of the Run 2 G4 / G5 contrasts: 5 independent pool redraws at P = 5 and P = 100 on the Run 2
       items, whose bare calls are cached (secondary / descriptive: those items are already unsealed).

Pre-registration: reports/preregistration_run4.md. Items: datasets/run4.py. Every request is built by an existing dev /
Gate builder except the Run 4 additions named in the pre-registration (the X3 displays, the SuperICL sentence, the X2
redrawn pools, the time-split namespace). Analysis: paired item accuracy, paraphrase-averaged; the PRIMARY cluster unit
is the gold class, resampled within each dataset; dataset-equal pooling; Holm over the 5 family tests.

    python -m jev_prompt_lab.stages.run4 --dry                 # sealed labels, cache read-only: fresh counts, checks, power, cost
    python -m jev_prompt_lab.stages.run4 --dry --write-items   # also write registry_post/run4/run4_items.json (label-free)
    python -m jev_prompt_lab.stages.run4 --plan                # planning values from the (unsealed) Run 3 cache; no API call
    python -m jev_prompt_lab.stages.run4 --mock --items 60     # free: mock backend, PSEUDO labels, cache_mock.sqlite
    python -m jev_prompt_lab.stages.run4 --live --max-usd 7.0  # PAID (jev-1.13); refuses unless 4 manifests verify
    python -m jev_prompt_lab.stages.run4 --analyze             # re-score from the cache only (no backend)

--live and --analyze refuse unless the Run 4, Run 3 and Gate 2 manifests verify and no frozen file of the first Gate
changed; --live also refuses if the fresh-item lists recomputed from the cache differ from the frozen lists.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..budget import cost_usd, estimate_tokens
from ..cache import cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import gate as G
from ..datasets import run4 as D4
from ..datasets.base import Item
from ..screen import Technique, build_tasks, single
from . import gate as GS

ALIAS = "jev-1.13"
PARAS = 2                       # paraphrases 0 and 1 (the dev / Gate ones) for every arm
P = 100
P_LOW = 5
M = 20
ALPHA = 0.05
NI = 0.015                      # X1a, X1b: non-inferiority margin, 1.5 accuracy points
EPS = 1e-3                      # product smoothing (Gate 2 G5)
B = 20000
B_SEC = 10000
BOOT_SEED = 20261111
LR_THREADS = 4
KEYS = D4.KEYS                  # massive, ledgar, metatool
SI_KEYS = ("massive", "ledgar")
TS = D4.TS_KEY
X2_KEYS = D4.X2_KEYS
X2_SEEDS = (1, 2, 3, 4, 5)      # redrawn pools; seed 0 = the Run 2 pool (cached)
RESULTS = ROOT / "experiments" / "results"
POST = ROOT / "registry_post" / "run4"
ITEMS_JSON = POST / "run4_items.json"
DESIGN_JSON = POST / "run4_design.json"
FREEZE_DIR = ROOT / "registry_post" / "freeze"
# billed / estimated tokens: the Gate's conservative per-dataset ratios (stages/gate.CALIB); MASSIVE and the time split
# take the Run 3 values (MASSIVE 1.84 = the largest ratio measured on any dataset; cfpbt = CFPB).
CALIB = {"massive": 1.84, "ledgar": GS.CALIB["ledgar"], "metatool": GS.CALIB["metatool"], TS: GS.CALIB["cfpb"],
         "tweetfin": GS.CALIB["tweetfin"], "cfpb": GS.CALIB["cfpb"]}

# items per arm: the first n analysed items of each dataset's fixed order (arms are nested)
# X1: every usable fresh MASSIVE item, 1,500 LEDGAR in-scope items, and MetaTool's 1,782 non-reserve fresh items plus the
# first 600 of Run 3's reserve (the last 400 reserve items stay unused). Arms take min(n, available).
N_X1 = {"massive": 2000, "ledgar": 1500, "metatool": 2382}
N_X3, N_SI, N_TS = 400, 600, 2000
N_X2 = {"tweetfin": 600, "cfpb": 400}

# SuperICL (Xu et al. 2023, arXiv:2305.08848): the plug-in model's prediction and confidence, placed with the input. Here:
# ONE sentence appended to the instruction (the place where the G2 shares sentence goes), never in the option descriptions.
SICL_TEMPLATE = "A classifier trained on labelled examples predicts: {label} (confidence {conf:.2f})."


def design() -> dict:
    return json.loads(DESIGN_JSON.read_text(encoding="utf-8")) if DESIGN_JSON.exists() else {}


# ============================================================================================ the pre-registered plan

@dataclass(frozen=True)
class Arm4:
    id: str
    dataset: str
    builder: str            # dense5 | dense100 | sicl5 | sicl100 | x3 | ts_dense | x2
    n: int
    exp: str                # X1 | SI | X3 | TS | X2
    paras: int = PARAS
    desc: str = ""
    extra: tuple = ()


X3_VARIANTS = (("del", 1), ("del", 2), ("del", 3), ("dist", 1), ("dist", 2), ("dist", 3), ("same", 2), ("same", 3))


def make_arms() -> tuple[Arm4, ...]:
    out = []
    for k in KEYS:
        out.append(Arm4(f"R4_{k}_dense5", k, "dense5", N_X1[k], "X1", desc="bare -> dense kNN-20 from 5/class (X1a)"))
        out.append(Arm4(f"R4_{k}_dense100", k, "dense100", N_X1[k], "X1", desc="bare -> dense kNN-20 from 100/class (X1b)"))
        if k in SI_KEYS:
            for pp in (5, 100):
                out.append(Arm4(f"R4_{k}_sicl{pp}", k, f"sicl{pp}", N_SI, "SI", desc=f"bare -> bare + the tuned LR({pp}/class) "
                                "label and confidence in the instruction (SuperICL)", extra=(pp,)))
        for v, kk in X3_VARIANTS:
            out.append(Arm4(f"R4_{k}_x3_{v}{kk}", k, "x3", N_X3, "X3", desc=f"clean TF-IDF kNN-20 -> {kk} gold-labelled shown "
                            f"examples {'deleted' if v == 'del' else 'relabelled to distinct rivals' if v == 'dist' else 'relabelled to ONE rival'}",
                            extra=(v, kk)))
    out.append(Arm4(f"R4_{TS}_dense", TS, "ts_dense", N_TS, "TS", desc="bare -> dense kNN-20 from the natural time-split pool"))
    for k in X2_KEYS:
        for s in (0,) + X2_SEEDS:
            for pp in (5, 100):
                out.append(Arm4(f"R4_X2_{k}_dense{pp}_s{s}", k, "x2", N_X2[k], "X2",
                                desc=f"bare -> dense kNN-20 from {pp}/class, pool draw {s}" + (" (the Run 2 pool, cached)" if s == 0 else ""),
                                extra=(pp, s)))
    return tuple(out)


ARMS: tuple[Arm4, ...] = make_arms()
ARM = {a.id: a for a in ARMS}


def arm_of(key: str, builder: str, extra: tuple = ()) -> str:
    return next(a.id for a in ARMS if a.dataset == key and a.builder == builder and (not extra or a.extra == extra))


def x3_arm(key: str, v: str, kk: int) -> str:
    return f"R4_{key}_x3_{v}{kk}"


@dataclass(frozen=True)
class Test4:
    id: str
    exp: str
    kind: str               # noninf | sup | harm
    datasets: tuple
    margin: float = 0.0
    desc: str = ""


TESTS: tuple[Test4, ...] = (
    Test4("X1a", "X1", "noninf", KEYS, NI, "at 5 labels per class, bare x tuned LR(5) (one bare call, no example text) is "
          "non-inferior (-1.5) to the dense kNN-20 prompt from the same 5/class, pooled over MASSIVE, LEDGAR, MetaTool"),
    Test4("X1b", "X1", "noninf", KEYS, NI, "at 100 labels per class, bare x vote x tuned LR(100) (the G5 product) is "
          "non-inferior (-1.5) to the dense kNN-20 prompt, pooled over MASSIVE, LEDGAR, MetaTool"),
    Test4("X3a", "X3", "sup", KEYS, 0.0, "deleting k gold-labelled shown examples costs LESS than relabelling them to "
          "distinct rivals (mean over k = 1, 2, 3 of acc(delete k) - acc(relabel k) > 0), pooled"),
    Test4("X3b", "X3", "harm", KEYS, 0.0, "relabelling k gold examples to ONE rival costs MORE than to distinct rivals "
          "(mean over k = 2, 3 of acc(same k) - acc(distinct k) < 0), pooled"),
    Test4("X3c", "X3", "sup", KEYS, 0.0, "deletion still shows a jump at k = 3: the k = 2 -> 3 deletion loss exceeds the "
          "1 -> 2 deletion loss ((D2 - D3) - (D1 - D2) > 0), pooled"),
)
FAMILY = tuple(t.id for t in TESTS)


# ============================================================================================ local models (CPU, no API)

def _prior_correct(pr: np.ndarray, opts: list[str], labels: list[str], prior: dict | None) -> np.ndarray:
    if prior is None:
        return pr
    cnt = Counter(labels)
    share = np.array([cnt.get(o, 0) / max(len(labels), 1) for o in opts])
    w = np.array([prior.get(o, 0.0) for o in opts]) / np.maximum(share, 1e-9)
    q = pr * w[None, :]
    return q / np.maximum(q.sum(1, keepdims=True), 1e-300)


def lr_fit(labels, mat, Xq, opts, prior) -> tuple[np.ndarray, dict]:
    """stages/run3.tuned_lr on an explicit pool: analysis_r9_baselines.lr_fit_predict (C by stratified CV log loss,
    temperature on out-of-fold logits), 4 BLAS threads, then prior-corrected. Classes absent from the pool get p = 0."""
    from threadpoolctl import threadpool_limits
    from .gate2 import _r9
    R9 = _r9()
    present = [o for o in opts if o in set(labels)]
    oi = {o: i for i, o in enumerate(present)}
    y = np.array([oi[l] for l in labels])
    with threadpool_limits(LR_THREADS):
        pr, info = R9.lr_fit_predict(np.asarray(mat, np.float32), y, np.asarray(Xq, np.float32), len(present))
    full = np.zeros((pr.shape[0], len(opts)))
    for j, o in enumerate(opts):
        if o in oi:
            full[:, j] = pr[:, oi[o]]
    return _prior_correct(full, list(opts), list(labels), prior), {**info, "pool": len(labels), "classes": len(present)}


def centroid_fit(labels, mat, Xq, opts, prior) -> tuple[np.ndarray, dict]:
    """stages/run3.centroid (round 12) on an explicit pool."""
    oi = {o: i for i, o in enumerate(opts)}
    y = np.array([oi[l] for l in labels])
    X = np.asarray(mat, np.float64)
    K = len(opts)
    S = np.zeros((K, X.shape[1]))
    np.add.at(S, y, X)
    cnt = np.bincount(y, minlength=K).astype(float)
    loo = np.zeros((len(y), K))
    for c in range(K):
        cen = S[c][None, :] - np.where((y == c)[:, None], X, 0.0)
        nrm = np.linalg.norm(cen, axis=1, keepdims=True)
        loo[:, c] = (X * (cen / np.maximum(nrm, 1e-12))).sum(1)
    taus = np.geomspace(0.005, 1.0, 120)

    def nll(tau):
        z = loo / tau
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    tau = float(taus[np.argmin([nll(t) for t in taus])])
    cen = S / np.maximum(cnt[:, None], 1)
    cen = cen / np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-12)
    z = (np.asarray(Xq, np.float64) @ cen.T) / tau
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p = p / p.sum(1, keepdims=True)
    return _prior_correct(p, list(opts), list(labels), prior), {"tau": tau, "loo_acc": float((loo.argmax(1) == y).mean())}


def vote_fit(labels, mat, Xq, opts, prior) -> np.ndarray:
    """The frozen Gate vote (stages/gate.vote_probs: dense top-10, similarity-weighted, eps 1e-3, prior / pool share)."""
    cnt = Counter(labels)
    share = {o: cnt.get(o, 0) / max(len(labels), 1) for o in opts}
    sims = np.asarray(Xq, np.float64) @ np.asarray(mat, np.float64).T
    return np.array([[GS.vote_probs(s, list(labels), list(opts), prior=prior, pool_share=share)[o] for o in opts] for s in sims])


def class_prior4(bd, key: str) -> dict | None:
    from ..datasets import prod
    from .run3 import class_prior3
    if key in KEYS:
        return class_prior3(key)
    if key in X2_KEYS:
        return prod.REST_PRIORS.get(key)
    if key == TS:
        return dict(bd.sets[TS].info.get("pool", {}).get("pool_window_shares") or {}) or None
    raise KeyError(key)


# ============================================================================================ request builders

def sicl_sentence(label: str, conf: float) -> str:
    return SICL_TEMPLATE.format(label=label, conf=conf)


def sicl_arm(ns, plug: dict):
    """bare -> bare + SICL sentence (plug[item id] = (label, confidence) of the prior-corrected tuned LR)."""
    from .r8_retrieval import with_sentence

    def make(ctx, item, para):
        b = ns.base(item, para)
        lab, conf = plug[item.id]
        return single(b), single(replace(b, instructions=with_sentence(b.instructions, sicl_sentence(lab, conf))))
    return make


def x3_plan(ns, item, opts) -> dict:
    """The X3 display and manipulation plan of one item. Display = the H2 / Gate T4 clean TF-IDF kNN-20
    (r8_mechanism.shown_indices, P = 100, m = 20, <= 3 per label). G = shown ranks whose label is the gold class (g <= 3),
    in a seeded random order ('run4x3/<ns>/<item id>'). Rivals r1, r2, r3 = 3 DISTINCT options other than the gold class,
    seeded ('run4rival/<ns>/<item id>'). For k = 1..3 the same first min(k, g) ranks of the order are manipulated:
      del  k : removed from the display (no relabel);
      dist k : the j-th manipulated rank relabelled to r_j (distinct rivals);
      same k : every manipulated rank relabelled to r1 (one rival).  same 1 == dist 1 (identical request).
    Under SEALED labels (--dry) G is every shown rank and the rivals are drawn from all options (cost proxy)."""
    from . import r8_mechanism as RM
    pool = ns.pool(RM.P100)
    shown = RM.shown_indices(ns, item, pool, RM.M)
    true = [pool[0][i] for i in shown]
    sealed = item.gold == G.SEALED
    gr = list(range(len(shown))) if sealed else [r for r in range(len(shown)) if true[r] == item.gold]
    perm = list(gr)
    random.Random(f"run4x3/{ns.name}/{item.id}").shuffle(perm)
    cands = sorted(o for o in opts if o != item.gold)
    rivals = random.Random(f"run4rival/{ns.name}/{item.id}").sample(cands, 3)
    return {"pool": pool, "shown": shown, "true": true, "order": perm, "rivals": rivals,
            "gold_shown": None if sealed else len(gr), "S": len(shown)}


def x3_arm_make(ns, v: str, kk: int, meta: dict):
    from . import r8_mechanism as RM
    from .prodtransfer import _crit
    memo: dict = {}

    def make(ctx, item, para):
        b = ns.base(item, para)
        if item.id not in memo:
            memo[item.id] = x3_plan(ns, item, list(ns.opts))
        pl = memo[item.id]
        pool, shown, true = pl["pool"], pl["shown"], pl["true"]
        ranks = pl["order"][: min(kk, len(pl["order"]))]
        ctl = single(replace(b, criteria=_crit(b, RM.examples_dict(pool[1], shown, true))))
        if v == "del":
            keep = [r for r in range(len(shown)) if r not in set(ranks)]
            ex = RM.examples_dict(pool[1], [shown[r] for r in keep], [true[r] for r in keep])
        else:
            new = list(true)
            for j, r in enumerate(ranks):
                new[r] = pl["rivals"][j] if v == "dist" else pl["rivals"][0]
            ex = RM.examples_dict(pool[1], shown, new)
        meta[item.id] = {"S": pl["S"], "gold_shown": pl["gold_shown"], "k": kk, "k_eff": len(ranks), "ranks": sorted(ranks),
                         "rivals": pl["rivals"][: len(ranks)] if v == "dist" else [pl["rivals"][0]] * len(ranks) if v == "same" else [],
                         "r1_already_shown": pl["rivals"][0] in set(true)}
        return ctl, single(replace(b, criteria=_crit(b, ex)))
    return make


def pool_examples(nd, item, pool, m: int = M) -> dict[str, list[str]]:
    """r8_retrieval.retrieved_examples on an explicit (labels, texts, mat) pool (same ranking, same <= 3 per label)."""
    from .r8_retrieval import _group
    labels, texts, mat = pool
    sims = nd.query_sims(mat, item.request.state)
    return _group(nd, labels, texts, np.argsort(-sims)[:m])


def pool_arm(nd, pool):
    from .r8_retrieval import examples_arm
    return examples_arm(nd, lambda it, nd=nd, pl=pool: pool_examples(nd, it, pl))


# ============================================================================================ assembly

@dataclass
class Bundle:
    sets: dict = field(default_factory=dict)        # key -> Run4Set (items with .gold, .meta['cluster'])
    gs: dict = field(default_factory=dict)          # X2 key -> Gate2Set.gs (for the Gate prior)
    ns: dict = field(default_factory=dict)          # key -> TF-IDF NS
    nsd: dict = field(default_factory=dict)         # key -> dense NS
    techs: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    scan: dict = field(default_factory=dict)
    local: dict = field(default_factory=dict)
    pools: dict = field(default_factory=dict)       # (X2 key, seed) -> {P: (labels, texts, mat)}
    pop_info: dict = field(default_factory=dict)
    fresh_all: dict = field(default_factory=dict)
    reserved: dict = field(default_factory=dict)


def frozen_items() -> dict:
    if not ITEMS_JSON.exists():
        raise SystemExit(f"{ITEMS_JSON.relative_to(ROOT).as_posix()} is missing: run --dry --write-items before freezing")
    return json.loads(ITEMS_JSON.read_text(encoding="utf-8"))


def pseudo_gold(items: list, opts: list[str]) -> list:
    return [Item(it.id, it.request, random.Random(f"run4mock/{it.id}").choice(list(opts)), it.license, it.attribution, it.meta)
            for it in items]


def n_use(key: str) -> int:
    return max(a.n for a in ARMS if a.dataset == key)


def x2_pools(bd: Bundle, key: str, log=print) -> None:
    """Seed 0 = the Run 2 pool (nd.pool(P)); seed s >= 1: 100 rows per class sampled WITHOUT replacement from the class's
    population (datasets/run4.population), seeded 'run4pool/<ns>/<s>/<class>', in sample order; the P = 5 pool of a draw is
    the first 5 rows of its 100 (nested, as the Run 2 pools)."""
    nd = bd.nsd[key]
    texts_items = [str(it.request.state) for it in bd.sets[key].items]
    pop, info = D4.population(key, texts_items)
    bd.pop_info[key] = info
    allt = [t for o in nd.opts for t in pop[o]]
    nd.embed(allt)                                   # one batch (cached on disk by text hash)
    for s in (0,) + X2_SEEDS:
        if s == 0:
            bd.pools[(key, 0)] = {pp: nd.pool(pp) for pp in (P_LOW, P)}
            continue
        picks = {o: random.Random(f"run4pool/{nd.name}/{s}/{o}").sample(range(len(pop[o])), min(P, len(pop[o]))) for o in nd.opts}
        out = {}
        for pp in (P_LOW, P):
            labels, texts = [], []
            for o in nd.opts:
                for j in picks[o][:pp]:
                    labels.append(o)
                    texts.append(pop[o][j])
            out[pp] = (labels, texts, nd.encode(texts))
        bd.pools[(key, s)] = out
        orig = set(bd.pools[(key, 0)][P][1])
        log(f"[{key}] pool draw {s}: {len(out[P][0])} rows at P=100 ({np.mean([t in orig for t in out[P][1]]):.1%} also in the Run 2 pool), "
            f"{len(out[P_LOW][0])} at P=5")


def assemble(mode: str, n_items: int | None = None, log=print) -> Bundle:
    """mode: 'dry' (sealed; fresh lists recomputed from the cache), 'live' / 'analyze' (unsealed; frozen lists), 'mock'
    (sealed; frozen lists; pseudo labels)."""
    from ..datasets import run3 as D3
    from .r8_retrieval import default_embedder, make_ns
    bd = Bundle()
    frozen = frozen_items() if mode in ("live", "analyze", "mock") else None
    unseal = mode in ("live", "analyze")
    if mode in ("dry", "live", "analyze"):
        bd.scan = D4.sent_scan(data_dir() / "cache.sqlite")
        log(f"never-sent scan: {bd.scan['n_obs_rows']:,} observation rows ({bd.scan['n_id_rows']:,} with an item id); ledger "
            f"${bd.scan['ledger_usd']:.3f}; Run 4's own tags ignored: {sum(len(v) for v in bd.scan['own'].values())}")
    emb = default_embedder()

    def check(k, ids_now, fz):
        if ids_now != fz["fresh_ids"]:
            msg = f"{k}: the fresh items recomputed from the cache differ from the frozen list ({len(ids_now)} vs {len(fz['fresh_ids'])})"
            if mode == "live":
                raise SystemExit("REFUSED: " + msg + ": a fresh item was sent after the freeze")
            log("WARNING " + msg + " (frozen list used)")

    for k in KEYS + (TS,):
        if k == TS:
            if mode == "dry":
                st = D4.build_cfpbt(scan=bd.scan)
            else:
                fz = frozen["datasets"][k]
                if mode in ("live", "analyze"):
                    D4.cfpbt_stream(True, D4.cfpb_dev_opts())   # ONE pass (manifests verified); the sealed view blanks test labels
                    sealed, _ = D4.build_cfpbt_candidates(unseal=False)
                    same_sealed = G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in sealed.items) == fz.get("sealed_candidates_digest")
                    if not (same_sealed and G.digest(sorted(D4.cfpbt_sent_ids(bd.scan))) == fz.get("sent_gate_ids_digest")):
                        ids_now, _inf = D4.select_fresh_cfpbt(sealed, bd.scan)
                        check(k, ids_now, fz)
                st = D4.build_cfpbt(frozen_ids=fz["fresh_ids"], unseal=unseal, manifest_ok=unseal)
                st.info.update({kk: v for kk, v in fz.items() if kk != "fresh_ids"})
        else:
            sealed = D3.build_gate_key(k, unseal=False)
            if mode == "dry":
                st = D4.build_fresh(k, scan=bd.scan, sealed=sealed)
                bd.reserved[k] = list(st.reserved_ids)
            else:
                fz = frozen["datasets"][k]
                if mode in ("live", "analyze"):
                    same_sealed = G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in sealed.items) == fz.get("sealed_candidates_digest")
                    if same_sealed and D4.log_unchanged(k, bd.scan, fz):
                        log(f"[{k}] observation log unchanged for this dataset since the freeze")
                    else:
                        ids_now, _res, _inf = D4.select_fresh(k, sealed, bd.scan)
                        check(k, ids_now, fz)
                st = D4.build_fresh(k, frozen_ids=fz["fresh_ids"], unseal=unseal, manifest_ok=unseal, sealed=sealed)
                st.info.update({kk: v for kk, v in fz.items() if kk not in ("fresh_ids", "reserved_ids")})
        if mode == "mock":
            st.items = pseudo_gold(st.items, st.dev["opts"])
        st.info["fresh_analysable"] = len(st.items)
        bd.fresh_all[k] = [it.id for it in st.items]
        st.items = st.items[: (n_items or n_use(k))]
        bd.sets[k] = st
        i = st.info
        log(f"[{k}] ({D4.KIND[k]}, {len(st.dev['opts'])} options) candidates {i.get('candidates_gate_rules', '?')}, sent (R1) "
            f"{i.get('sent_r1', '?')}, sent twins removed (R2) {i.get('removed_r2_sent_twins', '?')}, fresh {i.get('fresh_sealed')}"
            + (f", outside the option set {i['label_filtered']}" if i.get("label_filtered") else "")
            + (f", Run 3 reserve: {i.get('run3_reserve_used_by_run4')} usable, {i.get('kept_unused')} kept unused" if k == "metatool" and mode == "dry" else "")
            + f" -> {len(st.items)} items" + (" [labels SEALED]" if mode == "dry" else " [PSEUDO labels]" if mode == "mock" else ""))
        dev = st.dev
        if k in KEYS:
            nt = make_ns(dev, "tfidf")
            nt.items = list(st.items)
            bd.ns[k] = nt
        emb.embed([t for o in dev["opts"] for t in dev["pool"][o]] + [str(it.request.state) for it in st.items])
        nd = make_ns(dev, "dense", emb)
        nd.items = list(st.items)
        bd.nsd[k] = nd
    for k in X2_KEYS:
        g2 = D4.build_x2(k, unseal=unseal, manifest_ok=unseal)
        items = g2.items
        if mode == "mock":
            items = pseudo_gold(items, g2.gate.dev["opts"])
        items = items[: (n_items or N_X2[k])]
        st = D4.Run4Set(k, g2.gate.dev, items, dict(g2.info), sealed=not unseal)
        bd.sets[k] = st
        bd.gs[k] = replace(g2.gs, items=list(items))
        emb.embed([t for o in st.dev["opts"] for t in st.dev["pool"][o]] + [str(it.request.state) for it in items])
        nd = GS.gate_ns(bd.gs[k], "dense", emb)
        bd.nsd[k] = nd
        log(f"[{k}] Run 2 items (X2, already unsealed by Gate 2): {len(items)} used of {len(g2.items)}"
            + (" [labels SEALED]" if mode == "dry" else " [PSEUDO labels]" if mode == "mock" else ""))
        x2_pools(bd, k, log)
    # SuperICL needs the plug-in predictions before its requests can be built (label-free: pool-trained models)
    for k in SI_KEYS:
        local_models(bd, k)
    for a in ARMS:
        if a.dataset in bd.sets:
            bd.techs[a.id] = build_arm(bd, a)
    return bd


def build_arm(bd: Bundle, a: Arm4) -> Technique:
    from . import r8_retrieval as RR
    b, k = a.builder, a.dataset
    nd = bd.nsd[k]
    if b == "dense5":
        make = RR.examples_arm(nd, lambda it, nd=nd: RR.retrieved_examples(nd, it, P_LOW, M))      # dev gk20_dense_P5 / G2 dense5
    elif b == "dense100":
        make = RR.examples_arm(nd, lambda it, nd=nd: RR.retrieved_examples(nd, it, P, M))          # Gate gk_dense
    elif b in ("sicl5", "sicl100"):
        L = bd.local[k]
        pr = L["lr5"] if b == "sicl5" else L["lr100"]
        plug = {i: (L["opts"][int(np.argmax(pr[j]))], float(np.max(pr[j]))) for i, j in L["idx"].items()}
        bd.meta.setdefault(a.id, {})["plug"] = plug
        make = sicl_arm(nd, plug)
    elif b == "x3":
        make = x3_arm_make(bd.ns[k], a.extra[0], a.extra[1], bd.meta.setdefault(a.id, {}).setdefault("x3", {}))
    elif b == "ts_dense":
        make = RR.examples_arm(nd, lambda it, nd=nd: RR.retrieved_examples(nd, it, 10 ** 9, M))    # the whole natural pool
    elif b == "x2":
        pp, s = a.extra
        if s == 0:
            make = RR.examples_arm(nd, lambda it, nd=nd, pp=pp: RR.retrieved_examples(nd, it, pp, M))   # == G2 dense5 / dense100
        else:
            make = pool_arm(nd, bd.pools[(k, s)][pp])
    else:
        raise ValueError(f"unknown builder {b!r}")
    return Technique(a.id, k, make, a.desc, paras=a.paras, n=a.n)


def local_models(bd: Bundle, key: str) -> dict:
    """Per item (dataset order): prior-corrected tuned LR at P = 5 and 100, nearest centroid at P = 5 and the frozen vote at
    P = 100 (fresh sets, X2 seed 0 equivalents); for X2 one set per pool draw; for the time split the natural pool."""
    if key in bd.local:
        return bd.local[key]
    nd = bd.nsd[key]
    items = bd.sets[key].items
    opts = list(nd.opts)
    Xq = nd.embed([str(it.request.state) for it in items])
    prior = class_prior4(bd, key)
    out = {"opts": opts, "idx": {it.id: j for j, it in enumerate(items)}, "info": {}}
    if key == TS:
        lab, _t, mat = nd.pool(10 ** 9)
        out["lr"], out["info"]["lr"] = lr_fit(lab, mat, Xq, opts, prior)
        out["vote"] = vote_fit(lab, mat, Xq, opts, prior)
        out["info"]["pool_counts"] = dict(Counter(lab))
    else:
        pools = {0: {pp: nd.pool(pp) for pp in (P_LOW, P)}} if key in KEYS else {s: bd.pools[(key, s)] for s in (0,) + X2_SEEDS}
        for s, pl in pools.items():
            sfx = "" if s == 0 else f"_s{s}"
            lab5, _t5, m5 = pl[P_LOW]
            lab100, _t100, m100 = pl[P]
            out["lr5" + sfx], out["info"]["lr5" + sfx] = lr_fit(lab5, m5, Xq, opts, prior)
            out["lr100" + sfx], out["info"]["lr100" + sfx] = lr_fit(lab100, m100, Xq, opts, prior)
            out["cen5" + sfx], out["info"]["cen5" + sfx] = centroid_fit(lab5, m5, Xq, opts, prior)
            out["vote100" + sfx] = vote_fit(lab100, m100, Xq, opts, prior)
    bd.local[key] = out
    return out


def write_items_json(bd: Bundle) -> Path:
    import datetime as _dt
    data = {"schema": 1, "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "note": "Run 4 fresh items (label-free): Run 3's candidate sets minus every item id now in the cache's observation "
                    "log (only Run 4's own 'R4_' tags ignored; Run 3's tags COUNT) minus exact / TF-IDF cos >= 0.9 twins of every "
                    "text that may have been sent (datasets/run4.py); MetaTool: the first 600 of Run 3's 1,000 reserve ids follow the "
                    "non-reserve items, the last 400 ('reserved_ids') stay unused; cfpbt: the CFPB time split (2025 pool, 2026 "
                    "test). Written by stages/run4.py --dry --write-items before freezing.",
            "gate_seed": G.SEED, "cos": G.COS, "own_tech_prefix": D4.OWN_TECH_PREFIX,
            "sent_scan": {"n_obs_rows": bd.scan["n_obs_rows"], "n_id_rows": bd.scan["n_id_rows"],
                          "ledger_usd_at_scan": round(bd.scan["ledger_usd"], 6),
                          "logged_ids_by_prefix": {p: len(v) for p, v in sorted(bd.scan["by_prefix"].items())
                                                   if p.split("-")[0] in ("massive", "massive_en", "ledgar", "metatool", "metatool_c", "cfpb", "cfpbt")}},
            "datasets": {k: {**{kk: v for kk, v in bd.sets[k].info.items() if kk not in ("sealed", "items", "groups")},
                             "fresh_ids": list(bd.fresh_all[k]), "reserved_ids": list(bd.reserved.get(k, []))}
                         for k in KEYS + (TS,)},
            "x2": {k: {"gate2_ids_used": [it.id for it in bd.sets[k].items], "population": bd.pop_info.get(k)} for k in X2_KEYS}}
    POST.mkdir(parents=True, exist_ok=True)
    ITEMS_JSON.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    return ITEMS_JSON


# ============================================================================================ cost estimate

def estimate(bd: Bundle, cache) -> dict:
    rows, seen = [], set()
    spec = models()[ALIAS]
    for aid, t in bd.techs.items():
        a = ARM[aid]
        tasks, _ = build_tasks(t, {}, bd.sets[a.dataset].items)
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
        f = CALIB[a.dataset]
        rows.append({"arm": aid, "exp": a.exp, "dataset": a.dataset, "builder": a.builder, "n_items": min(t.n, len(bd.sets[a.dataset].items)),
                     "requests": len(tasks), "unique": len(uniq), "shared_with_earlier": shared, "cached": hit, "new": new,
                     "est_tokens": tok, "est_usd_formula": usd, "calib": f, "est_usd": usd * f})
    return {"arms": rows, "total_usd": sum(r["est_usd"] for r in rows), "total_new": sum(r["new"] for r in rows),
            "total_cached": sum(r["cached"] for r in rows)}


def print_estimate(est: dict, log=print) -> None:
    log(f"{'arm':<30}{'items':>6}{'req':>7}{'shared':>7}{'cached':>7}{'new':>7}{'formula tok':>12}{'calib':>6}{'est $':>8}")
    for r in est["arms"]:
        log(f"{r['arm']:<30}{r['n_items']:>6}{r['requests']:>7}{r['shared_with_earlier']:>7}{r['cached']:>7}{r['new']:>7}"
            f"{r['est_tokens']:>12,}{r['calib']:>6.2f}{r['est_usd']:>8.4f}")
    by = defaultdict(lambda: [0, 0, 0, 0, 0.0])
    for r in est["arms"]:
        v = by[(r["exp"], r["dataset"])]
        v[0] += r["requests"]; v[1] += r["shared_with_earlier"]; v[2] += r["cached"]; v[3] += r["new"]; v[4] += r["est_usd"]
    log(f"{'experiment / dataset':<26}{'requests':>10}{'shared':>8}{'cached':>8}{'new':>8}{'est $':>8}")
    for (e, d), v in sorted(by.items()):
        log(f"{e + ' / ' + d:<26}{v[0]:>10,}{v[1]:>8,}{v[2]:>8,}{v[3]:>8,}{v[4]:>8.3f}")
    byx = defaultdict(float)
    for r in est["arms"]:
        byx[r["exp"]] += r["est_usd"]
    log("by experiment: " + ", ".join(f"{e} ${v:.3f}" for e, v in sorted(byx.items())))
    log(f"TOTAL: {est['total_new']:,} new requests ({est['total_cached']:,} already cached); calibrated ${est['total_usd']:.3f} "
        "(no API call, cache read-only)")


# ============================================================================================ power (normal approximation)

# Planning values (preregistration_run4.md, Appendix D), accuracy POINTS. X1: the same contrasts on the Run 3 items of the same
# datasets (python -m jev_prompt_lab.stages.run4 --plan). X3: Run 3's H2 items (relabel steps) with the assumptions stated in
# Appendix D. G_EFF = 1 / sum of squared class shares (Run 3 items).
G_EFF = {"massive": 28.9, "ledgar": 18.5, "metatool": 14.3}
FEAS = {"massive": 0.77, "ledgar": 0.94, "metatool": 0.89}          # Run 3: share of items with 3 gold examples shown
SCOPE = {"massive": 1.0, "ledgar": 0.525, "metatool": 1.0}
PLAN = {
    "X1a": {"effect": {"massive": 0.92, "ledgar": -0.75, "metatool": 0.08}, "sd": {"massive": 25.7, "ledgar": 15.7, "metatool": 26.2},
            "tau": {"massive": 3.6, "ledgar": 0.0, "metatool": 3.4}, "n": N_X1, "feas": False, "dist": lambda e: 100 * NI + e},
    "X1b": {"effect": {"massive": 0.08, "ledgar": 0.20, "metatool": 1.17}, "sd": {"massive": 23.4, "ledgar": 16.7, "metatool": 28.4},
            "tau": {"massive": 1.8, "ledgar": 0.0, "metatool": 2.0}, "n": N_X1, "feas": False, "dist": lambda e: 100 * NI + e},
    "X3a": {"effect": {"massive": 5.9, "ledgar": 2.65, "metatool": 7.7}, "sd": {"massive": 23.5, "ledgar": 20.9, "metatool": 27.5},
            "tau": {"massive": 5.4, "ledgar": 8.3, "metatool": 2.5}, "n": N_X3, "feas": True, "dist": lambda e: e},
    "X3b": {"effect": {"massive": -3.9, "ledgar": -1.6, "metatool": -7.4}, "sd": {"massive": 30.0, "ledgar": 30.0, "metatool": 30.0},
            "tau": {"massive": 5.0, "ledgar": 5.0, "metatool": 5.0}, "n": N_X3, "feas": True, "dist": lambda e: -e},
    "X3c": {"effect": {"massive": 18.7, "ledgar": 5.3, "metatool": 11.3}, "sd": {"massive": 60.2, "ledgar": 45.9, "metatool": 72.4},
            "tau": {"massive": 22.4, "ledgar": 10.9, "metatool": 7.8}, "n": N_X3, "feas": True, "dist": lambda e: e},
    "X1a_cent (secondary)": {"effect": {"massive": 1.00, "ledgar": -0.83, "metatool": 1.08},
                             "sd": {"massive": 26.3, "ledgar": 16.8, "metatool": 27.0}, "tau": {"massive": 4.0, "ledgar": 0.0, "metatool": 10.2},
                             "n": N_X1, "feas": False, "dist": lambda e: 100 * NI + e},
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


def power_table(avail: dict | None = None) -> list[dict]:
    """Normal-approximation power under dataset-stratified class clustering: per-dataset SE = sqrt(sd^2 / n + tau^2 / G_eff),
    pooled SE = sqrt(sum SE_d^2) / D. Power at the Bonferroni level alpha/5 (a lower bound for Holm), at alpha/2 (Holm's
    level for a test ranked 4th of 5) and at alpha (Holm's last step)."""
    m = len(TESTS)
    zs = {"bonf": _z(ALPHA / m), "a2": _z(ALPHA / 2), "holm_last": _z(ALPHA)}
    av = avail or {}
    out = []
    for t, p in PLAN.items():
        se2, ns = 0.0, {}
        for k in KEYS:
            n = min(p["n"][k] if isinstance(p["n"], dict) else p["n"], av.get(k, 10 ** 9) * SCOPE[k])
            n_an = n * (FEAS[k] if p["feas"] else 1.0)
            ns[k] = int(n_an)
            se2 += p["sd"][k] ** 2 / n_an + p["tau"][k] ** 2 / G_EFF[k]
        se = math.sqrt(se2) / len(KEYS)
        e = float(np.mean(list(p["effect"].values())))
        dist = p["dist"](e)
        row = {"test": t, "effect": e, "distance": dist, "se": se, "z": dist / se, "n_analysed": ns,
               "mde80_bonf": (zs["bonf"] + _z(0.2)) * se}
        for nm, z in zs.items():
            row["power_" + nm] = _phi(dist / se - z)
        out.append(row)
    return out


def print_power(log=print, avail: dict | None = None) -> None:
    log(f"{'test':<22}{'effect':>8}{'distance':>9}{'SE':>7}{'z':>6}{'pow a/5':>9}{'a/2':>6}{'a':>6}{'MDE80':>7}  n analysed")
    for r in power_table(avail):
        log(f"{r['test']:<22}{r['effect']:>+8.2f}{r['distance']:>9.2f}{r['se']:>7.2f}{r['z']:>6.2f}{r['power_bonf']:>9.2f}"
            f"{r['power_a2']:>6.2f}{r['power_holm_last']:>6.2f}{r['mde80_bonf']:>7.2f}  {r['n_analysed']}")


# ============================================================================================ analysis: tables and bootstrap

def tables(rows: dict) -> dict:
    from .run3 import tables_from_rows
    return {aid: tables_from_rows(r, ARM[aid].paras) for aid, r in rows.items()}


def p_value(kind: str, d: np.ndarray, margin: float = 0.0) -> float:
    Bn = len(d)
    if kind == "sup":
        return (1 + int((d <= margin).sum())) / (Bn + 1)
    if kind == "noninf":
        return (1 + int((d <= -margin).sum())) / (Bn + 1)
    if kind == "harm":
        return (1 + int((d >= 0).sum())) / (Bn + 1)
    raise ValueError(kind)


def _seed(*parts) -> int:
    return BOOT_SEED + sum(ord(c) * (j + 1) for j, c in enumerate("/".join(map(str, parts)))) % 1000003


def _ci(d: np.ndarray, a: float = 0.05) -> tuple[float, float]:
    return (float(np.quantile(d, a)), float(np.quantile(d, 1 - a))) if len(d) else (float("nan"), float("nan"))


def clusters_of(bd: Bundle, key: str, ids: list[str], scheme: str) -> list[str]:
    items = {it.id: it for it in bd.sets[key].items}
    if scheme == "class":
        return [f"{key}:class:{items[i].gold}" for i in ids]
    return [f"{key}:{items[i].meta['cluster']}" for i in ids]


def pooled(bd: Bundle, comps: dict, scheme: str, draws: int, tag: str) -> dict:
    """comps: dataset -> (values, ids). Each dataset bootstrapped within itself; pooled draw = mean of the datasets' draws."""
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


def _argmax_hit(vec: np.ndarray, gi: int) -> float:
    return float(int(np.argmax(vec)) == gi)


def x1_values(bd: Bundle, tabs: dict, key: str, system: str, para: int | None = None, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Per item: mean over paraphrases of [hit(system)] - [hit(kNN-20 prompt)] at the system's label budget.
    systems: p5_lr (bare x LR5), p5_cent (bare x centroid5), p5_bare (bare), p5_lr_alone, p5_cent_alone, p100_ens
    (bare x vote x LR100), p100_blr (bare x LR100), p100_lr_alone, p100_bare. seed > 0: X2 pool draw (tweetfin / cfpb)."""
    L = local_models(bd, key)
    sfx = "" if seed == 0 else f"_s{seed}"
    oi = {o: j for j, o in enumerate(L["opts"])}
    budget = 5 if system.startswith("p5") else 100
    if key in X2_KEYS:
        aid = f"R4_X2_{key}_dense{budget}_s{seed}"
    else:
        aid = arm_of(key, "dense5" if budget == 5 else "dense100")
    tab = tabs.get(aid, {})
    ids = [it.id for it in bd.sets[key].items if it.id in tab]
    ps = range(PARAS) if para is None else [para]
    vals = []
    for i in ids:
        r, j = tab[i], L["idx"][i]
        gi = oi[r["gold"]]
        v = []
        for p in ps:
            pc = np.array([r["pc"][p].get(o, 0.0) for o in L["opts"]])
            if system == "p5_lr":
                s = (pc + EPS) * (L["lr5" + sfx][j] + EPS)
            elif system == "p5_cent":
                s = (pc + EPS) * (L["cen5" + sfx][j] + EPS)
            elif system in ("p5_bare", "p100_bare"):
                s = pc
            elif system == "p5_lr_alone":
                s = L["lr5" + sfx][j]
            elif system == "p5_cent_alone":
                s = L["cen5" + sfx][j]
            elif system == "p100_ens":
                s = (pc + EPS) * (L["vote100" + sfx][j] + EPS) * (L["lr100" + sfx][j] + EPS)
            elif system == "p100_blr":
                s = (pc + EPS) * (L["lr100" + sfx][j] + EPS)
            elif system == "p100_lr_alone":
                s = L["lr100" + sfx][j]
            elif system == "tempered5":
                w = design()["tempered"]["p5"]
                s = w[0] * np.log(pc + EPS) + w[1] * np.log(L["lr5"][j] + EPS)
            elif system == "tempered100":
                w = design()["tempered"]["p100"]
                s = w[0] * np.log(pc + EPS) + w[1] * np.log(L["vote100"][j] + EPS) + w[2] * np.log(L["lr100"][j] + EPS)
            else:
                raise ValueError(system)
            v.append(_argmax_hit(s, gi) - r["ht"][p])
        vals.append(float(np.mean(v)))
    return np.array(vals), ids


X3_SET = ("a0", "D1", "D2", "D3", "R1", "R2", "R3", "S2", "S3")


def x3_table(bd: Bundle, tabs: dict, key: str, para: int | None = None, feasible_only: bool = True) -> tuple[np.ndarray, list[str]]:
    """[items x 9] accuracies (a0, D1..D3, R1..R3, S2, S3), paraphrase-averaged (or one paraphrase); feasible = 3 gold shown."""
    arms = {("del", k): x3_arm(key, "del", k) for k in (1, 2, 3)} | {("dist", k): x3_arm(key, "dist", k) for k in (1, 2, 3)} | \
           {("same", k): x3_arm(key, "same", k) for k in (2, 3)}
    meta = bd.meta.get(x3_arm(key, "del", 3), {}).get("x3", {})
    sel = (lambda v: float(np.mean(v))) if para is None else (lambda v: float(v[para]))
    rows, ids = [], []
    for it in bd.sets[key].items:
        i = it.id
        if not all(i in tabs.get(a, {}) for a in arms.values()):
            continue
        if feasible_only and meta.get(i, {}).get("gold_shown") != 3:
            continue
        t = {kk: tabs[a][i] for kk, a in arms.items()}
        rows.append([sel(t[("del", 1)]["hc"]), sel(t[("del", 1)]["ht"]), sel(t[("del", 2)]["ht"]), sel(t[("del", 3)]["ht"]),
                     sel(t[("dist", 1)]["ht"]), sel(t[("dist", 2)]["ht"]), sel(t[("dist", 3)]["ht"]),
                     sel(t[("same", 2)]["ht"]), sel(t[("same", 3)]["ht"])])
        ids.append(i)
    return (np.asarray(rows, float) if rows else np.zeros((0, 9))), ids


X3_W = {
    "X3a": {"D1": 1 / 3, "D2": 1 / 3, "D3": 1 / 3, "R1": -1 / 3, "R2": -1 / 3, "R3": -1 / 3},
    "X3b": {"S2": 0.5, "S3": 0.5, "R2": -0.5, "R3": -0.5},
    "X3c": {"D1": -1.0, "D2": 2.0, "D3": -1.0},
    # secondary components
    "del-rel k1": {"D1": 1, "R1": -1}, "del-rel k2": {"D2": 1, "R2": -1}, "del-rel k3": {"D3": 1, "R3": -1},
    "same-dist k2": {"S2": 1, "R2": -1}, "same-dist k3": {"S3": 1, "R3": -1},
    "del step 0->1": {"D1": 1, "a0": -1}, "del step 1->2": {"D2": 1, "D1": -1}, "del step 2->3": {"D3": 1, "D2": -1},
    "dist step 0->1": {"R1": 1, "a0": -1}, "dist step 1->2": {"R2": 1, "R1": -1}, "dist step 2->3": {"R3": 1, "R2": -1},
    "same step 1->2": {"S2": 1, "R1": -1}, "same step 2->3": {"S3": 1, "S2": -1},
    "dist curvature (R2-R3)-(R1-R2)": {"R1": -1, "R2": 2, "R3": -1},
    "jump difference: dist minus del curvature": {"R1": -1, "R2": 2, "R3": -1, "D1": 1, "D2": -2, "D3": 1},
    "del 3 - clean": {"D3": 1, "a0": -1}, "dist 3 - clean": {"R3": 1, "a0": -1}, "same 3 - clean": {"S3": 1, "a0": -1},
}


def x3_values(bd, tabs, key, contrast, para=None) -> tuple[np.ndarray, list[str]]:
    A, ids = x3_table(bd, tabs, key, para)
    w = np.array([X3_W[contrast].get(c, 0.0) for c in X3_SET])
    return (A @ w if len(A) else np.zeros(0)), ids


def values_for(bd, tabs, test: str, key: str, para=None):
    if test == "X1a":
        return x1_values(bd, tabs, key, "p5_lr", para)
    if test == "X1b":
        return x1_values(bd, tabs, key, "p100_ens", para)
    return x3_values(bd, tabs, key, test, para)


def _row(t: Test4, res: dict, p: float, scheme: str, analysis: str, comps: dict | None = None) -> dict:
    lo, hi = _ci(res["draws"])
    lob, hib = _ci(res["draws"], ALPHA / len(TESTS))
    return {"test": t.id, "exp": t.exp, "kind": t.kind, "margin": t.margin, "scheme": scheme, "analysis": analysis,
            "estimate": res["estimate"], "ci90_lo": lo, "ci90_hi": hi, "ci_bonf_lo": lob, "ci_bonf_hi": hib, "p_raw": float(p),
            "n_items": res["n"], "n_clusters": res["clusters"], "desc": t.desc,
            "per_dataset": {k: {kk: (list(vv) if kk == "ci90" else vv) for kk, vv in v.items() if kk != "draws"} for k, v in res["per"].items()},
            "components": comps or {}}


def score(bd, tabs, t: Test4, scheme="class", draws=B, analysis="primary", para=None) -> dict:
    res = pooled(bd, {k: values_for(bd, tabs, t.id, k, para) for k in t.datasets}, scheme, draws, f"{t.id}/{para}")
    return _row(t, res, p_value(t.kind, res["draws"], t.margin), scheme, analysis)


def _side_ok(t: Test4, est: float) -> bool:
    return est > -t.margin if t.kind == "noninf" else est > 0 if t.kind == "sup" else est < 0


def primary_table(bd, tabs) -> list[dict]:
    rows = [score(bd, tabs, t) for t in TESTS]
    for t, r in zip(TESTS, rows):
        q = []
        bad = [f"{k} {100 * v['estimate']:+.2f}" for k, v in r["per_dataset"].items() if not _side_ok(t, v["estimate"])]
        if bad:
            q.append("not consistent across datasets: " + "; ".join(bad))
        badp = []
        for p in range(PARAS):
            rp = score(bd, tabs, t, draws=200, analysis="para", para=p)
            if not _side_ok(t, rp["estimate"]):
                badp.append(f"paraphrase {p} {100 * rp['estimate']:+.2f}")
        if badp:
            q.append("not consistent across paraphrases: " + "; ".join(badp))
        # per-k wording qualifiers (X3a: deletion cheaper at EACH k; X3b: one rival worse at k = 2 AND k = 3)
        comps = {}
        if t.id in ("X3a", "X3b"):
            names = ("del-rel k1", "del-rel k2", "del-rel k3") if t.id == "X3a" else ("same-dist k2", "same-dist k3")
            for nm in names:
                rc = pooled(bd, {k: x3_values(bd, tabs, k, nm) for k in KEYS}, "class", 2000, f"{t.id}/{nm}")
                comps[nm] = {"estimate": rc["estimate"], "ci90": list(_ci(rc["draws"])),
                             "per_dataset": {k: v["estimate"] for k, v in rc["per"].items()}}
            badk = [f"{nm} {100 * c['estimate']:+.2f}" for nm, c in comps.items() if not _side_ok(t, c["estimate"])]
            if badk:
                q.append("not at every k: " + "; ".join(badk))
        r["components"] = comps
        r["qualifiers"] = q
    hm = GS.holm({r["test"]: r["p_raw"] for r in rows}, ALPHA)
    for r in rows:
        r.update(hm[r["test"]])
        rej = r["reject"]
        word = {"noninf": "non-inferior", "sup": "confirmed", "harm": "confirmed"}[r["kind"]]
        r["decision"] = (word if rej else ("not shown non-inferior" if r["kind"] == "noninf" else "not confirmed")) + \
            ("".join(f" ({x})" for x in r["qualifiers"]) if rej else "")
    return rows


# ---------------------------------------------------------------------------------------------- secondary

SEC_X1 = (  # (row id, system, kind, margin, description)
    ("X1a_cent", "p5_cent", "noninf", NI, "bare x nearest centroid(5) vs kNN-20(5) (round 12's post hoc product)"),
    ("X1_p5_bare", "p5_bare", "harm", 0.0, "bare vs kNN-20(5): the prompt beats bare (H4 / G4 replication)"),
    ("X1_p5_lr_alone", "p5_lr_alone", "harm", 0.0, "tuned LR(5) alone vs kNN-20(5)"),
    ("X1_p5_cent_alone", "p5_cent_alone", "harm", 0.0, "centroid(5) alone vs kNN-20(5)"),
    ("X1b_blr", "p100_blr", "noninf", NI, "bare x LR(100) vs kNN-20(100)"),
    ("X1_p100_lr_alone", "p100_lr_alone", "harm", 0.0, "tuned LR(100) alone vs kNN-20(100)"),
    ("X1_p100_bare", "p100_bare", "harm", 0.0, "bare vs kNN-20(100)"),
)


def sec_x1_rows(bd, tabs) -> list[dict]:
    out = []
    for rid, sysname, kind, margin, desc in SEC_X1:
        t = Test4(rid, "X1", kind, KEYS, margin, desc)
        for scheme, draws in (("class", B_SEC), ("group", B_SEC)):
            res = pooled(bd, {k: x1_values(bd, tabs, k, sysname) for k in KEYS}, scheme, draws, f"{rid}/sec")
            out.append(_row(t, res, p_value(kind, res["draws"], margin), scheme, "secondary"))
    temp = design().get("tempered") or {}
    for rid, sysname, key in (("X1a_tempered", "tempered5", "p5"), ("X1b_tempered", "tempered100", "p100")):
        if not temp.get(key):
            continue
        t = Test4(rid, "X1", "noninf", KEYS, NI, f"tempered product (exponents {temp[key]} frozen in run4_design.json) "
                  f"minus the kNN-20 prompt at {'5' if key == 'p5' else '100'} per class")
        for scheme in ("class", "group"):
            res = pooled(bd, {k: x1_values(bd, tabs, k, sysname) for k in KEYS}, scheme, B_SEC, f"{rid}/sec")
            out.append(_row(t, res, p_value("noninf", res["draws"], NI), scheme, "secondary (tempered, zero extra calls)"))
    for t in TESTS:     # every family test under near-duplicate clusters and under each paraphrase alone
        out.append(score(bd, tabs, t, "group", B_SEC, "near-dup group clusters"))
        for p in range(PARAS):
            out.append(score(bd, tabs, t, "class", B_SEC, f"paraphrase {p} alone", para=p))
    for nm in X3_W:
        if nm.startswith("X3"):
            continue
        t = Test4(nm, "X3", "harm" if ("step" in nm or "- clean" in nm or nm.startswith("same")) else "sup", KEYS, 0.0, nm)
        res = pooled(bd, {k: x3_values(bd, tabs, k, nm) for k in KEYS}, "class", B_SEC, f"x3sec/{nm}")
        out.append(_row(t, res, p_value(t.kind, res["draws"]), "class", "secondary (X3 component)"))
    return out


def sicl_values(bd, tabs, key, budget: int, ref: str, para=None) -> tuple[np.ndarray, list[str]]:
    """SuperICL hit minus the reference hit: ref = prompt (kNN-20 at the same budget), local (bare x LR5 at 5 / the G5 product at
    100), bare, lr (the plug-in alone)."""
    L = local_models(bd, key)
    oi = {o: j for j, o in enumerate(L["opts"])}
    ts = tabs.get(arm_of(key, f"sicl{budget}"), {})
    tp = tabs.get(arm_of(key, "dense5" if budget == 5 else "dense100"), {})
    ids = [it.id for it in bd.sets[key].items if it.id in ts and it.id in tp]
    ps = range(PARAS) if para is None else [para]
    out = []
    for i in ids:
        rs, rp, j = ts[i], tp[i], L["idx"][i]
        gi = oi[rs["gold"]]
        v = []
        for p in ps:
            if ref == "prompt":
                r_ = rp["ht"][p]
            elif ref == "bare":
                r_ = rs["hc"][p]
            elif ref == "lr":
                r_ = _argmax_hit(L["lr5" if budget == 5 else "lr100"][j], gi)
            else:
                pc = np.array([rs["pc"][p].get(o, 0.0) for o in L["opts"]])
                s = (pc + EPS) * (L["lr5"][j] + EPS) if budget == 5 else (pc + EPS) * (L["vote100"][j] + EPS) * (L["lr100"][j] + EPS)
                r_ = _argmax_hit(s, gi)
            v.append(rs["ht"][p] - r_)
        out.append(float(np.mean(v)))
    return np.array(out), ids


def sicl_rows(bd, tabs) -> list[dict]:
    out = []
    for budget in (5, 100):
        for ref, kind, margin in (("prompt", "noninf", NI), ("local", "noninf", NI), ("bare", "sup", 0.0), ("lr", "sup", 0.0)):
            rid = f"SI_{budget}_vs_{ref}"
            t = Test4(rid, "SI", kind, SI_KEYS, margin, f"SuperICL (LR{budget} label + confidence in the request) minus {ref}")
            for scheme in ("class", "group"):
                res = pooled(bd, {k: sicl_values(bd, tabs, k, budget, ref) for k in SI_KEYS}, scheme, B_SEC, f"{rid}/{scheme}")
                out.append(_row(t, res, p_value(kind, res["draws"], margin), scheme, "secondary (SuperICL)"))
    # how often Jev's SuperICL answer follows the plug-in label, and accuracy when the plug-in is right / wrong
    for k in SI_KEYS:
        L = local_models(bd, k)
        oi = {o: j for j, o in enumerate(L["opts"])}
        for budget in (5, 100):
            ts = tabs.get(arm_of(k, f"sicl{budget}"), {})
            pr = L["lr5" if budget == 5 else "lr100"]
            fol, acc_right, acc_wrong = [], [], []
            for i, r in ts.items():
                j = L["idx"][i]
                plug = int(np.argmax(pr[j]))
                for p in range(PARAS):
                    ans = oi[max(r["pt"][p], key=r["pt"][p].get)]
                    fol.append(ans == plug)
                    (acc_right if plug == oi[r["gold"]] else acc_wrong).append(r["ht"][p])
            out.append({"test": f"SI_{budget}_follow", "exp": "SI", "analysis": "descriptive", "dataset": k, "n_items": len(ts),
                        "share_answer_equals_plugin": float(np.mean(fol)) if fol else float("nan"),
                        "acc_when_plugin_right": float(np.mean(acc_right)) if acc_right else float("nan"),
                        "acc_when_plugin_wrong": float(np.mean(acc_wrong)) if acc_wrong else float("nan"),
                        "plugin_acc": float(np.mean([np.argmax(pr[L['idx'][i]]) == oi[r['gold']] for i, r in ts.items()])) if ts else float("nan")})
    return out


# ---------------------------------------------------------------------------------------------- time split

def _f1_parts(pred: np.ndarray, gold: np.ndarray, K: int, W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted (bootstrap multiplicities W: draws x n) accuracy, macro-F1 and worst-class recall (classes present in gold)."""
    G1 = np.eye(K)[gold]                     # n x K
    P1 = np.eye(K)[pred]
    TP = W @ (G1 * P1)                       # draws x K
    NG = W @ G1
    NP = W @ P1
    acc = TP.sum(1) / np.maximum(W.sum(1), 1e-12)
    rec = TP / np.maximum(NG, 1e-12)
    prec = TP / np.maximum(NP, 1e-12)
    f1 = np.where(TP > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    present = NG > 0
    mf1 = (f1 * present).sum(1) / np.maximum(present.sum(1), 1)
    worst = np.where(present, rec, np.inf).min(1)
    return acc, mf1, worst


def ts_systems(bd, tabs) -> tuple[dict, np.ndarray, list[str], int]:
    """Per system: predictions [paraphrase][item] for bare, kNN-20 prompt, product (bare x vote x LR) and the LR alone."""
    L = local_models(bd, TS)
    oi = {o: j for j, o in enumerate(L["opts"])}
    tab = tabs.get(arm_of(TS, "ts_dense"), {})
    ids = [it.id for it in bd.sets[TS].items if it.id in tab]
    gold = np.array([oi[tab[i]["gold"]] for i in ids], int)
    sysp = {"bare": [], "prompt": [], "product": [], "lr": []}
    for p in range(PARAS):
        b, pr, pd, lr = [], [], [], []
        for i in ids:
            r, j = tab[i], L["idx"][i]
            pc = np.array([r["pc"][p].get(o, 0.0) for o in L["opts"]])
            pt = np.array([r["pt"][p].get(o, 0.0) for o in L["opts"]])
            b.append(int(np.argmax(pc)))
            pr.append(int(np.argmax(pt)))
            pd.append(int(np.argmax((pc + EPS) * (L["vote"][j] + EPS) * (L["lr"][j] + EPS))))
            lr.append(int(np.argmax(L["lr"][j])))
        for nm, v in (("bare", b), ("prompt", pr), ("product", pd), ("lr", lr)):
            sysp[nm].append(np.array(v, int))
    return sysp, gold, ids, len(L["opts"])


def ts_rows(bd, tabs, draws: int = 2000) -> list[dict]:
    if TS not in bd.sets:
        return []
    sysp, gold, ids, K = ts_systems(bd, tabs)
    if not ids:
        return []
    out = []
    for scheme in ("group", "class"):
        cl = clusters_of(bd, TS, ids, scheme)
        uc, inv = np.unique(np.asarray(cl), return_inverse=True)
        rng = np.random.default_rng(_seed("TS", scheme))
        Wc = rng.multinomial(len(uc), [1 / len(uc)] * len(uc), size=draws).astype(float)
        W = Wc[:, inv]
        W0 = np.ones((1, len(ids)))
        met = {}
        for nm, preds in sysp.items():
            pt = [_f1_parts(pp, gold, K, W0) for pp in preds]
            bs = [_f1_parts(pp, gold, K, W) for pp in preds]
            met[nm] = {"point": [float(np.mean([x[m][0] for x in pt])) for m in range(3)],
                       "draws": [np.mean([x[m] for x in bs], axis=0) for m in range(3)]}
        for nm, v in met.items():
            out.append({"test": f"TS_{nm}", "exp": "TS", "analysis": f"time split, system ({scheme} clusters)", "n_items": len(ids),
                        "accuracy": v["point"][0], "macro_f1": v["point"][1], "worst_class_recall": v["point"][2],
                        "accuracy_ci90": list(_ci(v["draws"][0])), "macro_f1_ci90": list(_ci(v["draws"][1])),
                        "worst_class_recall_ci90": list(_ci(v["draws"][2]))})
        for a, b_ in (("prompt", "bare"), ("product", "prompt"), ("lr", "prompt"), ("product", "bare"), ("product", "lr")):
            row = {"test": f"TS_{a}_minus_{b_}", "exp": "TS", "analysis": f"time split, contrast ({scheme} clusters)", "n_items": len(ids)}
            for m, nmm in enumerate(("accuracy", "macro_f1", "worst_class_recall")):
                d = met[a]["draws"][m] - met[b_]["draws"][m]
                row[nmm] = met[a]["point"][m] - met[b_]["point"][m]
                row[nmm + "_ci90"] = list(_ci(d))
                row[nmm + "_p_sup"] = (1 + int((d <= 0).sum())) / (len(d) + 1)
            out.append(row)
    # per-class recall (descriptive) and the pool counts
    L = local_models(bd, TS)
    for nm, preds in sysp.items():
        for c in range(K):
            m = gold == c
            out.append({"test": f"TS_recall_{nm}", "exp": "TS", "analysis": "time split, per-class recall", "class": L["opts"][c],
                        "n_gold": int(m.sum()), "pool_count": L["info"]["pool_counts"].get(L["opts"][c], 0),
                        "recall": float(np.mean([np.mean(pp[m] == c) for pp in preds])) if m.any() else float("nan")})
    return out


# ---------------------------------------------------------------------------------------------- X2 pool redraws

X2_SYSTEMS = (("G5 product - prompt100", "p100_ens"), ("bare - prompt5 (G4, negated)", "p5_bare"),
              ("LR5 - prompt5 (G4, negated)", "p5_lr_alone"), ("centroid5 - prompt5 (H4, negated)", "p5_cent_alone"),
              ("bare x LR5 - prompt5", "p5_lr"), ("bare x centroid5 - prompt5", "p5_cent"))


def x2_rows(bd, tabs, draws: int = B_SEC) -> list[dict]:
    """Per pool draw (0 = the Run 2 pool): per-dataset and pooled (dataset-equal) contrasts; across draws: mean, SD, min, max,
    the number of draws on each side of the decision bound; and a pool x item bootstrap (draws and clusters resampled
    jointly) of the across-draw mean. Secondary / descriptive."""
    out = []
    seeds = (0,) + X2_SEEDS
    for label, sysname in X2_SYSTEMS:
        for scheme in ("group", "class"):
            Ys, idsets = {}, {}
            for k in X2_KEYS:
                cols, ids0 = [], None
                for s in seeds:
                    v, ids = x1_values(bd, tabs, k, sysname, seed=s)
                    if ids0 is None:
                        ids0 = ids
                    d = dict(zip(ids, v))
                    cols.append([d.get(i, np.nan) for i in ids0])
                Y = np.array(cols, float).T                  # items x draws
                keep = ~np.isnan(Y).any(1)
                Ys[k], idsets[k] = Y[keep], [i for i, kk in zip(ids0, keep) if kk]
            per_draw = []
            for j, s in enumerate(seeds):
                comps = {k: (Ys[k][:, j], idsets[k]) for k in X2_KEYS if len(idsets[k])}
                res = pooled(bd, comps, scheme, 2000, f"X2/{sysname}/{s}")
                per_draw.append(res["estimate"])
                out.append({"test": f"X2 {label}", "exp": "X2", "analysis": f"pool draw {s} ({scheme} clusters)", "seed": s,
                            "estimate": res["estimate"], "ci90": list(_ci(res["draws"])), "n_items": res["n"],
                            "per_dataset": {k: v["estimate"] for k, v in res["per"].items()}})
            pd_ = np.array(per_draw)
            # pool x item bootstrap: clusters resampled within each dataset (shared across draws), draws resampled jointly
            rng = np.random.default_rng(_seed("X2pi", sysname, scheme))
            V = rng.multinomial(len(seeds), [1 / len(seeds)] * len(seeds), size=draws).astype(float)
            stat = np.zeros(draws)
            for k in X2_KEYS:
                Y = Ys[k]
                if not len(Y):
                    continue
                cl = clusters_of(bd, k, idsets[k], scheme)
                uc, inv = np.unique(np.asarray(cl), return_inverse=True)
                Wc = rng.multinomial(len(uc), [1 / len(uc)] * len(uc), size=draws).astype(float)[:, inv]
                means = (Wc @ Y) / np.maximum(Wc.sum(1, keepdims=True), 1e-12)        # draws x seeds
                stat += (means * V).sum(1) / len(seeds) / len(X2_KEYS)
            bound = -NI if sysname == "p100_ens" else 0.0
            out.append({"test": f"X2 {label}", "exp": "X2", "analysis": f"across pool draws ({scheme} clusters)",
                        "draws_estimates": pd_.tolist(), "mean_all_draws": float(pd_.mean()), "sd_across_draws": float(pd_.std(ddof=1)),
                        "mean_new_draws": float(pd_[1:].mean()), "sd_new_draws": float(pd_[1:].std(ddof=1)),
                        "min": float(pd_.min()), "max": float(pd_.max()), "bound": bound,
                        "draws_above_bound": int((pd_ > bound).sum()), "draws_above_zero": int((pd_ > 0).sum()),
                        "draws_below_zero": int((pd_ < 0).sum()),
                        "sign_stable": bool((pd_ > 0).all() or (pd_ < 0).all()), "n_draws": len(seeds),
                        "pool_x_item_ci90": list(_ci(stat)), "pool_x_item_p_above_bound": (1 + int((stat <= bound).sum())) / (draws + 1),
                        "pool_x_item_p_below_zero": (1 + int((stat >= 0).sum())) / (draws + 1)})
    for k in X2_KEYS:
        out.append({"test": "X2 population", "exp": "X2", "analysis": "pool population", "dataset": k, **(bd.pop_info.get(k) or {})})
    return out


# ---------------------------------------------------------------------------------------------- descriptive

def macro_f1(pred, gold) -> float:
    from .prodtransfer import macro_f1 as mf
    return mf(list(pred), list(gold))


def descriptive_rows(bd, tabs) -> list[dict]:
    out = []
    for aid, tab in tabs.items():
        if not tab:
            continue
        a = ARM[aid]
        spec = models()[ALIAS]
        hc = np.array([np.mean(v["hc"]) for v in tab.values()]); ht = np.array([np.mean(v["ht"]) for v in tab.values()])
        tc = np.mean([np.mean(v["tokc"]) for v in tab.values()]); tt = np.mean([np.mean(v["tokt"]) for v in tab.values()])
        out.append({"analysis": "arm", "arm": aid, "exp": a.exp, "dataset": a.dataset, "n": len(tab), "acc_c": float(hc.mean()),
                    "acc_t": float(ht.mean()), "d_acc": float((ht - hc).mean()), "tok_c": float(tc), "tok_t": float(tt),
                    "usd_per_1k_c": cost_usd(spec, tc) * 1000, "usd_per_1k_t": cost_usd(spec, tt) * 1000})
    for k in KEYS:
        meta = bd.meta.get(x3_arm(k, "del", 3), {}).get("x3", {})
        gs = Counter(m.get("gold_shown") for m in meta.values())
        out.append({"analysis": "X3 feasibility", "dataset": k, "n": len(meta),
                    "gold_shown_counts": json.dumps({str(x): v for x, v in sorted(gs.items(), key=str)}),
                    "share_feasible": gs.get(3, 0) / max(len(meta), 1),
                    "share_r1_already_shown": float(np.mean([m.get("r1_already_shown", False) for m in meta.values()])) if meta else float("nan")})
        A, ids = x3_table(bd, tabs, k)
        if len(A):
            out.append({"analysis": "X3 accuracy by arm (feasible items)", "dataset": k, "n": len(ids),
                        **{c: float(A[:, j].mean()) for j, c in enumerate(X3_SET)}})
            r1s = [meta.get(i, {}).get("r1_already_shown", False) for i in ids]
            for flag in (False, True):
                sel = [j for j, f in enumerate(r1s) if f == flag]
                if sel:
                    out.append({"analysis": "X3 accuracy by arm, by whether rival r1 is already shown", "dataset": k,
                                "r1_already_shown": flag, "n": len(sel), **{c: float(A[sel, j].mean()) for j, c in enumerate(X3_SET)}})
        # X1 systems: accuracy, macro-F1 and worst-class recall (single-call convention: per paraphrase, then averaged)
        L = local_models(bd, k)
        oi = {o: j for j, o in enumerate(L["opts"])}
        for budget, aid in ((5, arm_of(k, "dense5")), (100, arm_of(k, "dense100"))):
            tab = tabs.get(aid, {})
            ids = [it.id for it in bd.sets[k].items if it.id in tab]
            if not ids:
                continue
            gold = np.array([oi[tab[i]["gold"]] for i in ids])
            W0 = np.ones((1, len(ids)))
            systems = {"bare": [], "prompt": [], "product": []}
            for p in range(PARAS):
                b, pr, pd = [], [], []
                for i in ids:
                    r, j = tab[i], L["idx"][i]
                    pc = np.array([r["pc"][p].get(o, 0.0) for o in L["opts"]])
                    b.append(int(np.argmax(pc)))
                    pr.append(int(np.argmax([r["pt"][p].get(o, 0.0) for o in L["opts"]])))
                    s = (pc + EPS) * (L["lr5"][j] + EPS) if budget == 5 else (pc + EPS) * (L["vote100"][j] + EPS) * (L["lr100"][j] + EPS)
                    pd.append(int(np.argmax(s)))
                for nm, v in (("bare", b), ("prompt", pr), ("product", pd)):
                    systems[nm].append(np.array(v))
            for nm, preds in systems.items():
                m = [_f1_parts(pp, gold, len(L["opts"]), W0) for pp in preds]
                out.append({"analysis": f"X1 system metrics at P={budget}", "dataset": k, "system": nm, "n": len(ids),
                            "accuracy": float(np.mean([x[0][0] for x in m])), "macro_f1": float(np.mean([x[1][0] for x in m])),
                            "worst_class_recall": float(np.mean([x[2][0] for x in m]))})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, default=float) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})


def completeness(bd, tabs) -> list[str]:
    probs = []
    for aid in bd.techs:
        a = ARM[aid]
        n = min(a.n, len(bd.sets[a.dataset].items))
        if len(tabs.get(aid, {})) < 0.98 * n:
            probs.append(f"{aid}: {len(tabs.get(aid, {}))}/{n} complete items (< 98%)")
    return probs


def analyse(bd: Bundle, rows: dict, out_dir: Path, suffix: str = "", log=print) -> dict:
    tabs = tables(rows)
    probs = completeness(bd, tabs)
    for p_ in probs:
        log("VALIDITY: " + p_)
    prim = primary_table(bd, tabs)
    write_csv(out_dir / f"run4_primary{suffix}.csv", prim)
    write_csv(out_dir / f"run4_secondary{suffix}.csv", sec_x1_rows(bd, tabs) + sicl_rows(bd, tabs))
    write_csv(out_dir / f"run4_timesplit{suffix}.csv", ts_rows(bd, tabs))
    write_csv(out_dir / f"run4_x2{suffix}.csv", x2_rows(bd, tabs))
    write_csv(out_dir / f"run4_descriptive{suffix}.csv", descriptive_rows(bd, tabs))
    items = []
    for t in TESTS:
        for k in t.datasets:
            v, ids = values_for(bd, tabs, t.id, k)
            g = {it.id: (it.gold, it.meta.get("cluster")) for it in bd.sets[k].items}
            items += [{"test": t.id, "dataset": k, "item": i, "value": float(x), "gold": g[i][0], "group": g[i][1]} for i, x in zip(ids, v)]
    for k in KEYS:
        A, ids = x3_table(bd, tabs, k)
        items += [{"test": "X3 arms", "dataset": k, "item": i, "acc": dict(zip(X3_SET, map(float, a)))} for i, a in zip(ids, A)]
    write_csv(out_dir / f"run4_items{suffix}.csv", items)
    lines = ["| Test | Kind | Estimate (acc. points) | 90% CI (class clusters) | p raw | p Holm | Decision |", "|---|---|---|---|---|---|---|"]
    for r in prim:
        lines.append(f"| {r['test']} {r['desc']} (n={r['n_items']}, {r['n_clusters']} classes) | {r['kind']} | {100 * r['estimate']:+.2f} | "
                     f"[{100 * r['ci90_lo']:+.2f}, {100 * r['ci90_hi']:+.2f}] | {r['p_raw']:.2g} | {r['p_holm']:.2g} | {r['decision']} |")
    (out_dir / f"run4_primary{suffix}.md").write_text("# Run 4 primary results (pre-registered rule)\n\n" + "\n".join(lines) + "\n",
                                                      encoding="utf-8", newline="\n")
    for l in lines:
        log(l)
    (out_dir / f"run4_run_meta{suffix}.json").write_text(json.dumps(
        {"validity_problems": probs, "datasets": {k: g.info for k, g in bd.sets.items()},
         "local_model_info": {k: v["info"] for k, v in bd.local.items()}}, indent=1, default=str) + "\n", encoding="utf-8")
    return {"validity_problems": probs, "primary": prim}


# ============================================================================================ label-free checks (--dry)

def design_checks(bd: Bundle, log=print) -> dict:
    """SuperICL sentence well formed and label-free (plug-in labels come from pool-trained models only); X3 rivals distinct;
    X2 seed-0 requests are cache hits (byte-identical to the Run 2 arms); the time-split pool is earlier than every test item."""
    out = {"ok": True}
    plug_ok = all(lab in set(bd.local[k]["opts"]) and 0.0 <= conf <= 1.0
                  for k in SI_KEYS for aid in (arm_of(k, "sicl5"), arm_of(k, "sicl100"))
                  for lab, conf in bd.meta.get(aid, {}).get("plug", {}).values())
    out["sicl_plugins_valid"] = plug_ok
    ex = sicl_sentence("alarm_set", 0.8712)
    log(f"  SuperICL sentence example: '{ex}'; plug-in predictions valid: {plug_ok}")
    temp = design().get("tempered") or {}
    t_ok = temp.get("p5") is None or (len(temp["p5"]) == 2 and all(x >= 0 for x in temp["p5"]))
    t_ok &= temp.get("p100") is None or (len(temp["p100"]) == 3 and all(x >= 0 for x in temp["p100"]))
    log(f"  tempered exponents (run4_design.json): P=100 {temp.get('p100')}, P=5 {temp.get('p5')}; well formed: {t_ok}")
    out["tempered_ok"] = t_ok
    out["ok"] &= t_ok
    for k in SI_KEYS:
        for pp in (5, 100):
            pl = bd.meta.get(arm_of(k, f"sicl{pp}"), {}).get("plug", {})
            if pl:
                confs = np.array([c for _l, c in pl.values()])
                log(f"  [{k}] LR{pp} plug-in: mean confidence {confs.mean():.2f} (label-free), share >= 0.9: {(confs >= 0.9).mean():.1%}")
    out["ok"] &= plug_ok
    pi = bd.sets[TS].info.get("pool") or {}
    tr = bd.sets[TS].info.get("test_date_range") or [None, None]
    if pi.get("pool_dates") and tr[0]:
        out["ts_order_ok"] = pi["pool_dates"][1] < tr[0]
        log(f"  [cfpbt] pool dates {pi['pool_dates']} (counts {pi.get('pool_counts')}), test dates {tr}: pool earlier than every "
            f"test item: {out['ts_order_ok']}")
        out["ok"] &= out["ts_order_ok"]
    return out


def x2_seed0_hits(bd: Bundle, cache, log=print) -> dict:
    spec = models()[ALIAS]
    out = {}
    for k in X2_KEYS:
        for pp in (5, 100):
            t = bd.techs[f"R4_X2_{k}_dense{pp}_s0"]
            tasks, _ = build_tasks(t, {}, bd.sets[k].items)
            hits = sum(cache.get(cache_key(spec.model_id, tk.request, tk.rep)) is not None for tk in tasks)
            out[f"{k}/{pp}"] = (hits, len(tasks))
            log(f"  [{k}] X2 seed 0 at P={pp}: {hits}/{len(tasks)} requests are cache hits (Run 2 bare + prompt)")
    return out


# ============================================================================================ planning (--plan)

def plan_from_run3(out_path: Path | None = None, log=print) -> dict:
    """Planning values of Appendix D from the Run 3 items (already unsealed and analysed). Verifies the Run 3 manifest first.
    Reads the cache read-only; no API call."""
    from . import r8_mechanism as RM
    from . import run3 as R3
    st = R3.freeze_status()
    if not st["run3"][0]:
        raise SystemExit("REFUSED: the Run 3 manifest does not verify")
    R3.KEYS = KEYS
    bd3 = R3.assemble("analyze", blocks=("main",), log=log)
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    rows = R3.rows_from_cache(bd3, cache, ("main",))
    cache.close()
    tabs3 = {aid: R3.tables_from_rows(r, R3.ARM[aid].paras) for aid, r in rows.items()}

    def summ(v, ids, key):
        v = np.asarray(v, float)
        items = {it.id: it for it in bd3.sets[key].items}
        cl = [items[i].gold for i in ids]
        d = GS.boot_means(v, cl, draws=4000, seed=1)
        shares = np.array(list(Counter(cl).values())) / len(v)
        geff = 1 / np.sum(shares ** 2)
        sd, se = float(v.std(ddof=1)), float(d.std())
        return {"n": len(v), "mean": 100 * float(v.mean()), "sd": 100 * sd, "se_class": 100 * se, "geff": float(geff),
                "tau": 100 * float(np.sqrt(max(se ** 2 - sd ** 2 / len(v), 0.0) * geff))}
    out = {}
    for k in KEYS:
        L = R3.local_models(bd3, k)
        oi = {o: j for j, o in enumerate(L["opts"])}
        res = {}
        for nm, aid, fn in (("X1a bare x LR5 - prompt5", R3.arm_of(k, "dense5"), lambda pc, j: (pc + EPS) * (L["lr5"][j] + EPS)),
                            ("X1a_cent bare x centroid5 - prompt5", R3.arm_of(k, "dense5"), lambda pc, j: (pc + EPS) * (L["cen5"][j] + EPS)),
                            ("X1b G5 product - prompt100", R3.arm_of(k, "dense100"),
                             lambda pc, j: (pc + EPS) * (L["vote100"][j] + EPS) * (L["lr100"][j] + EPS))):
            ids, vals = [], []
            for i, r in tabs3[aid].items():
                j, g = L["idx"][i], oi[r["gold"]]
                vals.append(np.mean([float(np.argmax(fn(np.array([r["pc"][p].get(o, 0.0) for o in L["opts"]]), j)) == g) - r["ht"][p]
                                     for p in range(2)]))
                ids.append(i)
            res[nm] = summ(vals, ids, k)
        a = {kk: next(x.id for x in R3.ARMS if x.dataset == k and x.builder == "dose" and x.extra[0] == kk) for kk in (1, 2, 3)}
        meta3 = bd3.meta[a[3]]["dose"]
        ns = bd3.ns[k]
        pool = ns.pool(RM.P100)
        items = {it.id: it for it in bd3.sets[k].items}
        A, ids, c2, c3 = [], [], [], []
        for i, m in meta3.items():
            if m.get("gold_shown") != 3 or not all(i in tabs3[x] for x in a.values()):
                continue
            it = items[i]
            shown = RM.shown_indices(ns, it, pool, RM.M)
            true = [pool[0][x] for x in shown]
            perm = [r for r in range(len(shown)) if true[r] == it.gold]
            random.Random(f"run3dose/{ns.name}/{it.id}").shuffle(perm)
            wl = [RM.wrong_label(ns, it.id, shown[r], true[r], "uniform", RM.P100) for r in perm]
            c2.append(wl[0] == wl[1])
            c3.append(len(set(wl)) < 3)
            A.append([float(np.mean(tabs3[a[1]][i]["hc"])), float(np.mean(tabs3[a[1]][i]["ht"])), float(np.mean(tabs3[a[2]][i]["ht"])),
                      float(np.mean(tabs3[a[3]][i]["ht"]))])
            ids.append(i)
        A, c2, c3 = np.array(A), np.array(c2), np.array(c3)
        res["H2"] = {"n_feasible": len(ids), "acc_k": (100 * A.mean(0)).tolist(),
                     "share_same_rival_k2": float(c2.mean()), "share_some_rival_twice_k3": float(c3.mean()),
                     "acc_k2_same_vs_distinct": [100 * float(A[c2, 2].mean()) if c2.any() else None, 100 * float(A[~c2, 2].mean()), int(c2.sum())],
                     "acc_k3_repeat_vs_distinct": [100 * float(A[c3, 3].mean()) if c3.any() else None, 100 * float(A[~c3, 3].mean()), int(c3.sum())]}
        for nm, w in (("loss mean over k", [-1, 1 / 3, 1 / 3, 1 / 3]), ("curvature (A1-2A2+A3 sign-flipped)", [0, -1, 2, -1]),
                      ("step 2->3", [0, 0, -1, 1])):
            res["H2"][nm] = summ(A @ np.array(w, float), ids, k)
        out[k] = res
        log(f"[{k}] " + json.dumps(res, default=float))
    if out_path:
        out_path.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return out


# ============================================================================================ freeze checks and runs

def _fm():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import freeze_manifest as FM
        import freeze_manifest_gate2 as FM2
        import freeze_manifest_run3 as FM3
        import freeze_manifest_run4 as FM4
    finally:
        sys.path.pop(0)
    return FM, FM2, FM3, FM4


def freeze_status(manifest4: str | None = None) -> dict:
    FM, FM2, FM3, FM4 = _fm()
    ok4, pr4, man4 = FM4.verify(manifest4 or None)
    ok3, pr3, _ = FM3.verify(None)
    ok2, pr2, _ = FM2.verify(None)
    ok1, pr1, _ = FM.verify(None)
    ok1 = ok1 or not [p for p in pr1 if not p.startswith("added: ")]
    return {"run4": (ok4, pr4, man4), "run3": (ok3, pr3), "gate2": (ok2, pr2), "gate": (ok1, pr1)}


def rows_from_cache(bd: Bundle, cache) -> dict:
    spec = models()[ALIAS]
    out = {}
    for aid, t in bd.techs.items():
        _tasks, rows = build_tasks(t, {}, bd.sets[ARM[aid].dataset].items)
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


async def _run(bd: Bundle, cap: float, mock: bool, log=print) -> None:
    from ..backends import make_backend
    from ..budget import BudgetGuard
    from ..cache import Cache
    from ..runner import run_tasks
    from ..screen import STAGE
    cache = Cache(data_dir() / ("cache_mock.sqlite" if mock else "cache.sqlite"))
    before = cache.total_spend()

    async def one(aid: str, t: Technique):
        be = make_backend(models()[ALIAS], mock=mock)
        tasks, _ = build_tasks(t, {}, bd.sets[ARM[aid].dataset].items)
        try:
            return await run_tasks(tasks, be, cache, BudgetGuard(cache), STAGE, concurrency=24, cell_cap_usd=cap)
        finally:
            await be.aclose()

    try:
        sel = list(bd.techs.items())
        res = await asyncio.gather(*(one(aid, t) for aid, t in sel), return_exceptions=True)
        for (aid, _t), r in zip(sel, res):
            if isinstance(r, Exception):
                log(f"{aid:<30} ERROR {type(r).__name__}: {str(r)[:300]}")
        cache.flush()
        log(f"spent in this run ${cache.total_spend() - before:.4f}; ledger ${cache.total_spend():.3f}" + (" (MOCK ledger)" if mock else ""))
    finally:
        cache.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="sealed labels, fresh lists from the cache, checks, power, cost (default)")
    g.add_argument("--plan", action="store_true", help="planning values from the unsealed Run 3 cache (no API call)")
    g.add_argument("--live", action="store_true", help="PAID: verify the freezes and the fresh lists, unseal, send, score")
    g.add_argument("--analyze", action="store_true", help="verify the freezes, unseal, score from the cache only")
    g.add_argument("--mock", action="store_true", help="free smoke test: mock backend, pseudo labels, cache_mock.sqlite")
    ap.add_argument("--write-items", action="store_true", help="with --dry: write registry_post/run4/run4_items.json")
    ap.add_argument("--items", type=int, default=None, help="--mock only: first N items per dataset")
    ap.add_argument("--manifest", default="", help="Run 4 manifest (default: latest registry_post/freeze/manifest_run4_*.json)")
    ap.add_argument("--max-usd", type=float, default=7.0, help="--live refuses when the calibrated estimate exceeds this")
    ap.add_argument("--cap", type=float, default=0.9, help="per-arm USD cap passed to the runner (formula estimate)")
    ap.add_argument("--out-dir", default="", help="results directory (default experiments/results)")
    a = ap.parse_args(argv)
    if not (a.live or a.analyze or a.mock or a.plan):
        a.dry = True
    if a.items and not a.mock:
        ap.error("--items is only for --mock: the confirmatory run uses the pre-registered n")
    out_dir = Path(a.out_dir) if a.out_dir else RESULTS
    if a.plan:
        plan_from_run3(out_dir / "run4_planning_from_run3.json")
        return 0
    st = freeze_status(a.manifest or None)
    ok4, pr4, man4 = st["run4"]
    print(f"Run 4 manifest: {'OK ' + man4.get('_path', '') if ok4 else 'NOT VERIFIED (' + (pr4[0] if pr4 else '?') + ')'}")
    for nm in ("run3", "gate2"):
        print(f"{nm} manifest: {'OK' if st[nm][0] else 'NOT VERIFIED (' + (st[nm][1][0] if st[nm][1] else '?') + ')'}")
    print(f"Gate manifest: {'frozen files unchanged' if st['gate'][0] else 'FROZEN GATE FILES CHANGED: ' + '; '.join(st['gate'][1][:5])}")
    if a.dry:
        bd = assemble("dry")
        if a.write_items:
            print(f"wrote {write_items_json(bd).relative_to(ROOT).as_posix()}")
        print("label-free design checks:")
        chk = design_checks(bd)
        cache = GS.ROCache(data_dir() / "cache.sqlite")
        x2_seed0_hits(bd, cache)
        est = estimate(bd, cache)
        cache.close()
        print_estimate(est)
        print("power under dataset-stratified class clustering (planning values of preregistration_run4.md, Appendix D):")
        print_power(avail={k: len(v) for k, v in bd.fresh_all.items() if k in KEYS})
        print("X3 note: under sealed labels every arm is priced as a distinct request (upper bound: k > g repeats k = g live).")
        print(f"design checks {'OK' if chk['ok'] else 'FAILED'}; --live refuses unless the four manifests verify and the fresh lists are unchanged")
        return 0 if chk["ok"] else 1
    if a.mock:
        bd = assemble("mock", a.items)
        asyncio.run(_run(bd, a.cap, mock=True))
        cache = GS.ROCache(data_dir() / "cache_mock.sqlite")
        rows = rows_from_cache(bd, cache)
        cache.close()
        analyse(bd, rows, out_dir, suffix="_mock")
        print("MOCK run: pseudo labels, mock responses; the numbers mean nothing (code path check only)")
        return 0
    problems = []
    if not ok4:
        problems.append("the Run 4 freeze manifest does not verify:\n  " + "\n  ".join(pr4[:30]))
    for nm in ("run3", "gate2"):
        if not st[nm][0]:
            problems.append(f"the {nm} freeze manifest does not verify:\n  " + "\n  ".join(st[nm][1][:30]))
    if not st["gate"][0]:
        problems.append("a frozen Gate file changed or is missing:\n  " + "\n  ".join(st["gate"][1][:30]))
    if problems:
        raise SystemExit("REFUSED: " + "\nREFUSED: ".join(problems))
    if a.live:
        load_env()
    bd = assemble("live" if a.live else "analyze")
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    if a.analyze:
        rows = rows_from_cache(bd, cache)
        cache.close()
        analyse(bd, rows, out_dir)
        return 0
    est = estimate(bd, cache)
    cache.close()
    print_estimate(est)
    if est["total_usd"] > a.max_usd:
        raise SystemExit(f"REFUSED: estimate ${est['total_usd']:.2f} exceeds --max-usd {a.max_usd}")
    asyncio.run(_run(bd, a.cap, mock=False))
    cache = GS.ROCache(data_dir() / "cache.sqlite")
    rows = rows_from_cache(bd, cache)
    cache.close()
    analyse(bd, rows, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
