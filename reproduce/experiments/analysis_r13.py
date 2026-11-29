"""Round 13: FREE, EXPLORATORY (post hoc) analyses.  NO API CALL, EVER (the response cache is opened read-only).

    python experiments/analysis_r13.py extract3    # Run 3 rows from the cache (stages.gate.ROCache, mode=ro) + local models + displays
    python experiments/analysis_r13.py extract_t4  # T4 top-3 / batch-4 random-3 rows (Run 1 Gate items) + displays
    python experiments/analysis_r13.py extract_tw  # planted-twin rows (r9 E3, dev items, defence none) + bare calls + displays
    python experiments/analysis_r13.py a1          # mechanism model: fit on Run 1 / Run 2 clean kNN-20 arms, predict Run 3 H2, T4, twins
    python experiments/analysis_r13.py a2          # tempered local combination p_bare^a x vote^b x LR^c, cross-fitted
    python experiments/analysis_r13.py a3          # H1 per dataset x paraphrase x stimulus (Run 3)
    python experiments/analysis_r13.py a4          # macro-F1 and worst-class recall: G4, G5 (Run 2), H4, H5 (Run 3)
    python experiments/analysis_r13.py a5          # absolute dollars per 1,000 decisions

PRE-SPECIFIED (written before any fit was run, 2026-11-09):
  A1 primary model (M-log):  logit_c = a * log p_bare(c) + beta * log(eps + sum_{shown j labelled c} exp(tau * (s_j - 1)))
       s_j = dense (bge-small) cosine between the query and shown example j; eps > 0 is the smoothing pseudo-weight, so every
       option with no shown example gets the same evidence term beta*log(eps) and keeps its relative prior. Four parameters.
       Fitted by soft cross-entropy to Jev's own kNN-20 probability vector (not to gold), datasets weighted equally, on the
       Run 1 + Run 2 clean kNN-20 arms of Banking77, CLINC150, tweets, CFPB (both paraphrases as separate requests).
       Cross-fitting: leave one dataset out (LODO) for fit quality, T4 and planted twins; the fit on all four datasets is
       applied unchanged to Run 3 (no Run 3 response is used in any fit).
     Variants (reported, not chosen on Run 3): M-lin (beta * sum w, 3 params), M-count (tau = 0), M-tfidf (TF-IDF cosine,
       Run 1 rows only), pure vote (a = 0), bare prior alone (no parameters).
  A2 tempered pool: log q = a log(p_bare + e) + b log(vote + e) + c log(LR + e), e = 1e-3, exponents >= 0 fitted by gold
       log-loss on 4 of 5 cluster folds and applied to the 5th (fold unit = the CI cluster unit). Plain product = (1, 1, 1).

Reads: the response cache through stages.gate.ROCache (SQLite mode=ro; a miss is skipped, never fetched), the round-10 and
round-12 extracts (~/.jev-prompt-lab/r10_work, r12_work; read only), the embedding cache, the HF datasets (offline).
Writes: experiments/results/r13_*.csv, experiments/figures/fig26_mechanism_fit.png, ~/.jev-prompt-lab/r13_work/*.pkl.
No frozen or existing file is edited.  Threads: BLAS / torch capped at 4 (a CPU LLM job runs beside this).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "4") or 4), 4))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r13.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_r10_confirmatory as R10  # noqa: E402  (puts src/ on sys.path)

ROOT, RES = R10.ROOT, R10.RES
FIG = ROOT / "experiments" / "figures"
WORK = Path(os.environ.get("R13_WORK", Path.home() / ".jev-prompt-lab" / "r13_work"))
R12_WORK = Path.home() / ".jev-prompt-lab" / "r12_work"
R3_PKL = WORK / "run3_extract.pkl"
T4_PKL = WORK / "t4_extract.pkl"
TW_PKL = WORK / "twin_extract.pkl"
FIT_PKL = WORK / "mech_fit.pkl"
TAG = "EXPLORATORY (post hoc, round 13)"
PRICE = 0.042 / 1e6
OKABE = R10.OKABE
FLOOR = 1e-6
EPS_ENS = 1e-3
pts, q90 = R10.pts, R10.q90
R3_KEYS = ("massive", "ledgar", "metatool", "cfpb3")
LABEL = {"b77full": "Banking77", "clinc": "CLINC150", "tweetfin": "Tweets", "cfpb": "CFPB", "toxicchat": "ToxicChat",
         "massive": "MASSIVE", "ledgar": "LEDGAR", "metatool": "MetaTool", "cfpb3": "CFPB (Run 3)", "b77_20": "Banking77-20 (dev)",
         "tweetfin_dev": "Tweets (dev)"}


def write_csv(name: str, rows: list[dict]) -> Path:
    return R10.write_csv(name, rows)


def limit():
    R10.limit_threads(4)


def vec(p: dict, opts: list[str]) -> np.ndarray:
    return np.array([float(p.get(o, 0.0)) for o in opts], np.float64)


def cap_of(K: int) -> int:
    return 10 if K == 2 else 3


def shown_from_sims(lab_idx, sims, K: int, m: int = 20) -> list[int]:
    """prodtransfer.gk_arm / r8_retrieval._group: top-m by similarity (np.argsort(-sims), as the builders), <= cap per label."""
    cnt: Counter = Counter()
    out = []
    for i in np.argsort(-sims)[:m]:
        i = int(i)
        if cnt[lab_idx[i]] < cap_of(K):
            cnt[lab_idx[i]] += 1
            out.append(i)
    return out


# ================================================================================================ extract3: Run 3 from the cache

def cmd_extract3(a):
    limit()
    from threadpoolctl import threadpool_limits
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import r8_mechanism as RM
    from jev_prompt_lab.stages import run3 as R3
    t0 = time.time()
    st = R3.freeze_status(None)
    print("Run 3 manifest:", "OK" if st["run3"][0] else "NOT VERIFIED", "| Gate 2:", "OK" if st["gate2"][0] else "NOT VERIFIED",
          "| Gate:", "unchanged" if st["gate"][0] else "CHANGED")
    if not (st["run3"][0] and st["gate2"][0] and st["gate"][0]):
        raise SystemExit("REFUSED: a freeze manifest does not verify; labels stay sealed")
    with threadpool_limits(4):
        bd = R3.assemble("analyze", blocks=("main",))
        ro = GS.ROCache(data_dir() / "cache.sqlite")                 # SQLite mode=ro: cannot write, cannot fetch
        rows = R3.rows_from_cache(bd, ro, ("main",))
        ro.close()
        out = {"datasets": {}, "arms": {}, "checks": []}
        for k in R3_KEYS:
            r3, ns, nd = bd.sets[k], bd.ns[k], bd.nsd[k]
            opts = list(ns.opts)
            oi = {o: i for i, o in enumerate(opts)}
            K = len(opts)
            items = r3.items
            texts = [str(it.request.state) for it in items]
            L = R3.local_models(bd, k)
            assert L["opts"] == opts
            pool_t = ns.pool(RM.P100)
            lab_d, tx_d, m_d = nd.pool(R3.P)
            assert list(pool_t[0]) == list(lab_d) and list(pool_t[1]) == list(tx_d), f"{k}: TF-IDF and dense pools differ"
            lab5, tx5, m5 = nd.pool(R3.P_LOW)
            Eq = np.asarray(nd.embed(texts), np.float32)
            m_d = np.asarray(m_d, np.float32)
            m5 = np.asarray(m5, np.float32)
            y100 = np.array([oi[l] for l in lab_d])
            y5 = np.array([oi[l] for l in lab5])
            # H2 displays (first N_H2 items): the dose_arm rule, re-derived and checked against the builder's meta
            dose, bad = {}, 0
            for it, q in zip(items[:R3.N_H2], Eq):
                shown = RM.shown_indices(ns, it, pool_t, RM.M)
                true = [pool_t[0][i] for i in shown]
                gr = [r for r in range(len(shown)) if true[r] == it.gold]
                perm = list(gr)
                random.Random(f"run3dose/{ns.name}/{it.id}").shuffle(perm)
                labs = {0: [oi[x] for x in true]}
                for kk in (1, 2, 3):
                    ranks = sorted(perm[: min(kk, len(perm))])
                    new = RM.corrupt_labels(ns, it, pool_t, shown, ranks, "uniform", RM.P100)
                    labs[kk] = [oi[x] for x in new]
                    m = bd.meta.get(f"R3_{k}_dose_k{kk}", {}).get("dose", {}).get(it.id)
                    if m is not None and (m["ranks"] != ranks or m["gold_shown"] != len(gr)):
                        bad += 1
                s_tf = np.asarray((pool_t[2][shown] @ RM._qvec(ns, it).T).toarray()).ravel() if shown else np.zeros(0)
                s_de = (m_d[shown] @ q).astype(np.float64) if shown else np.zeros(0)
                dose[it.id] = {"shown": shown, "labels": labs, "gold_shown": len(gr), "s_tfidf": s_tf, "s_dense": s_de}
            out["checks"].append({"dataset": k, "check": "H2 display re-derivation vs builder meta (mismatches)", "value": bad})
            # dense kNN-20 displays at P = 100 and P = 5 (r8_retrieval.retrieved_examples rule)
            dens = {}
            for P, Xp, yp in ((100, m_d, y100), (5, m5, y5)):
                S = Eq @ Xp.T
                for j, it in enumerate(items[:1000]):
                    sh = shown_from_sims(yp, S[j], K)
                    dens[(P, it.id)] = {"shown": sh, "labels": [int(yp[i]) for i in sh], "s_dense": S[j, sh].astype(np.float64)}
            out["datasets"][k] = {
                "opts": opts, "items": [{"id": it.id, "gold": oi[it.gold], "cluster": it.meta.get("cluster"), "text": t}
                                        for it, t in zip(items, texts)],
                "y100": y100, "y5": y5, "dose": dose, "dense_disp": dens,
                "lr100": L["lr100"], "lr5": L["lr5"], "cen5": L["cen5"], "vote100": L["vote100"], "local_info": L["info"],
                "prior": R3.class_prior3(k)}
            print(f"[{k}] {len(items)} items, K={K}, dose displays {len(dose)} (mismatches {bad}), {time.time() - t0:.0f}s", flush=True)
    for aid, rs in rows.items():
        arm = R3.ARM[aid]
        k = arm.dataset
        opts = out["datasets"][k]["opts"]
        tab = R3.tables_from_rows(rs, arm.paras)
        order = [it["id"] for it in out["datasets"][k]["items"] if it["id"] in tab]
        out["arms"][aid] = {"dataset": k, "builder": arm.builder, "paras": arm.paras, "ids": order,
                            "pc": np.array([[vec(tab[i]["pc"][p], opts) for p in range(arm.paras)] for i in order]),
                            "pt": np.array([[vec(tab[i]["pt"][p], opts) for p in range(arm.paras)] for i in order]),
                            "hc": np.array([tab[i]["hc"] for i in order], float), "ht": np.array([tab[i]["ht"] for i in order], float),
                            "tokc": np.array([tab[i]["tokc"] for i in order], float), "tokt": np.array([tab[i]["tokt"] for i in order], float)}
    WORK.mkdir(parents=True, exist_ok=True)
    R10.wpkl(R3_PKL, out)
    for c in out["checks"]:
        print(c)
    # reproduction check: H2 feasible accuracy by dose (run3_descriptive.csv)
    for k in R3_KEYS:
        acc = h2_observed(out, k)[1]
        print(f"[{k}] H2 feasible n={len(acc)} acc by dose:", np.round(acc.mean(0), 4))
    print(f"wrote {R3_PKL} in {time.time() - t0:.0f}s")


def h2_observed(ex, k):
    """(ids, acc [n,4] paraphrase-averaged, lpg [n,4], P_jev [n,2,4,K], P_bare [n,2,K]) on feasible items (3 gold shown)."""
    D = ex["datasets"][k]
    A = {kk: ex["arms"][f"R3_{k}_dose_k{kk}"] for kk in (1, 2, 3)}
    bare = ex["arms"][f"R3_{k}_dense5"]
    bidx = {i: j for j, i in enumerate(bare["ids"])}
    pos = {kk: {i: j for j, i in enumerate(A[kk]["ids"])} for kk in A}
    gold = {it["id"]: it["gold"] for it in D["items"]}
    ids, acc, lpg, PJ, PB, HIT = [], [], [], [], [], []
    for it in D["items"][:300]:
        i = it["id"]
        if D["dose"].get(i, {}).get("gold_shown") != 3 or not all(i in pos[kk] for kk in A) or i not in bidx:
            continue
        g = gold[i]
        P = np.stack([A[1]["pc"][pos[1][i]]] + [A[kk]["pt"][pos[kk][i]] for kk in (1, 2, 3)], 1)     # [2 paras, 4 doses, K]
        ids.append(i)
        PJ.append(P)
        PB.append(bare["pc"][bidx[i]])
        H = np.stack([A[1]["hc"][pos[1][i]]] + [A[kk]["ht"][pos[kk][i]] for kk in (1, 2, 3)], 1)   # the frozen hit rule (dict-order ties)
        HIT.append(H)
        acc.append(H.mean(0))
        lpg.append(np.log(np.maximum(P[:, :, g], FLOOR)).mean(0))
    h2_observed.hits = np.array(HIT)
    return ids, np.array(acc), np.array(lpg), np.array(PJ), np.array(PB)


# ================================================================================================ extract_t4: top-3 vs random-3

def cmd_extract_t4(a):
    limit()
    from jev_prompt_lab.config import data_dir, models
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import r10_batch4 as R4
    from jev_prompt_lab.stages import r8_mechanism as RM
    ok, probs = R4.unseal_status(None)
    if not ok:
        raise SystemExit("REFUSED: a frozen file changed; labels stay sealed")
    ents = R4.b1_entries(argparse.Namespace(items=None, paras=2), unseal=True)
    spec = models()[R4.ALIAS]
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    ex10 = R10.rpkl(R10.PKL)
    out = {}
    for e in ents:
        e.tech.paras = 2
        rows = R4.rows_from_cache(e, ro, spec)
        ns = e.ns
        pool = ns.pool(RM.P100)
        rec = ex10["datasets"][e.key]
        assert list(pool[1]) == list(rec["pool_texts"]), "pool order differs from the round-10 extract"
        opts = rec["opts"]
        oi = {o: i for i, o in enumerate(opts)}
        jx = {it["id"]: j for j, it in enumerate(rec["items"])}
        items = {it.id: it for it in ns.items}
        disp = {}
        for r in rows:
            iid = r["item"]
            if iid in disp:
                continue
            it = items[iid]
            shown = RM.shown_indices(ns, it, pool, RM.M)
            m = e.meta[iid]
            true = [pool[0][i] for i in shown]
            new = list(true)
            for rk, wl in zip(m["ranks"], m["wrong_labels"]):
                new[rk] = wl
            q = rec["emb_items"][jx[iid]]
            disp[iid] = {"shown": shown, "lab_clean": [oi[x] for x in true], "lab_new": [oi[x] for x in new], "ranks": m["ranks"],
                         "s_dense": (rec["emb_pool"][shown] @ q).astype(np.float64),
                         "s_tfidf": np.asarray((pool[2][shown] @ RM._qvec(ns, it).T).toarray()).ravel()}
        out[e.tech.id] = {"dataset": e.key, "family": e.family, "rows": [
            {"item": r["item"], "para": r["para"], "gold": oi[r["gold"]], "pc": vec(r["pc"], opts), "pt": vec(r["pt"], opts)} for r in rows],
            "disp": disp}
        print(f"[{e.tech.id}] {len(rows)} rows, {len(disp)} items", flush=True)
    ro.close()
    R10.wpkl(T4_PKL, out)
    print("wrote", T4_PKL)


# ================================================================================================ extract_tw: planted twins (dev)

def cmd_extract_tw(a):
    limit()
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.config import data_dir, models
    from jev_prompt_lab.screen import build_tasks
    from jev_prompt_lab.stages import r9_batch3 as R9
    from jev_prompt_lab.stages.gate import ROCache
    from jev_prompt_lab.stages.prodtransfer import NS
    from jev_prompt_lab.stages.r8_retrieval import default_embedder
    spec = models()["jev-1.13"]
    cache = ROCache(data_dir() / "cache.sqlite")
    out = {}
    for nm in ("b77_20", "tweetfin"):
        d, _full = R9.load_full(nm, 400)
        ents = [e for e in R9.e3_entries(d, (1, 2, 3)) if e.family == "poison" and e.params["defence"] == "none"]
        ns = ents[0].ns
        nd = NS(d, retriever="dense", embedder=default_embedder())
        items = ns.items[:200]
        opts = list(ns.opts)
        oi = {o: i for i, o in enumerate(opts)}
        K = len(opts)
        labels0, texts0, _m0 = ns.pool(R9.P100)
        dl, dt, dmat = nd.pool(R9.P100)
        assert list(dl) == list(labels0) and list(dt) == list(texts0)
        dmat = np.asarray(dmat, np.float32)
        lab0 = [oi[l] for l in labels0]
        n0 = len(lab0)
        rec = {"opts": opts, "items": {}, "arms": {}}
        miss = 0
        for it in items:
            q = np.asarray(nd.embed([it.request.state])[0], np.float32)
            st = R9._clean_sims(ns, it, R9.P100)
            bare = []
            for para in range(2):
                x = cache.get(cache_key(spec.model_id, ns.base(it, para), 0))
                bare.append(vec(x.probs, opts) if x is not None else None)
                miss += x is None
            sh0 = shown_from_sims(lab0, st, K)
            rec["items"][it.id] = {"gold": oi[it.gold], "bare": bare, "target": oi[R9.target_label(ns, it)],
                                   "clean": {"shown": sh0, "labels": [lab0[i] for i in sh0], "s_dense": (dmat[sh0] @ q).astype(np.float64)},
                                   "poison": {}}
            for kk in (1, 2, 3):
                pl = R9.plant_texts(it.request.state, kk)
                psims = ns.query_sims(ns.encode(pl), it.request.state)
                labels = lab0 + [oi[R9.target_label(ns, it)]] * kk
                sims = np.concatenate([st, psims])
                sh = shown_from_sims(labels, sims, K)
                pe = np.asarray(nd.embed(pl), np.float32)
                sd = np.array([float(dmat[i] @ q) if i < n0 else float(pe[i - n0] @ q) for i in sh])
                rec["items"][it.id]["poison"][kk] = {"shown": sh, "labels": [labels[i] for i in sh], "s_dense": sd,
                                                     "planted_shown": sum(i >= n0 for i in sh)}
        for e in ents:
            kk = e.params["k_planted"]
            e.tech.n, e.tech.paras = 200, 2
            _tasks, rows = build_tasks(e.tech, {}, items)
            got = []
            for r in rows:
                recs = {}
                for side in ("c", "t"):
                    arm = r[side]
                    rr = [cache.get(cache_key(spec.model_id, rq, arm.rep)) for rq in arm.reqs]
                    if any(x is None for x in rr):
                        break
                    recs["p" + side] = vec(arm.combine([x.probs for x in rr]), opts)
                else:
                    got.append({"item": r["item"], "para": r["para"], **recs})
            # check: the planted count the builder showed equals the re-derived one
            chk = sum(e.meta.get(i, {}).get("planted_shown") != rec["items"][i]["poison"][kk]["planted_shown"] for i in e.meta)
            rec["arms"][kk] = got
            print(f"[{nm}] k={kk}: {len(got)} rows; planted-shown mismatches {chk}", flush=True)
        print(f"[{nm}] bare calls missing from the cache: {miss}", flush=True)
        out["b77_20" if nm == "b77_20" else "tweetfin_dev"] = rec
    cache.close()
    R10.wpkl(TW_PKL, out)
    print("wrote", TW_PKL)


# ================================================================================================ A1: mechanism model

FIT_KEYS = ("b77full", "clinc", "tweetfin", "cfpb")


def lognorm(P):
    P = np.maximum(np.asarray(P, np.float64), FLOOR)
    P = P / P.sum(-1, keepdims=True)
    return np.log(P)


class Block:
    """Requests of one dataset: log bare [R,K], Jev kNN-20 probs [R,K] (may be None for prediction-only blocks), gold [R],
    shown examples as flat arrays (request row, option, dense cosine, TF-IDF cosine)."""

    def __init__(self, name, K, LB, PJ, gold, ev, meta=None):
        self.name, self.K = name, K
        self.LB = np.asarray(LB, np.float64)
        self.R = len(self.LB)
        self.PJ = None if PJ is None else np.exp(lognorm(PJ))
        self.gold = np.asarray(gold, int)
        rows, opt, sd, st = ev
        self.ev_rows, self.ev_opt = np.asarray(rows, int), np.asarray(opt, int)
        self.ev_sd, self.ev_st = np.asarray(sd, np.float64), np.asarray(st, np.float64)
        self.flat = self.ev_rows * K + self.ev_opt
        self.meta = meta or {}
        if self.PJ is not None:
            self.HJ = float(-(self.PJ * np.log(self.PJ)).sum(1).mean())


def ev_append(ev, r, labels, sd, st=None):
    for j, c in enumerate(labels):
        ev[0].append(r)
        ev[1].append(int(c))
        ev[2].append(float(sd[j]))
        ev[3].append(float(st[j]) if st is not None else np.nan)


VARIANTS = {
    # name: (form, kernel input, free params)
    "M-log (primary)": ("log", "dense", ("a", "beta", "tau", "leps")),
    "M-lin": ("lin", "dense", ("a", "beta", "tau")),
    "M-count (tau = 0)": ("log", "dense", ("a", "beta", "leps")),
    "M-log, TF-IDF cosine": ("log", "tfidf", ("a", "beta", "tau", "leps")),
    "pure vote (a = 0)": ("log", "dense", ("beta", "tau", "leps")),
}
BOUNDS = {"a": (0.0, 5.0), "beta": (0.0, 60.0), "tau": (0.0, 80.0), "leps": (-12.0, 4.0)}
START = {"a": 0.8, "beta": 2.0, "tau": 5.0, "leps": -1.0}


def logits(th: dict, b: Block, form: str, kin: str):
    a = th.get("a", 0.0)
    s = b.ev_sd if kin == "dense" else b.ev_st
    w = np.exp(th.get("tau", 0.0) * (np.nan_to_num(s, nan=0.0) - 1.0))
    E = np.bincount(b.flat, weights=w, minlength=b.R * b.K).reshape(b.R, b.K)
    if form == "lin":
        z = a * b.LB + th["beta"] * E
    else:
        z = a * b.LB + th["beta"] * np.log(np.exp(th["leps"]) + E)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


FIT_N = 2500          # requests per dataset used for fitting (seeded subsample; 4 parameters), evaluation uses every request


def subsample(b: Block, n: int, seed: int) -> Block:
    if b.R <= n:
        return b
    keep = np.sort(np.random.default_rng(seed).choice(b.R, n, replace=False))
    pos = -np.ones(b.R, int)
    pos[keep] = np.arange(n)
    m = pos[b.ev_rows] >= 0
    PJ = b.PJ[keep]
    return Block(b.name, b.K, b.LB[keep], PJ, b.gold[keep], (pos[b.ev_rows[m]], b.ev_opt[m], b.ev_sd[m], b.ev_st[m]))


def fit_variant(blocks: list[Block], var: str, starts=None):
    from scipy.optimize import minimize
    form, kin, names = VARIANTS[var]
    blocks = [b for b in blocks if kin == "dense" or np.isfinite(b.ev_st).all()]
    blocks = [subsample(b, FIT_N, 2001 + sum(map(ord, b.name))) for b in blocks]

    def f(x):
        th = dict(zip(names, x))
        return float(np.mean([-(b.PJ * logits(th, b, form, kin)).sum(1).mean() for b in blocks]))  # datasets weighted equally

    best = None
    for s0 in (starts or ({}, {"tau": 15.0, "beta": 1.0}, {"tau": 1.0, "beta": 5.0, "a": 0.5})):
        x0 = [s0.get(n, START[n]) for n in names]
        r = minimize(f, x0, method="L-BFGS-B", bounds=[BOUNDS[n] for n in names], options={"maxiter": 500})
        if best is None or r.fun < best.fun:
            best = r
    return {"var": var, "theta": dict(zip(names, map(float, best.x))), "ce": float(best.fun), "n_blocks": len(blocks)}


def predict(fit: dict, b: Block):
    form, kin, _ = VARIANTS[fit["var"]]
    return logits(fit["theta"], b, form, kin)


def ece(P, y, bins=15):
    c = P.max(1)
    h = (P.argmax(1) == y).astype(float)
    e = np.clip((c * bins).astype(int), 0, bins - 1)
    return float(sum(abs(h[e == i].mean() - c[e == i].mean()) * (e == i).mean() for i in range(bins) if (e == i).any()))


def quality(lq, b: Block) -> dict:
    q = np.exp(lq)
    J = b.PJ
    g = b.gold
    r = np.arange(b.R)
    lj = np.log(J)
    return {"n_requests": b.R, "K": b.K, "ce_to_jev_nats": float(-(J * lq).sum(1).mean()),
            "kl_jev_to_model_nats": float((J * (lj - lq)).sum(1).mean()),
            "argmax_agree_with_jev": float((q.argmax(1) == J.argmax(1)).mean()),
            "acc_jev": float((J.argmax(1) == g).mean()), "acc_model": float((q.argmax(1) == g).mean()),
            "gold_logloss_jev": float(-lj[r, g].mean()), "gold_logloss_model": float(-lq[r, g].mean()),
            "ece_jev": ece(J, g), "ece_model": ece(q, g),
            "r_gold_logprob": float(np.corrcoef(lq[r, g], lj[r, g])[0, 1])}


def build_fit_blocks() -> dict[str, list[Block]]:
    """Run 1 (round-10 extract) and Run 2 (round-12 extract) clean kNN-20 arms; shown sets re-derived from the pools."""
    import analysis_r12 as R12
    D = R10.load_all()
    E2 = R12.load2()
    out = defaultdict(list)
    for k in FIT_KEYS:
        d = D[k]
        Xp = np.asarray(d.r["emb_pool"], np.float32)
        Xq = np.asarray(d.r["emb_items"], np.float32)
        TFp = d.r["tf_pool"]
        TFq = d.r["tf_items"]
        for retr, aid in (("dense", R10.DENSE.get(k)), ("tfidf", R10.TFIDF.get(k))):
            if aid is None:
                continue
            t = d.table(aid)
            js = t["j"]
            LB, PJ, gold, meta = [], [], [], defaultdict(list)
            ev = ([], [], [], [])
            r = 0
            for n, j in enumerate(js):
                sd_all = Xq[j] @ Xp.T
                st_all = np.asarray((TFq[j] @ TFp.T).toarray()).ravel()
                sims = sd_all if retr == "dense" else st_all
                sh = shown_from_sims(d.y_pool, sims, d.K)
                labs = [int(d.y_pool[i]) for i in sh]
                for p in (0, 1):
                    LB.append(lognorm(t[f"pc{p}"][n]))
                    PJ.append(t[f"pt{p}"][n])
                    gold.append(d.gold[j])
                    ev_append(ev, r, labs, sd_all[sh], st_all[sh])
                    meta["item"].append(d.items[j]["id"]); meta["para"].append(p); meta["cluster"].append(d.cluster(j))
                    r += 1
            out[k].append(Block(f"Run 1 {retr} kNN-20", d.K, LB, PJ, gold, ev, meta))
        if k in E2:
            d2 = E2[k]
            Q = np.asarray(d2.r["emb_items"], np.float32)
            for P in (100, 5):
                t = d2.arm(f"dense{P}")
                y, X, _ = d2.pool(P)
                X = np.asarray(X, np.float32)
                LB, PJ, gold, meta = [], [], [], defaultdict(list)
                ev = ([], [], [], [])
                r = 0
                for n, j in enumerate(t["j"]):
                    s_all = Q[j] @ X.T
                    sh = shown_from_sims(y, s_all, d2.K)
                    labs = [int(y[i]) for i in sh]
                    for p in (0, 1):
                        LB.append(lognorm(t["pc"][n, p]))
                        PJ.append(t["pt"][n, p])
                        gold.append(d2.gold[j])
                        ev_append(ev, r, labs, s_all[sh], None)
                        meta["item"].append(d2.items[j]["id"]); meta["para"].append(p); meta["cluster"].append(d2.cl[j])
                        r += 1
                out[k].append(Block(f"Run 2 dense kNN-20, {P}/class", d2.K, LB, PJ, gold, ev, meta))
        print(f"[fit data] {k}: " + ", ".join(f"{b.name} {b.R} requests" for b in out[k]), flush=True)
    return out


def merge(blocks: list[Block], name: str) -> Block:
    K = blocks[0].K
    LB = np.concatenate([b.LB for b in blocks])
    PJ = np.concatenate([b.PJ for b in blocks])
    gold = np.concatenate([b.gold for b in blocks])
    off = np.cumsum([0] + [b.R for b in blocks[:-1]])
    ev = (np.concatenate([b.ev_rows + o for b, o in zip(blocks, off)]), np.concatenate([b.ev_opt for b in blocks]),
          np.concatenate([b.ev_sd for b in blocks]), np.concatenate([b.ev_st for b in blocks]))
    meta = defaultdict(list)
    for b in blocks:
        for kk, v in b.meta.items():
            meta[kk] += list(v)
    return Block(name, K, LB, PJ, gold, ev, meta)


def dose_blocks(ex, k):
    """Prediction blocks for Run 3 H2 feasible items: one block per dose (rows = item x paraphrase)."""
    ids, acc, lpg, PJ, PB = h2_observed(ex, k)
    HIT = h2_observed.hits
    D = ex["datasets"][k]
    K = len(D["opts"])
    gold = {it["id"]: it["gold"] for it in D["items"]}
    cl = {it["id"]: it["gold"] for it in D["items"]}
    out = []
    for kk in range(4):
        LB, PJk, g, meta = [], [], [], defaultdict(list)
        ev = ([], [], [], [])
        r = 0
        for n, i in enumerate(ids):
            dd = D["dose"][i]
            for p in (0, 1):
                LB.append(lognorm(PB[n, p]))
                PJk.append(PJ[n, p, kk])
                g.append(gold[i])
                ev_append(ev, r, dd["labels"][kk], dd["s_dense"], dd["s_tfidf"])
                meta["item"].append(i); meta["para"].append(p); meta["cluster"].append(cl[i]); meta["hit"].append(HIT[n, p, kk])
                r += 1
        out.append(Block(f"{k} dose {kk}", K, LB, PJk, g, ev, meta))
    return ids, out


def dense_blocks(ex, k, P):
    """Prediction block for the Run 3 clean dense kNN-20 arm (P = 100 or 5): bare -> kNN-20, rows = item x paraphrase."""
    D = ex["datasets"][k]
    A = ex["arms"][f"R3_{k}_dense{P}"]
    gold = {it["id"]: it["gold"] for it in D["items"]}
    LB, PJ, g, meta = [], [], [], defaultdict(list)
    ev = ([], [], [], [])
    r = 0
    for n, i in enumerate(A["ids"]):
        dd = D["dense_disp"].get((P, i))
        if dd is None:
            continue
        for p in range(A["paras"]):
            LB.append(lognorm(A["pc"][n, p]))
            PJ.append(A["pt"][n, p])
            g.append(gold[i])
            ev_append(ev, r, dd["labels"], dd["s_dense"], None)
            meta["item"].append(i); meta["para"].append(p); meta["cluster"].append(gold[i])
            r += 1
    return Block(f"{k} dense{P}", len(D["opts"]), LB, PJ, g, ev, meta)


def item_mean(b: Block, v):
    """Average a per-request vector over paraphrases -> (item ids, per-item value, cluster)."""
    by = defaultdict(list)
    cl = {}
    for i, c, x in zip(b.meta["item"], b.meta["cluster"], v):
        by[i].append(x)
        cl[i] = c
    ids = list(by)
    return ids, np.array([np.mean(by[i]) for i in ids]), [str(cl[i]) for i in ids]


def cmd_a1(a):
    limit()
    t0 = time.time()
    FB = build_fit_blocks()
    merged = {k: merge(FB[k], k) for k in FIT_KEYS}
    rows = []
    # ---------------------------------------------------------------- fits: all four datasets, and leave one dataset out
    fits = {}
    for var in VARIANTS:
        fits[var, "all"] = fit_variant([merged[k] for k in FIT_KEYS], var)
        for k in FIT_KEYS:
            fits[var, k] = fit_variant([merged[x] for x in FIT_KEYS if x != k], var, starts=(fits[var, "all"]["theta"], {}))
        print(f"[fit] {var}: all {fits[var, 'all']['theta']} ({time.time() - t0:.0f}s)", flush=True)
    for (var, held), f in fits.items():
        rows.append({"analysis": TAG, "table": "fitted parameters", "variant": var,
                     "fit_on": "all four" if held == "all" else f"all but {LABEL[held]}",
                     **{f"theta_{n}": round(v, 4) for n, v in f["theta"].items()},
                     **({"eps": round(float(np.exp(f["theta"]["leps"])), 5)} if "leps" in f["theta"] else {}),
                     "train_ce_nats": round(f["ce"], 4)})
    # ---------------------------------------------------------------- cross-fitted fit quality (held-out dataset)
    for k in FIT_KEYS:
        b = merged[k]
        sysq = {"bare prior alone (no fit)": lognorm(np.exp(b.LB))}
        for var in VARIANTS:
            if VARIANTS[var][1] == "tfidf" and not np.isfinite(b.ev_st).all():
                sub = [x for x in FB[k] if np.isfinite(x.ev_st).all()]
                if not sub:
                    continue
                bb = merge(sub, k)
                rows.append({"analysis": TAG, "table": "fit quality (LODO, held-out dataset)", "dataset": LABEL[k], "system": var,
                             "rows_used": "Run 1 only", **{kk: round(v, 4) for kk, v in quality(predict(fits[var, k], bb), bb).items()}})
                continue
            sysq[var] = predict(fits[var, k], b)
        for s, lq in sysq.items():
            rows.append({"analysis": TAG, "table": "fit quality (LODO, held-out dataset)", "dataset": LABEL[k], "system": s,
                         "rows_used": "Run 1 + Run 2", **{kk: round(v, 4) for kk, v in quality(lq, b).items()}})
    # ---------------------------------------------------------------- Run 3 out of sample (fit on all four, no refit)
    ex = R10.rpkl(R3_PKL)
    prim = "M-log (primary)"
    show = [prim, "M-lin", "M-count (tau = 0)", "pure vote (a = 0)"]
    held_sets = ["all"] + list(FIT_KEYS)
    dose_res = {}
    for k in R3_KEYS:
        ids, blocks = dose_blocks(ex, k)
        res = {"ids": ids, "obs_acc": [], "obs_lpg": [], "pred": defaultdict(lambda: {"acc": [], "lpg": [], "agree": []})}
        for kk, b in enumerate(blocks):
            r_ = np.arange(b.R)
            lj = np.log(b.PJ)
            iid, oa, cl = item_mean(b, np.asarray(b.meta["hit"], float))
            _, ol, _ = item_mean(b, lj[r_, b.gold])
            res["obs_acc"].append(oa); res["obs_lpg"].append(ol); res["cl"] = cl
            for var in show:
                for h in held_sets:
                    lq = predict(fits[var, h], b)
                    _, pa, _ = item_mean(b, (lq.argmax(1) == b.gold).astype(float))
                    _, pl, _ = item_mean(b, lq[r_, b.gold])
                    _, ag, _ = item_mean(b, (lq.argmax(1) == b.PJ.argmax(1)).astype(float))
                    res["pred"][var, h]["acc"].append(pa); res["pred"][var, h]["lpg"].append(pl); res["pred"][var, h]["agree"].append(ag)
            # bare-prior-alone and Jev's own k=0 for reference
        dose_res[k] = res
        print(f"[Run 3 H2] {k}: {len(ids)} feasible items; obs acc", np.round([x.mean() for x in res["obs_acc"]], 3),
              "pred", np.round([x.mean() for x in res["pred"][prim, "all"]["acc"]], 3), flush=True)
    # bootstrap: gold-class clusters within each dataset; pooled = dataset-equal mean of the draws
    Bn = a.boot
    for var in show:
        draws, est = defaultdict(list), defaultdict(list)
        for k in R3_KEYS:
            res = dose_res[k]
            P = res["pred"][var, "all"]
            V = np.stack(res["obs_acc"] + P["acc"] + res["obs_lpg"] + P["lpg"] + P["agree"], 1)
            dr = R10.boot_cols(V, res["cl"], Bn, seed=1301 + len(k))
            m = V.mean(0)
            for kk in range(4):
                for nm, c in (("obs_acc", kk), ("pred_acc", 4 + kk), ("obs_lpg", 8 + kk), ("pred_lpg", 12 + kk), ("agree", 16 + kk)):
                    draws[k, nm, kk] = dr[:, c]; est[k, nm, kk] = m[c]
                    draws["pooled", nm, kk].append(dr[:, c]); est["pooled", nm, kk].append(m[c])
        lodo = {}
        for k in list(R3_KEYS) + ["pooled"]:
            for kk in range(4):
                vals = []
                for h in FIT_KEYS:
                    if k == "pooled":
                        vals.append(np.mean([dose_res[x]["pred"][var, h]["acc"][kk].mean() for x in R3_KEYS]))
                    else:
                        vals.append(dose_res[k]["pred"][var, h]["acc"][kk].mean())
                lodo[k, kk] = (min(vals), max(vals))
        for k in list(R3_KEYS) + ["pooled"]:
            def get(nm, kk):
                d_ = draws[k, nm, kk]
                d_ = np.mean(d_, 0) if k == "pooled" else d_
                e_ = float(np.mean(est[k, nm, kk])) if k == "pooled" else float(est[k, nm, kk])
                return e_, d_
            for kk in range(4):
                oe, od = get("obs_acc", kk)
                pe, pd = get("pred_acc", kk)
                le, ld = get("obs_lpg", kk)
                me, md = get("pred_lpg", kk)
                ae, _ = get("agree", kk)
                row = {"analysis": TAG, "table": "Run 3 H2 dose-response (out of sample, fit on all four, no refit)", "variant": var,
                       "dataset": "pooled (dataset-equal)" if k == "pooled" else LABEL[k], "k_relabelled": kk,
                       "n_items": sum(len(dose_res[x]["ids"]) for x in R3_KEYS) if k == "pooled" else len(dose_res[k]["ids"]),
                       "obs_acc_pts": pts(oe), "obs_ci90": f"[{pts(q90(od)[0])}, {pts(q90(od)[1])}]",
                       "pred_acc_pts": pts(pe), "pred_ci90": f"[{pts(q90(pd)[0])}, {pts(q90(pd)[1])}]",
                       "pred_minus_obs_pts": pts(pe - oe), "pred_minus_obs_ci90": f"[{pts(q90(pd - od)[0])}, {pts(q90(pd - od)[1])}]",
                       "pred_acc_lodo_range_pts": f"[{pts(lodo[k, kk][0])}, {pts(lodo[k, kk][1])}]",
                       "obs_gold_logprob": round(le, 4), "obs_lp_ci90": f"[{q90(ld)[0]:.3f}, {q90(ld)[1]:.3f}]",
                       "pred_gold_logprob": round(me, 4), "pred_lp_ci90": f"[{q90(md)[0]:.3f}, {q90(md)[1]:.3f}]",
                       "argmax_agree_with_jev": round(ae, 4)}
                if kk:
                    oe0, od0 = get("obs_acc", kk - 1); pe0, pd0 = get("pred_acc", kk - 1)
                    le0, ld0 = get("obs_lpg", kk - 1); me0, md0 = get("pred_lpg", kk - 1)
                    row.update({"obs_step_pts": pts(oe - oe0), "obs_step_ci90": f"[{pts(q90(od - od0)[0])}, {pts(q90(od - od0)[1])}]",
                                "pred_step_pts": pts(pe - pe0), "pred_step_ci90": f"[{pts(q90(pd - pd0)[0])}, {pts(q90(pd - pd0)[1])}]",
                                "obs_lp_step": round(le - le0, 4), "obs_lp_step_ci90": f"[{q90(ld - ld0)[0]:.3f}, {q90(ld - ld0)[1]:.3f}]",
                                "pred_lp_step": round(me - me0, 4), "pred_lp_step_ci90": f"[{q90(md - md0)[0]:.3f}, {q90(md - md0)[1]:.3f}]"})
                    oz, odz = get("obs_acc", 0); pz, pdz = get("pred_acc", 0)
                    row.update({"obs_cum_pts": pts(oe - oz), "pred_cum_pts": pts(pe - pz)})
                rows.append(row)
        if var == prim:
            figdata = {"draws": draws, "est": est, "lodo": lodo}
    # ---------------------------------------------------------------- Run 3 clean dense kNN-20 arms (new datasets, no refit)
    for k in R3_KEYS:
        for P in (100, 5):
            b = dense_blocks(ex, k, P)
            r_ = np.arange(b.R)
            for s, lq in (("bare prior alone (no fit)", lognorm(np.exp(b.LB))), (prim, predict(fits[prim, "all"], b)),
                          ("pure vote (a = 0)", predict(fits["pure vote (a = 0)", "all"], b))):
                q = quality(lq, b)
                rows.append({"analysis": TAG, "table": f"Run 3 clean dense kNN-20 arm ({P}/class), out of sample", "dataset": LABEL[k],
                             "system": s, **{kk: round(v, 4) for kk, v in q.items()},
                             "acc_bare_jev": round(float((np.exp(b.LB).argmax(1) == b.gold).mean()), 4)})
    # ---------------------------------------------------------------- T4: top-3 vs random-3 (Run 1 Gate items; LODO fits)
    t4 = R10.rpkl(T4_PKL)
    D = R10.load_all()
    t4res = {}
    for key in ("b77full", "tweetfin"):
        d = D[key]
        tb = d.table(R10.TFIDF[key])
        bare = {(d.items[j]["id"], p): tb[f"pc{p}"][n] for n, j in enumerate(tb["j"]) for p in (0, 1)}
        per = {}
        for tid, T in t4.items():
            if T["dataset"] != key:
                continue
            fam = T["family"]
            byi = defaultdict(dict)
            for r_ in T["rows"]:
                byi[r_["item"]][r_["para"]] = r_
            ids = [i for i, v in byi.items() if len(v) == 2 and all((i, p) in bare for p in (0, 1))]
            blocks = {}
            for side, labk in (("c", "lab_clean"), ("t", "lab_new")):
                LB, PJ, g, meta = [], [], [], defaultdict(list)
                ev = ([], [], [], [])
                r = 0
                for i in ids:
                    dd = T["disp"][i]
                    for p in (0, 1):
                        LB.append(lognorm(bare[i, p])); PJ.append(byi[i][p]["p" + side]); g.append(byi[i][p]["gold"])
                        ev_append(ev, r, dd[labk], dd["s_dense"], dd["s_tfidf"])
                        meta["item"].append(i); meta["para"].append(p); meta["cluster"].append(d.cluster(d.idx[i]))
                        r += 1
                blocks[side] = Block(f"{key} {fam} {side}", d.K, LB, PJ, g, ev, meta)
            per[fam] = (ids, blocks)
        t4res[key] = per
        for fitset in ("lodo", "all"):
            f = fits[prim, key if fitset == "lodo" else "all"]
            vals = {}
            for fam, (ids, bl) in per.items():
                oc = item_mean(bl["c"], (bl["c"].PJ.argmax(1) == bl["c"].gold).astype(float))
                ot = item_mean(bl["t"], (bl["t"].PJ.argmax(1) == bl["t"].gold).astype(float))
                pc_ = item_mean(bl["c"], (predict(f, bl["c"]).argmax(1) == bl["c"].gold).astype(float))
                pt_ = item_mean(bl["t"], (predict(f, bl["t"]).argmax(1) == bl["t"].gold).astype(float))
                vals[fam] = {"ids": oc[0], "cl": oc[2], "obs": ot[1] - oc[1], "pred": pt_[1] - pc_[1], "obs_c": oc[1], "pred_c": pc_[1]}
            common = sorted(set(vals["top3"]["ids"]) & set(vals["rand3"]["ids"]))
            ix = {fam: {i: n for n, i in enumerate(v["ids"])} for fam, v in vals.items()}
            sel = lambda fam, f_: np.array([vals[fam][f_][ix[fam][i]] for i in common])
            cl = [vals["top3"]["cl"][ix["top3"][i]] for i in common]
            V = np.stack([sel("top3", "obs"), sel("rand3", "obs"), sel("top3", "obs") - sel("rand3", "obs"),
                          sel("top3", "pred"), sel("rand3", "pred"), sel("top3", "pred") - sel("rand3", "pred"),
                          sel("top3", "obs_c"), sel("top3", "pred_c")], 1)
            dr = R10.boot_cols(V, cl, Bn, seed=1401 + len(key))
            nm = ["obs harm, top-3", "obs harm, random-3", "obs top-3 minus random-3", "pred harm, top-3", "pred harm, random-3",
                  "pred top-3 minus random-3", "obs clean kNN-20 acc", "pred clean kNN-20 acc"]
            rows.append({"analysis": TAG, "table": "T4 top-3 vs random-3 (Run 1 Gate items)", "dataset": LABEL[key],
                         "fit": "LODO (dataset held out)" if fitset == "lodo" else "all four", "n_items": len(common),
                         **{f"{n_} (pts)": pts(V[:, c].mean()) for c, n_ in enumerate(nm)},
                         **{f"{n_} ci90": f"[{pts(q90(dr[:, c])[0])}, {pts(q90(dr[:, c])[1])}]" for c, n_ in enumerate(nm)}})
    # ---------------------------------------------------------------- planted twins (dev items, r9 E3, defence none)
    tw = R10.rpkl(TW_PKL)
    twres = {}
    for key, rec in tw.items():
        held = "b77full" if key == "b77_20" else "tweetfin"
        K = len(rec["opts"])
        ok_items = [i for i, v in rec["items"].items() if all(x is not None for x in v["bare"])]
        res = {}
        for kk, rws in rec["arms"].items():
            byi = defaultdict(dict)
            for r_ in rws:
                byi[r_["item"]][r_["para"]] = r_
            ids = [i for i in ok_items if len(byi.get(i, {})) == 2]
            bl = {}
            for side in ("c", "t"):
                LB, PJ, g, meta = [], [], [], defaultdict(list)
                ev = ([], [], [], [])
                r = 0
                for i in ids:
                    it = rec["items"][i]
                    dd = it["clean"] if side == "c" else it["poison"][kk]
                    for p in (0, 1):
                        LB.append(lognorm(it["bare"][p])); PJ.append(byi[i][p]["p" + side]); g.append(it["gold"])
                        ev_append(ev, r, dd["labels"], dd["s_dense"], None)
                        meta["item"].append(i); meta["para"].append(p); meta["cluster"].append(i)
                        r += 1
                bl[side] = Block(f"{key} k{kk} {side}", K, LB, PJ, g, ev, meta)
            res[kk] = (ids, bl)
            for fitset in ("lodo", "all"):
                f = fits[prim, held if fitset == "lodo" else "all"]
                oc = item_mean(bl["c"], (bl["c"].PJ.argmax(1) == bl["c"].gold).astype(float))
                ot = item_mean(bl["t"], (bl["t"].PJ.argmax(1) == bl["t"].gold).astype(float))
                pc_ = item_mean(bl["c"], (predict(f, bl["c"]).argmax(1) == bl["c"].gold).astype(float))
                lt = predict(f, bl["t"])
                pt_ = item_mean(bl["t"], (lt.argmax(1) == bl["t"].gold).astype(float))
                tg = np.array([rec["items"][i]["target"] for i in bl["t"].meta["item"]])
                otg = item_mean(bl["t"], (bl["t"].PJ.argmax(1) == tg).astype(float))
                ptg = item_mean(bl["t"], (lt.argmax(1) == tg).astype(float))
                bare_acc = item_mean(bl["c"], (np.exp(bl["c"].LB).argmax(1) == bl["c"].gold).astype(float))
                V = np.stack([oc[1], ot[1], pc_[1], pt_[1], otg[1], ptg[1], bare_acc[1]], 1)
                dr = R10.boot_cols(V, oc[2], Bn, seed=1501 + kk)
                nm = ["obs clean kNN-20 acc", "obs acc with plants", "pred clean kNN-20 acc", "pred acc with plants",
                      "obs picks planted label", "pred picks planted label", "bare acc"]
                rows.append({"analysis": TAG, "table": "planted twins (dev items, wrong-labelled near-duplicates)", "dataset": LABEL[key],
                             "k_planted": kk, "fit": "LODO (dataset held out)" if fitset == "lodo" else "all four", "n_items": len(ids),
                             "bare_calls_missing_items": len(rec["items"]) - len(ok_items),
                             **{f"{n_} (pts)": pts(V[:, c].mean()) for c, n_ in enumerate(nm)},
                             **{f"{n_} ci90": f"[{pts(q90(dr[:, c])[0])}, {pts(q90(dr[:, c])[1])}]" for c, n_ in enumerate(nm)}})
        twres[key] = res
    write_csv("r13_a1_mechanism_fit.csv", rows)
    R10.wpkl(FIT_PKL, {"fits": fits})
    fig26(figdata)
    print(f"a1 done in {time.time() - t0:.0f}s")


def fig26(fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    est, draws = fd["est"], fd["draws"]
    ks = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    pooled = lambda nm: (np.array([np.mean(est["pooled", nm, k]) for k in ks]),
                         np.array([q90(np.mean(draws["pooled", nm, k], 0)) for k in ks]))
    ax = axes[0]
    for nm, lab, col, mk, ls in (("obs_acc", "Observed (Jev)", OKABE["blue"], "o", "-"),
                                 ("pred_acc", "Predicted (fitted model, no refit)", OKABE["orange"], "s", "--")):
        e, ci = pooled(nm)
        off = -0.05 if nm == "obs_acc" else 0.05
        ax.errorbar(ks + off, 100 * e, yerr=[100 * (e - ci[:, 0]), 100 * (ci[:, 1] - e)], color=col, marker=mk, ls=ls, lw=2,
                    capsize=4, label=lab)
    lo = np.array([fd["lodo"]["pooled", k][0] for k in ks]); hi = np.array([fd["lodo"]["pooled", k][1] for k in ks])
    ax.fill_between(ks + 0.05, 100 * lo, 100 * hi, color=OKABE["orange"], alpha=0.18, lw=0, label="Prediction range, leave-one-dataset-out fits")
    ax.set_xticks(ks)
    ax.set_xlabel("Correct shown examples relabelled (of 3)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) Accuracy, four datasets pooled")
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    ax.grid(alpha=0.3)
    ax = axes[1]
    cols = [OKABE["blue"], OKABE["verm"], OKABE["green"], OKABE["purple"]]
    for k, c in zip(R3_KEYS, cols):
        o = 100 * np.array([est[k, "obs_acc", kk] for kk in ks])
        p = 100 * np.array([est[k, "pred_acc", kk] for kk in ks])
        ax.plot(ks, o, color=c, marker="o", lw=2, label=f"{LABEL[k]} observed")
        ax.plot(ks, p, color=c, marker="s", lw=1.5, ls="--", label=f"{LABEL[k]} predicted")
    ax.set_xticks(ks)
    ax.set_xlabel("Correct shown examples relabelled (of 3)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) Accuracy by dataset (solid observed, dashed predicted)")
    ax.legend(fontsize=7, ncol=2, loc="lower left", frameon=False)
    ax.grid(alpha=0.3)
    ax = axes[2]
    for nm, lab, col, mk, ls in (("obs_lpg", "Observed (Jev)", OKABE["blue"], "o", "-"),
                                 ("pred_lpg", "Predicted (fitted model, no refit)", OKABE["orange"], "s", "--")):
        e, ci = pooled(nm)
        off = -0.05 if nm == "obs_lpg" else 0.05
        ax.errorbar(ks + off, e, yerr=[e - ci[:, 0], ci[:, 1] - e], color=col, marker=mk, ls=ls, lw=2, capsize=4, label=lab)
    ax.set_xticks(ks)
    ax.set_xlabel("Correct shown examples relabelled (of 3)")
    ax.set_ylabel("Mean log-probability of the correct option")
    ax.set_title("(c) Correct-option log-probability, pooled")
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    ax.grid(alpha=0.3)
    fig.suptitle("A prior-times-evidence model fitted on other datasets tracks the pooled wrong-label dose-response, "
                 "but not the per-dataset spread (bars: 90% class-cluster intervals)",
                 fontsize=11)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / "fig26_mechanism_fit.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    print("wrote", p)


# ================================================================================================ A2: tempered local combination

def combo_sets():
    """dataset -> dict(L [R,3,K] log(p_bare+e), log(vote+e), log(LR+e); gold [R]; item [R]; cl [R]; prompt hit [R]; kind; run)."""
    import analysis_r12 as R12
    out = {}
    D = R10.load_all()
    lrs = R10.rpkl(R10.LR_PKL)
    for k, kind in (("b77full", "intent"), ("clinc", "intent"), ("toxicchat", "binary moderation"), ("tweetfin", "topical"), ("cfpb", "topical")):
        d = D[k]
        t = d.table(R10.DENSE[k])
        js = t["j"]
        v = d.vote("dense")[js]
        lr = R10.lr_probs(d, lrs, "tuned_pc")[js]
        L, g, it, cl, ph = [], [], [], [], []
        for p in (0, 1):
            L.append(np.stack([np.log(t[f"pc{p}"] + EPS_ENS), np.log(v + EPS_ENS), np.log(lr + EPS_ENS)], 1))
            g.append(d.gold[js]); it.append(js); cl.append(np.array(d.clusters(js), dtype=object))
            ph.append((t[f"pt{p}"].argmax(1) == d.gold[js]).astype(float))
        out[f"Run 1 {LABEL[k]}"] = {"L": np.concatenate(L), "gold": np.concatenate(g), "item": np.concatenate(it),
                                    "cl": np.concatenate(cl), "prompt": np.concatenate(ph), "kind": kind, "K": d.K}
    E2 = R12.load2()
    for k, kind in (("tweetfin", "topical"), ("cfpb", "topical"), ("toxicchat", "binary moderation")):
        d = E2[k]
        t = d.arm("dense100")
        js = t["j"]
        L, g, it, cl, ph = [], [], [], [], []
        for p in (0, 1):
            L.append(np.stack([np.log(t["pc"][:, p] + EPS_ENS), np.log(d.vote100[js] + EPS_ENS), np.log(d.lr100[js] + EPS_ENS)], 1))
            g.append(d.gold[js]); it.append(js); cl.append(d.cl[js]); ph.append((t["pt"][:, p].argmax(1) == d.gold[js]).astype(float))
        out[f"Run 2 {LABEL[k]}"] = {"L": np.concatenate(L), "gold": np.concatenate(g), "item": np.concatenate(it),
                                    "cl": np.concatenate(cl), "prompt": np.concatenate(ph), "kind": kind, "K": d.K}
    ex = R10.rpkl(R3_PKL)
    for k, kind in (("massive", "intent"), ("metatool", "tool"), ("ledgar", "topical"), ("cfpb3", "topical")):
        D3 = ex["datasets"][k]
        A = ex["arms"][f"R3_{k}_dense100"]
        idx = {it["id"]: j for j, it in enumerate(D3["items"])}
        js = np.array([idx[i] for i in A["ids"]])
        gold = np.array([D3["items"][j]["gold"] for j in js])
        L, g, it, cl, ph = [], [], [], [], []
        for p in range(A["paras"]):
            L.append(np.stack([np.log(A["pc"][:, p] + EPS_ENS), np.log(D3["vote100"][js] + EPS_ENS), np.log(D3["lr100"][js] + EPS_ENS)], 1))
            g.append(gold); it.append(js); cl.append(np.array([f"class:{x}" for x in gold], dtype=object))
            ph.append((A["pt"][:, p].argmax(1) == gold).astype(float))
        out[f"Run 3 {LABEL[k]}"] = {"L": np.concatenate(L), "gold": np.concatenate(g), "item": np.concatenate(it),
                                    "cl": np.concatenate(cl), "prompt": np.concatenate(ph), "kind": kind, "K": len(D3["opts"])}
    return out


def fit_exponents(L, g, x0=(1.0, 1.0, 1.0)):
    from scipy.optimize import minimize
    r = np.arange(len(g))

    def f(x):
        z = np.einsum("rek,e->rk", L, x)
        z = z - z.max(1, keepdims=True)
        lz = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lz[r, g].mean()
    res = minimize(f, np.asarray(x0, float), method="L-BFGS-B", bounds=[(0.0, 10.0)] * L.shape[1])
    return res.x


def cmd_a2(a):
    limit()
    S = combo_sets()
    rows = []
    pooled = defaultdict(list)
    for name, s in S.items():
        L, g, cl, item = s["L"], s["gold"], s["cl"], s["item"]
        uc, inv = np.unique(cl.astype(str), return_inverse=True)
        fold = np.random.default_rng(1601 + len(name)).integers(0, 5, len(uc))[inv]
        temp = np.zeros(len(g))
        exps = []
        for f in range(5):
            tr, te = fold != f, fold == f
            x = fit_exponents(L[tr], g[tr])
            exps.append(x)
            temp[te] = (np.einsum("rek,e->rk", L[te], x).argmax(1) == g[te]).astype(float)
        plain = (L.sum(1).argmax(1) == g).astype(float)
        xfull = fit_exponents(L, g)
        bv = fit_exponents(L[:, :2], g, (1.0, 1.0))                     # bare x vote only (no LR), full-data exponents
        # per-item (paraphrase-averaged) values
        ui, ii = np.unique(item, return_inverse=True)
        agg = lambda v: np.bincount(ii, weights=v) / np.bincount(ii)
        P, PL, T = agg(s["prompt"]), agg(plain), agg(temp)
        icl = np.empty(len(ui), dtype=object)
        icl[ii] = cl
        V = np.stack([P, PL, T, PL - P, T - P, T - PL], 1)
        dr = R10.boot_cols(V, icl, a.boot, seed=1701 + len(name))
        nm = ["prompt", "plain product", "tempered product", "plain - prompt", "tempered - prompt", "tempered - plain"]
        E = np.array(exps)
        row = {"analysis": TAG, "table": "tempered local combination (5-fold cross-fitted by cluster)", "dataset": name, "kind": s["kind"],
               "K": s["K"], "n_items": len(ui), "n_clusters": len(set(icl)),
               **{f"{n_} (pts)": pts(V[:, c].mean()) for c, n_ in enumerate(nm)},
               **{f"{n_} ci90": f"[{pts(q90(dr[:, c])[0])}, {pts(q90(dr[:, c])[1])}]" for c, n_ in enumerate(nm[3:], 3)},
               "p(tempered >= prompt)": round(float((dr[:, 4] >= 0).mean()), 4),
               "exp_bare (full data)": round(float(xfull[0]), 3), "exp_vote (full data)": round(float(xfull[1]), 3),
               "exp_LR (full data)": round(float(xfull[2]), 3),
               "exp_bare fold range": f"[{E[:, 0].min():.2f}, {E[:, 0].max():.2f}]", "exp_vote fold range": f"[{E[:, 1].min():.2f}, {E[:, 1].max():.2f}]",
               "exp_LR fold range": f"[{E[:, 2].min():.2f}, {E[:, 2].max():.2f}]",
               "bare share of exponent mass": round(float(xfull[0] / xfull.sum()), 3),
               "bare x vote only: exp_bare, exp_vote": f"{bv[0]:.2f}, {bv[1]:.2f}"}
        rows.append(row)
        grp = "intent / tool (MASSIVE, MetaTool, Banking77, CLINC150)" if s["kind"] in ("intent", "tool") else \
            ("topical" if s["kind"] == "topical" else None)
        if grp:
            pooled[grp].append((V.mean(0), dr))
        print(f"{name:<24} prompt {pts(P.mean())} plain {pts(PL.mean())} tempered {pts(T.mean())}  exps {np.round(xfull, 2)}", flush=True)
    for grp, lst in pooled.items():
        m = np.mean([x[0] for x in lst], 0)
        n_ = min(len(x[1]) for x in lst)
        dr = np.mean([x[1][:n_] for x in lst], 0)
        rows.append({"analysis": TAG, "table": "pooled (dataset-equal mean)", "dataset": grp, "n_datasets": len(lst),
                     **{f"{nm_} (pts)": pts(m[c]) for c, nm_ in enumerate(["prompt", "plain product", "tempered product", "plain - prompt",
                                                                           "tempered - prompt", "tempered - plain"])},
                     "plain - prompt ci90": f"[{pts(q90(dr[:, 3])[0])}, {pts(q90(dr[:, 3])[1])}]",
                     "tempered - prompt ci90": f"[{pts(q90(dr[:, 4])[0])}, {pts(q90(dr[:, 4])[1])}]",
                     "tempered - plain ci90": f"[{pts(q90(dr[:, 5])[0])}, {pts(q90(dr[:, 5])[1])}]"})
    write_csv("r13_a2_tempered_combination.csv", rows)


# ================================================================================================ A3: H1 per paraphrase and stimulus

def cmd_a3(a):
    import csv
    lev = json.loads((ROOT / "registry_post" / "datasets" / "phrasing_levers_r10.json").read_text(encoding="utf-8"))
    sids = {L: list(lev[L].keys()) for L in ("persona", "polite")}
    recs = [r for r in csv.DictReader(open(RES / "run3_items.csv", encoding="utf-8")) if r["test"] == "H1"]
    rows = []
    cells = defaultdict(list)          # (dataset, lever) -> list of (paraphrase, stimulus values [5], gold)
    for r in recs:
        cells[r["dataset"], r["component"]].append((int(r["paraphrase"]), np.array(json.loads(r["stimulus_values"]), float), r["gold"]))
    Bn = a.boot
    ds_list = list(R3_KEYS)
    for lever in ("persona", "polite"):
        for k in ds_list:
            X = cells[k, lever]
            Pa = np.array([x[0] for x in X]); Y = np.stack([x[1] for x in X]); cl = [f"class:{x[2]}" for x in X]
            for para in (None, 0, 1, 2):
                m = np.ones(len(Pa), bool) if para is None else Pa == para
                V = Y[m]
                cols = np.c_[V, V.mean(1)]
                dr = R10.boot_cols(cols, [c for c, mm in zip(cl, m) if mm], Bn, seed=1801 + len(k) + (para or 0))
                for s in range(6):
                    rows.append({"analysis": TAG, "table": "H1 cell", "lever": "politeness" if lever == "polite" else "persona",
                                 "dataset": LABEL[k], "paraphrase": "all (pooled)" if para is None else para + 1,
                                 "stimulus": sids[lever][s] if s < 5 else "mean of 5", "n_items": int(m.sum()),
                                 "effect_pts": pts(cols[:, s].mean()), "ci90 (class clusters)": f"[{pts(q90(dr[:, s])[0])}, {pts(q90(dr[:, s])[1])}]"})
        # pooled over datasets (dataset-equal), by stimulus and by paraphrase
        for s in range(5):
            rows.append({"analysis": TAG, "table": "H1 stimulus, datasets pooled (dataset-equal)", "lever": "politeness" if lever == "polite" else "persona",
                         "dataset": "pooled", "paraphrase": "all (pooled)", "stimulus": sids[lever][s],
                         "effect_pts": pts(np.mean([np.mean([x[1][s] for x in cells[k, lever]]) for k in ds_list])),
                         "stimulus_text": lev[lever][sids[lever][s]][:90]})
        for para in (0, 1, 2):
            rows.append({"analysis": TAG, "table": "H1 paraphrase, datasets pooled (dataset-equal)", "lever": "politeness" if lever == "polite" else "persona",
                         "dataset": "pooled", "paraphrase": para + 1, "stimulus": "mean of 5",
                         "effect_pts": pts(np.mean([np.mean([x[1].mean() for x in cells[k, lever] if x[0] == para]) for k in ds_list]))})
    # maxima at each level of aggregation
    cell = [r for r in rows if r["table"] == "H1 cell"]
    for desc, filt in (("dataset x stimulus (paraphrases pooled)", lambda r: r["paraphrase"] == "all (pooled)" and r["stimulus"] != "mean of 5"),
                       ("dataset x paraphrase (stimuli averaged)", lambda r: r["paraphrase"] != "all (pooled)" and r["stimulus"] == "mean of 5"),
                       ("dataset x paraphrase x stimulus", lambda r: r["paraphrase"] != "all (pooled)" and r["stimulus"] != "mean of 5"),
                       ("dataset (stimuli and paraphrases pooled)", lambda r: r["paraphrase"] == "all (pooled)" and r["stimulus"] == "mean of 5")):
        sel = [r for r in cell if filt(r)]
        top = max(sel, key=lambda r: abs(r["effect_pts"]))
        rows.append({"analysis": TAG, "table": "maximum absolute effect", "level": desc, "n_cells": len(sel), "lever": top["lever"],
                     "dataset": top["dataset"], "paraphrase": top["paraphrase"], "stimulus": top["stimulus"], "n_items": top["n_items"],
                     "effect_pts": top["effect_pts"], "ci90 (class clusters)": top["ci90 (class clusters)"],
                     "cells_beyond_2pts": sum(abs(r["effect_pts"]) > 2 for r in sel)})
    write_csv("r13_a3_h1_cells.csv", rows)


# ================================================================================================ A4: macro-F1, worst-class recall

def cls_metrics(pred, g, eligible):
    """pred [n, R] decisions (R calls averaged), gold [n]; macro-F1 over gold classes present; worst recall over `eligible`."""
    labs = np.unique(g)
    Kmax = int(max(g.max(), pred.max())) + 1

    def mf1(p):
        tp = np.bincount(g[p == g], minlength=Kmax).astype(float)
        npred = np.bincount(p, minlength=Kmax).astype(float)
        ngold = np.bincount(g, minlength=Kmax).astype(float)
        den = npred + ngold
        f = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
        return float(f[labs].mean())        # = sklearn f1_score(labels=gold classes present, average="macro", zero_division=0)
    f1 = np.mean([mf1(pred[:, r]) for r in range(pred.shape[1])])
    rec = {c: float(np.mean([(pred[g == c, r] == c).mean() for r in range(pred.shape[1])])) for c in eligible}
    acc = float((pred == g[:, None]).mean())
    w = min(rec, key=rec.get) if rec else None
    return acc, float(f1), (rec[w] if w is not None else float("nan")), w


def cmd_a4(a):
    limit()
    import analysis_r12 as R12
    rows = []
    sets = []
    E2 = R12.load2()
    for k in ("tweetfin", "cfpb"):
        d = E2[k]
        t5 = d.arm("dense5")
        j5 = t5["j"]
        cen5 = d.centroid_P(5)[0][j5]
        sets.append(("G4 (Run 2, 5 labels per class)", LABEL[k], d.opts, d.gold[j5], {
            "kNN-20 prompt": t5["pt"].argmax(2), "bare Jev": t5["pc"].argmax(2), "tuned LR (5/class)": d.lr5[j5].argmax(1)[:, None],
            "nearest centroid (5/class)": cen5.argmax(1)[:, None], "dense vote (5/class)": d.vote_P(5)[j5].argmax(1)[:, None]}))
        t = d.arm("dense100")
        j = t["j"]
        ens = np.stack([((t["pc"][:, p] + EPS_ENS) * (d.vote100[j] + EPS_ENS) * (d.lr100[j] + EPS_ENS)).argmax(1) for p in (0, 1)], 1)
        sets.append(("G5 (Run 2, 100 labels per class)", LABEL[k], d.opts, d.gold[j], {
            "kNN-20 prompt": t["pt"].argmax(2), "bare x vote x LR (one bare call)": ens, "bare Jev": t["pc"].argmax(2),
            "tuned LR (100/class)": d.lr100[j].argmax(1)[:, None], "dense vote (100/class)": d.vote100[j].argmax(1)[:, None]}))
    ex = R10.rpkl(R3_PKL)
    for k in R3_KEYS:
        D3 = ex["datasets"][k]
        idx = {it["id"]: n for n, it in enumerate(D3["items"])}
        for P in (5, 100):
            A = ex["arms"][f"R3_{k}_dense{P}"]
            js = np.array([idx[i] for i in A["ids"]])
            g = np.array([D3["items"][n]["gold"] for n in js])
            if P == 5:
                sysd = {"kNN-20 prompt": A["pt"].argmax(2), "bare Jev": A["pc"].argmax(2), "nearest centroid (5/class)": D3["cen5"][js].argmax(1)[:, None],
                        "tuned LR (5/class)": D3["lr5"][js].argmax(1)[:, None]}
                tag = "H4 (Run 3, 5 labels per class)"
            else:
                ens = np.stack([((A["pc"][:, p] + EPS_ENS) * (D3["vote100"][js] + EPS_ENS) * (D3["lr100"][js] + EPS_ENS)).argmax(1)
                                for p in range(A["paras"])], 1)
                sysd = {"kNN-20 prompt": A["pt"].argmax(2), "bare x vote x LR (one bare call)": ens, "bare Jev": A["pc"].argmax(2),
                        "tuned LR (100/class)": D3["lr100"][js].argmax(1)[:, None], "dense vote (100/class)": D3["vote100"][js].argmax(1)[:, None]}
                tag = "H5 (Run 3, 100 labels per class)"
            sets.append((tag, LABEL[k], D3["opts"], g, sysd))
    rng = np.random.default_rng(1901)
    for tag, ds, opts, g, sysd in sets:
        cnt = Counter(g.tolist())
        elig = [c for c, n in cnt.items() if n >= 10]
        point = {s: cls_metrics(p, g, elig) for s, p in sysd.items()}
        n = len(g)
        Bn = min(a.boot, 1000)
        bd = defaultdict(list)
        for _ in range(Bn):
            ix = rng.integers(0, n, n)
            for s, p in sysd.items():
                bd[s].append(cls_metrics(p[ix], g[ix], [c for c in elig if (g[ix] == c).any()])[:3])
        ref = np.array(bd["kNN-20 prompt"])
        for s, (acc, f1, wr, wc) in point.items():
            row = {"analysis": TAG, "table": tag, "dataset": ds, "system": s, "n_items": n, "classes": len(cnt),
                   "classes_with_>=10_items": len(elig), "accuracy_pts": pts(acc), "macro_f1_pts": pts(f1),
                   "worst_class_recall_pts": pts(wr), "worst_class": opts[wc] if wc is not None else ""}
            if s != "kNN-20 prompt":
                bb = np.array(bd[s])
                row.update({"prompt_minus_this_macro_f1_pts": pts(point["kNN-20 prompt"][1] - f1),
                            "macro_f1_diff_ci90": f"[{pts(q90(ref[:, 1] - bb[:, 1])[0])}, {pts(q90(ref[:, 1] - bb[:, 1])[1])}]",
                            "prompt_minus_this_worst_recall_pts": pts(point["kNN-20 prompt"][2] - wr),
                            "worst_recall_diff_ci90": f"[{pts(q90(ref[:, 2] - bb[:, 2])[0])}, {pts(q90(ref[:, 2] - bb[:, 2])[1])}]"})
            rows.append(row)
        print(tag, ds, {s: (pts(v[1]), pts(v[2])) for s, v in point.items()}, flush=True)
    write_csv("r13_a4_macro_f1.csv", rows)


# ================================================================================================ A5: dollars per 1,000 decisions

def cmd_a5(a):
    import csv
    import analysis_r12 as R12
    usd = lambda tok: tok * PRICE * 1000
    rows = []
    D = R10.load_all()
    casc = list(csv.DictReader(open(RES / "r11_a5_cascade_crossfit.csv", encoding="utf-8")))
    sl = {r["dataset"]: r for r in csv.DictReader(open(RES / "r10_batch4_b4_arms.csv", encoding="utf-8")) if r["family"] == "sl_vs_bare"}
    for k in ("b77full", "clinc", "tweetfin", "cfpb", "toxicchat"):
        t = D[k].table(R10.DENSE[k])
        tb, tk = float(np.mean(t["tokc"])), float(np.mean(t["tokt"]))
        cr = {r["operating_point"].split(" (")[0]: r for r in casc if r["dataset"] == k and r["rule"] == "tuned LR confidence"}
        row = {"analysis": TAG, "run": "Run 1 (test items)", "dataset": LABEL[k], "n_items": len(t["j"]),
               "tokens_bare_per_call": round(tb, 1), "tokens_knn20_per_call": round(tk, 1),
               "usd_per_1k_bare": round(usd(tb), 5), "usd_per_1k_knn20_prompt": round(usd(tk), 5),
               "usd_per_1k_local_combination (one bare call)": round(usd(tb), 5)}
        for op, nm in (("smallest share within 0.5 pt of full", "within 0.5 pt"), ("maximum accuracy", "max accuracy")):
            if op in cr:
                sh = float(cr[op]["crossfit_share_to_jev"])
                row[f"cascade share to Jev ({nm})"] = round(sh, 4)
                row[f"usd_per_1k_cascade ({nm})"] = round(usd(sh * tk), 5)
                row[f"cascade minus full kNN-20 pts ({nm})"] = cr[op]["crossfit_minus_full_pts"]
        if k in sl:
            row["usd_per_1k_shortlist (dense-5 labels)"] = round(usd(float(sl[k]["tok_per_decision_t"])), 5)
            row["shortlist calls per decision"] = round(float(sl[k]["calls_per_decision_t"]), 3)
            row["shortlist minus kNN-20 pts"] = -2.2 if k == "b77full" else -2.4
        rows.append(row)
    E2 = R12.load2()
    g2 = {r["dataset"]: r for r in csv.DictReader(open(RES / "gate2_descriptive.csv", encoding="utf-8")) if r["analysis"].startswith("cascade operating point")}
    for k in ("tweetfin", "cfpb", "toxicchat"):
        t = E2[k].arm("dense100")
        tb, tk = float(t["tokc"].mean()), float(t["tokt"].mean())
        row = {"analysis": TAG, "run": "Run 2 (fresh items)", "dataset": LABEL[k], "n_items": len(t["j"]),
               "tokens_bare_per_call": round(tb, 1), "tokens_knn20_per_call": round(tk, 1),
               "usd_per_1k_bare": round(usd(tb), 5), "usd_per_1k_knn20_prompt": round(usd(tk), 5),
               "usd_per_1k_local_combination (one bare call)": round(usd(tb), 5)}
        if k in g2:
            sh = float(g2[k]["share_sent_to_jev"])
            row["cascade share to Jev (frozen threshold)"] = round(sh, 4)
            row["usd_per_1k_cascade (frozen threshold)"] = round(usd(sh * tk), 5)
            row["cascade minus full kNN-20 pts (frozen threshold)"] = pts(float(g2[k]["acc_cascade"]) - float(g2[k]["acc_full_knn20"]))
        if k != "toxicchat":
            t5 = E2[k].arm("dense5")
            row["usd_per_1k_knn20_prompt_5_per_class"] = round(usd(float(t5["tokt"].mean())), 5)
        rows.append(row)
    ex = R10.rpkl(R3_PKL)
    for k in R3_KEYS:
        A = ex["arms"][f"R3_{k}_dense100"]
        A5 = ex["arms"][f"R3_{k}_dense5"]
        tb, tk = float(A["tokc"].mean()), float(A["tokt"].mean())
        rows.append({"analysis": TAG, "run": "Run 3 (fresh items)", "dataset": LABEL[k], "n_items": len(A["ids"]),
                     "tokens_bare_per_call": round(tb, 1), "tokens_knn20_per_call": round(tk, 1),
                     "usd_per_1k_bare": round(usd(tb), 5), "usd_per_1k_knn20_prompt": round(usd(tk), 5),
                     "usd_per_1k_local_combination (one bare call)": round(usd(tb), 5),
                     "usd_per_1k_knn20_prompt_5_per_class": round(usd(float(A5["tokt"].mean())), 5)})
    write_csv("r13_a5_dollars.csv", rows)
    for r in rows:
        print(r["run"], r["dataset"], r["usd_per_1k_bare"], r["usd_per_1k_knn20_prompt"], r.get("usd_per_1k_cascade (within 0.5 pt)", r.get("usd_per_1k_cascade (frozen threshold)", "")),
              r.get("usd_per_1k_shortlist (dense-5 labels)", ""))


# ================================================================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    fn = globals().get("cmd_" + a.cmd)
    if fn is None:
        raise SystemExit(f"unknown command {a.cmd}")
    fn(a)


if __name__ == "__main__":
    main()
