"""N01 shortlist-then-rerank and N02 kNN retrieval on Banking77 77-way (dev only).

Control = the 800 S0b responses already in the cache (stage 'S0b', alias jev-1.13, bare 77 names, rep 0). They are
REUSED, never re-asked. Treatments re-ask Jev 1.13 with a reduced option set:

  N01_k{3,5,10}  options = control top-k (IReRa-style shortlist), bare names
  N02a           options = labels of the 10 TF-IDF nearest TRAIN neighbours, bare names
  N02b           N02a + up to 2 neighbour texts per label in that option's description
  N02c           options = control top-5 UNION kNN labels, + neighbour examples where available

The TF-IDF index is built ONLY over train items outside the dev zone (public._b77_order(...)[B77_DEV_ZONE:]);
disjointness from the dev items is asserted. Final vector = the re-ask probabilities on the shortlisted options,
0 elsewhere; accuracy is argmax over that vector. Gold missing from the shortlist counts as an error.

    python -m jev_prompt_lab.stages.shortlist            # dry run (default): calls, cost, free diagnostics
    python -m jev_prompt_lab.stages.shortlist --mock     # mock backend into a throwaway cache
    python -m jev_prompt_lab.stages.shortlist --live     # spends money (est. ~$0.1 total)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..budget import BudgetGuard, cost_usd, estimate_tokens
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..runner import Task, run_tasks
from ..screen import seed_of
from ..transforms import permute_options
from ..types import Request
from .s0_smoke import req_hash

STAGE = "S1"
CONTROL_STAGE = "S0b"
ALIAS = "jev-1.13"
INSTR = "What is the customer asking about?"
FLOOR = 0.005                  # half a grid step, same as screen.LOGP_FLOOR
KS = (3, 5, 10)
KNN_N = 10
RESULTS = ROOT / "experiments" / "results"
FIELDS = ["tech", "n", "mean_options", "recall", "acc_c", "acc_t", "d_acc", "d_logp", "ci90_lo", "ci90_hi",
          "calls", "cost_usd", "est_cost_usd", "mock"]


@dataclass
class Control:
    item_id: str
    text: str
    gold: str
    probs: dict


@dataclass
class Cand:
    tech: str
    item_id: str
    gold: str
    request: Request
    options: list


# ------------------------------------------------------------------------------------------ data

def topk(probs: dict, k: int) -> list:
    """Top-k option names by probability; ties broken by name so the shortlist is deterministic."""
    return sorted(probs, key=lambda n: (-probs[n], n))[:k]


def load_controls(cache: Cache, items: list, alias: str = ALIAS) -> list:
    """items: [(item_id, text)]. Reads the S0b rep-0 probability vectors from the cache (no API calls)."""
    text = dict(items)
    got: dict[str, Control] = {}
    for a, _mreq, _mret, _st, tag, rec in cache.rows(CONTROL_STAGE):
        if a != alias or tag.get("rep", 0) != 0 or tag["item_id"] not in text:
            continue
        got[tag["item_id"]] = Control(tag["item_id"], text[tag["item_id"]], tag["gold"], rec.probs)
    return [got[i] for i, _ in items if i in got]


def assert_disjoint(dev_ids: list, pool_idx) -> None:
    dev_idx = {int(i.rsplit("-", 1)[1]) for i in dev_ids}
    overlap = dev_idx & set(pool_idx)
    assert not overlap, f"kNN pool overlaps dev items: {sorted(overlap)[:5]}"


def load_real_data(n: int = 800, seed: int = 0):
    """Dev items + the train-only pool for the kNN index. Needs the HF datasets cache (already populated)."""
    from ..datasets import public
    dev = public.banking77(n, seed)
    ds = public._load("PolyAI/banking77")
    names = ds["train"].features["label"].names
    pool_idx = public._b77_order(len(ds["train"]), seed)[public.B77_DEV_ZONE:]
    assert_disjoint([d.id for d in dev], pool_idx)
    train = ds["train"]
    texts = [train[i]["text"] for i in pool_idx]
    labels = [names[train[i]["label"]] for i in pool_idx]
    return [(d.id, d.request.state) for d in dev], texts, labels


class KnnIndex:
    """TF-IDF (word 1-2 grams, sublinear tf) cosine nearest neighbours over labelled TRAIN texts."""

    def __init__(self, texts: list, labels: list):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
        self.X = self.vec.fit_transform(texts)
        self.texts, self.labels = texts, labels

    def neighbours(self, queries: list, n: int = KNN_N, chunk: int = 200) -> list:
        out = []
        for s in range(0, len(queries), chunk):
            sim = (self.vec.transform(queries[s:s + chunk]) @ self.X.T).toarray()
            for row in sim:
                idx = np.argsort(-row, kind="stable")[:n]
                out.append([(self.labels[j], self.texts[j]) for j in idx])
        return out


# ------------------------------------------------------------------------------------------ requests

def example_desc(texts: list) -> str | None:
    """Same format as transforms.embed_examples: 'Examples: "a"; "b"'."""
    return ("Examples: " + "; ".join(f'"{t}"' for t in texts)) if texts else None


def make_request(text: str, options: list, item_id: str, descriptions: dict | None = None) -> Request:
    """Options listed in rank order, then shuffled with seed_of(item_id) (no position leakage from the rank)."""
    crit = {o: (descriptions or {}).get(o) for o in options}
    req = Request(state=text, qtype="choice", instructions=INSTR, criteria=crit)
    return permute_options(req, seed_of(item_id))


def knn_labels(neigh: list) -> list:
    seen: list = []
    for lab, _ in neigh:
        if lab not in seen:
            seen.append(lab)
    return seen


def knn_examples(neigh: list, per_label: int = 2) -> dict:
    ex: dict = {}
    for lab, txt in neigh:
        if len(ex.setdefault(lab, [])) < per_label:
            ex[lab].append(txt)
    return ex


def build_variants(controls: list, index: KnnIndex, ks=KS) -> dict:
    neigh = index.neighbours([c.text for c in controls])
    out: dict = {f"N01_k{k}": [] for k in ks}
    out.update({"N02a": [], "N02b": [], "N02c": []})
    for c, nb in zip(controls, neigh):
        for k in ks:
            opts = topk(c.probs, k)
            out[f"N01_k{k}"].append(Cand(f"N01_k{k}", c.item_id, c.gold, make_request(c.text, opts, c.item_id), opts))
        lab = knn_labels(nb)
        ex = {l: example_desc(t) for l, t in knn_examples(nb).items()}
        out["N02a"].append(Cand("N02a", c.item_id, c.gold, make_request(c.text, lab, c.item_id), lab))
        out["N02b"].append(Cand("N02b", c.item_id, c.gold, make_request(c.text, lab, c.item_id, ex), lab))
        union = topk(c.probs, 5) + [l for l in lab if l not in topk(c.probs, 5)]
        out["N02c"].append(Cand("N02c", c.item_id, c.gold, make_request(c.text, union, c.item_id, ex), union))
    return out


# ------------------------------------------------------------------------------------------ evaluation

def _logp(p: dict, g: str) -> float:
    return math.log(max(p.get(g, 0.0), FLOOR))


def evaluate(tech: str, cands: list, controls: list, probs_by_item: dict, seed: int = 0) -> dict:
    ctrl = {c.item_id: c for c in controls}
    d_logp, d_acc, acc_c, acc_t, rec, nopt = [], [], [], [], [], []
    for cd in cands:
        pc, pt = ctrl[cd.item_id].probs, probs_by_item[cd.item_id]          # pt covers candidate options only
        full = {o: pt.get(o, 0.0) for o in pc}                              # 0 elsewhere
        a_c = float(max(pc, key=pc.get) == cd.gold)         # same rule as Record.argmax, so acc_c matches S0b
        a_t = float(max(full, key=full.get) == cd.gold)
        acc_c.append(a_c); acc_t.append(a_t); d_acc.append(a_t - a_c)
        d_logp.append(_logp(full, cd.gold) - _logp(pc, cd.gold))
        rec.append(float(cd.gold in cd.options)); nopt.append(len(cd.options))
    dl = np.array(d_logp)
    rng = np.random.default_rng(seed)
    means = dl[rng.integers(0, len(dl), size=(4000, len(dl)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return {"tech": tech, "n": len(cands), "mean_options": float(np.mean(nopt)), "recall": float(np.mean(rec)),
            "acc_c": float(np.mean(acc_c)), "acc_t": float(np.mean(acc_t)), "d_acc": float(np.mean(d_acc)),
            "d_logp": float(dl.mean()), "ci90_lo": float(lo), "ci90_hi": float(hi)}


def estimate(cands: list, run_cache: Cache, alias: str = ALIAS, spec=None) -> dict:
    """Unique + uncached request count and token/dollar estimate (no network).

    `spec` is the BACKEND's spec when given: mock backends use a distinct 'mock-...' model ID, so cache keys
    must be computed from it, not from models()[alias]."""
    spec = spec or models()[alias]
    seen: dict = {}
    for cd in cands:
        seen.setdefault(cache_key(spec.model_id, cd.request, 0), cd.request)
    todo = [r for k, r in seen.items() if run_cache.get(k) is None]
    tok = sum(estimate_tokens(r, spec.model_id) for r in todo)
    return {"calls": len(todo), "tokens": tok, "usd": cost_usd(spec, tok)}


async def run_variants(variants: dict, controls: list, run_cache: Cache, mock: bool, only=None,
                       alias: str = ALIAS, cap: float = 0.5, concurrency: int = 24) -> list:
    be = make_backend(models()[alias], mock=mock)
    spec = be.spec                      # mock backends carry a distinct model ID => distinct cache keys
    guard = BudgetGuard(run_cache)
    results = []
    try:
        for tech, cands in variants.items():
            if only and tech not in only:
                continue
            est = estimate(cands, run_cache, alias, spec)
            before = run_cache.total_spend()
            tasks = [Task(cd.request, {"tech": tech, "arm": "t", "k": 0, "dataset": "banking77", "item_id": cd.item_id,
                                       "gold": cd.gold, "rep": 0, "req": req_hash(cd.request)}) for cd in cands]
            await run_tasks(tasks, be, run_cache, guard, STAGE, concurrency=concurrency, cell_cap_usd=cap)
            probs = {cd.item_id: run_cache.get(cache_key(spec.model_id, cd.request, 0)).probs for cd in cands}
            r = evaluate(tech, cands, controls, probs)
            r.update(calls=est["calls"], cost_usd=round(run_cache.total_spend() - before, 5),
                     est_cost_usd=round(est["usd"], 5), mock=mock)
            results.append(r)
            print(f"{tech:<8} n={r['n']} opts={r['mean_options']:.1f} recall={r['recall']:.3f} "
                  f"acc {r['acc_c']:.3f}->{r['acc_t']:.3f} dlogp={r['d_logp']:+.3f} "
                  f"[{r['ci90_lo']:+.3f},{r['ci90_hi']:+.3f}] ${r['cost_usd']:.4f}", flush=True)
    finally:
        await be.aclose()
    return results


def write_csv(results: list, mock: bool) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / ("shortlist_r1_mock.csv" if mock else "shortlist_r1.csv")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    return path


def diagnostics(controls: list, variants: dict) -> None:
    """Free diagnostics straight from the cached control vectors and the kNN candidate sets."""
    n = len(controls)
    acc = np.mean([topk(c.probs, 1)[0] == c.gold for c in controls])
    print(f"control items={n}  top-1 acc={acc:.3f}")
    for k in (1, 2, 3, 5, 10, 20):
        print(f"  control recall@{k:<2} = {np.mean([c.gold in topk(c.probs, k) for c in controls]):.3f}")
    for tech, cands in variants.items():
        print(f"  {tech:<8} candidate-set recall = {np.mean([cd.gold in cd.options for cd in cands]):.3f}  "
              f"mean #options = {np.mean([len(cd.options) for cd in cands]):.1f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry", action="store_true", help="default: no API calls, print cost + diagnostics")
    g.add_argument("--mock", action="store_true", help="mock backend into a throwaway cache")
    g.add_argument("--live", action="store_true", help="real Jev 1.13 calls (spends money)")
    ap.add_argument("--variants", default="", help="comma list, e.g. N01_k5,N02b")
    ap.add_argument("--n", type=int, default=800)
    a = ap.parse_args(argv)
    load_env()
    real = Cache(data_dir() / "cache.sqlite")
    items, texts, labels = load_real_data(a.n)
    controls = load_controls(real, items)
    variants = build_variants(controls, KnnIndex(texts, labels))
    only = set(a.variants.split(",")) - {""} or None
    diagnostics(controls, variants)
    if a.live or a.mock:
        run_cache = real if a.live else Cache(Path(tempfile.mkdtemp(prefix="jpl-shortlist-")) / "cache.sqlite")
        res = asyncio.run(run_variants(variants, controls, run_cache, mock=a.mock, only=only))
        print("wrote", write_csv(res, a.mock))
        print(f"total spend in this cache ${run_cache.total_spend():.4f}")
        return
    tot = 0.0
    print("DRY RUN (no API calls):")
    for tech, cands in variants.items():
        if only and tech not in only:
            continue
        e = estimate(cands, real)
        tot += e["usd"]
        print(f"  {tech:<8} calls={e['calls']:>5} est_tokens={e['tokens']:>9,} est=${e['usd']:.4f}")
    print(f"TOTAL est ${tot:.4f}. Re-run with --live to spend it.")


if __name__ == "__main__":
    main()
