"""N69-N71: do the dev-split findings transfer to production-style tasks and REALISTIC data budgets? (Jev 1.13, dev)

Datasets (see datasets/prod.py): Twitter Financial News topic (20 options, short), LEDGAR top-25 clause types
(paragraphs), synthetic helpdesk queues (10 options), CFPB complaint product (8 options, long narratives), and the
Enron spam set at controlled prevalence. Natural class imbalance is kept.

Arms (control = bare option names; same dev items for every arm, 2 instruction paraphrases):
  gk20_P{P}   global-kNN 20 neighbours from a labelled pool of P examples PER CLASS (P in 1, 5, 20, 100): the
              label-budget sweep ("a few dozen examples in total" up to "a 100-per-class golden set")
  rg20_P100   20 RANDOM pool examples shown under their own labels (relevance control)
  fx{k}       the first k pool examples per option, class-conditional (what a team writes by hand)
  gk20_P100_wr{10,30}   treatment = the same retrieval from a pool with 10% / 30% of labels randomly wrong
              (control = the clean pool): realistic annotator noise
  AA          identical request resent (noise floor, per dataset)
Supervised comparator (offline, no API): TF-IDF logistic regression trained on the SAME pool of P per class.

    python -m jev_prompt_lab.stages.prodtransfer --datasets tweetfin,ledgar,tickq,cfpb --dry
    python -m jev_prompt_lab.stages.prodtransfer --datasets tweetfin,ledgar,tickq,cfpb --live
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
from dataclasses import replace

import numpy as np

from ..backends import make_backend
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import prod
from ..runner import plan
from ..screen import Technique, build_tasks, run_technique, seed_of, single, summarize
from ..transforms import permute_options

OUT = ROOT / "experiments" / "results" / "prodtransfer_r6.csv"
BASE_OUT = ROOT / "experiments" / "results" / "prodtransfer_r6_baselines.csv"
POOLS = (1, 5, 20, 100)


class NS:
    """One dataset namespace with a TF-IDF index over its full pool (P=100 per class)."""

    def __init__(self, d: dict, retriever: str = "tfidf", embedder=None):
        """retriever='tfidf' (default, unchanged) or 'dense' (round 8, N100): neighbours by cosine on L2-normalised sentence
        embeddings. `embedder` is any object with .embed(list[str]) -> (n, dim) array; default stages.r8_retrieval.DenseEmbedder
        (fastembed BAAI/bge-small-en-v1.5, cached on disk by text hash)."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        if retriever not in ("tfidf", "dense"):
            raise ValueError(f"unknown retriever {retriever!r}")
        self.retriever, self.embedder = retriever, embedder
        self.d = d
        self.name, self.opts, self.instr = d["name"], d["opts"], d["instr"]
        self.items = d["items"]
        self.tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode").fit(
            [t for o in self.opts for t in d["pool"][o]] + [i.request.state for i in self.items])
        self.cache: dict = {}

    def pool(self, P: int, wrong: float = 0.0, seed: int = 1) -> tuple[list[str], list[str]]:
        """(labels, texts) for the first P examples per class; `wrong` of the labels replaced by another class."""
        key = (P, wrong, seed)
        if key not in self.cache:
            labels, texts = [], []
            for o in self.opts:
                for t in self.d["pool"][o][:P]:
                    labels.append(o); texts.append(t)
            if wrong > 0:
                rng = random.Random(f"wrong/{self.name}/{seed}")
                for i in rng.sample(range(len(labels)), round(wrong * len(labels))):
                    labels[i] = rng.choice([o for o in self.opts if o != labels[i]])
            self.cache[key] = (labels, texts, self.encode(texts))
        return self.cache[key]

    def embed(self, texts: list[str]):
        if self.embedder is None:
            from .r8_retrieval import default_embedder
            self.embedder = default_embedder()
        return np.asarray(self.embedder.embed(list(texts)), dtype=np.float32)

    def encode(self, texts: list[str]):
        """Retrieval representation of texts: TF-IDF sparse matrix (default) or dense unit vectors."""
        return self.tf.transform(texts) if self.retriever == "tfidf" else self.embed(texts)

    def query_sims(self, mat, text: str) -> np.ndarray:
        """Similarity of one query text to every row of a pool matrix built by `encode` (cosine for both retrievers)."""
        if self.retriever == "tfidf":
            return (mat @ self.tf.transform([text]).T).toarray().ravel()
        return np.asarray(mat @ self.embed([text])[0]).ravel()

    def base(self, item, para):
        r = replace(item.request, instructions=self.instr[para % len(self.instr)])
        return permute_options(r, seed_of(item.id))


def _crit(b, ex: dict) -> dict:
    return {c: (("Examples: " + "; ".join(f'"{e}"' for e in ex[c])) if ex.get(c) else d) for c, d in b.criteria.items()}


def gk_arm(ns: NS, m: int, P: int, wrong: float = 0.0, control_wrong: bool = False, random_ctl: bool = False):
    per_label = 10 if len(ns.opts) == 2 else 3

    def examples(item, pool):
        labels, texts, mat = pool
        if random_ctl:
            idx = random.Random(seed_of("rg" + item.id)).sample(range(len(texts)), min(m, len(texts)))
        else:
            sims = ns.query_sims(mat, item.request.state)
            idx = np.argsort(-sims)[:m]
        ex: dict[str, list[str]] = {}
        for i in idx:
            if len(ex.setdefault(labels[i], [])) < per_label:
                ex[labels[i]].append(texts[i])
        return ex

    def make(ctx, item, para):
        b = ns.base(item, para)
        if control_wrong:          # control = clean retrieval, treatment = noisy pool
            clean, noisy = ns.pool(P), ns.pool(P, wrong)
            return single(replace(b, criteria=_crit(b, examples(item, clean)))), \
                single(replace(b, criteria=_crit(b, examples(item, noisy))))
        return single(b), single(replace(b, criteria=_crit(b, examples(item, ns.pool(P)))))
    return make


def fixed_arm(ns: NS, k: int):
    def make(ctx, item, para):
        b = ns.base(item, para)
        ex = {o: ns.d["pool"][o][:k] for o in ns.opts}
        return single(b), single(replace(b, criteria=_crit(b, ex)))
    return make


def techniques(ns: NS, pools=POOLS) -> list[Technique]:
    n = ns.name
    ts = [Technique(f"{n}_gk20_P{P}", n, gk_arm(ns, 20, P), f"{n}: global kNN 20 from {P}/class vs bare") for P in pools]
    ts.append(Technique(f"{n}_rg20_P100", n, gk_arm(ns, 20, 100, random_ctl=True), f"{n}: 20 random pool examples vs bare"))
    kfix = 3 if n in ("tweetfin", "tickq") else 1
    if len(ns.opts) <= 10 or n == "tweetfin":
        ts.append(Technique(f"{n}_fx{kfix}", n, fixed_arm(ns, kfix), f"{n}: {kfix} fixed examples per option vs bare"))
    for w in (0.10, 0.30):
        ts.append(Technique(f"{n}_gk20_P100_wr{int(w * 100)}", n, gk_arm(ns, 20, 100, wrong=w, control_wrong=True),
                            f"{n}: {int(w * 100)}% wrong pool labels (control = clean kNN)"))
    ts.append(Technique(f"AA_{n}", n, lambda ctx, it, p, ns=ns: (single(ns.base(it, p)), single(ns.base(it, p), rep=1)),
                        f"{n}: A/A floor"))
    return ts


# ------------------------------------------------------------------------------------------ extra metrics

def _avg_by_item(rows, key):
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["item"], []).append(r)
    return {k: (v[0]["gold"], {o: float(np.mean([x[key].get(o, 0.0) for x in v])) for o in v[0][key]}) for k, v in by.items()}


def macro_f1(pred: list[str], gold: list[str]) -> float:
    f = []
    for c in sorted(set(gold)):
        tp = sum(p == c and g == c for p, g in zip(pred, gold)); fp = sum(p == c and g != c for p, g in zip(pred, gold))
        fn = sum(p != c and g == c for p, g in zip(pred, gold))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def extras(rows) -> dict:
    out = {}
    for tag, key in (("c", "pc"), ("t", "pt")):
        d = _avg_by_item(rows, key)
        gold = [g for g, _ in d.values()]
        pred = [max(p, key=p.get) for _, p in d.values()]
        conf = np.array([max(p.values()) for _, p in d.values()])
        ok = np.array([a == b for a, b in zip(pred, gold)])
        order = np.argsort(-conf)
        k80 = max(1, int(0.8 * len(order)))
        out[f"macro_f1_{tag}"] = macro_f1(pred, gold)
        out[f"sel_acc80_{tag}"] = float(ok[order[:k80]].mean())
        out[f"brier_{tag}"] = float(np.mean([sum((v - (o == g)) ** 2 for o, v in p.items()) for g, p in d.values()]))
        out[f"conf_mean_{tag}"] = float(conf.mean())
        classes = sorted({o for _, p in d.values() for o in p})
        if len(classes) == 2:                              # binary task: precision/recall/F1/AP of the minority class
            from collections import Counter
            pos = Counter(gold).most_common()[-1][0]
            score = np.array([p.get(pos, 0.0) for _, p in d.values()])
            y = np.array([g == pos for g in gold])
            pred_pos = np.array([a == pos for a in pred])
            tp = float((pred_pos & y).sum())
            out[f"prec_{tag}"] = tp / max(float(pred_pos.sum()), 1.0)
            out[f"rec_{tag}"] = tp / max(float(y.sum()), 1.0)
            out[f"f1pos_{tag}"] = 2 * tp / max(float(pred_pos.sum() + y.sum()), 1.0)
            order2 = np.argsort(-score)
            hits = np.cumsum(y[order2])
            out[f"ap_{tag}"] = float((hits / np.arange(1, len(y) + 1))[y[order2]].mean()) if y.any() else float("nan")
    return out


def lr_baseline(ns: NS) -> list[dict]:
    """TF-IDF logistic regression trained on the same pool (P per class), scored on the same dev items."""
    from sklearn.linear_model import LogisticRegression
    rows = []
    gold = [i.gold for i in ns.items]
    X = ns.encode([i.request.state for i in ns.items])
    for P in POOLS:
        labels, _texts, mat = ns.pool(P)
        if len(set(labels)) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, C=10.0).fit(mat, labels)
        pred = list(clf.predict(X))
        proba = clf.predict_proba(X)
        cls = list(clf.classes_)
        brier = float(np.mean([sum((proba[j, cls.index(c)] - (c == g)) ** 2 for c in cls) for j, g in enumerate(gold)]))
        rows.append({"dataset": ns.name, "pool_per_class": P, "model": "tfidf_logreg",
                     "acc": float(np.mean([a == b for a, b in zip(pred, gold)])), "macro_f1": macro_f1(pred, gold), "brier": brier})
    return rows


# ------------------------------------------------------------------------------------------ main

async def main_async(args):
    load_env()
    cache = Cache(data_dir() / "cache.sqlite")
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    nss = []
    for nm in names:
        if nm == "toxicchat":
            d = prod.toxicchat(n_test=args.items)
        elif nm.startswith("enron"):
            prev = float(nm[5:] or 5) / 100
            d = prod.enron_spam(n_test=args.items, prevalence=prev)
        elif nm.startswith("b77s"):
            d = prod.b77_subset(int(nm[4:]), n_test=args.items)
        elif nm == "b77full":
            d = prod.b77_subset(None, n_test=args.items)
        else:
            d = prod.BUILDERS[nm](n_test=args.items)
        nss.append(NS(d))
        print(f"loaded {d['name']}: {len(d['opts'])} options, {len(d['items'])} items ({d['note']})", flush=True)
    pools = tuple(int(x) for x in args.pools.split(","))
    sel = [(ns, t) for ns in nss for t in techniques(ns, pools)]
    spec = models()["jev-1.13"]
    if args.dry:
        be = make_backend(spec, mock=True)
        tot = 0.0
        per_ds: dict[str, float] = {}
        for ns, t in sel:
            t.n = args.items
            tasks, _ = build_tasks(t, {}, ns.items)
            seen = {}
            for k in tasks:
                seen.setdefault(cache_key(spec.model_id, k.request, k.rep), k)
            _, rep = plan(list(seen.values()), be, cache)
            tot += rep.est_usd; per_ds[ns.name] = per_ds.get(ns.name, 0.0) + rep.est_usd
        print({k: round(v, 3) for k, v in per_ds.items()}, f"TOTAL est ${tot:.3f}")
        return []
    for _, t in sel:
        t.n = args.items
    results = await asyncio.gather(*(run_technique(t, {}, ns.items, cache, alias="jev-1.13", cap=2.0) for ns, t in sel),
                                   return_exceptions=True)
    aa = {}
    summaries = []
    for (ns, t), r in zip(sel, results):
        if isinstance(r, Exception):
            print(f"{t.id:<26} ERROR {type(r).__name__}: {str(r)[:160]}", flush=True)
            continue
        rows, cost, _ = r
        if t.id.startswith("AA_"):
            s = summarize(t, rows, None)
            aa[ns.name] = s["flip"]
            continue
        summaries.append((ns, t, rows, cost))
    out = []
    for ns, t, rows, cost in summaries:
        s = summarize(t, rows, aa.get(ns.name))
        s.update(extras(rows))
        s.update({"cost_usd": round(cost, 4), "pool_per_class": int(t.id.split("_P")[1].split("_")[0]) if "_P" in t.id else 0,
                  "hypothesis": t.hypothesis, "n_options": len(ns.opts),
                  "tok_ratio": s["tok_t"] / max(s["tok_c"], 1)})
        out.append(s)
        flag = "PROMOTE+floor" if s["promote_floor"] else ("HARM+floor" if s["harm_floor"] else
                                                          ("promote(old)" if s["promote"] else ("harm(old)" if s["harm"] else "-")))
        print(f"{t.id:<26} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} mF1 {s['macro_f1_c']:.3f}->{s['macro_f1_t']:.3f} "
              f"dlogp {s['d_logp']:+.3f} [{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] tok {s['tok_c']:.0f}->{s['tok_t']:.0f} {flag}", flush=True)
    cache.flush()
    fields = ["tech", "dataset", "n_options", "pool_per_class", "n", "acc_c", "acc_t", "d_acc", "macro_f1_c", "macro_f1_t",
              "prec_c", "prec_t", "rec_c", "rec_t", "f1pos_c", "f1pos_t", "ap_c", "ap_t", "brier_c", "brier_t", "sel_acc80_c", "sel_acc80_t", "conf_mean_c", "conf_mean_t", "d_logp", "ci90_lo", "ci90_hi",
              "flip", "aa_flip", "para_signs", "tok_c", "tok_t", "tok_ratio", "promote", "harm", "promote_floor", "harm_floor",
              "cost_usd", "hypothesis"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in out:
            s = dict(s); s["para_signs"] = json.dumps(s["para_signs"]); w.writerow(s)
    base_rows = [r for ns in nss for r in lr_baseline(ns)]
    with BASE_OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(base_rows[0])); w.writeheader(); w.writerows(base_rows)
    for r in base_rows:
        print(f"  LR  {r['dataset']:<9} P={r['pool_per_class']:<4} acc {r['acc']:.3f} macroF1 {r['macro_f1']:.3f} Brier {r['brier']:.3f}")
    print(f"spent so far ${cache.total_spend():.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="tweetfin,ledgar,tickq,cfpb")
    ap.add_argument("--pools", default="1,5,20,100")
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if not (a.dry or a.live):
        a.dry = True
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
