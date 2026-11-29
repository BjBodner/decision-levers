"""N84: strong local baselines on the SAME pools and dev items as the Jev arms (no API calls, $0).

For each dataset and pool size P (labelled examples per class) it reports accuracy, macro-F1, Brier and selective
accuracy at 80% coverage for:
  knn_tfidf / knn_dense : retriever-only distance-weighted vote over the 5 nearest pool items (no model)
  lr_tfidf / lr_dense   : logistic regression on TF-IDF / dense embeddings (BAAI/bge-small-en-v1.5 via fastembed)
  lr_dense_cal          : lr_dense with temperature scaling fitted on cross-validated pool predictions (P >= 5)

    python experiments/analysis_baselines_r6.py [--datasets tweetfin,ledgar,tickq,cfpb,b77_20,clinc]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jev_prompt_lab.datasets import prod, public            # noqa: E402
from jev_prompt_lab.stages.prodtransfer import NS, macro_f1  # noqa: E402

OUT = ROOT / "experiments" / "results" / "baselines_r6.csv"
POOLS = (1, 5, 20, 100)
_EMB = None


def embed(texts: list[str]) -> np.ndarray:
    global _EMB
    if _EMB is None:
        from fastembed import TextEmbedding
        _EMB = TextEmbedding("BAAI/bge-small-en-v1.5")
    v = np.array(list(_EMB.embed(texts, batch_size=64)), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)


def namespace(name: str) -> dict:
    if name in prod.BUILDERS:
        return prod.BUILDERS[name](n_test=400)
    if name.startswith("b77s"):
        return prod.b77_subset(int(name[4:]), n_test=400)
    if name == "b77full":
        return prod.b77_subset(None, n_test=400)
    if name == "b77_20":
        from jev_prompt_lab.types import Request
        import json
        sel = json.load(open(ROOT / "registry" / "datasets" / "banking77_20.json", encoding="utf-8"))
        intents = sel["intents"]
        items = public.banking77(300, 0, "dev", intents)
        pool = public.example_pool(per_class=100, seed=0, intents=intents)
        return {"name": "b77_20", "opts": intents, "instr": ["What is the customer asking about?"] * 2, "pool": pool, "items": items}
    if name == "clinc":
        opts, pool = public.clinc_pool(per_class=100, seed=0)
        items = public.clinc150(300, 0, "dev")
        return {"name": "clinc", "opts": opts, "instr": ["What does the user want?"] * 2, "pool": pool, "items": items}
    raise KeyError(name)


def temp_scale(logits_cv: np.ndarray, y: np.ndarray) -> float:
    best, bt = 1e9, 1.0
    for T in np.exp(np.linspace(np.log(0.2), np.log(20), 60)):
        z = logits_cv / T
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        nll = -np.log(p[np.arange(len(y)), y].clip(1e-9)).mean()
        if nll < best:
            best, bt = nll, T
    return bt


def metrics(proba: np.ndarray, classes: list[str], gold: list[str]) -> dict:
    pred = [classes[i] for i in proba.argmax(1)]
    conf = proba.max(1)
    ok = np.array([a == b for a, b in zip(pred, gold)])
    order = np.argsort(-conf)
    k80 = max(1, int(0.8 * len(order)))
    y = np.array([[c == g for c in classes] for g in gold], dtype=float)
    return {"acc": float(ok.mean()), "macro_f1": macro_f1(pred, gold), "brier": float(((proba - y) ** 2).sum(1).mean()),
            "sel_acc80": float(ok[order[:k80]].mean())}


def knn_vote(sim: np.ndarray, labels: list[str], classes: list[str], k: int = 5) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    out = np.full((sim.shape[0], len(classes)), 1e-3)
    for j in range(sim.shape[0]):
        for i in np.argsort(-sim[j])[:k]:
            out[j, idx[labels[i]]] += max(sim[j, i], 0.0)
    return out / out.sum(1, keepdims=True)


def run(name: str) -> list[dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    d = namespace(name)
    ns = NS(d)
    gold = [i.gold for i in ns.items]
    texts_test = [i.request.state for i in ns.items]
    Xt_tf = ns.tf.transform(texts_test)
    E_test = embed(texts_test)
    rows = []
    for P in POOLS:
        labels, texts, mat = ns.pool(P)
        if len(set(labels)) < 2:
            continue
        E = embed(texts)
        classes = sorted(set(labels))
        res = {}
        res["knn_tfidf"] = knn_vote((Xt_tf @ mat.T).toarray(), labels, classes)
        res["knn_dense"] = knn_vote(E_test @ E.T, labels, classes)
        for tag, Xtr, Xte in (("tfidf", mat, Xt_tf), ("dense", E, E_test)):
            clf = LogisticRegression(max_iter=3000, C=10.0).fit(Xtr, labels)
            pr = np.zeros((Xte.shape[0], len(classes)))
            pr[:, [classes.index(c) for c in clf.classes_]] = clf.predict_proba(Xte)
            res[f"lr_{tag}"] = pr
            if tag == "dense" and P >= 5:
                cv = min(5, min(labels.count(c) for c in classes))
                if cv >= 2:
                    dec = cross_val_predict(LogisticRegression(max_iter=3000, C=10.0), Xtr, labels, cv=cv, method="decision_function")
                    if dec.ndim == 2 and dec.shape[1] == len(classes):
                        T = temp_scale(dec, np.array([classes.index(c) for c in labels]))
                        z = clf.decision_function(Xte) / T
                        z = z - z.max(1, keepdims=True)
                        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
                        pr2 = np.zeros_like(pr); pr2[:, [classes.index(c) for c in clf.classes_]] = p
                        res["lr_dense_cal"] = pr2
        for m, proba in res.items():
            r = {"dataset": name, "pool_per_class": P, "model": m, "n_pool": len(labels), "n_test": len(gold)}
            r.update(metrics(proba, classes, gold))
            rows.append(r)
            print(f"{name:<9} P={P:<4} {m:<13} acc {r['acc']:.3f} mF1 {r['macro_f1']:.3f} Brier {r['brier']:.3f} sel80 {r['sel_acc80']:.3f}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="tweetfin,ledgar,tickq,cfpb,b77_20,clinc")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out_path = Path(a.out)
    allrows = []
    for nm in a.datasets.split(","):
        allrows += run(nm.strip())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
