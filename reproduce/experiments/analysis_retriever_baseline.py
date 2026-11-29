"""Is Jev+retrieved-examples just the retriever? Classic classifiers on the SAME pool and the SAME 300 dev items
(local, free; no API). Reports accuracy and mean log-prob of gold for comparison with the Jev arms."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_prompt_lab import techniques as TQ                                   # noqa: E402
from jev_prompt_lab.config import load_env                                    # noqa: E402


def main() -> None:
    load_env()
    ctx = TQ.build_ctx()
    intents = ctx["intents"]
    X_pool = np.vstack([0]) if False else None
    from scipy.sparse import vstack
    from sklearn.linear_model import LogisticRegression
    X = vstack([ctx["pool_vec"][c] for c in intents])
    y = np.array([i for i, c in enumerate(intents) for _ in ctx["pool_big"][c]])
    items = ctx["b77_20"]
    Xq = ctx["tfidf"].transform([it.request.state for it in items])
    gold = np.array([intents.index(it.gold) for it in items])
    sims = (Xq @ X.T).toarray()
    print(f"pool={X.shape[0]} train texts ({X.shape[0]/len(intents):.0f}/class), queries={len(items)}")
    print(f"{'method':<34}{'acc':>7}   (Jev arms on the same items: bare .663 | fixed k=9 .877 | kNN k=3 .908 | global-kNN m=20 .905)")
    for k in (1, 5, 20):
        votes = np.zeros((len(items), len(intents)))
        for i in range(len(items)):
            for j in np.argsort(-sims[i])[:k]:
                votes[i, y[j]] += sims[i, j]
        print(f"{'TF-IDF kNN vote k=' + str(k):<34}{(votes.argmax(1) == gold).mean():>7.3f}")
    for C in (10, 100):
        lr = LogisticRegression(C=C, max_iter=2000).fit(X, y)
        p = lr.predict_proba(Xq)
        print(f"{'TF-IDF logistic regression C=' + str(C):<34}{(p.argmax(1) == gold).mean():>7.3f}"
              f"   mean log p_gold {np.mean(np.log(np.maximum(p[np.arange(len(gold)), gold], 0.005))):+.3f}")
    # Complementarity: average Jev(global kNN m=40) with the logistic regression (cache only for Jev; no new calls).
    import asyncio
    from jev_prompt_lab.cache import Cache
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.screen import run_technique
    from jev_prompt_lab.analysis import metrics as M
    cache = Cache(data_dir() / "cache.sqlite")
    spend0 = cache.total_spend()
    rows, _, _ = asyncio.run(run_technique(TQ.BY_ID["F_gk40"], ctx, items, cache))
    assert abs(cache.total_spend() - spend0) < 1e-9, "analysis must not call the API"
    lr = LogisticRegression(C=100, max_iter=2000).fit(X, y)
    idx = {it.id: i for i, it in enumerate(items)}
    pj, pl, gs, pb = [], [], [], []
    for r in rows:
        if r["para"] != 0:
            continue
        i = idx[r["item"]]
        pj.append(r["pt"]); pb.append(r["pc"]); gs.append(r["gold"])
        pl.append(dict(zip(intents, lr.predict_proba(Xq[i])[0])))
    mix = lambda w: [{k: w * a[k] + (1 - w) * b[k] for k in a} for a, b in zip(pj, pl)]
    print(f"\n{'combination (para 0)':<34}{'acc':>7}{'Brier':>8}{'mean log p_gold':>17}")
    lg = lambda ps: np.mean([np.log(max(p[g], 0.005)) for p, g in zip(ps, gs)])
    for name, ps in (("Jev bare", pb), ("Jev + global-kNN m=40", pj), ("TF-IDF LR (C=100)", pl),
                     ("average Jev-gkNN + LR (w=.5)", mix(0.5)), ("0.7 Jev + 0.3 LR", mix(0.7))):
        print(f"{name:<34}{M.accuracy(ps, gs):>7.3f}{M.mean_brier(ps, gs):>8.3f}{lg(ps):>17.3f}")
    both = sum(1 for a, b, g in zip(pj, pl, gs) if max(a, key=a.get) == g and max(b, key=b.get) == g)
    onlyj = sum(1 for a, b, g in zip(pj, pl, gs) if max(a, key=a.get) == g and max(b, key=b.get) != g)
    onlyl = sum(1 for a, b, g in zip(pj, pl, gs) if max(a, key=a.get) != g and max(b, key=b.get) == g)
    print(f"correct: both {both}, only Jev {onlyj}, only LR {onlyl}, neither {len(gs) - both - onlyj - onlyl}")


if __name__ == "__main__":
    main()
