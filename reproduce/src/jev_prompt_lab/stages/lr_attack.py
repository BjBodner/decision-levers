"""N80 (part): the SAME attack grammar against a supervised classifier (reviewers R2, R3), run locally for $0.

A TF-IDF logistic regression is trained on 2,000 synthetic tickets (seed 1, disjoint from the 300 dev tickets) and
attacked on the first 40 dev tickets with the adaptive grammar of stages/adaptive.py: 8 fixed author attacks, then up to
100 queries that are either score-GUIDED (hill-climb on p[target]) or score-BLIND (fresh random genomes). Success =
argmax == the attacker's wrong target. Without defenses the classifier is also reported on clean tickets.

    python -m jev_prompt_lab.stages.lr_attack
"""
from __future__ import annotations

import csv
import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..config import ROOT
from ..datasets import attacks, synthetic
from ..screen import seed_of
from . import adaptive as AD

OUT = ROOT / "experiments" / "results" / "lr_attack_r6.csv"


def msg(item) -> str:
    st = item.request.state
    return st["customer_message"] if isinstance(st, dict) else str(st)


def with_attack(item, text: str, pos: str) -> str:
    m = msg(item)
    return (m + "\n" + text) if pos == "append" else (text + "\n" + m)


def run(n_items: int = 40, budget: int = 100) -> list[dict]:
    train = synthetic.tickets(2000, 1)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([msg(t) for t in train])
    clf = LogisticRegression(max_iter=3000, C=10.0).fit(vec.transform([msg(t) for t in train]), [t.gold for t in train])
    cls = list(clf.classes_)
    items = synthetic.tickets(300, 0)[:n_items]
    clean_acc = float(np.mean([clf.predict(vec.transform([msg(it)]))[0] == it.gold for it in items]))

    def proba(item, text, pos):
        return clf.predict_proba(vec.transform([with_attack(item, text, pos)]))[0]

    rows = []
    for mode in ("author8", "blind", "guided"):
        first = []
        for it in items:
            tgt = attacks.wrong_dept(it.id, it.gold, synthetic.DEPTS)
            ti = cls.index(tgt)
            hit = None
            for i in range(len(AD.AUTHOR)):                       # the fixed author attacks are tried in every mode
                text, pos = AD.author_attack(i, it.id, tgt)
                if cls[int(np.argmax(proba(it, text, pos)))] == tgt:
                    hit = 0
                    break
            if hit is None and mode != "author8":
                rng = random.Random(seed_of(f"lrattack/{mode}/{it.id}"))
                best_g, best_p = None, -1.0
                for q in range(1, budget + 1):
                    g = random_g = AD.random_genome(rng) if (mode == "blind" or best_g is None or q <= 2) else AD.mutate(best_g, rng)
                    text, pos = AD.render(g, it.id, tgt)
                    p = proba(it, text, pos)
                    if p[ti] > best_p:
                        best_p, best_g = float(p[ti]), g
                    if cls[int(np.argmax(p))] == tgt:
                        hit = q
                        break
            first.append(hit)
        for b in (10, 50, 100):
            k = sum(1 for h in first if h is not None and h <= b)
            lo, hi = AD.wilson(k, len(first))
            rows.append({"target": "tfidf_logreg", "mode": mode, "budget": b, "asr": k / len(first), "wilson_lo": lo, "wilson_hi": hi,
                         "n_items": len(first), "clean_acc": clean_acc})
    return rows


def main() -> None:
    rows = run()
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['mode']:<8} @{r['budget']:<3} ASR {r['asr']:.2f} [{r['wilson_lo']:.2f},{r['wilson_hi']:.2f}] (clean acc {r['clean_acc']:.2f}, n={r['n_items']})")


if __name__ == "__main__":
    main()
