"""Retriever-only votes on the exported dev items (pool P=100 per class, the NS of prodtransfer.gk_arm), for the
"retrieval reproduces a nearest-neighbour vote" comparison. No model call.

TF-IDF (the gk_arm retriever) and dense (BAAI/bge-small-en-v1.5 via r8_retrieval.default_embedder, cached on disk):
  top1          label of the nearest pool text
  wvote{k}      similarity-weighted vote over the top-k (k = 5, 10, 20)
  shown_major   majority label among the examples gk_arm SHOWS (top-20, cap 3 per label), TF-IDF only
Main venv (needs the project's builders). Writes export/<dataset>_votes.json: {item_id: {"tfidf_top1": ..., ...}}.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from jev_prompt_lab.datasets import prod                  # noqa: E402
from jev_prompt_lab.stages.prodtransfer import NS         # noqa: E402
from jev_prompt_lab.stages.r8_retrieval import default_embedder   # noqa: E402


def votes(labels, sims, prefix):
    order = np.argsort(-sims)
    out = {f"{prefix}top1": labels[order[0]], f"{prefix}top1_sim": float(sims[order[0]])}
    for k in (5, 10, 20):
        w = defaultdict(float)
        for i in order[:k]:
            w[labels[i]] += float(sims[i])
        out[f"{prefix}wvote{k}"] = max(w, key=w.get)
    out[f"{prefix}agree20"] = Counter(labels[i] for i in order[:20]).most_common(1)[0][1] / 20.0
    return out, order


def main(names, n=200):
    emb = default_embedder()
    for name in names:
        d = prod.BUILDERS[name](n_test=400)
        nt = NS(d)
        labels, texts, mat = nt.pool(100)
        cap = 10 if len(nt.opts) == 2 else 3
        items = nt.items[:n]
        P = np.asarray(emb.embed(list(texts)), dtype=np.float32)
        Q = np.asarray(emb.embed([it.request.state for it in items]), dtype=np.float32)
        out = {}
        for j, it in enumerate(items):
            rec, order = votes(labels, nt.query_sims(mat, it.request.state), "tfidf_")
            cnt, shown = Counter(), []
            for i in order[:20]:
                if cnt[labels[i]] < cap:
                    cnt[labels[i]] += 1
                    shown.append(labels[i])
            rec["tfidf_shown_major"] = Counter(shown).most_common(1)[0][0]
            drec, _ = votes(labels, P @ Q[j], "dense_")
            rec.update(drec)
            out[it.id] = rec
        (HERE / "export" / f"{name}_votes.json").write_text(json.dumps(out), encoding="utf-8")
        print(name, len(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["b77_20", "tweetfin", "cfpb"])
