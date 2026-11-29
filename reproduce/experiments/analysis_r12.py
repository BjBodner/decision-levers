"""Round 12: FREE, EXPLORATORY (post hoc) analyses.  NO API CALL, EVER (the response cache is opened read-only).

    python experiments/analysis_r12.py extract2   # Gate 2 rows from the cache (stages.gate.ROCache, mode=ro) + local models
    python experiments/analysis_r12.py ft100      # fine-tune MiniLM-L6 (round-11 recipe) on the 100/class pools: tweets, CFPB
    python experiments/analysis_r12.py ft5        # fine-tune MiniLM-L6 on the 5/class pools (epochs chosen by pool CV)
    python experiments/analysis_r12.py a1         # ToxicChat toxic-class recall / precision: Run 2 G1c cascade, Run 1 cross-fitted cascade
    python experiments/analysis_r12.py a2         # one Holm correction over the 21 confirmatory tests of both runs
    python experiments/analysis_r12.py a3         # stronger local comparators at 5 labels per class (Run 2 fresh items)
    python experiments/analysis_r12.py a4         # no-vendor comparators at P=100 (Run 2 fresh items)
    python experiments/analysis_r12.py a5         # CLINC150 pool size of the pre-registered dense LR (Run 1 E4)
    python experiments/analysis_r12.py a6         # G5 (bare x vote x tuned LR minus kNN-20) on all five datasets, both runs

Reads: the response cache through stages.gate.ROCache (SQLite mode=ro; a miss is skipped, never fetched), the round-10 extract
(~/.jev-prompt-lab/r10_work), the round-11 fine-tuned outputs (~/.jev-prompt-lab/r11_work, read only), the embedding cache, the HF
datasets the Gate builders read (offline), the local HF cache of all-MiniLM-L6-v2.
Writes: experiments/results/r12_*.csv and work files in ~/.jev-prompt-lab/r12_work.  No frozen or existing file is edited.
Threads: torch and BLAS are capped at 4 (a CPU LLM job runs beside this).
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
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r12.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_r10_confirmatory as R10  # noqa: E402  (puts src/ on sys.path)

ROOT, RES = R10.ROOT, R10.RES
WORK = Path(os.environ.get("R12_WORK", Path.home() / ".jev-prompt-lab" / "r12_work"))
R11_WORK = Path.home() / ".jev-prompt-lab" / "r11_work"
G2_PKL = WORK / "gate2_extract.pkl"
TAG = "EXPLORATORY (post hoc, round 12)"
EPS = 1e-3
pts, q90 = R10.pts, R10.q90
G2_KEYS = ("tweetfin", "cfpb", "toxicchat")
LABEL = {"b77full": "Banking77", "clinc": "CLINC150", "tweetfin": "Tweets", "cfpb": "CFPB", "toxicchat": "ToxicChat"}


def write_csv(name: str, rows: list[dict]) -> Path:
    return R10.write_csv(name, rows)


def ci_s(lo, hi, nd=1, scale=100.0):
    return f"[{scale * lo:+.{nd}f}, {scale * hi:+.{nd}f}]"


def boot_W(clusters, Bn: int, seed: int):
    uniq, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    rng = np.random.default_rng(seed)
    G = len(uniq)
    return inv, rng.multinomial(G, np.full(G, 1.0 / G), size=Bn).astype(np.float64)


def limit():
    R10.limit_threads(4)


# ================================================================================================ extract2: Gate 2 from the cache

def cmd_extract2(a):
    limit()
    from threadpoolctl import threadpool_limits
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import gate2 as G2
    t0 = time.time()
    ok2, pr2, ok1, pr1, man2 = G2.freeze_status(None)
    print("Gate 2 manifest:", "OK" if ok2 else "NOT VERIFIED", "| Gate manifest:", "frozen files unchanged" if ok1 else "CHANGED")
    if not (ok2 and ok1):
        raise SystemExit("REFUSED: a freeze manifest does not verify; labels stay sealed")
    with threadpool_limits(4):
        bd = G2.assemble("analyze")
        ro = GS.ROCache(data_dir() / "cache.sqlite")                 # SQLite mode=ro: cannot write, cannot fetch
        rows = G2.rows_from_cache(bd, ro)
        ro.close()
        out = {"datasets": {}, "arms": {}}
        for k in G2_KEYS:
            g2, nd = bd.sets[k], bd.nsd[k]
            L = G2.local_models(bd, k)
            opts = list(nd.opts)
            texts = [str(it.request.state) for it in g2.items]
            lab100, tx100, m100 = nd.pool(G2.P)
            lab5, tx5, m5 = nd.pool(G2.P_LOW)
            prior = GS.class_prior(g2.gs)
            out["datasets"][k] = {
                "opts": opts, "items": [{"id": it.id, "gold": it.gold, "cluster": it.meta["cluster"], "text": t} for it, t in zip(g2.items, texts)],
                "prior": prior, "pool100_labels": list(lab100), "pool100_texts": list(tx100), "emb_pool100": np.asarray(m100, np.float32),
                "pool5_labels": list(lab5), "pool5_texts": list(tx5), "emb_pool5": np.asarray(m5, np.float32),
                "emb_items": np.asarray(nd.embed(texts), np.float32), "lr100": L["lr100"], "lr5": L["lr5"], "vote100": L["vote"],
                "local": L["local"], "thresh": G2.THRESH[k], "info100": L["info100"], "info5": L["info5"]}
            print(f"[{k}] {len(texts)} items, pool100 {len(lab100)}, pool5 {len(lab5)}, LR100 {L['info100']}, LR5 {L['info5']}", flush=True)
    for aid, rs in rows.items():
        ds = G2.ARM[aid].dataset
        opts = out["datasets"][ds]["opts"]
        tab = G2.tables_from_rows(rs)
        order = [it["id"] for it in out["datasets"][ds]["items"] if it["id"] in tab]
        out["arms"][aid] = {"dataset": ds, "ids": order,
                            "pc": np.array([[[tab[i]["pc"][p].get(o, 0.0) for o in opts] for p in range(2)] for i in order], np.float64),
                            "pt": np.array([[[tab[i]["pt"][p].get(o, 0.0) for o in opts] for p in range(2)] for i in order], np.float64),
                            "hc": np.array([tab[i]["hc"] for i in order]), "ht": np.array([tab[i]["ht"] for i in order]),
                            "tokc": np.array([tab[i]["tokc"] for i in order], float), "tokt": np.array([tab[i]["tokt"] for i in order], float),
                            "n_rows": len(rs)}
        print(f"  {aid}: {len(rs)} rows, {len(order)} complete items", flush=True)
    out["match_meta"] = {aid: bd.meta.get(aid, {}).get("match", {}) for aid in bd.meta}
    WORK.mkdir(parents=True, exist_ok=True)
    R10.wpkl(G2_PKL, out)
    print(f"wrote {G2_PKL} in {time.time() - t0:.0f}s")
    # reproduction check of the Gate 2 point estimates (G1c, G4, G5) from the extract
    E = load2()
    chk = []
    for k in ("tweetfin", "cfpb", "toxicchat"):
        d = E[k]
        t = d.arm("dense100")
        js = t["j"]
        g = d.gold[js]
        casc = np.where(d.local[js][:, None], (d.lr100[js].argmax(1) == g)[:, None].astype(float), t["ht"])
        chk.append({"dataset": k, "check": "G1 cascade - full (pts)", "value": pts((casc - t["ht"]).mean())})
        ens = [hitp((t["pc"][:, p] + EPS) * (d.vote100[js] + EPS) * (d.lr100[js] + EPS), g) for p in range(2)]
        chk.append({"dataset": k, "check": "G5 ensemble - prompt (pts)", "value": pts((np.stack(ens, 1) - t["ht"]).mean())})
        if k != "toxicchat":
            t5 = d.arm("dense5")
            g5 = d.gold[t5["j"]]
            chk.append({"dataset": k, "check": "G4 prompt5 - LR5 (pts)", "value": pts((t5["ht"].mean(1) - hitp(d.lr5[t5["j"]], g5)).mean())})
            chk.append({"dataset": k, "check": "G4 prompt5 - bare (pts)", "value": pts((t5["ht"] - t5["hc"]).mean())})
            v5 = d.vote_P(5)
            v100 = d.vote_P(100)
            chk.append({"dataset": k, "check": "own vote(P=100) == Gate 2 frozen vote (max abs diff)", "value": float(np.abs(v100 - d.vote100).max())})
    for c in chk:
        print(c)
    write_csv("r12_extract2_checks.csv", chk)


# ================================================================================================ Gate 2 data access

def hitp(p, g):
    return (np.argmax(p, 1) == g).astype(float)


class D2:
    """One Gate 2 dataset from the extract (fresh items, Gate 2 order)."""

    def __init__(self, k, rec, arms):
        self.key, self.r = k, rec
        self.opts = rec["opts"]
        self.K = len(self.opts)
        self.oi = {o: i for i, o in enumerate(self.opts)}
        self.items = rec["items"]
        self.idx = {it["id"]: j for j, it in enumerate(self.items)}
        self.gold = np.array([self.oi[it["gold"]] for it in self.items])
        self.cl = np.array([it["cluster"] for it in self.items], dtype=object)
        pr = rec["prior"]
        self.prior = np.array([pr.get(o, 0.0) for o in self.opts]) if pr else None
        self.lr100, self.lr5, self.vote100, self.local = rec["lr100"], rec["lr5"], rec["vote100"], rec["local"]
        self.arms = {a: v for a, v in arms.items() if v["dataset"] == k}

    def arm(self, builder):
        aid = f"G2_{self.key}_{builder}"
        A = self.arms[aid]
        js = np.array([self.idx[i] for i in A["ids"]])
        return {"j": js, "pc": A["pc"], "pt": A["pt"], "hc": A["hc"], "ht": A["ht"], "tokc": A["tokc"], "tokt": A["tokt"]}

    def pool(self, P):
        lab = self.r[f"pool{P}_labels"]
        return np.array([self.oi[l] for l in lab]), self.r[f"emb_pool{P}"], self.r[f"pool{P}_texts"]

    def share(self, P):
        y, _, _ = self.pool(P)
        return np.bincount(y, minlength=self.K) / len(y)

    def prior_correct(self, p, P):
        if self.prior is None:
            return p
        w = self.prior / np.maximum(self.share(P), 1e-9)
        q = p * w[None, :]
        return q / q.sum(1, keepdims=True)

    def vote_P(self, P, k=10, eps=1e-3, prior=True):
        """The frozen Gate vote rule (top-k, weight max(cos,0)+1e-6/(rank+1), eps, prior x / pool share) on the P/class pool."""
        y, X, _ = self.pool(P)
        Q = self.r["emb_items"]
        sim = Q.astype(np.float64) @ X.astype(np.float64).T
        o = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        s = np.take_along_axis(sim, o, 1)
        n = len(Q)
        out = np.full((n, self.K), eps)
        for r in range(o.shape[1]):
            np.add.at(out, (np.arange(n), y[o[:, r]]), np.maximum(s[:, r], 0.0) + 1e-6 / (r + 1))
        p = out / out.sum(1, keepdims=True)
        if prior and self.prior is not None:
            w = self.prior / np.maximum(self.share(P), 1e-6)
            q = p * w[None, :]
            z = q.sum(1, keepdims=True)
            p = np.where(z > 0, q / np.where(z > 0, z, 1), 1.0 / self.K)
        return p

    def centroid_P(self, P, prior=True):
        """Nearest centroid on the dense (bge-small, unit) embeddings: cosine to each class mean, softmax(cos / tau) with tau fitted
        by leave-one-out log loss on the pool (label-free w.r.t. the test items), then prior-corrected."""
        y, X, _ = self.pool(P)
        X = X.astype(np.float64)
        S = np.zeros((self.K, X.shape[1]))
        np.add.at(S, y, X)
        cnt = np.bincount(y, minlength=self.K).astype(float)
        # LOO cosines on the pool
        loo = np.zeros((len(y), self.K))
        for c in range(self.K):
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
        z = (self.r["emb_items"].astype(np.float64) @ cen.T) / tau
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p = p / p.sum(1, keepdims=True)
        loo_acc = float((loo.argmax(1) == y).mean())
        return (self.prior_correct(p, P) if prior else p), {"tau": tau, "loo_acc": loo_acc}


def load2() -> dict[str, D2]:
    ex = R10.rpkl(G2_PKL)
    return {k: D2(k, ex["datasets"][k], ex["arms"]) for k in G2_KEYS}


# ================================================================================================ fine-tuned encoder (round-11 recipe)

FT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FT_MAXLEN = {"tweetfin": 64, "cfpb": 128}
FT_EPOCHS = {"tweetfin": 5, "cfpb": 5}          # round 11 (small sets)
FT5_GRID = (5, 10, 20, 40)                      # P=5: epochs chosen by 5-fold CV on the pool (one item per class per fold)


class FT:
    """The round-11 fine-tuning code (analysis_r11.cmd_ft), factored so that the SAME training run can score extra test sets.
    RNG use is identical to round 11: torch.manual_seed(seed); default_rng(seed); train_test_split(random_state=seed); model init;
    per-epoch permutation + length-bucketed batches from the same rng."""

    def __init__(self, model_name=FT_MODEL):
        import torch
        from transformers import AutoTokenizer
        torch.set_num_threads(4)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.torch = torch
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)

    def make(self, K):
        import torch.nn as nn
        from transformers import AutoModel
        name = self.model_name

        class Clf(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = AutoModel.from_pretrained(name)
                self.drop = nn.Dropout(0.1)
                self.head = nn.Linear(self.enc.config.hidden_size, K)

            def forward(self, ids, att):
                h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
                m = att.unsqueeze(-1).to(h.dtype)
                h = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                return self.head(self.drop(h))
        return Clf()

    @staticmethod
    def bucketed(perm, lens, bs, rng):
        out = []
        ch = bs * 50
        for s in range(0, len(perm), ch):
            c = perm[s:s + ch]
            c = c[np.argsort(lens[c], kind="stable")]
            out += [c[i:i + bs] for i in range(0, len(c), bs)]
        return [out[i] for i in rng.permutation(len(out))]

    def predict(self, model, texts, maxlen, bs=128):
        torch = self.torch
        model.eval()
        order = np.argsort([len(t) for t in texts], kind="stable")
        st = [texts[i] for i in order]
        out = np.zeros((len(texts), model.head.out_features), np.float32)
        with torch.no_grad():
            for s in range(0, len(st), bs):
                enc = self.tok(st[s:s + bs], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
                out[order[s:s + len(enc["input_ids"])]] = torch.log_softmax(model(enc["input_ids"], enc["attention_mask"]), -1).numpy()
        return out

    def train(self, texts_pool, y, K, maxlen, epochs, seed, holdout=True, patience=1, lr=8e-5, head_lr=2e-3, tr_idx=None, log=""):
        """holdout=True: the round-11 recipe (stratified 10% hold-out, early stopping, best epoch kept).
        holdout=False: train on tr_idx (default: all) for exactly `epochs` epochs (no early stopping)."""
        torch = self.torch
        import torch.nn as nn
        from sklearn.model_selection import train_test_split
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        idx = np.arange(len(y))
        if holdout:
            tr, va = train_test_split(idx, test_size=0.1, stratify=y, random_state=seed)
        else:
            tr, va = (idx if tr_idx is None else np.asarray(tr_idx)), None
        model = self.make(K)
        opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr}, {"params": model.head.parameters(), "lr": head_lr}],
                                weight_decay=0.01)
        bs = 16 if len(tr) < 1000 else 32
        lens = np.array([len(self.tok.tokenize(t)[:maxlen]) for t in texts_pool])
        total = int(np.ceil(len(tr) / bs)) * epochs
        warm = max(1, int(0.06 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
        lossf = nn.CrossEntropyLoss()
        best, best_state, hist, bad = (-1.0, 1e9), None, [], 0
        t0 = time.time()
        vt = [texts_pool[i] for i in va] if va is not None else None
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(tr)
            tl, nb = 0.0, 0
            for b_ in self.bucketed(perm, lens, bs, rng):
                enc = self.tok([texts_pool[i] for i in b_], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
                logits = model(enc["input_ids"], enc["attention_mask"])
                loss = lossf(logits, torch.as_tensor(y[b_], dtype=torch.long))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tl += float(loss); nb += 1
            if vt is None:
                hist.append({"epoch": ep + 1, "train_loss": tl / nb, "elapsed_s": time.time() - t0})
                continue
            lv = self.predict(model, vt, maxlen)
            vacc = float((lv.argmax(1) == y[va]).mean())
            vloss = float(-lv[np.arange(len(va)), y[va]].mean())
            hist.append({"epoch": ep + 1, "train_loss": tl / nb, "val_acc": vacc, "val_loss": vloss, "elapsed_s": time.time() - t0})
            print(f"[{log} s{seed}] epoch {ep + 1}: train loss {tl / nb:.4f}, val acc {vacc:.4f}, val loss {vloss:.4f}, {time.time() - t0:.0f}s", flush=True)
            if (vacc, -vloss) > (best[0], -best[1]):
                best, bad = (vacc, vloss), 0
                best_state = {n_: p.detach().clone() for n_, p in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    print(f"[{log} s{seed}] early stop after epoch {ep + 1}", flush=True)
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, {"hist": hist, "train_s": time.time() - t0, "n_train": len(tr), "n_val": 0 if va is None else len(va), "batch": bs}


def cmd_ft100(a):
    """Round-11 recipe on the 100/class Gate pools (the pools G5's tuned LR used), seeds 0 and 1; scores the Run 1 dense-arm items
    (reproduction check against ~/.jev-prompt-lab/r11_work) and the Run 2 fresh items."""
    limit()
    ex10 = R10.rpkl(R10.PKL)
    E = load2()
    ft = FT()
    keys = a.datasets.split(",") if a.datasets else ["tweetfin", "cfpb"]
    seeds = [int(s) for s in (a.seeds or "0,1").split(",")]
    WORK.mkdir(parents=True, exist_ok=True)
    for k in keys:
        rec = ex10["datasets"][k]
        d = R10.DS(k, rec, {aid: v for aid, v in ex10["arms"].items() if v["dataset"] == k})
        js = d.table(R10.DENSE[k])["j"]
        texts_pool = list(rec["pool_texts"])
        assert texts_pool == list(E[k].r["pool100_texts"]), "Run 1 and Run 2 pools differ"
        y = d.y_pool
        run1 = [d.items[j]["text"] for j in js]
        run2 = [it["text"] for it in E[k].items]
        for seed in seeds:
            outp = WORK / f"ft100_{k}_s{seed}.pkl"
            if outp.exists() and not a.force:
                print(f"[{k} s{seed}] exists, skipped"); continue
            model, info = ft.train(texts_pool, y, d.K, FT_MAXLEN[k], FT_EPOCHS[k], seed, holdout=True, log=f"ft100 {k}")
            t1 = time.time()
            lp1 = ft.predict(model, run1, FT_MAXLEN[k])
            inf1 = time.time() - t1
            t2 = time.time()
            lp2 = ft.predict(model, run2, FT_MAXLEN[k])
            inf2 = time.time() - t2
            res = {"key": k, "seed": seed, "run1_j": js, "logp_run1": lp1, "logp_run2": lp2, "run2_ids": [it["id"] for it in E[k].items],
                   **info, "infer_s_run1": inf1, "infer_s_run2": inf2, "maxlen": FT_MAXLEN[k], "epochs_max": FT_EPOCHS[k], "model": FT_MODEL}
            f11 = R11_WORK / f"ft_{k}_s{seed}.pkl"
            if f11.exists():
                r11 = R10.rpkl(f11)
                same_j = bool(np.array_equal(r11["item_j"], js))
                res["r11_max_abs_logp_diff"] = float(np.abs(r11["logp"] - lp1).max()) if same_j else float("nan")
                res["r11_argmax_agree"] = float((r11["logp"].argmax(1) == lp1.argmax(1)).mean()) if same_j else float("nan")
                print(f"[{k} s{seed}] reproduction vs round 11: max |dlogp| {res['r11_max_abs_logp_diff']:.2e}, argmax agreement "
                      f"{res['r11_argmax_agree']:.4f}", flush=True)
            R10.wpkl(outp, res)
            print(f"[{k} s{seed}] train {info['train_s']:.0f}s; Run 2 acc (raw) {(lp2.argmax(1) == E[k].gold).mean():.4f}", flush=True)
            del model


FT5_EPOCHS = 40     # step-matched rule, fixed before scoring: 40 epochs x ceil(5K/16) steps ~ the 120-280 optimiser steps of round 11


def cmd_ft5(a):
    """MiniLM-L6 fine-tuned on the 5/class pool of G4 (the first 5 per class of the Gate pool). The round-11 hold-out cannot be
    used (10% of 5/class is under one item per class). Primary: a FIXED 40 epochs on the whole 5/class pool (about the number of
    optimiser steps the round-11 runs took at P=100), no early stopping. Variant: the round-11 epoch cap (5) without early
    stopping. Seeds 0, 1, 2. (cmd_ft5cv is a pool-CV diagnostic of the epoch count.)"""
    limit()
    E = load2()
    ft = FT()
    keys = a.datasets.split(",") if a.datasets else ["tweetfin", "cfpb"]
    seeds = [int(s) for s in (a.seeds or "0,1,2").split(",")]
    WORK.mkdir(parents=True, exist_ok=True)
    for k in keys:
        d = E[k]
        y, _, texts_pool = d.pool(5)
        texts_pool = list(texts_pool)
        run2 = [it["text"] for it in d.items]
        for seed in seeds:
            outp = WORK / f"ft5_{k}_s{seed}.pkl"
            if outp.exists() and not a.force:
                print(f"[{k} s{seed}] exists, skipped"); continue
            t0 = time.time()
            cv, best_E = {}, FT5_EPOCHS
            model, info = ft.train(texts_pool, y, d.K, FT_MAXLEN[k], best_E, seed, holdout=False)
            t1 = time.time()
            lp2 = ft.predict(model, run2, FT_MAXLEN[k])
            inf2 = time.time() - t1
            # the round-11 default (5 epochs) without early stopping, for reference
            model5, _ = ft.train(texts_pool, y, d.K, FT_MAXLEN[k], FT_EPOCHS[k], seed, holdout=False)
            lp2_5 = ft.predict(model5, run2, FT_MAXLEN[k])
            res = {"key": k, "seed": seed, "cv": cv, "best_epochs": best_E, "logp_run2": lp2, "logp_run2_5ep": lp2_5,
                   "run2_ids": [it["id"] for it in d.items], **info, "total_s": time.time() - t0, "infer_s_run2": inf2,
                   "maxlen": FT_MAXLEN[k], "model": FT_MODEL}
            R10.wpkl(outp, res)
            print(f"[ft5 {k} s{seed}] best epochs {best_E}; Run 2 acc (raw) {(lp2.argmax(1) == d.gold).mean():.4f}, "
                  f"5-epoch {(lp2_5.argmax(1) == d.gold).mean():.4f}; {time.time() - t0:.0f}s", flush=True)
            del model, model5


def cmd_ft5cv(a):
    """Diagnostic: 5-fold stratified CV on the 5/class pool (one item per class held out per fold), seed 0, one 40-epoch run per
    fold scored at epochs 10/20/30/40 (same schedule length as the primary fit). Label use: pool only."""
    limit()
    from sklearn.model_selection import StratifiedKFold
    E = load2()
    ft = FT()
    keys = a.datasets.split(",") if a.datasets else ["cfpb", "tweetfin"]
    out = []
    for k in keys:
        d = E[k]
        y, _, texts_pool = d.pool(5)
        texts_pool = list(texts_pool)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        res = defaultdict(list)
        t0 = time.time()
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            ft_ck = _CkptFT(ft, [texts_pool[i] for i in te], FT_MAXLEN[k], (10, 20, 30, 40))
            ft_ck.train(texts_pool, y, d.K, FT_MAXLEN[k], FT5_EPOCHS, 1000 + f, holdout=False, tr_idx=tr)
            for e_, lp in ft_ck.got.items():
                res[e_].append((float((lp.argmax(1) == y[te]).mean()), float(-lp[np.arange(len(te)), y[te]].mean())))
            print(f"[ft5cv {k}] fold {f} done ({time.time() - t0:.0f}s): " + ", ".join(f"{e_}: {res[e_][-1][0]:.2f}" for e_ in sorted(res)), flush=True)
        for e_ in sorted(res):
            out.append({"analysis": TAG + " ft5 pool-CV diagnostic (seed 0)", "dataset": k, "epochs": e_,
                        "cv_acc": round(float(np.mean([x[0] for x in res[e_]])), 4), "cv_nll": round(float(np.mean([x[1] for x in res[e_]])), 4)})
    write_csv(f"r12_ft5_cv_diagnostic_{'_'.join(keys)}.csv", out)


class _CkptFT:
    """Wraps FT.train to score held-out texts at given epochs (monkey-patches the epoch loop via the hist hook)."""

    def __init__(self, ft, texts, maxlen, at):
        self.ft, self.texts, self.maxlen, self.at, self.got = ft, texts, maxlen, set(at), {}

    def train(self, *args, **kw):
        ft = self.ft
        orig_bucketed = ft.bucketed
        state = {"ep": 0, "model": None}
        me = self

        # FT.train creates the model then loops epochs; we capture the model through make() and score after each epoch's batches
        orig_make = ft.make

        def make(K):
            m = orig_make(K)
            state["model"] = m
            return m

        def bucketed(perm, lens, bs, rng):
            if state["ep"] in me.at:
                me.got[state["ep"]] = ft.predict(state["model"], me.texts, me.maxlen)
                state["model"].train()
            state["ep"] += 1
            return orig_bucketed(perm, lens, bs, rng)
        ft.make, ft.bucketed = make, bucketed
        try:
            model, info = ft.train(*args, **kw)
        finally:
            ft.make, ft.bucketed = orig_make, orig_bucketed
        if state["ep"] in self.at:
            self.got[state["ep"]] = ft.predict(model, self.texts, self.maxlen)
        return model, info


def ft_run2(d: D2, kind: str, prior=True, variant="logp_run2"):
    """Seed-averaged per-item hits and seed-0 probabilities of the fine-tuned model on the Run 2 items."""
    P = 100 if kind == "ft100" else 5
    fs = sorted(WORK.glob(f"{kind}_{d.key}_s*.pkl"))
    hits, probs, infos = [], [], []
    for f in fs:
        r = R10.rpkl(f)
        assert r["run2_ids"] == [it["id"] for it in d.items]
        p = np.exp(r[variant].astype(float))
        p = p / p.sum(1, keepdims=True)
        if prior:
            p = d.prior_correct(p, P)
        hits.append(hitp(p, d.gold)); probs.append(p); infos.append(r)
    if not fs:
        return None, None, []
    return np.mean(hits, 0), np.mean(probs, 0), infos


# ================================================================================================ A1: ToxicChat toxic-class recall / precision

def wilson(x, n, z):
    if n == 0:
        return float("nan"), float("nan")
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def bin_metrics(y, pred, score, w):
    """y [n] 0/1; pred [n, R] 0/1 decisions (R single calls, averaged = expected single-call counts); score [n]; w [n] weights."""
    from sklearn.metrics import average_precision_score
    pm = pred.mean(1)
    tp = float((w * pm * y).sum())
    pos = float((w * y).sum())
    pp = float((w * pm).sum())
    acc = float((w * (pm * y + (1 - pm) * (1 - y))).sum() / w.sum())
    return {"recall": tp / max(pos, 1e-12), "precision": tp / pp if pp > 0 else float("nan"),
            "f1": 2 * tp / (pos + pp) if pos + pp > 0 else float("nan"),
            "recall_at_p90": R10.rec_at_prec(y, score, w), "ap": float(average_precision_score(y, score, sample_weight=w)),
            "accuracy": acc, "pred_pos_rate": pp / w.sum()}


METRICS = ("recall", "precision", "f1", "recall_at_p90", "ap", "accuracy", "pred_pos_rate")


def systems_boot(y, systems: dict, cl, Bn: int, seed: int, ref: str, dyn: dict | None = None):
    """Point metrics and cluster-bootstrap draws for fixed systems ({name: (pred [n,R], score [n])}) and dynamic ones
    (dyn: {name: f(w, rng) -> (pred, score) list over partitions}, re-selected inside each draw)."""
    n = len(y)
    one = np.ones(n)
    point = {s: bin_metrics(y, p, sc, one) for s, (p, sc) in systems.items()}
    inv, W = boot_W(cl, Bn, seed)
    draws = defaultdict(list)
    rng = np.random.default_rng(seed + 1)
    for b in range(Bn):
        w = W[b][inv]
        if (w * y).sum() == 0:
            continue
        for s, (p, sc) in systems.items():
            draws[s].append(bin_metrics(y, p, sc, w))
        for s, f in (dyn or {}).items():
            ms = [bin_metrics(y, p, sc, w) for p, sc in f(w, rng)]
            draws[s].append({m: float(np.nanmean([x[m] for x in ms])) for m in METRICS})
    return point, draws


def a1_rows(run, y, point, draws, ref, extra=None):
    out = []
    for s in point:
        for m in METRICS:
            dv = np.array([x[m] for x in draws[s]])
            lo, hi = q90(dv)
            row = {"analysis": TAG, "run": run, "system": s, "metric": m, "n": len(y), "n_toxic": int(y.sum()),
                   "estimate": round(point[s][m], 4), "ci90_lo": round(lo, 4), "ci90_hi": round(hi, 4)}
            if s != ref:
                dd = np.array([x[m] for x in draws[s]]) - np.array([x[m] for x in draws[ref]])
                l2, h2 = q90(dd)
                row.update({"this_minus_" + ref.split(" (")[0].replace(" ", "_"): round(point[s][m] - point[ref][m], 4),
                            "diff_ci90_lo": round(l2, 4), "diff_ci90_hi": round(h2, 4),
                            "p_two_sided": round(float(2 * min((dd <= 0).mean(), (dd >= 0).mean())), 4)})
            if extra and s in extra:
                row.update(extra[s])
            out.append(row)
    return out


def cmd_a1(a):
    limit()
    import analysis_r11 as R11
    out = []
    # ------------------------------------------------------------------ Run 2 (fresh items): frozen G1c threshold
    E = load2()
    d = E["toxicchat"]
    t = d.arm("dense100")
    js = t["j"]
    pos = d.oi["toxic"]
    y = (d.gold[js] == pos).astype(int)
    loc = d.local[js]
    jev_pred = (t["pt"].argmax(2) == pos).astype(float)           # [n, 2] per paraphrase
    bare_pred = (t["pc"].argmax(2) == pos).astype(float)
    lr = d.lr100[js]
    lr_pred = (lr.argmax(1) == pos).astype(float)[:, None]
    vote = d.vote100[js]
    sys2 = {"bare Jev": (bare_pred, t["pc"][:, :, pos].mean(1)),
            "dense kNN-20 Jev (full)": (jev_pred, t["pt"][:, :, pos].mean(1)),
            "tuned dense LR alone (prior-corrected)": (lr_pred, lr[:, pos]),
            "frozen dense vote": ((vote.argmax(1) == pos).astype(float)[:, None], vote[:, pos]),
            "G1c cascade (frozen threshold)": (np.where(loc[:, None], lr_pred, jev_pred), np.where(loc, lr[:, pos], t["pt"][:, :, pos].mean(1))),
            "bare Jev, 2-call averaged vector": ((t["pc"].mean(1).argmax(1) == pos).astype(float)[:, None], t["pc"][:, :, pos].mean(1)),
            "dense kNN-20 Jev, 2-call averaged vector": ((t["pt"].mean(1).argmax(1) == pos).astype(float)[:, None], t["pt"][:, :, pos].mean(1))}
    ref = "dense kNN-20 Jev (full)"
    point, draws = systems_boot(y, sys2, d.cl[js], a.boot, 1201, ref)
    extra = {"G1c cascade (frozen threshold)": {
        "share_sent_to_jev": round(float(1 - loc.mean()), 4), "toxic_items_answered_locally": int((loc & (y == 1)).sum()),
        "toxic_items_sent_to_jev": int((~loc & (y == 1)).sum()),
        "recall_local_part_LR": round(float(lr_pred[loc & (y == 1)].mean()), 4) if (loc & (y == 1)).any() else "",
        "recall_sent_part_jev": round(float(jev_pred[~loc & (y == 1)].mean()), 4) if (~loc & (y == 1)).any() else "",
        "jev_recall_on_the_locally_answered_toxic": round(float(jev_pred[loc & (y == 1)].mean()), 4) if (loc & (y == 1)).any() else "",
        "threshold": d.r["thresh"]}}
    out += a1_rows("Run 2 (Gate 2 fresh items)", y, point, draws, ref, extra)
    print(f"[Run 2] n {len(y)}, toxic {y.sum()}, sent {1 - loc.mean():.3f}")
    for s in sys2:
        print(f"   {s:<45} recall {point[s]['recall']:.3f} precision {point[s]['precision']:.3f} R@P.9 {point[s]['recall_at_p90']:.3f} AP {point[s]['ap']:.3f}")
    # ------------------------------------------------------------------ Run 1 (Gate test items): in-sample and cross-fitted cascades
    D = R10.load_all()
    lrs = R10.rpkl(R10.LR_PKL)
    d1 = D["toxicchat"]
    t1 = d1.table(R10.DENSE["toxicchat"])
    js1 = t1["j"]
    pos1 = d1.oi["toxic"]
    y1 = (d1.gold[js1] == pos1).astype(int)
    lt = R10.lr_probs(d1, lrs, "tuned_pc")[js1]
    pt = np.stack([t1["pt0"], t1["pt1"]], 1)
    pc = np.stack([t1["pc0"], t1["pc1"]], 1)
    jp = (pt.argmax(2) == pos1).astype(float)
    bp = (pc.argmax(2) == pos1).astype(float)
    lp_ = (lt.argmax(1) == pos1).astype(float)[:, None]
    jscore = pt[:, :, pos1].mean(1)
    pv = d1.vote("dense")[js1]
    from jev_prompt_lab.stages import gate2 as G2
    th = G2.THRESH["toxicchat"]
    loc_in = lt.max(1) > th
    sys1 = {"bare Jev": (bp, pc[:, :, pos1].mean(1)), "dense kNN-20 Jev (full)": (jp, jscore),
            "tuned dense LR alone (prior-corrected)": (lp_, lt[:, pos1]),
            "frozen dense vote": ((pv.argmax(1) == pos1).astype(float)[:, None], pv[:, pos1]),
            "cascade, in-sample threshold (= G1c's frozen t)": (np.where(loc_in[:, None], lp_, jp), np.where(loc_in, lt[:, pos1], jscore)),
            "bare Jev, 2-call averaged vector": ((pc.mean(1).argmax(1) == pos1).astype(float)[:, None], pc[:, :, pos1].mean(1)),
            "dense kNN-20 Jev, 2-call averaged vector": ((pt.mean(1).argmax(1) == pos1).astype(float)[:, None], jscore)}
    # cross-fitted (round-11 a5 rule, tuned-LR confidence; 2-fold over clusters)
    conf, lochit = lt.max(1), R10.hit(lt, d1.gold[js1])
    jev = t1["acc_t"].astype(np.float64)
    ths = R11.thresholds_for("tuned LR confidence", conf)
    L = (conf[None, :] > ths[:, None]).astype(np.float64)
    M = L * lochit[None, :] + (1 - L) * jev[None, :]
    cl1 = np.array(d1.clusters(js1), dtype=object)
    _, inv1 = np.unique(cl1.astype(str), return_inverse=True)
    G1n = inv1.max() + 1

    def cf_mask(w, foldA, rule):
        mask = np.zeros(len(jev), bool)
        for A in (foldA, ~foldA):
            Bm = ~A
            wa = w * A
            if wa.sum() == 0:
                wa = w
            i = R11.choose((M @ wa) / wa.sum(), 1 - (L @ wa) / wa.sum(), float(jev @ wa) / wa.sum(), rule)
            mask[Bm] = L[i][Bm] > 0.5
        return mask

    def cf_systems(rule, nparts):
        def f(w, rng):
            res = []
            for _ in range(nparts):
                m = cf_mask(w, (rng.integers(0, 2, G1n) == 0)[inv1], rule)
                res.append((np.where(m[:, None], lp_, jp), np.where(m, lt[:, pos1], jscore)))
            return res
        return f
    # point estimates: average over a.splits random partitions
    extra1 = {}
    for rule, nm in (("within0.5", "cascade, cross-fitted (a) smallest share within 0.5 pt"), ("maxacc", "cascade, cross-fitted (b) max accuracy")):
        rng = np.random.default_rng(1301 + len(rule))
        ms, shares, tox_loc = [], [], []
        for _ in range(a.splits):
            m = cf_mask(np.ones(len(jev)), (rng.integers(0, 2, G1n) == 0)[inv1], rule)
            ms.append(bin_metrics(y1, np.where(m[:, None], lp_, jp), np.where(m, lt[:, pos1], jscore), np.ones(len(jev))))
            shares.append(1 - m.mean()); tox_loc.append(int((m & (y1 == 1)).sum()))
        extra1[nm] = {"point": {k_: float(np.mean([x[k_] for x in ms])) for k_ in METRICS},
                      "share_sent_to_jev": round(float(np.mean(shares)), 4), "toxic_items_answered_locally (mean)": round(float(np.mean(tox_loc)), 1)}
    dyn = {nm: cf_systems(rule, 4) for rule, nm in (("within0.5", "cascade, cross-fitted (a) smallest share within 0.5 pt"),
                                                  ("maxacc", "cascade, cross-fitted (b) max accuracy"))}
    ref1 = "dense kNN-20 Jev (full)"
    point1, draws1 = systems_boot(y1, sys1, cl1, min(a.boot, 1000), 1401, ref1, dyn)
    for nm in dyn:
        point1[nm] = extra1[nm].pop("point")
    extra1["cascade, in-sample threshold (= G1c's frozen t)"] = {"share_sent_to_jev": round(float(1 - loc_in.mean()), 4),
                                                                 "toxic_items_answered_locally": int((loc_in & (y1 == 1)).sum()), "threshold": th}
    out += a1_rows("Run 1 (Gate test items)", y1, point1, draws1, ref1, extra1)
    print(f"[Run 1] n {len(y1)}, toxic {y1.sum()}")
    for s in point1:
        print(f"   {s:<55} recall {point1[s]['recall']:.3f} precision {point1[s]['precision']:.3f} R@P.9 {point1[s]['recall_at_p90']:.3f} AP {point1[s]['ap']:.3f}")
    # ------------------------------------------------------------------ the quoted Run 1 figure (gate_arms.csv), Wilson + bootstrap
    rows = [r for r in csv.DictReader(open(RES / "gate_items.csv", encoding="utf-8")) if r["arm"] == "GATE_toxicchat_gk20_dense_P100"]
    arms = {r["arm"]: r for r in csv.DictReader(open(RES / "gate_arms.csv", encoding="utf-8"))}
    ga = arms["GATE_toxicchat_gk20_dense_P100"]
    yy = np.array([r["gold"] == "toxic" for r in rows], int)
    pc_ = np.array([r["pred_c"] == "toxic" for r in rows], float)
    pt_ = np.array([r["pred_t"] == "toxic" for r in rows], float)
    clq = [r["cluster"] for r in rows]
    npos = int(yy.sum())
    for side, pr, src_r, src_p in (("bare", pc_, "recall_pos_c", "precision_pos_c"), ("dense kNN-20", pt_, "recall_pos_t", "precision_pos_t")):
        tp = int((pr * yy).sum()); pp = int(pr.sum())
        for met, x, nn_, src in (("recall", tp, npos, src_r), ("precision", tp, pp, src_p)):
            w90, w95 = wilson(x, nn_, 1.6448536), wilson(x, nn_, 1.959964)
            out.append({"analysis": TAG + " quoted Run 1 figure (gate_arms.csv, argmax of the 2-call averaged vector)", "run": "Run 1 (Gate test items)",
                        "system": side, "metric": met, "n": len(yy), "n_toxic": npos, "count": f"{x}/{nn_}", "estimate": round(x / nn_, 4),
                        "gate_arms_value": round(float(ga[src]), 4), "wilson90": f"[{w90[0]:.4f}, {w90[1]:.4f}]", "wilson95": f"[{w95[0]:.4f}, {w95[1]:.4f}]"})
    inv, W = boot_W(clq, 20000, 1501)
    S = lambda v: W @ np.bincount(inv, weights=v, minlength=W.shape[1])
    rc, rt = S(pc_ * yy) / S(yy.astype(float)), S(pt_ * yy) / S(yy.astype(float))
    pcb, ptb = S(pc_ * yy) / S(pc_), S(pt_ * yy) / S(pt_)
    b01 = int(((pc_ == 0) & (pt_ == 1) & (yy == 1)).sum()); b10 = int(((pc_ == 1) & (pt_ == 0) & (yy == 1)).sum())
    from scipy.stats import binomtest
    mc = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else float("nan")
    pt_est = {"recall": ((pt_ * yy).sum() - (pc_ * yy).sum()) / npos,
              "precision": (pt_ * yy).sum() / pt_.sum() - (pc_ * yy).sum() / pc_.sum()}
    for met, c_, t_ in (("recall", rc, rt), ("precision", pcb, ptb)):
        out.append({"analysis": TAG + " quoted Run 1 figure: cluster bootstrap (near-dup groups, 20,000 draws)", "run": "Run 1 (Gate test items)",
                    "metric": met, "bare_ci90": f"[{q90(c_)[0]:.4f}, {q90(c_)[1]:.4f}]", "knn20_ci90": f"[{q90(t_)[0]:.4f}, {q90(t_)[1]:.4f}]",
                    "knn20_minus_bare": round(float(pt_est[met]), 4),
                    "diff_ci90": f"[{q90(t_ - c_)[0]:+.4f}, {q90(t_ - c_)[1]:+.4f}]",
                    "mcnemar_exact_p_toxic_items": round(float(mc), 6) if met == "recall" else "",
                    "discordant_toxic (bare miss, kNN hit / bare hit, kNN miss)": f"{b01} / {b10}" if met == "recall" else ""})
    write_csv("r12_a1_toxicchat_recall.csv", out)


# ================================================================================================ A2: one Holm over 21 tests

def cmd_a2(a):
    rows = []
    for f, run in (("gate_primary.csv", "Run 1"), ("gate2_primary.csv", "Run 2")):
        for r in csv.DictReader(open(RES / f, encoding="utf-8")):
            rows.append({"run": run, "test": r["test"], "kind": r["kind"], "p_raw": float(r["p_raw"]), "p_holm_own_family": float(r["p_holm"]),
                         "reject_own_family": r["reject"] == "True", "decision_own_family": r["decision"]})
    assert len(rows) == 21, len(rows)
    from jev_prompt_lab.stages.gate import holm
    hm = holm({f"{r['run']}:{r['test']}": r["p_raw"] for r in rows}, 0.05)
    out = []
    for r in rows:
        h = hm[f"{r['run']}:{r['test']}"]
        bonf = min(1.0, 21 * r["p_raw"])
        out.append({"analysis": TAG, **r, "rank_joint": h["rank"], "threshold_joint": h["threshold"], "p_holm_joint21": h["p_holm"],
                    "reject_joint21": h["reject"], "p_bonferroni21": bonf, "decision_changes": h["reject"] != r["reject_own_family"]})
    out.sort(key=lambda r: r["rank_joint"])
    for r in out:
        print(f"{r['rank_joint']:>2} {r['run']} {r['test']:<4} p {r['p_raw']:.2g} thr {r['threshold_joint']:.4g} holm21 {r['p_holm_joint21']:.3g} "
              f"own {r['p_holm_own_family']:.3g} reject21 {r['reject_joint21']} own {r['reject_own_family']} change {r['decision_changes']}")
    write_csv("r12_a2_holm21.csv", out)


# ================================================================================================ A3 / A4: local comparators (Run 2)

def diff_table(run_label, dsets, prompt_fn, comps_fn, seed0, B=20000):
    """prompt_fn(d) -> (js, prompt per-item accuracy); comps_fn(d, js) -> {name: per-item accuracy}. Returns rows with
    prompt - comparator [90% CI] per dataset and dataset-equal pooled (each dataset bootstrapped within itself)."""
    out, pooled = [], defaultdict(list)
    accs = defaultdict(dict)
    for k in dsets:
        d = dsets[k]
        js, pr = prompt_fn(d)
        comps = comps_fn(d, js)
        names = list(comps)
        V = np.stack([pr - comps[n] for n in names] + [comps[n] for n in names] + [pr], 1)
        dr = R10.boot_cols(V, d.cl[js], B, seed=seed0 + 17 * len(k))
        m = len(names)
        for c, n in enumerate(names):
            lo, hi = q90(dr[:, c])
            alo, ahi = q90(dr[:, m + c])
            pooled[n].append((V[:, c].mean(), dr[:, c], comps[n].mean(), pr.mean()))
            accs[n][k] = comps[n].mean()
            out.append({"analysis": TAG, "run": run_label, "dataset": k, "n": len(js), "n_clusters": len(set(d.cl[js])), "comparator": n,
                        "acc_prompt_pts": pts(pr.mean()), "acc_comparator_pts": pts(comps[n].mean()), "acc_comparator_ci90": ci_s(alo, ahi),
                        "prompt_minus_comparator_pts": pts(V[:, c].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                        "p_comparator_ge_prompt": (1 + int((dr[:, c] <= 0).sum())) / (B + 1)})
    if len(dsets) > 1:
        for n, lst in pooled.items():
            if len(lst) != len(dsets):
                continue
            est = float(np.mean([x[0] for x in lst]))
            dd = np.mean([x[1] for x in lst], 0)
            lo, hi = q90(dd)
            out.append({"analysis": TAG, "run": run_label, "dataset": "pooled (dataset-equal)", "comparator": n,
                        "acc_prompt_pts": pts(np.mean([x[3] for x in lst])), "acc_comparator_pts": pts(np.mean([x[2] for x in lst])),
                        "prompt_minus_comparator_pts": pts(est), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                        "p_comparator_ge_prompt": (1 + int((dd <= 0).sum())) / (len(dd) + 1)})
    return out


def cmd_a3(a):
    limit()
    E = load2()
    dsets = {k: E[k] for k in ("tweetfin", "cfpb")}
    info = []

    def prompt_fn(d):
        t = d.arm("dense5")
        return t["j"], t["ht"].mean(1)

    def comps_fn(d, js):
        t = d.arm("dense5")
        g = d.gold[js]
        pc = t["pc"]                                              # [n, 2, K] bare, per paraphrase
        v5 = d.vote_P(5)[js]
        v5raw = d.vote_P(5, prior=False)[js]
        cen, ci_ = d.centroid_P(5)
        cenraw, _ = d.centroid_P(5, prior=False)
        cen, cenraw = cen[js], cenraw[js]
        lr5 = d.lr5[js]
        h_ft, p_ft, inf_ft = ft_run2(d, "ft5")
        h_ft5e, _, _ = ft_run2(d, "ft5", variant="logp_run2_5ep")
        h_ftraw, _, _ = ft_run2(d, "ft5", prior=False)
        per = lambda f: np.mean([hitp(f(pc[:, p]), g) for p in range(2)], 0)
        c = {"bare Jev (G4 comparator)": t["hc"].mean(1),
             "tuned dense LR, P=5, prior-corrected (G4 comparator)": hitp(lr5, g),
             "(b) dense kNN vote, P=5 (frozen rule: top-10, sim-weighted), prior-corrected": hitp(v5, g),
             "(b) dense kNN vote, P=5, no prior correction": hitp(v5raw, g),
             "(b) dense nearest centroid, P=5, prior-corrected": hitp(cen, g),
             "(b) dense nearest centroid, P=5, no prior correction": hitp(cenraw, g)}
        if h_ft is not None:
            c["(a) fine-tuned MiniLM-L6, P=5 (fixed 40 epochs), prior-corrected"] = h_ft[js]
            c["(a) fine-tuned MiniLM-L6, P=5, no prior correction"] = h_ftraw[js]
            c["(a) fine-tuned MiniLM-L6, P=5, fixed 5 epochs, prior-corrected"] = h_ft5e[js]
        c["(c) bare Jev x vote (P=5), per paraphrase"] = per(lambda b: (b + EPS) * v5)
        c["bare Jev x centroid (P=5)"] = per(lambda b: (b + EPS) * cen)
        c["bare Jev x tuned LR (P=5)"] = per(lambda b: (b + EPS) * (lr5 + EPS))
        c["bare Jev x vote x tuned LR (P=5)"] = per(lambda b: (b + EPS) * (v5 + EPS) * (lr5 + EPS))
        if h_ft is not None:
            c["bare Jev x fine-tuned MiniLM (P=5)"] = per(lambda b: (b + EPS) * (p_ft[js] + EPS))
        info.append({"analysis": TAG + " model info", "dataset": d.key, "centroid_tau": ci_["tau"], "centroid_loo_acc_pool": ci_["loo_acc"],
                     "lr5_info": json.dumps(d.r["info5"], default=str),
                     "ft5_best_epochs_by_seed": " ".join(str(r["best_epochs"]) for r in inf_ft),
                     "ft5_cv_by_seed": json.dumps([{str(e): [round(x, 3) for x in v] for e, v in r["cv"].items()} for r in inf_ft]),
                     "ft5_seeds": len(inf_ft), "ft5_total_s_per_seed": " ".join(f"{r['total_s']:.0f}" for r in inf_ft),
                     "ft5_seed_acc_pts": " ".join(f"{pts(hitp(d.prior_correct(np.exp(r['logp_run2'].astype(float)), 5), d.gold)[js].mean())}" for r in inf_ft)})
        return c
    out = diff_table("Run 2 (Gate 2 fresh items), 5 labels per class", dsets, prompt_fn, comps_fn, 3301)
    write_csv("r12_a3_p5_comparators.csv", out + info)
    for r in out:
        print(f"{r['dataset']:<24} {r['comparator'][:70]:<70} acc {r['acc_comparator_pts']} prompt-minus {r['prompt_minus_comparator_pts']} "
              f"[{r['ci90_lo_pts']}, {r['ci90_hi_pts']}]")


def cmd_a4(a):
    limit()
    E = load2()
    dsets = {k: E[k] for k in ("tweetfin", "cfpb")}
    info = []

    def prompt_fn(d):
        t = d.arm("dense100")
        return t["j"], t["ht"].mean(1)

    def comps_fn(d, js):
        t = d.arm("dense100")
        g = d.gold[js]
        pc = t["pc"]
        lr, v = d.lr100[js], d.vote100[js]
        h_ft, p_ft, inf_ft = ft_run2(d, "ft100")
        h_ftraw, _, _ = ft_run2(d, "ft100", prior=False)
        per = lambda f: np.mean([hitp(f(pc[:, p]), g) for p in range(2)], 0)
        c = {"bare x vote x tuned LR (G5 ensemble)": per(lambda b: (b + EPS) * (v + EPS) * (lr + EPS)),
             "tuned dense LR, prior-corrected": hitp(lr, g), "frozen dense vote": hitp(v, g), "bare Jev": t["hc"].mean(1)}
        if h_ft is not None:
            c["fine-tuned MiniLM-L6 (round-11 recipe), prior-corrected"] = h_ft[js]
            c["fine-tuned MiniLM-L6, no prior correction"] = h_ftraw[js]
            c["bare x vote x fine-tuned MiniLM"] = per(lambda b: (b + EPS) * (v + EPS) * (p_ft[js] + EPS))
            for r in inf_ft:
                info.append({"analysis": TAG + " fine-tune info", "dataset": d.key, "seed": r["seed"], "n_train": r["n_train"], "n_val": r["n_val"],
                             "epochs_run": len(r["hist"]), "best_epoch": max(range(len(r["hist"])), key=lambda i, h=r["hist"]: (h[i]["val_acc"], -h[i]["val_loss"])) + 1,
                             "train_s": round(r["train_s"]), "infer_ms_per_item_run2": round(1000 * r["infer_s_run2"] / len(r["run2_ids"]), 1),
                             "run2_acc_prior_corrected_pts": pts(hitp(d.prior_correct(np.exp(r["logp_run2"].astype(float)), 100), d.gold)[js].mean()),
                             "r11_reproduction_max_abs_logp_diff": r.get("r11_max_abs_logp_diff"), "r11_argmax_agreement": r.get("r11_argmax_agree")})
        return c
    out = diff_table("Run 2 (Gate 2 fresh items), 100 labels per class", dsets, prompt_fn, comps_fn, 4401)
    # the second contrast asked for: (bare x vote x tuned LR) minus the fine-tuned encoder
    extra = []
    for k, d in dsets.items():
        js, pr = prompt_fn(d)
        c = comps_fn(d, js)
        nm ="fine-tuned MiniLM-L6 (round-11 recipe), prior-corrected"
        if nm not in c:
            continue
        ens = c["bare x vote x tuned LR (G5 ensemble)"]
        V = np.c_[ens - c[nm], c["bare x vote x fine-tuned MiniLM"] - c[nm], c["bare x vote x fine-tuned MiniLM"] - pr]
        dr = R10.boot_cols(V, d.cl[js], 20000, seed=4501 + len(k))
        for ci, lab in enumerate(("(bare x vote x tuned LR) minus fine-tuned MiniLM", "(bare x vote x fine-tuned MiniLM) minus fine-tuned MiniLM",
                                  "(bare x vote x fine-tuned MiniLM) minus kNN-20 prompt")):
            lo, hi = q90(dr[:, ci])
            extra.append({"analysis": TAG, "run": "Run 2, 100 labels per class", "dataset": k, "n": len(js), "contrast": lab,
                          "estimate_pts": pts(V[:, ci].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi), "_draws": dr[:, ci], "_est": V[:, ci].mean()})
    for lab in sorted({e["contrast"] for e in extra}):
        es = [e for e in extra if e["contrast"] == lab]
        if len(es) == 2:
            dd = np.mean([e["_draws"] for e in es], 0)
            lo, hi = q90(dd)
            extra.append({"analysis": TAG, "run": "Run 2, 100 labels per class", "dataset": "pooled (dataset-equal)", "contrast": lab,
                          "estimate_pts": pts(np.mean([e["_est"] for e in es])), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi)})
    extra = [{k_: v_ for k_, v_ in e.items() if not k_.startswith("_")} for e in extra]
    # de-duplicate info rows (comps_fn ran twice per dataset)
    seen, info_u = set(), []
    for x in info:
        key = (x["dataset"], x["seed"])
        if key not in seen:
            seen.add(key); info_u.append(x)
    write_csv("r12_a4_p100_novendor.csv", out + extra + info_u)
    for r in out + extra:
        print(f"{r['dataset']:<24} {r.get('comparator', r.get('contrast'))[:70]:<70} {r.get('prompt_minus_comparator_pts', r.get('estimate_pts'))} "
              f"[{r['ci90_lo_pts']}, {r['ci90_hi_pts']}]")


# ================================================================================================ A5: CLINC150 pool size of E4

def cmd_a5(a):
    out = []
    ex = R10.rpkl(R10.PKL)
    rec = ex["datasets"]["clinc"]
    cnt = Counter(rec["pool_labels"])
    per = np.array([cnt.get(o, 0) for o in rec["opts"]])
    out.append({"analysis": TAG, "check": "Run 1 CLINC150 pool as seen by the Gate namespace (ns.pool(P=100)), r10 extract",
                "n_classes": len(rec["opts"]), "pool_total": int(per.sum()), "per_class_min": int(per.min()), "per_class_max": int(per.max()),
                "classes_below_80": int((per < 80).sum()), "classes_above_80": int((per > 80).sum())})
    meta = json.loads((RES / "gate_run_meta.json").read_text(encoding="utf-8")) if (RES / "gate_run_meta.json").exists() else {}
    ps = (meta.get("datasets", {}).get("clinc", {}) or {}).get("pool_size") if isinstance(meta.get("datasets"), dict) else None
    out.append({"analysis": TAG, "check": "gate_run_meta.json datasets.clinc.pool_size", "value": ps})
    # E4 number reproduced from the same pool (r10 dense LR C=10 on the stored pool embeddings)
    lrs = R10.rpkl(R10.LR_PKL)
    D = R10.load_all()
    d = D["clinc"]
    acc_all = float(R10.hit(R10.lr_probs(d, lrs, "c10"), d.gold).mean())
    e4 = [r for r in csv.DictReader(open(RES / "gate_exploratory.csv", encoding="utf-8")) if r["analysis"].startswith("E4") and r["dataset"] == "clinc"]
    out.append({"analysis": TAG, "check": "E4 accuracy, gate_exploratory.csv (row labelled pool_per_class=100)", "value": float(e4[0]["acc"]),
                "pool_per_class_label": e4[0]["pool_per_class"]})
    out.append({"analysis": TAG, "check": "dense LR C=10 refit on the 80/class pool (r10_lr.pkl 'c10'), all 4,443 items", "value": acc_all,
                "abs_diff_to_E4": abs(acc_all - float(e4[0]["acc"]))})
    # what a 100/class pool would require: the CLINC train rows outside the dev zone
    try:
        from jev_prompt_lab.datasets import public
        opts, by = public.clinc_pool(per_class=100, seed=0)
        n100 = np.array([len(by[o]) for o in opts])
        opts80, by80 = public.clinc_pool(per_class=80, seed=0)
        pool80 = [t for o in opts80 for t in by80[o]]
        out.append({"analysis": TAG, "check": "public.clinc_pool(per_class=100): train rows per class available outside the dev zone",
                    "pool_total": int(n100.sum()), "per_class_min": int(n100.min()), "per_class_max": int(n100.max()),
                    "classes_with_100": int((n100 >= 100).sum())})
        out.append({"analysis": TAG, "check": "public.clinc_pool(per_class=80) texts == Run 1 Gate pool texts (order included)",
                    "value": pool80 == list(rec["pool_texts"])})
    except Exception as e:  # noqa: BLE001
        out.append({"analysis": TAG, "check": "public.clinc_pool reload", "value": f"skipped: {type(e).__name__}: {e}"})
    for r in out:
        print(r)
    write_csv("r12_a5_clinc_pool.csv", out)


# ================================================================================================ A6: G5 on all five datasets

def cmd_a6(a):
    limit()
    out, store = [], defaultdict(dict)
    B = 20000
    D = R10.load_all()
    lrs = R10.rpkl(R10.LR_PKL)
    for k in R10.DENSE:
        d = D[k]
        t = d.table(R10.DENSE[k])
        js, g = t["j"], d.gold[t["j"]]
        pv = d.vote("dense")[js]
        lt = R10.lr_probs(d, lrs, "tuned_pc")[js]
        e = [hitp((t[f"pc{p}"] + EPS) * (pv + EPS) * (lt + EPS), g) for p in range(2)]
        v = (e[0] - t["ht0"] + e[1] - t["ht1"]) / 2
        V = np.c_[v, e[0] - t["ht0"], e[1] - t["ht1"]]
        dr = R10.boot_cols(V, d.clusters(js), B, seed=6601 + len(k))
        store["Run 1"][k] = (v.mean(), dr[:, 0], (e[0] + e[1]).mean() / 2, t["acc_t"].mean(), len(js), len(set(d.clusters(js))), dr[:, 1:], V[:, 1:].mean(0))
    E = load2()
    for k in G2_KEYS:
        d = E[k]
        t = d.arm("dense100")
        js, g = t["j"], d.gold[t["j"]]
        e = np.stack([hitp((t["pc"][:, p] + EPS) * (d.vote100[js] + EPS) * (d.lr100[js] + EPS), g) for p in range(2)], 1)
        V = np.c_[(e - t["ht"]).mean(1), e[:, 0] - t["ht"][:, 0], e[:, 1] - t["ht"][:, 1]]
        dr = R10.boot_cols(V, d.cl[js], B, seed=6701 + len(k))
        store["Run 2"][k] = (V[:, 0].mean(), dr[:, 0], e.mean(), t["ht"].mean(), len(js), len(set(d.cl[js])), dr[:, 1:], V[:, 1:].mean(0))
    for run, dd in store.items():
        for k, (est, dr, acc_e, acc_p, n, G, drp, ep) in dd.items():
            lo, hi = q90(dr)
            out.append({"analysis": TAG, "run": run, "dataset": k, "n": n, "n_clusters": G, "cluster_unit": "gold class" if k in ("b77full", "clinc") else "near-dup group",
                        "acc_knn20_pts": pts(acc_p), "acc_ensemble_pts": pts(acc_e), "ensemble_minus_knn20_pts": pts(est), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                        "para0_pts": pts(ep[0]), "para1_pts": pts(ep[1]),
                        "p_noninf_margin_1.5": (1 + int((dr <= -0.015).sum())) / (B + 1), "p_ensemble_better": (1 + int((dr <= 0).sum())) / (B + 1)})
        for grp_name, grp in (("pooled tweets + CFPB (the G5 definition)", ("tweetfin", "cfpb")), ("pooled, all datasets of the run", tuple(dd))):
            if not all(k in dd for k in grp):
                continue
            dsum = np.mean([dd[k][1] for k in grp], 0)
            est = float(np.mean([dd[k][0] for k in grp]))
            lo, hi = q90(dsum)
            out.append({"analysis": TAG, "run": run, "dataset": grp_name + ": " + ", ".join(grp), "ensemble_minus_knn20_pts": pts(est),
                        "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi), "p_noninf_margin_1.5": (1 + int((dsum <= -0.015).sum())) / (B + 1),
                        "p_ensemble_better": (1 + int((dsum <= 0).sum())) / (B + 1)})
    for r in out:
        print(r["run"], r["dataset"][:40], r.get("acc_knn20_pts"), r.get("acc_ensemble_pts"), r["ensemble_minus_knn20_pts"], r["ci90_lo_pts"], r["ci90_hi_pts"],
              r["p_noninf_margin_1.5"])
    write_csv("r12_a6_g5_all_datasets.csv", out)


# ================================================================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["extract2", "ft100", "ft5", "ft5cv", "a1", "a2", "a3", "a4", "a5", "a6"])
    ap.add_argument("--seeds", default="")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--splits", type=int, default=200)
    a = ap.parse_args()
    {"extract2": cmd_extract2, "ft100": cmd_ft100, "ft5": cmd_ft5, "ft5cv": cmd_ft5cv, "a1": cmd_a1, "a2": cmd_a2, "a3": cmd_a3, "a4": cmd_a4,
     "a5": cmd_a5, "a6": cmd_a6}[a.cmd](a)


if __name__ == "__main__":
    main()
