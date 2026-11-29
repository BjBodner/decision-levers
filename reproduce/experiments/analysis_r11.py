"""Round 11: FREE, EXPLORATORY (post hoc) analyses answering the round-11 reviewers.  NO API CALL, EVER.

    python experiments/analysis_r11.py a1   # T4 rank vs gold-evidence displacement (T4 top-3 vs batch-4 b1 random-3), cache read-only
    python experiments/analysis_r11.py ft   # fine-tune all-MiniLM-L6-v2 on the 100/class pools (local CPU, <= 4 torch threads)
    python experiments/analysis_r11.py a2   # prompt minus fine-tuned encoder on the confirmatory dense-arm items
    python experiments/analysis_r11.py a3   # T2 dev-vs-test leakage diagnostic (max dense cosine to the pool, matched strata)
    python experiments/analysis_r11.py a4   # single-call (per-paraphrase) accuracy and cost per 1,000 decisions
    python experiments/analysis_r11.py a5   # cascade with cross-fitted thresholds + fig25_cascade_v2.png

Reads: the round-10 extract (~/.jev-prompt-lab/r10_work/r10_gate_extract.pkl, r10_lr.pkl: built from the response cache read-only),
the response cache through stages.gate.ROCache (SQLite mode=ro; a miss is skipped, never fetched) for a1, the round-8b dev cells
(experiments/results/r8b_cells.pkl, read only) for a3, and the local HF cache of sentence-transformers/all-MiniLM-L6-v2 (HF_HUB_OFFLINE=1) for ft.
Writes: experiments/results/r11_*.csv, experiments/figures/fig25_cascade_v2.png, and work files in ~/.jev-prompt-lab/r11_work.
No frozen file and no existing file is edited.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r11.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_r10_confirmatory as R10  # noqa: E402  (puts src/ on sys.path)

ROOT, RES = R10.ROOT, R10.RES
FIG = ROOT / "experiments" / "figures"
WORK = Path(os.environ.get("R11_WORK", Path.home() / ".jev-prompt-lab" / "r11_work"))
OKABE = R10.OKABE
PRICE = R10.PRICE
TAG = "EXPLORATORY (post hoc, round 11)"
DENSE = R10.DENSE
LABEL = R10.LABEL
B = 20000
pts = R10.pts
q90 = R10.q90


def write_csv(name: str, rows: list[dict]) -> Path:
    return R10.write_csv(name, rows)


def ci_str(lo, hi, nd=1):
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def boot_W(clusters, Bn: int, seed: int):
    """(inverse index, multinomial cluster weights W[Bn, G]) - the pairs/cluster bootstrap used throughout round 10."""
    uniq, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    rng = np.random.default_rng(seed)
    G = len(uniq)
    return inv, rng.multinomial(G, np.full(G, 1.0 / G), size=Bn).astype(np.float32), uniq


# ================================================================================================ A1: T4 rank vs gold evidence

def cmd_a1(a):
    R10.limit_threads(a.threads)
    from jev_prompt_lab.config import data_dir, models
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import r10_batch4 as R4
    from jev_prompt_lab.stages import r8_mechanism as RM
    ok, probs = R4.unseal_status(None)
    print("freeze manifest:", "frozen files unchanged" if ok else "FROZEN FILES CHANGED", "; ".join(probs[:3]))
    if not ok:
        raise SystemExit("REFUSED: a frozen file changed; labels stay sealed")
    args = argparse.Namespace(items=None, paras=2)
    ents = R4.b1_entries(args, unseal=True)
    for e in ents:
        e.tech.paras = 2
    spec = models()[R4.ALIAS]
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    recs, checks = [], []
    for e in ents:
        _tasks, planned = R4.build_tasks(e.tech, {}, e.ns.items)
        rows = R4.rows_from_cache(e, ro, spec)
        tab = R4.complete_table(rows, 2)
        ns = e.ns
        pool = ns.pool(RM.P100)
        items = {it.id: it for it in ns.items}
        gs = R4._SETS[e.key]
        bad = 0
        for iid, rec in tab.items():
            it = items[iid]
            m = e.meta[iid]
            shown = RM.shown_indices(ns, it, pool, RM.M, False)
            true = [pool[0][i] for i in shown]
            if [true[r] for r in m["ranks"]] != m["true_labels"] or len(shown) != m["S"]:
                bad += 1
            new = list(true)
            for r, wl in zip(m["ranks"], m["wrong_labels"]):
                new[r] = wl
            g = it.gold
            n_gold = sum(t == g for t in true)
            disp = sum(true[r] == g for r in m["ranks"])
            recs.append({"dataset": e.key, "arm": e.family, "item": iid, "gold": g,
                         "cluster": GS.cluster_of(gs, it, len(ns.opts)), "S": len(shown),
                         "n_gold_shown": n_gold, "n_gold_displaced": disp, "n_gold_left": n_gold - disp,
                         "gold_left": int(n_gold - disp > 0), "gold_added": int(any(new[r] == g and true[r] != g for r in m["ranks"])),
                         "n_gold_after": sum(x == g for x in new), "rank0_relabelled": int(0 in m["ranks"]),
                         "top1_is_gold": int(bool(true) and true[0] == g), "ranks": " ".join(map(str, m["ranks"])),
                         "acc_c": rec["acc_c"], "acc_t": rec["acc_t"], "d_acc": rec["acc_t"] - rec["acc_c"],
                         "d_lp": rec["lp_t"] - rec["lp_c"]})
        checks.append({"arm": e.tech.id, "rows_planned": len(planned), "rows_from_cache": len(rows), "complete_items": len(tab),
                       "shown_set_mismatch": bad})
        print(f"[{e.tech.id}] {len(rows)}/{len(planned)} rows from cache, {len(tab)} complete items, shown-set mismatches {bad}", flush=True)
    ro.close()
    write_csv("r11_a1_items.csv", recs)
    a1_analyze(recs, checks)


def _wls(X, y, w):
    XtW = X.T * w
    return np.linalg.lstsq(XtW @ X, XtW @ y, rcond=None)[0]


def a1_analyze(recs, checks):
    out = []
    for c in checks:
        out.append({"analysis": TAG, "table": "cache check", **c})
    dsets = ["b77full", "tweetfin"]
    for k in dsets:
        R = [r for r in recs if r["dataset"] == k]
        cl = [r["cluster"] for r in R]
        inv, W, _ = boot_W(cl, 10000, 1101 + len(k))
        y = np.array([r["d_acc"] for r in R])
        arm = np.array([r["arm"] for r in R])
        disp = np.array([r["n_gold_displaced"] for r in R])
        left = np.array([r["gold_left"] for r in R])
        shown = np.array([r["n_gold_shown"] for r in R])

        def mean_draws(mask):
            S = np.bincount(inv, weights=np.where(mask, y, 0.0), minlength=W.shape[1])
            N = np.bincount(inv, weights=mask.astype(float), minlength=W.shape[1])
            return (W @ S) / np.maximum(W @ N, 1e-12)

        # distribution of the displacement variables per arm
        for am in ("top3", "rand3"):
            mk = arm == am
            out.append({"analysis": TAG, "table": "displacement distribution", "dataset": k, "arm": am, "n": int(mk.sum()),
                        "mean_gold_shown": round(float(shown[mk].mean()), 3), "mean_gold_displaced": round(float(disp[mk].mean()), 3),
                        **{f"share_disp{j}": round(float((disp[mk] == j).mean()), 3) for j in range(4)},
                        "share_no_gold_left": round(float((left[mk] == 0).mean()), 3),
                        "share_gold_added": round(float(np.mean([r["gold_added"] for r, m_ in zip(R, mk) if m_])), 3),
                        "share_rank0_relabelled": round(float(np.mean([r["rank0_relabelled"] for r, m_ in zip(R, mk) if m_])), 3),
                        "harm_pts": pts(y[mk].mean())})
        # strata
        strata = {f"{j} gold relabelled": disp == j for j in range(4)}
        strata.update({"gold example left shown": left == 1, "no gold example left": left == 0})
        for j in range(4):
            for l_ in (1, 0):
                strata[f"{j} relabelled, {'gold left' if l_ else 'none left'}"] = (disp == j) & (left == l_)
        strata["all items"] = np.ones(len(R), bool)
        for sn, sm in strata.items():
            mt, mr = sm & (arm == "top3"), sm & (arm == "rand3")
            row = {"analysis": TAG, "table": "harm by stratum", "dataset": k, "stratum": sn, "n_top3": int(mt.sum()), "n_rand3": int(mr.sum())}
            if mt.sum():
                row["harm_top3_pts"] = pts(y[mt].mean())
            if mr.sum():
                row["harm_rand3_pts"] = pts(y[mr].mean())
            if mt.sum() >= 5 and mr.sum() >= 5:
                dt, dr = mean_draws(mt), mean_draws(mr)
                diff = dt - dr
                lo, hi = q90(diff)
                row.update({"top3_minus_rand3_pts": pts(y[mt].mean() - y[mr].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi)})
            out.append(row)
        # standardised (matched) contrast: cells (n gold shown, n gold displaced); weights = pooled share of both arms
        cells = sorted(set(zip(shown.tolist(), disp.tolist())))
        num_t, num_r, wsum, used = 0.0, 0.0, 0.0, []
        dT = np.zeros(W.shape[0]); dR = np.zeros(W.shape[0])
        for (s_, d_) in cells:
            cm = (shown == s_) & (disp == d_)
            mt, mr = cm & (arm == "top3"), cm & (arm == "rand3")
            if mt.sum() >= 3 and mr.sum() >= 3:
                w = float(cm.sum())
                used.append(f"{s_}/{d_}:{int(mt.sum())}/{int(mr.sum())}")
                num_t += w * y[mt].mean(); num_r += w * y[mr].mean(); wsum += w
                dT += w * mean_draws(mt); dR += w * mean_draws(mr)
        est = (num_t - num_r) / wsum
        lo, hi = q90((dT - dR) / wsum)
        cover = wsum / len(R)
        out.append({"analysis": TAG, "table": "matched (standardised) contrast", "dataset": k,
                    "stratum": "cells = (gold shown, gold displaced) with >= 3 items in both arms; weight = pooled cell size",
                    "cells_used (shown/displaced:n_top/n_rand)": "; ".join(used), "share_of_items_covered": round(cover, 3),
                    "harm_top3_pts": pts(num_t / wsum), "harm_rand3_pts": pts(num_r / wsum),
                    "top3_minus_rand3_pts": pts(est), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi)})
        # unadjusted, for reference
        dt, dr = mean_draws(arm == "top3"), mean_draws(arm == "rand3")
        lo, hi = q90(dt - dr)
        out.append({"analysis": TAG, "table": "matched (standardised) contrast", "dataset": k, "stratum": "unadjusted (all items)",
                    "harm_top3_pts": pts(y[arm == "top3"].mean()), "harm_rand3_pts": pts(y[arm == "rand3"].mean()),
                    "top3_minus_rand3_pts": pts(y[arm == "top3"].mean() - y[arm == "rand3"].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi)})
        # within the random arm: does hitting rank 0 matter at matched displacement?
        r0 = np.array([r["rank0_relabelled"] for r in R])
        mrand = arm == "rand3"
        n1, n0, d1, d0, wsum = 0.0, 0.0, np.zeros(W.shape[0]), np.zeros(W.shape[0]), 0.0
        for (s_, d_) in cells:
            cm = mrand & (shown == s_) & (disp == d_)
            a1, a0 = cm & (r0 == 1), cm & (r0 == 0)
            if a1.sum() >= 3 and a0.sum() >= 3:
                w = float(cm.sum())
                n1 += w * y[a1].mean(); n0 += w * y[a0].mean(); wsum += w
                d1 += w * mean_draws(a1); d0 += w * mean_draws(a0)
        if wsum:
            lo, hi = q90((d1 - d0) / wsum)
            out.append({"analysis": TAG, "table": "random arm: rank 0 relabelled vs not (matched cells)", "dataset": k,
                        "n_rank0": int((mrand & (r0 == 1)).sum()), "n_not_rank0": int((mrand & (r0 == 0)).sum()),
                        "share_of_items_covered": round(wsum / mrand.sum(), 3),
                        "harm_rank0_pts": pts(n1 / wsum), "harm_not_rank0_pts": pts(n0 / wsum),
                        "rank0_minus_not_pts": pts((n1 - n0) / wsum), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi)})
    # regressions (stacked item x arm rows), cluster bootstrap refits
    specs = {"M1: d_acc ~ top3 + gold displaced (count)": lambda R: np.c_[np.ones(len(R)), [r["arm"] == "top3" for r in R],
                                                                         [r["n_gold_displaced"] for r in R]],
             "M2: d_acc ~ top3 + factor(displaced) + no gold left + factor(gold shown) + gold added":
                 lambda R: np.c_[np.ones(len(R)), [r["arm"] == "top3" for r in R],
                                 *[[r["n_gold_displaced"] == j for r in R] for j in (1, 2, 3)],
                                 [1 - r["gold_left"] for r in R], *[[r["n_gold_shown"] == j for r in R] for j in (1, 2, 3)],
                                 [r["gold_added"] for r in R]],
             "M3: d_acc ~ top3 x gold displaced (count) + no gold left": lambda R: np.c_[np.ones(len(R)), [r["arm"] == "top3" for r in R],
                                                                                    [r["n_gold_displaced"] for r in R],
                                                                                    [(r["arm"] == "top3") * r["n_gold_displaced"] for r in R],
                                                                                    [1 - r["gold_left"] for r in R]]}
    names = {"M1": ["const", "top3", "gold_displaced"],
             "M2": ["const", "top3", "disp1", "disp2", "disp3", "no_gold_left", "shown1", "shown2", "shown3", "gold_added"],
             "M3": ["const", "top3", "gold_displaced", "top3_x_displaced", "no_gold_left"]}
    for sname, fx in specs.items():
        for k in dsets + ["pooled"]:
            R = [r for r in recs if (k == "pooled" or r["dataset"] == k)]
            X = fx(R).astype(float)
            if k == "pooled":
                X = np.c_[X, [r["dataset"] == "tweetfin" for r in R]]
            y = np.array([r["d_acc"] for r in R])
            keep = np.where(X[:, 1:].std(0) > 0)[0] + 1
            cols = [0] + keep.tolist()
            X = X[:, cols]
            nm = names[sname[:2]] + (["tweets_FE"] if k == "pooled" else [])
            nm = [nm[c] for c in cols]
            beta = _wls(X, y, np.ones(len(y)))
            # cluster bootstrap: clusters resampled within each dataset
            cl = np.array([r["dataset"] + "|" + r["cluster"] for r in R], dtype=object)
            dsk = np.array([r["dataset"] for r in R])
            rng = np.random.default_rng(1201 + len(sname) + len(k))
            Bn = 4000
            draws = np.zeros((Bn, X.shape[1]))
            groups = {}
            for d_ in set(dsk):
                uq, inv = np.unique(cl[dsk == d_].astype(str), return_inverse=True)
                groups[d_] = (np.where(dsk == d_)[0], inv, len(uq))
            for b in range(Bn):
                w = np.zeros(len(y))
                for d_, (ix, inv, G) in groups.items():
                    cnt = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
                    w[ix] = cnt[inv]
                draws[b] = _wls(X, y, w)
            for j, n_ in enumerate(nm):
                if n_ == "const":
                    continue
                lo, hi = q90(draws[:, j])
                out.append({"analysis": TAG, "table": "regression", "model": sname, "dataset": k, "n_rows": len(y), "term": n_,
                            "coef_pts": pts(beta[j]), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                            "p_two_sided": round(float(2 * min((draws[:, j] <= 0).mean(), (draws[:, j] >= 0).mean())), 4)})
    write_csv("r11_a1_rank_vs_evidence.csv", out)
    for r in out:
        if r["table"] in ("matched (standardised) contrast", "regression") and r.get("term", "top3") == "top3":
            print(r.get("model", ""), r["dataset"], r.get("stratum", ""), r.get("top3_minus_rand3_pts", r.get("coef_pts")),
                  r.get("ci90_lo_pts"), r.get("ci90_hi_pts"))


def cmd_a1_reanalyze(a):
    recs = list(csv.DictReader(open(RES / "r11_a1_items.csv", encoding="utf-8")))
    for r in recs:
        for f in ("S", "n_gold_shown", "n_gold_displaced", "n_gold_left", "gold_left", "gold_added", "n_gold_after", "rank0_relabelled",
                  "top1_is_gold"):
            r[f] = int(r[f])
        for f in ("acc_c", "acc_t", "d_acc", "d_lp"):
            r[f] = float(r[f])
    a1_analyze(recs, [])


# ================================================================================================ FT: fine-tuned encoder

FT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"     # bge-small (12 layers) measured ~2x slower on the shared CPU
FT_MAXLEN = {"b77full": 64, "clinc": 64, "tweetfin": 64, "cfpb": 128, "toxicchat": 128}
FT_EPOCHS = {"b77full": 4, "clinc": 4, "tweetfin": 5, "cfpb": 5, "toxicchat": 5}


def cmd_ft(a):
    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(min(a.threads, 4))
    torch.set_num_interop_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    ex = R10.rpkl(R10.PKL)
    keys = a.datasets.split(",") if a.datasets else list(DENSE)
    seeds = [int(s) for s in a.seeds.split(",")]
    model_name = a.model or FT_MODEL
    tok = AutoTokenizer.from_pretrained(model_name)
    cls_pool = "bge" in model_name.lower()

    class Clf(nn.Module):
        def __init__(self, K):
            super().__init__()
            self.enc = AutoModel.from_pretrained(model_name)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(self.enc.config.hidden_size, K)

        def forward(self, ids, att):
            h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
            if cls_pool:
                h = h[:, 0]                                                            # CLS pooling (bge)
            else:
                m = att.unsqueeze(-1).to(h.dtype)                                      # mean pooling (MiniLM's native pooling)
                h = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            return self.head(self.drop(h))

    def bucketed(perm, lens, bs, rng):
        """Shuffled indices -> batches of similar length (sorted within chunks of 50 batches), batch order shuffled."""
        out = []
        ch = bs * 50
        for s in range(0, len(perm), ch):
            c = perm[s:s + ch]
            c = c[np.argsort(lens[c], kind="stable")]
            out += [c[i:i + bs] for i in range(0, len(c), bs)]
        return [out[i] for i in rng.permutation(len(out))]

    def batches(texts, bs, maxlen):
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
            yield s, enc["input_ids"], enc["attention_mask"]

    @torch.no_grad()
    def predict(model, texts, maxlen, bs=128):
        model.eval()
        # length-sorted for speed, restored afterwards
        order = np.argsort([len(t) for t in texts], kind="stable")
        st = [texts[i] for i in order]
        out = np.zeros((len(texts), model.head.out_features), np.float32)
        for s, ids, att in batches(st, bs, maxlen):
            out[order[s:s + len(ids)]] = torch.log_softmax(model(ids, att), -1).numpy()
        return out

    for k in keys:
        rec = ex["datasets"][k]
        arms = {aid: v for aid, v in ex["arms"].items() if v["dataset"] == k}
        d = R10.DS(k, rec, arms)
        t = d.table(DENSE[k])
        js = t["j"]
        texts_pool = list(rec["pool_texts"])
        y = d.y_pool
        test_texts = [d.items[j]["text"] for j in js]
        maxlen = FT_MAXLEN[k]
        for seed in seeds:
            outp = WORK / f"ft_{k}_s{seed}.pkl"
            if outp.exists() and not a.force:
                print(f"[{k} s{seed}] exists, skipped", flush=True)
                continue
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            idx = np.arange(len(y))
            tr, va = train_test_split(idx, test_size=0.1, stratify=y, random_state=seed)
            model = Clf(d.K)
            opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr},
                                     {"params": model.head.parameters(), "lr": a.head_lr}], weight_decay=0.01)
            bs = 16 if len(tr) < 1000 else 32
            epochs = a.epochs or FT_EPOCHS[k]
            lens = np.array([len(tok.tokenize(t)[:maxlen]) for t in texts_pool])
            steps_per_epoch = int(np.ceil(len(tr) / bs))
            total = steps_per_epoch * epochs
            warm = max(1, int(0.06 * total))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
            lossf = nn.CrossEntropyLoss()
            best, best_state, hist, bad = (-1.0, 1e9), None, [], 0
            t0 = time.time()
            vt = [texts_pool[i] for i in va]
            for ep in range(epochs):
                model.train()
                perm = rng.permutation(tr)
                tl, nb = 0.0, 0
                for b_ in bucketed(perm, lens, bs, rng):
                    enc = tok([texts_pool[i] for i in b_], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
                    logits = model(enc["input_ids"], enc["attention_mask"])
                    loss = lossf(logits, torch.as_tensor(y[b_], dtype=torch.long))
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    tl += float(loss); nb += 1
                lv = predict(model, vt, maxlen)
                vacc = float((lv.argmax(1) == y[va]).mean())
                vloss = float(-lv[np.arange(len(va)), y[va]].mean())
                hist.append({"epoch": ep + 1, "train_loss": tl / nb, "val_acc": vacc, "val_loss": vloss, "elapsed_s": time.time() - t0})
                print(f"[{k} s{seed}] epoch {ep + 1}: train loss {tl / nb:.4f}, val acc {vacc:.4f}, val loss {vloss:.4f}, "
                      f"{time.time() - t0:.0f}s", flush=True)
                if (vacc, -vloss) > (best[0], -best[1]):
                    best, bad = (vacc, vloss), 0
                    best_state = {n_: p.detach().clone() for n_, p in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= a.patience:
                        print(f"[{k} s{seed}] early stop after epoch {ep + 1}", flush=True)
                        break
            train_s = time.time() - t0
            model.load_state_dict(best_state)
            t1 = time.time()
            lp = predict(model, test_texts, maxlen)
            infer_s = time.time() - t1
            best_ep = (max(range(len(hist)), key=lambda i: (hist[i]["val_acc"], -hist[i]["val_loss"])) + 1) if hist else 0
            res = {"key": k, "seed": seed, "item_j": js, "logp": lp, "hist": hist, "best_epoch": best_ep, "train_s": train_s,
                   "infer_s": infer_s, "n_train": len(tr), "n_val": len(va), "n_test": len(js), "maxlen": maxlen, "model": model_name,
                   "lr": a.lr, "head_lr": a.head_lr, "epochs_max": epochs, "patience": a.patience, "batch": bs,
                   "threads": torch.get_num_threads()}
            R10.wpkl(outp, res)
            acc = float((lp.argmax(1) == d.gold[js]).mean())
            print(f"[{k} s{seed}] train {train_s:.0f}s, test inference {infer_s:.0f}s ({len(js)} items), test acc (raw) {acc:.4f}", flush=True)
            del model, opt, best_state


def ft_probs(d, seed: int = 0, prior: bool = True):
    f = WORK / f"ft_{d.key}_s{seed}.pkl"
    if not f.exists():
        return None, None
    r = R10.rpkl(f)
    p = np.exp(r["logp"].astype(float))
    p = p / p.sum(1, keepdims=True)
    if prior and d.prior is not None:
        w = d.prior / np.maximum(d.share, 1e-9)
        p = p * w[None, :]
        p = p / p.sum(1, keepdims=True)
    return p, r


def cmd_a2(a):
    D = R10.load_all()
    lr = R10.rpkl(R10.LR_PKL)
    out = []
    for k in DENSE:
        d = D[k]
        t = d.table(DENSE[k])
        js, g = t["j"], d.gold[t["j"]]
        seeds = sorted(int(p.stem.split("_s")[-1]) for p in WORK.glob(f"ft_{k}_s*.pkl"))
        if not seeds:
            print(f"[{k}] no fine-tuned model yet")
            continue
        cols, names, info = [], [], []
        hits_pc, hits_raw = [], []
        for s in seeds:
            ppc, r = ft_probs(d, s, True)
            praw, _ = ft_probs(d, s, False)
            assert np.array_equal(r["item_j"], js)
            hits_pc.append(R10.hit(ppc, g)); hits_raw.append(R10.hit(praw, g))
            info.append(r)
        h_pc = np.mean(hits_pc, 0)                # mean over seeds (expected accuracy of one fine-tuning run)
        h_raw = np.mean(hits_raw, 0)
        lt = R10.lr_probs(d, lr, "tuned_pc")[js]
        systems = {"fine-tuned MiniLM-L6 (prior-corrected)" if d.prior is not None else "fine-tuned MiniLM-L6": h_pc,
                   "fine-tuned MiniLM-L6, no prior correction": h_raw,
                   "tuned dense LR (prior-corrected; r10 baseline b)": R10.hit(lt, g),
                   "frozen dense vote": R10.hit(d.vote("dense")[js], g)}
        for si, s in enumerate(seeds):
            systems[f"fine-tuned seed {s} (prior-corrected)"] = hits_pc[si]
        V = np.stack([t["acc_t"] - v for v in systems.values()], 1)
        dr = R10.boot_cols(V, d.clusters(js), B, seed=1301 + len(k))
        for c, (nm, v) in enumerate(systems.items()):
            lo, hi = q90(dr[:, c])
            row = {"analysis": TAG, "dataset": k, "n": len(js), "n_clusters": len(set(d.clusters(js))), "system": nm,
                   "acc_prompt_pts": pts(t["acc_t"].mean()), "acc_system_pts": pts(v.mean()),
                   "prompt_minus_system_pts": pts(V[:, c].mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi),
                   "p_system_ge_prompt": (1 + int((dr[:, c] <= 0).sum())) / (len(dr) + 1)}
            if nm.startswith("fine-tuned MiniLM-L6") and "no prior" not in nm:
                row["model"] = info[0]["model"]
                row.update({"seeds": " ".join(map(str, seeds)), "n_train": info[0]["n_train"], "n_val": info[0]["n_val"],
                            "maxlen": info[0]["maxlen"], "best_epochs": " ".join(str(max(range(len(r["hist"])), key=lambda i, h=r["hist"]: (h[i]["val_acc"], -h[i]["val_loss"])) + 1)
                                                   for r in info),
                            "epochs_run": " ".join(str(len(r["hist"])) for r in info),
                            "train_s_per_seed": " ".join(f"{r['train_s']:.0f}" for r in info),
                            "infer_ms_per_item": round(1000 * np.mean([r["infer_s"] / r["n_test"] for r in info]), 2),
                            "threads": info[0]["threads"], "val_acc_best": " ".join(f"{max(h['val_acc'] for h in r['hist']):.3f}" for r in info),
                            "acc_bare_pts": pts(t["acc_c"].mean())})
            out.append(row)
        # fine-tuned minus tuned LR (does fine-tuning beat the frozen-embedding LR?)
        v = h_pc - R10.hit(lt, g)
        dd = R10.boot_cols(v, d.clusters(js), B, seed=1311 + len(k))[:, 0]
        lo, hi = q90(dd)
        out.append({"analysis": TAG, "dataset": k, "n": len(js), "system": "fine-tuned minus tuned dense LR",
                    "prompt_minus_system_pts": pts(v.mean()), "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi)})
        print(f"[{k}] prompt {t['acc_t'].mean():.4f} FT(pc) {h_pc.mean():.4f} FT(raw) {h_raw.mean():.4f} LR {R10.hit(lt, g).mean():.4f}")
    write_csv("r11_a2_finetuned_encoder.csv", out)


# ================================================================================================ A3: dev-vs-test leakage (T2)

def cmd_a3(a):
    R10.limit_threads(a.threads)
    import analysis_r8b as RB
    D10 = R10.load_all()
    Ddev = RB.load()
    out, items_out = [], []
    edges_fixed = [0.0, 0.80, 0.85, 0.90, 0.95, 0.99, 1.0001]
    for k, (dsk, P) in {"b77full": ("b77full", 100), "clinc": ("clinc", 80)}.items():
        d = D10[k]
        # ---- dev side (r8b cells: TF-IDF kNN-20 prompt on dev items, the dense neighbours of the same pool)
        c = RB.build_cell(Ddev, dsk, "tfidf", P)
        meta = Ddev["meta"][dsk]
        dev_cls = meta["classes"]
        pool_dev = Ddev["pool"][dsk]
        keep = pool_dev["rank"] < P
        dev_pool_texts = [t for t, k_ in zip(pool_dev["texts"], keep) if k_]
        same_pool = sorted(dev_pool_texts) == sorted(d.r["pool_texts"])
        map_ = np.array([d.oi[o] for o in dev_cls])
        y_dev = map_[c.y]
        jv = np.nan_to_num(Ddev["jev"][(dsk, "tfidf", P)]["P"][c.ix])          # [n, paras, K]
        hit_pp = (jv.argmax(2) == c.y[:, None]).astype(float)
        dev_prompt = hit_pp.mean(1)                                             # mean of per-paraphrase hits (Gate convention)
        di, dsim = Ddev["nb"][(dsk, "dense", P)]
        di, dsim = di[c.ix], dsim[c.ix].astype(float)
        dev_max = dsim[:, 0]
        pl = map_[pool_dev["labels"]]
        # frozen vote rule (top-10, max(cos,0) + 1e-6/(r+1), eps 1e-3, prior-corrected with the Gate prior / pool share)
        K = d.K
        n = len(c.ix)
        pv = np.full((n, K), 1e-3)
        for r in range(10):
            np.add.at(pv, (np.arange(n), pl[di[:, r]]), np.maximum(dsim[:, r], 0.0) + 1e-6 / (r + 1))
        pv /= pv.sum(1, keepdims=True)
        pv_raw = pv.copy()
        if d.prior is not None:
            q = pv * (d.prior / np.maximum(d.share, 1e-6))[None, :]
            pv = q / q.sum(1, keepdims=True)
        dev_vote = R10.hit(pv, y_dev)
        dev_vote_raw = R10.hit(pv_raw, y_dev)
        dev_cl = np.array(["class:" + dev_cls[i] for i in c.y], dtype=object)
        dev_texts = [meta["texts"][i] for i in c.ix]
        pool_set = {p.strip().lower() for p in d.r["pool_texts"]}
        dev_dup = np.array([t.strip().lower() in pool_set for t in dev_texts])
        # ---- test side (Gate): TF-IDF kNN-20 arm items (T1) and dense arm items (T2)
        tt = d.table(R10.TFIDF[k])
        td = d.table(DENSE[k])
        vt_all = R10.hit(d.vote("dense"), d.gold)
        vt_raw_all = R10.hit(d.vote("dense", prior=False), d.gold)
        mx_all = d.nn("dense")[2]
        test_dup_all = np.array([it["text"].strip().lower() in pool_set for it in d.items])
        sides = {"dev (r8c N126 items)": dict(prompt=dev_prompt, vote=dev_vote, vote_raw=dev_vote_raw, mx=dev_max, cl=dev_cl, dup=dev_dup,
                                              prompt_name="TF-IDF kNN-20"),
                 "test, TF-IDF arm items (T1)": dict(prompt=tt["acc_t"], vote=vt_all[tt["j"]], vote_raw=vt_raw_all[tt["j"]], mx=mx_all[tt["j"]],
                                                     cl=np.array(d.class_clusters(tt["j"]), dtype=object), dup=test_dup_all[tt["j"]],
                                                     prompt_name="TF-IDF kNN-20"),
                 "test, dense arm items (T2)": dict(prompt=td["acc_t"], vote=vt_all[td["j"]], vote_raw=vt_raw_all[td["j"]], mx=mx_all[td["j"]],
                                                    cl=np.array(d.class_clusters(td["j"]), dtype=object), dup=test_dup_all[td["j"]],
                                                    prompt_name="dense kNN-20")}
        # quantile edges on the pooled max-sim (dev + T1 test items)
        pooled_mx = np.r_[sides["dev (r8c N126 items)"]["mx"], sides["test, TF-IDF arm items (T1)"]["mx"]]
        edges_q = np.r_[0.0, np.quantile(pooled_mx, [0.2, 0.4, 0.6, 0.8]), 1.0001]
        # distribution rows
        for sn, s in sides.items():
            mx = s["mx"]
            out.append({"analysis": TAG, "table": "max dense cosine to the pool", "dataset": k, "side": sn, "n": len(mx),
                        "same_pool_texts_as_gate": same_pool, "mean": round(float(mx.mean()), 4), "median": round(float(np.median(mx)), 4),
                        "p10": round(float(np.quantile(mx, 0.1)), 4), "p90": round(float(np.quantile(mx, 0.9)), 4),
                        "share_ge_0.90": round(float((mx >= 0.9).mean()), 3), "share_ge_0.95": round(float((mx >= 0.95).mean()), 3),
                        "share_ge_0.99": round(float((mx >= 0.99).mean()), 3), "share_exact_duplicate_in_pool": round(float(s["dup"].mean()), 3),
                        "acc_prompt_pts": pts(s["prompt"].mean()), "prompt": s["prompt_name"], "acc_vote_pts": pts(s["vote"].mean()),
                        "acc_vote_no_prior_pts": pts(s["vote_raw"].mean()), "prompt_minus_vote_pts": pts((s["prompt"] - s["vote"]).mean())})
        # strata rows + matched comparisons
        for ename, edges in (("pooled quintiles", edges_q), ("fixed edges", np.array(edges_fixed))):
            for sn, s in sides.items():
                b_ = np.clip(np.digitize(s["mx"], edges[1:-1], right=False), 0, len(edges) - 2)
                s["bin_" + ename] = b_
                for bi in range(len(edges) - 1):
                    m = b_ == bi
                    if not m.any():
                        continue
                    out.append({"analysis": TAG, "table": f"strata ({ename})", "dataset": k, "side": sn,
                                "stratum": f"[{edges[bi]:.3f}, {min(edges[bi + 1], 1.0):.3f})", "n": int(m.sum()),
                                "share": round(float(m.mean()), 3), "acc_vote_pts": pts(s["vote"][m].mean()),
                                "acc_prompt_pts": pts(s["prompt"][m].mean()), "prompt_minus_vote_pts": pts((s["prompt"] - s["vote"])[m].mean())})
            # matched: reweight the test side to the dev side's stratum distribution (direct standardisation), bootstrap both sides
            dev = sides["dev (r8c N126 items)"]
            nb_ = len(edges) - 1
            wdev = np.bincount(dev["bin_" + ename], minlength=nb_) / len(dev["mx"])
            for tn in ("test, TF-IDF arm items (T1)", "test, dense arm items (T2)"):
                te = sides[tn]
                for metric in ("vote", "prompt", "prompt_minus_vote", "vote_raw"):
                    vd = dev["prompt"] - dev["vote"] if metric == "prompt_minus_vote" else dev[metric]
                    vt = te["prompt"] - te["vote"] if metric == "prompt_minus_vote" else te[metric]
                    bt = te["bin_" + ename]
                    ok_bins = [bi for bi in range(nb_) if wdev[bi] > 0 and (bt == bi).sum() > 0]
                    miss = float(sum(wdev[bi] for bi in range(nb_) if bi not in ok_bins))
                    w = wdev[ok_bins] / wdev[ok_bins].sum()
                    matched = float(sum(w_ * vt[bt == bi].mean() for w_, bi in zip(w, ok_bins)))
                    raw_diff = float(vd.mean() - vt.mean())
                    # bootstrap draws (class clusters, independently per side; dev mean is unweighted = its own distribution)
                    dvd = R10.boot_cols(vd, dev["cl"], 10000, seed=1401 + len(metric))[:, 0]
                    invt, Wt, _ = boot_W(te["cl"], 10000, 1402 + len(metric) + len(tn))
                    mt = np.zeros(10000)
                    for w_, bi in zip(w, ok_bins):
                        msk = bt == bi
                        S_ = np.bincount(invt, weights=np.where(msk, vt, 0.0), minlength=Wt.shape[1])
                        N_ = np.bincount(invt, weights=msk.astype(float), minlength=Wt.shape[1])
                        mt += w_ * (Wt @ S_) / np.maximum(Wt @ N_, 1e-12)
                    rawt = R10.boot_cols(vt, te["cl"], 10000, seed=1402 + len(metric) + len(tn))[:, 0]
                    lo_r, hi_r = q90(dvd - rawt)
                    lo_m, hi_m = q90(dvd - mt)
                    out.append({"analysis": TAG, "table": f"matched dev vs test ({ename})", "dataset": k, "test_side": tn, "metric": metric,
                                "n_dev": len(vd), "n_test": len(vt), "dev_pts": pts(vd.mean()), "test_raw_pts": pts(vt.mean()),
                                "test_matched_to_dev_pts": pts(matched), "dev_minus_test_raw_pts": pts(raw_diff),
                                "raw_ci90": ci_str(100 * lo_r, 100 * hi_r), "dev_minus_test_matched_pts": pts(vd.mean() - matched),
                                "matched_ci90": ci_str(100 * lo_m, 100 * hi_m), "dev_weight_without_test_support": round(miss, 3)})
        for sn, s in sides.items():
            for j in range(len(s["mx"])):
                items_out.append({"dataset": k, "side": sn, "max_dense_cos": round(float(s["mx"][j]), 5), "acc_prompt": s["prompt"][j],
                                  "hit_vote": s["vote"][j], "cluster": s["cl"][j], "exact_dup": int(s["dup"][j])})
        print(f"[{k}] same pool texts: {same_pool}; dev n {n}, dev prompt {dev_prompt.mean():.4f} vote {dev_vote.mean():.4f}", flush=True)
    write_csv("r11_a3_dev_leakage.csv", out)
    write_csv("r11_a3_dev_leakage_items.csv", items_out)


# ================================================================================================ A4: single-call accuracy

def cmd_a4(a):
    D = R10.load_all()
    lr = R10.rpkl(R10.LR_PKL)
    prim = {}
    import csv as _csv
    for r in _csv.DictReader(open(RES / "gate_arms.csv", encoding="utf-8")):
        prim[r["arm"]] = r
    out = []
    for k, d in D.items():
        for aid in sorted(d.arms):
            t = d.table(aid)
            js = t["j"]
            cl = d.clusters(js)
            A = d.arms[aid]
            cols = {"acc_c_para0": t["hc0"], "acc_c_para1": t["hc1"], "acc_t_para0": t["ht0"], "acc_t_para1": t["ht1"],
                    "d_para0": t["ht0"] - t["hc0"], "d_para1": t["ht1"] - t["hc1"], "para1_minus_para0_t": t["ht1"] - t["ht0"],
                    "para1_minus_para0_c": t["hc1"] - t["hc0"]}
            V = np.stack(list(cols.values()), 1)
            dr = R10.boot_cols(V, cl, 10000, seed=1501 + len(aid))
            ci = {c: q90(dr[:, i]) for i, c in enumerate(cols)}
            tokc0 = float(A["tokc"][t["r0"]].mean()); tokc1 = float(A["tokc"][t["r1"]].mean())
            tokt0 = float(A["tokt"][t["r0"]].mean()); tokt1 = float(A["tokt"][t["r1"]].mean())
            hav_c = R10.hit(t["p_c"], d.gold[js]); hav_t = R10.hit(t["p_t"], d.gold[js])
            row = {"analysis": TAG, "dataset": k, "arm": aid.replace("GATE_", ""), "role": prim.get(aid, {}).get("role", ""),
                   "n_items": len(js), "acc_c_reported_pts": pts(t["acc_c"].mean()), "acc_t_reported_pts": pts(t["acc_t"].mean())}
            for c in ("acc_c_para0", "acc_c_para1", "acc_t_para0", "acc_t_para1", "d_para0", "d_para1", "para1_minus_para0_t",
                      "para1_minus_para0_c"):
                row[c + "_pts"] = pts(V[:, list(cols).index(c)].mean())
                row[c + "_ci90"] = ci_str(100 * ci[c][0], 100 * ci[c][1])
            row.update({"acc_c_2call_avgvec_pts": pts(hav_c.mean()), "acc_t_2call_avgvec_pts": pts(hav_t.mean()),
                        "tok_c_per_call_para0": round(tokc0, 1), "tok_c_per_call_para1": round(tokc1, 1),
                        "tok_t_per_call_para0": round(tokt0, 1), "tok_t_per_call_para1": round(tokt1, 1),
                        "usd_per_1k_one_call_c": round(np.mean([tokc0, tokc1]) * PRICE * 1000, 5),
                        "usd_per_1k_one_call_t": round(np.mean([tokt0, tokt1]) * PRICE * 1000, 5),
                        "usd_per_1k_two_calls_t": round((tokt0 + tokt1) * PRICE * 1000, 5)})
            out.append(row)
        if k in DENSE:
            t = d.table(DENSE[k])
            js, g = t["j"], d.gold[t["j"]]
            pv = d.vote("dense")[js]
            lt = R10.lr_probs(d, lr, "tuned_pc")[js]
            ens = lambda *ps: np.prod([p + 1e-3 for p in ps], axis=0)
            base = {"frozen dense vote (0 tokens)": (R10.hit(pv, g), R10.hit(pv, g)),
                    "tuned dense LR, prior-corrected (0 tokens)": (R10.hit(lt, g), R10.hit(lt, g)),
                    "bare x vote": (R10.hit((t["pc0"] + 1e-3) * pv, g), R10.hit((t["pc1"] + 1e-3) * pv, g)),
                    "bare x vote x tuned LR": (R10.hit(ens(t["pc0"], pv, lt), g), R10.hit(ens(t["pc1"], pv, lt), g)),
                    "dense kNN-20 prompt": (t["ht0"], t["ht1"]), "bare": (t["hc0"], t["hc1"])}
            ftp, _ = ft_probs(d, 0, True)
            if ftp is not None:
                base["fine-tuned MiniLM-L6, seed 0 (0 tokens)"] = (R10.hit(ftp, g), R10.hit(ftp, g))
            tokb = np.mean(d.arms[DENSE[k]]["tokc"]); tokk = np.mean(d.arms[DENSE[k]]["tokt"])
            cost = {"frozen dense vote (0 tokens)": 0.0, "tuned dense LR, prior-corrected (0 tokens)": 0.0, "bare x vote": tokb,
                    "bare x vote x tuned LR": tokb, "dense kNN-20 prompt": tokk, "bare": tokb, "fine-tuned MiniLM-L6, seed 0 (0 tokens)": 0.0}
            for nm, (h0, h1) in base.items():
                V = np.c_[t["ht0"] - h0, t["ht1"] - h1, h0, h1]
                dr = R10.boot_cols(V, d.clusters(js), 10000, seed=1511 + len(nm))
                out.append({"analysis": TAG, "dataset": k, "arm": "BASELINE " + nm, "role": "baseline (dense-arm items)", "n_items": len(js),
                            "acc_t_para0_pts": pts(h0.mean()), "acc_t_para1_pts": pts(h1.mean()),
                            "acc_t_para0_ci90": ci_str(100 * q90(dr[:, 2])[0], 100 * q90(dr[:, 2])[1]),
                            "acc_t_para1_ci90": ci_str(100 * q90(dr[:, 3])[0], 100 * q90(dr[:, 3])[1]),
                            "prompt_minus_this_para0_pts": pts(V[:, 0].mean()), "prompt_minus_this_para0_ci90": ci_str(100 * q90(dr[:, 0])[0], 100 * q90(dr[:, 0])[1]),
                            "prompt_minus_this_para1_pts": pts(V[:, 1].mean()), "prompt_minus_this_para1_ci90": ci_str(100 * q90(dr[:, 1])[0], 100 * q90(dr[:, 1])[1]),
                            "usd_per_1k_one_call_t": round(cost[nm] * PRICE * 1000, 5)})
    write_csv("r11_a4_single_call.csv", out)


# ================================================================================================ A5: cross-fitted cascade

def cascade_rules(d, t, lr, include_ft: bool = True):
    js, g = t["j"], d.gold[t["j"]]
    pv = d.vote("dense")[js]
    lt = R10.lr_probs(d, lr, "tuned_pc")[js]
    I, S, _ = d.nn("dense")
    lab = d.y_pool[I[js]]
    rules = {"tuned LR confidence": (lt.max(1), R10.hit(lt, g)), "vote confidence": (pv.max(1), R10.hit(pv, g))}
    agree_k = np.ones(len(js))
    for kk in range(2, 21):
        agree_k = np.where((agree_k == kk - 1) & np.all(lab[:, :kk] == lab[:, :1], axis=1), kk, agree_k)
    rules["top-k dense neighbours agree"] = (agree_k, (lab[:, 0] == g).astype(float))
    if include_ft:
        fp, _ = ft_probs(d, 0, True)
        if fp is not None:
            rules["fine-tuned encoder confidence"] = (fp.max(1), R10.hit(fp, g))
    return rules


def thresholds_for(rname, conf):
    if rname.startswith("top-k"):
        return np.array([kk - 0.5 for kk in range(1, 22)])
    return np.array(sorted(set(np.quantile(conf, np.linspace(0, 1, 201)).tolist()) | {1.0 + 1e-9, -1.0}))


def choose(Macc_w, sent_w, full_w, rule: str):
    """Pick a threshold index on the training fold. Macc_w: [T] weighted cascade accuracy; sent_w: [T]; full_w: scalar."""
    if rule == "within0.5":
        ok = Macc_w >= full_w - 0.005
        cand = np.where(ok)[0]
        # smallest share sent; ties -> highest accuracy
        return cand[np.lexsort((-Macc_w[cand], sent_w[cand]))[0]]
    if rule == "maxacc":
        best = Macc_w.max()
        cand = np.where(Macc_w >= best - 1e-12)[0]
        return cand[np.argmin(sent_w[cand])]
    raise ValueError(rule)


def crossfit_once(M, L, jev, w, foldA, rule):
    """2-fold cross-fit with item weights w (bootstrap multiplicities); returns (weighted cascade acc, weighted share sent,
    weighted full acc) over all items, thresholds chosen on the other fold."""
    accs, sents, fulls, tot = 0.0, 0.0, 0.0, 0.0
    for A in (foldA, ~foldA):
        Bm = ~A
        wa, wb = w * A, w * Bm
        if wa.sum() == 0 or wb.sum() == 0:
            continue
        accA = (M @ wa) / wa.sum()
        sentA = 1 - (L @ wa) / wa.sum()
        fullA = float(jev @ wa) / wa.sum()
        i = choose(accA, sentA, fullA, rule)
        accs += float(M[i] @ wb); sents += float((1 - L[i]) @ wb); fulls += float(jev @ wb); tot += wb.sum()
    return accs / tot, sents / tot, fulls / tot


def cmd_a5(a):
    R10.limit_threads(a.threads)
    D = R10.load_all()
    lr = R10.rpkl(R10.LR_PKL)
    summ, figdata = [], {}
    R_SPLITS, BN = a.splits, a.boot
    insample = {(r["dataset"], r["rule"]): r for r in csv.DictReader(open(RES / "r10_a5_cascade_summary.csv", encoding="utf-8"))}
    for k in DENSE:
        d = D[k]
        t = d.table(DENSE[k])
        js = t["j"]
        jev = t["acc_t"].astype(np.float64)
        full = jev.mean()
        tok = float(np.mean(d.arms[DENSE[k]]["tokt"]))
        tok_bare = float(np.mean(d.arms[DENSE[k]]["tokc"]))
        cl = np.array(d.clusters(js), dtype=object)
        uq, inv = np.unique(cl.astype(str), return_inverse=True)
        G = len(uq)
        rules = cascade_rules(d, t, lr)
        figdata[k] = {"full": full, "bare": t["acc_c"].mean(), "curves": {}, "cf": {}, "ins": {}}
        for rname, (conf, loc) in rules.items():
            ths = thresholds_for(rname, conf)
            L = (conf[None, :] > ths[:, None]).astype(np.float64)            # [T, n] local?
            M = L * loc[None, :] + (1 - L) * jev[None, :]                     # [T, n] cascade hit
            figdata[k]["curves"][rname] = list(zip((1 - L.mean(1)).tolist(), M.mean(1).tolist()))
            for op in ("within0.5", "maxacc"):
                # point estimate: average over R random 2-fold partitions OF CLUSTERS
                rng = np.random.default_rng(1601 + len(k) + len(rname) + len(op))
                ones = np.ones(len(jev))
                pe = np.array([crossfit_once(M, L, jev, ones, (rng.integers(0, 2, G) == 0)[inv], op) for _ in range(R_SPLITS)])
                acc_cf, sent_cf, full_cf = pe.mean(0)
                # bootstrap: resample clusters, redo one random partition + selection inside each draw
                rngb = np.random.default_rng(1701 + len(k) + len(rname) + len(op))
                bd = np.zeros((BN, 3))
                for b in range(BN):
                    wc = np.bincount(rngb.integers(0, G, G), minlength=G).astype(np.float64)
                    w = wc[inv]
                    bd[b] = np.mean([crossfit_once(M, L, jev, w, (rngb.integers(0, 2, G) == 0)[inv], op) for _ in range(a.bparts)], 0)
                dd = bd[:, 0] - bd[:, 2]
                lo, hi = q90(dd)
                slo, shi = q90(bd[:, 1])
                # in-sample (selected on all test items) for reference
                i_in = choose(M.mean(1), 1 - L.mean(1), full, op)
                ins_acc, ins_sent = float(M[i_in].mean()), float(1 - L[i_in].mean())
                cost_cf = sent_cf * tok * PRICE * 1000
                row = {"analysis": TAG, "dataset": k, "rule": rname, "operating_point": "smallest share within 0.5 pt of full (on the training fold)"
                       if op == "within0.5" else "maximum accuracy (on the training fold)", "n": len(js), "n_clusters": G,
                       "full_knn20_acc_pts": pts(full), "bare_acc_pts": pts(t["acc_c"].mean()), "local_only_acc_pts": pts(loc.mean()),
                       "crossfit_share_to_jev": round(float(sent_cf), 4), "share_ci90": f"[{slo:.3f}, {shi:.3f}]",
                       "crossfit_cascade_acc_pts": pts(acc_cf), "crossfit_minus_full_pts": pts(acc_cf - full_cf),
                       "ci90_lo_pts": pts(lo), "ci90_hi_pts": pts(hi), "p_cascade_ge_full": round(float((dd >= 0).mean()), 4),
                       "insample_share_to_jev": round(ins_sent, 4), "insample_minus_full_pts": pts(ins_acc - full),
                       "r10_insample_share (within 0.5)": insample.get((k, rname), {}).get("min_fraction_to_jev_within_0.5pt", ""),
                       "usd_per_1k_full_one_call": round(tok * PRICE * 1000, 5), "usd_per_1k_cascade_crossfit": round(cost_cf, 5),
                       "usd_per_1k_bare_one_call": round(tok_bare * PRICE * 1000, 5),
                       "cost_ratio_full_over_cascade": round(tok * PRICE * 1000 / max(cost_cf, 1e-12), 1),
                       "splits": R_SPLITS, "boot_draws": BN, "partitions_per_boot_draw": a.bparts, "fold_unit": "cluster (gold class for >= 50 options, near-dup group otherwise)"}
                summ.append(row)
                figdata[k]["cf"][(rname, op)] = (sent_cf, acc_cf, full + lo, full + hi, slo, shi)
                figdata[k]["ins"][(rname, op)] = (ins_sent, ins_acc)
                print(f"  A5 {k:<10} {rname:<30} {op:<10} cf share {sent_cf:.3f} [{slo:.3f},{shi:.3f}] d {100 * (acc_cf - full_cf):+.2f} "
                      f"[{100 * lo:+.2f},{100 * hi:+.2f}] | in-sample {ins_sent:.3f} {100 * (ins_acc - full):+.2f}", flush=True)
    write_csv("r11_a5_cascade_crossfit.csv", summ)
    fig25_v2(figdata)


def fig25_v2(figdata: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"vote confidence": OKABE["blue"], "tuned LR confidence": OKABE["verm"], "top-k dense neighbours agree": OKABE["green"],
           "fine-tuned encoder confidence": OKABE["orange"]}
    ls = {"vote confidence": "-", "tuned LR confidence": "--", "top-k dense neighbours agree": ":", "fine-tuned encoder confidence": "-."}
    ks = list(figdata)
    fig, axg = plt.subplots(2, 3, figsize=(13.5, 8.2))
    axes = axg.ravel()[:len(ks)]
    leg_ax = axg.ravel()[-1]
    for ax, k in zip(axes, ks):
        f = figdata[k]
        for rname, c in f["curves"].items():
            c = sorted(c)
            ax.plot([100 * s for s, _ in c], [100 * a_ for _, a_ in c], ls[rname], color=col[rname], lw=1.5, label=rname, alpha=0.9)
        ax.axhline(100 * f["full"], color=OKABE["black"], lw=1, label="all items to Jev kNN-20")
        ax.axhspan(100 * f["full"] - 0.5, 100 * f["full"], color=OKABE["grey"], alpha=0.25, lw=0, label="within 0.5 pt")
        ax.axhline(100 * f["bare"], color=OKABE["purple"], lw=1, ls="-.", label="bare Jev (all items)")
        for (rname, op), (s_, a_, lo, hi, slo, shi) in f["cf"].items():
            mk = "o" if op == "within0.5" else "D"
            ax.errorbar([100 * s_], [100 * a_], yerr=[[100 * max(a_ - lo, 0)], [100 * max(hi - a_, 0)]],
                        xerr=[[100 * max(s_ - slo, 0)], [100 * max(shi - s_, 0)]], fmt=mk, color=col[rname], ms=6, mec="black", mew=0.7,
                        capsize=2, lw=0.9, zorder=5)
            is_, ia_ = f["ins"][(rname, op)]
            ax.plot([100 * is_], [100 * ia_], mk, mfc="none", mec=col[rname], ms=6, mew=1.0, zorder=4)
        lo_y = max(100 * f["bare"] - 1, 100 * f["full"] - 6)
        top = max([100 * f["full"] + 2.0] + [100 * a_ + 0.5 for c in f["curves"].values() for _, a_ in c]
                  + [100 * v[3] + 0.3 for v in f["cf"].values()])
        ax.set_ylim(lo_y, top)
        if 100 * f["bare"] < lo_y:
            ax.text(99, lo_y + 0.15, f"bare Jev {100 * f['bare']:.1f}% (below axis)", ha="right", va="bottom", fontsize=7,
                    color=OKABE["purple"])
        ax.set_title(LABEL[k], fontsize=10)
        ax.set_xlabel("% of items sent to Jev kNN-20")
        ax.set_ylabel("cascade accuracy (%)")
        ax.grid(alpha=0.3)
    from matplotlib.lines import Line2D
    hs, ls_ = [], []
    for ax in axes:
        for h_, l2 in zip(*ax.get_legend_handles_labels()):
            if l2 not in ls_:
                hs.append(h_); ls_.append(l2)
    hs += [Line2D([], [], marker="o", ls="", color="grey", mec="black", label="cross-fitted: smallest share within 0.5 pt"),
           Line2D([], [], marker="D", ls="", color="grey", mec="black", label="cross-fitted: maximum accuracy"),
           Line2D([], [], marker="o", ls="", mfc="none", mec="grey", label="same rule selected on all test items (optimistic)")]
    leg_ax.axis("off")
    leg_ax.legend(handles=hs, fontsize=9, loc="center", frameon=False)
    fig.suptitle("Cascade with cross-fitted thresholds (2-fold over clusters, averaged over random splits; 90% cluster-bootstrap bars)\n"
                 "Exploratory, confirmatory test items", fontsize=11)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "fig25_cascade_v2.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


def cmd_fig25(a):
    """Redraw fig25_cascade_v2.png from r11_a5_cascade_crossfit.csv (curves recomputed; no re-bootstrap)."""
    D = R10.load_all()
    lr = R10.rpkl(R10.LR_PKL)
    rows = list(csv.DictReader(open(RES / "r11_a5_cascade_crossfit.csv", encoding="utf-8")))
    figdata = {}
    for k in DENSE:
        d = D[k]
        t = d.table(DENSE[k])
        jev = t["acc_t"].astype(np.float64)
        full = jev.mean()
        figdata[k] = {"full": full, "bare": t["acc_c"].mean(), "curves": {}, "cf": {}, "ins": {}}
        for rname, (conf, loc) in cascade_rules(d, t, lr).items():
            ths = thresholds_for(rname, conf)
            L = (conf[None, :] > ths[:, None]).astype(np.float64)
            M = L * loc[None, :] + (1 - L) * jev[None, :]
            figdata[k]["curves"][rname] = list(zip((1 - L.mean(1)).tolist(), M.mean(1).tolist()))
        for r in rows:
            if r["dataset"] != k:
                continue
            op = "within0.5" if r["operating_point"].startswith("smallest") else "maxacc"
            slo, shi = (float(x) for x in r["share_ci90"].strip("[]").split(","))
            figdata[k]["cf"][(r["rule"], op)] = (float(r["crossfit_share_to_jev"]), float(r["crossfit_cascade_acc_pts"]) / 100,
                                                 full + float(r["ci90_lo_pts"]) / 100, full + float(r["ci90_hi_pts"]) / 100, slo, shi)
            figdata[k]["ins"][(r["rule"], op)] = (float(r["insample_share_to_jev"]), full + float(r["insample_minus_full_pts"]) / 100)
    fig25_v2(figdata)


# ================================================================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["a1", "a1re", "ft", "a2", "a3", "a4", "a5", "fig25"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=0, help="0 = per-dataset default (FT_EPOCHS)")
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--model", default="")
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--head-lr", dest="head_lr", type=float, default=2e-3)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--bparts", type=int, default=4, help="a5: random 2-fold partitions averaged inside each bootstrap draw")
    a = ap.parse_args()
    a.threads = min(a.threads, 4)
    {"a1": cmd_a1, "a1re": cmd_a1_reanalyze, "ft": cmd_ft, "a2": cmd_a2, "a3": cmd_a3, "a4": cmd_a4, "a5": cmd_a5, "fig25": cmd_fig25}[a.cmd](a)


if __name__ == "__main__":
    main()
