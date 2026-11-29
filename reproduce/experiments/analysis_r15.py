"""Round 15: FREE, EXPLORATORY (post hoc) analyses requested by the v8 reviews.  NO API CALL, EVER.

The response cache is opened read-only (SQLite mode=ro, stages.gate.ROCache or a plain mode=ro connection); a miss is
skipped, never fetched.  Run 5 is live: none of its files are read except through the shared cache (read-only), and none of
its processes are touched.  No existing or frozen file is edited: outputs go to experiments/results/r15_*.csv and work files to
~/.jev-prompt-lab/r15_work.

    python experiments/analysis_r15.py ts         # 1. CFPB time split: how the 2026 items were sampled; post hoc prior correction
    python experiments/analysis_r15.py extract4   #    Run 4 X1 + X3 rows from the cache + local models (work file for 2 and 5)
    python experiments/analysis_r15.py heldout    # 2. held-out size for design choice (R3 E3): Runs 2, 3, 4
    python experiments/analysis_r15.py pool100    # 3. pooled 100-per-class local product minus prompt (R1 E1)
    python experiments/analysis_r15.py classrob   # 4. Run 1 tests under gold-class clusters (R1 E2)
    python experiments/analysis_r15.py dm         # 5. option-description matching rival vs the Section 7 model (R2 W3)
    python experiments/analysis_r15.py clones     # 6. Kev-0.8B / Laya open-clone pilot (prereg experiments/clones/prereg.json)
    python experiments/analysis_r15.py sizes      # 7. sample size of every confirmatory test (audit M-4)

Every number is exploratory.  Intervals are 90% percentile cluster bootstraps unless stated.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "4") or 4), 4))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sqlite3  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r15.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_r10_confirmatory as R10  # noqa: E402  (puts src/ on sys.path)

ROOT, RES = R10.ROOT, R10.RES
WORK = Path(os.environ.get("R15_WORK", Path.home() / ".jev-prompt-lab" / "r15_work"))
R4_PKL = WORK / "run4_extract.pkl"
CACHE = Path.home() / ".jev-prompt-lab" / "data" / "cache.sqlite"
TAG = "EXPLORATORY (post hoc, round 15)"
EPS = 1e-3
pts, q90 = R10.pts, R10.q90


def write_csv(name: str, rows: list[dict]) -> Path:
    path = RES / name
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else (json.dumps(v) if isinstance(v, (list, dict)) else v))
                        for k, v in r.items()})
    print("wrote", path.relative_to(ROOT), len(rows), "rows")
    return path


def ci_s(d, nd=1):
    lo, hi = q90(d)
    return f"[{100 * lo:+.{nd}f}, {100 * hi:+.{nd}f}]"


def limit():
    R10.limit_threads(4)


def ro_conn():
    c = sqlite3.connect(CACHE.as_uri() + "?mode=ro", uri=True, timeout=60)
    c.execute("SELECT 1 FROM responses LIMIT 1")
    return c


def check_freezes():
    from jev_prompt_lab.stages import run4 as R4
    st = R4.freeze_status(None)
    print("Run 4 manifest:", "OK" if st["run4"][0] else "NOT VERIFIED", "| Run 3:", "OK" if st["run3"][0] else "NOT VERIFIED",
          "| Gate 2:", "OK" if st["gate2"][0] else "NOT VERIFIED", "| Gate:", "unchanged" if st["gate"][0] else "CHANGED", flush=True)
    if not all(v[0] for v in st.values()):
        raise SystemExit("REFUSED: a freeze manifest does not verify; labels stay sealed")


# ================================================================================================ 1. time split

def _metrics(pred: np.ndarray, gold: np.ndarray, K: int, W: np.ndarray):
    from jev_prompt_lab.stages import run4 as R4
    return R4._f1_parts(pred, gold, K, W)


def _norm(P):
    return P / np.maximum(P.sum(-1, keepdims=True), 1e-300)


def em_prior(P: np.ndarray, base: np.ndarray, iters: int = 500, tol: float = 1e-10) -> np.ndarray:
    """Saerens et al. (2002) EM: test prior q from posteriors P trained under prior `base` (label-free)."""
    q = base.copy()
    for _ in range(iters):
        post = _norm(P * (q / np.maximum(base, 1e-12))[None, :])
        qn = post.mean(0)
        if np.abs(qn - q).max() < tol:
            q = qn
            break
        q = qn
    return q


def cmd_ts(a):
    limit()
    t0 = time.time()
    check_freezes()
    from threadpoolctl import threadpool_limits
    from jev_prompt_lab.datasets import run4 as D4
    from jev_prompt_lab.stages import run4 as R4
    from jev_prompt_lab.stages.r8_retrieval import default_embedder, make_ns
    meta = json.loads((RES / "run4_run_meta.json").read_text(encoding="utf-8"))["datasets"]["cfpbt"]
    opts = sorted(meta["pool_window_counts"])
    D4._DEV_OPTS[:] = opts                                     # the 8 dev products (no stream pass over rows 0..79,999)
    K = len(opts)
    oi = {o: j for j, o in enumerate(opts)}
    rows_out = []
    # ---------------------------------------------------------------- A. how the 2026 test items were sampled
    memo = json.loads(D4._sealed_memo_path().read_text(encoding="utf-8"))
    info = memo["info"]
    frozen = R4.frozen_items()["datasets"]["cfpbt"]
    c = ro_conn()
    gold, resp = {}, defaultdict(dict)
    for key, tag in c.execute("SELECT key, tag FROM obs WHERE stage='S1' AND tag LIKE '%\"tech\": \"R4_cfpbt_dense\"%'"):
        d = json.loads(tag)
        gold[d["item_id"]] = d["gold"]
        resp[d["item_id"]][(d["arm"], int(d["para"]))] = key
    keys = sorted({k for v in resp.values() for k in v.values()})
    rec = {}
    for s in range(0, len(keys), 500):
        ch = keys[s:s + 500]
        for k_, r_ in c.execute(f"SELECT key, record FROM responses WHERE key IN ({','.join('?' * len(ch))})", ch):
            rec[k_] = json.loads(r_)["probs"]
    c.close()
    st = D4.build_cfpbt(frozen_ids=frozen["fresh_ids"], unseal=False)
    # the live run unsealed, dropped out-of-scope products (label filter), then took the first 2,000: the sealed list in the
    # frozen order, restricted to ids with a cached Run 4 row, must give exactly those 2,000 and nothing else
    items = [it for it in st.items if it.id in gold][: R4.N_TS]
    ids = [it.id for it in items]
    assert set(ids) == set(gold), f"time-split items differ from the cached Run 4 items ({len(set(ids) ^ set(gold))})"
    last = max(j for j, it in enumerate(st.items) if it.id in gold)
    skipped_out_of_scope = (last + 1) - len(items)
    print(f"[A] {len(items)} cached items = the first {last + 1} frozen candidates minus {skipped_out_of_scope} with no cached row "
          f"(out-of-scope products dropped by the label filter: {skipped_out_of_scope / (last + 1):.1%})", flush=True)
    items = [replace(it, gold=gold[it.id]) for it in items]
    G = np.array([oi[it.gold] for it in items])
    n = len(items)
    test_share = np.bincount(G, minlength=K) / n
    pw = np.array([meta["pool"]["pool_window_shares"][o] for o in opts])
    pool_rows = memo["pool"]
    # 2025 pool sample by month: volume and credit-reporting share (pool rows carry dates and products, dev-side labels)
    CR = "Credit reporting or other personal consumer reports"
    bym = defaultdict(list)
    for r_, _t, g_, d_ in pool_rows:
        bym[d_[:7]].append(g_)
    scale = info["pool_window_rows_in_scope"] / len(pool_rows)
    for m_ in sorted(bym):
        v = bym[m_]
        rows_out.append({"analysis": TAG, "table": "A. 2025 pool window by month (uniform sample of 1,200 in-scope narratives)",
                         "month": m_, "sample_n": len(v), "est_in_scope_narratives": round(len(v) * scale),
                         "credit_reporting_share": round(sum(x == CR for x in v) / len(v), 4)})
    tr = np.array([int(i.split("-")[-1]) for i in ids])
    cr_rows = [int(i.split("-")[-1]) for i, it in zip(ids, items) if it.gold == CR]
    q = np.quantile(tr, np.linspace(0, 1, 6))
    for lo_, hi_ in zip(q, q[1:]):
        sel = (tr >= lo_) & (tr <= hi_)
        rows_out.append({"analysis": TAG, "table": "A. test items by stream position (quintiles of stream row)",
                         "rows": f"{int(lo_)}..{int(hi_)}", "n": int(sel.sum()),
                         "credit_reporting_share": round(float(np.mean([g_ == oi[CR] for g_ in G[sel]])), 4)})
    nx = len(items)
    cand, gate_twins, r2 = info["test_candidates_kept"], frozen.get("gate_removed_pool_twins"), frozen.get("removed_r2_sent_twins")
    lab_f = meta.get("label_filtered")
    removed_unlabelled = (gate_twins or 0) + (r2 or 0)
    cr_obs = test_share[oi[CR]]
    bound_hi = (cr_obs * meta["items"] + removed_unlabelled) / (cand)
    flow = [("2026 narratives at stream rows >= 400,000 (test window)", info["test_window_rows"]),
            ("label-free seeded hash sample kept (G.order_key)", cand),
            ("after Gate rule: TF-IDF >= 0.9 twins of the 2025 pool removed", frozen.get("candidates_gate_rules")),
            ("after R1 (never sent)", frozen.get("candidates_gate_rules", 0) - frozen.get("sent_r1", 0)),
            ("after R2 (twins of narratives in rows 0..399,999 removed)", frozen.get("fresh_sealed")),
            ("after the post-unsealing label filter (product among the 8 dev products)", meta.get("items")),
            ("used (first 2,000 in the fixed hash order)", nx)]
    for s_, v in flow:
        rows_out.append({"analysis": TAG, "table": "A. sampling flow of the 2026 test items", "step": s_, "n": v})
    rows_out += [
        {"analysis": TAG, "table": "A. checks", "step": "narratives in stream rows 0..399,999 (excluded from the test window), any date", "n": info["sent_texts"]},
        {"analysis": TAG, "table": "A. checks", "step": "removed before unsealing (pool twins + sent twins), labels unknown", "n": removed_unlabelled},
        {"analysis": TAG, "table": "A. checks", "step": "removed by the label filter (out-of-scope products)", "n": lab_f},
        {"analysis": TAG, "table": "A. checks", "step": "credit-reporting share, used test items", "n": round(float(cr_obs), 4)},
        {"analysis": TAG, "table": "A. checks", "step": "upper bound on the credit-reporting share of the 6,000 sampled candidates (every removed item credit reporting)", "n": round(float(bound_hi), 4)},
        {"analysis": TAG, "table": "A. checks", "step": "upper bound if all 7,060 early-row narratives were 2026 credit reporting",
         "n": round(float((cr_obs * info["test_window_rows"] + info["sent_texts"]) / (info["test_window_rows"] + info["sent_texts"])), 4)},
        {"analysis": TAG, "table": "A. checks", "step": "2025 in-scope narratives per month (mean)", "n": round(info["pool_window_rows_in_scope"] / 12)},
        {"analysis": TAG, "table": "A. checks", "step": "2026 narratives per month at rows >= 400k (Jan 1 - Jun 12, all products)",
         "n": round(info["test_window_rows"] / (162 / 30.44))},
        {"analysis": TAG, "table": "A. checks", "step": "credit-reporting stream rows among test items: min / median", "n": f"{min(cr_rows)} / {int(np.median(cr_rows))}"}]
    print(f"[A] test share CR {cr_obs:.3f}; bound {bound_hi:.3f}; 2025 monthly CR shares:",
          {m_: round(sum(x == CR for x in v) / len(v), 2) for m_, v in sorted(bym.items())}, flush=True)
    # ---------------------------------------------------------------- B. systems and post hoc prior correction
    with threadpool_limits(4):
        emb = default_embedder()
        nd = make_ns(st.dev, "dense", emb)
        nd.items = list(items)
        Xq = nd.embed([str(it.request.state) for it in items])
        lab, _tx, mat = nd.pool(10 ** 9)
        pool_cnt = Counter(lab)
        pshare = np.array([pool_cnt.get(o, 0) / len(lab) for o in opts])
        lr_raw, lr_info = R4.lr_fit(lab, mat, Xq, opts, None)            # LR under the pool's own shares (no correction)
        vote_raw = R4.vote_fit(lab, mat, Xq, opts, None)
    print(f"[B] LR {lr_info}; pool counts {dict(pool_cnt)} ({time.time() - t0:.0f}s)", flush=True)

    def retarget(P, target):        # local expert trained on the pool: p * target / pool share (the pipeline's own rule)
        if target is None:
            return P
        return _norm(P * (target / np.maximum(pshare, 1e-9))[None, :])
    PC = np.array([[[rec[resp[i][("c", p)]].get(o, 0.0) for o in opts] for p in range(2)] for i in ids])
    PT = np.array([[[rec[resp[i][("t", p)]].get(o, 0.0) for o in opts] for p in range(2)] for i in ids])
    uni = np.full(K, 1.0 / K)
    q_mean_bare = PC.mean((0, 1))
    q_em_bare = em_prior(PC.mean(1), uni)
    q_em_lr = em_prior(retarget(lr_raw, pw), pw)
    q_em_prod = em_prior(_norm((PC.mean(1) + EPS) * (retarget(vote_raw, uni) + EPS) * (retarget(lr_raw, uni) + EPS)), uni)
    tv = lambda x: 0.5 * float(np.abs(x - test_share).sum())
    for nm, qq in (("true 2026 test shares", test_share), ("2025 pool-window shares", pw), ("2025 pool sample shares", pshare),
                   ("mean bare Jev probability on the 2026 items", q_mean_bare), ("EM on bare Jev (uniform base)", q_em_bare),
                   ("EM on LR (2025 base)", q_em_lr), ("EM on the uniform-prior product", q_em_prod)):
        rows_out.append({"analysis": TAG, "table": "B. class-share estimates (label-free unless 'true')", "estimate": nm,
                         "tv_distance_to_true": round(tv(qq), 4), "credit_reporting": round(float(qq[oi[CR]]), 4),
                         "shares": {o: round(float(x), 4) for o, x in zip(opts, qq)}})
    print("[B] TV to true shares:", {"pool-window": round(tv(pw), 3), "EM bare": round(tv(q_em_bare), 3), "EM LR": round(tv(q_em_lr), 3),
                                     "mean bare": round(tv(q_mean_bare), 3), "EM product": round(tv(q_em_prod), 3)}, flush=True)
    q_hat = q_em_bare                                           # the label-free re-estimate used below

    def jev(Pp, target):            # Jev's output times target shares (uniform base: the paper's 'multiply by the shares' lever)
        return Pp if target is None else _norm(Pp * target[None, :])

    def product(pc, tv_, tl, once=None):
        s = (pc + EPS) * (retarget(vote_raw, tv_) + EPS) * (retarget(lr_raw, tl) + EPS)
        return s if once is None else s * once[None, :]
    sysdef = {   # name -> (setting, function of paraphrase p -> score matrix)
        "bare | as run": ("as run", lambda p: PC[:, p]),
        "prompt | as run": ("as run", lambda p: PT[:, p]),
        "product | as run (local experts at 2025 shares)": ("as run", lambda p: product(PC[:, p], pw, pw)),
        "LR | as run (2025 shares)": ("as run", lambda p: retarget(lr_raw, pw)),
        "bare | x true 2026 shares": ("oracle shares", lambda p: jev(PC[:, p], test_share)),
        "prompt | x true 2026 shares": ("oracle shares", lambda p: jev(PT[:, p], test_share)),
        "product | local experts re-targeted to true 2026 shares": ("oracle shares", lambda p: product(PC[:, p], test_share, test_share)),
        "product | local experts uniform, x true 2026 shares once": ("oracle shares", lambda p: product(PC[:, p], uni, uni, test_share)),
        "LR | re-targeted to true 2026 shares": ("oracle shares", lambda p: retarget(lr_raw, test_share)),
        "bare | x EM-estimated shares": ("EM shares (label-free)", lambda p: jev(PC[:, p], q_hat)),
        "prompt | x EM-estimated shares": ("EM shares (label-free)", lambda p: jev(PT[:, p], q_hat)),
        "product | local experts re-targeted to EM shares": ("EM shares (label-free)", lambda p: product(PC[:, p], q_hat, q_hat)),
        "product | local experts uniform, x EM shares once": ("EM shares (label-free)", lambda p: product(PC[:, p], uni, uni, q_hat)),
        "LR | re-targeted to EM shares": ("EM shares (label-free)", lambda p: retarget(lr_raw, q_hat)),
        "product | local experts uniform (balanced), no shares": ("uniform", lambda p: product(PC[:, p], uni, uni)),
        "LR | uniform": ("uniform", lambda p: retarget(lr_raw, uni)),
    }
    preds = {nm: [np.argmax(f(p), 1) for p in range(2)] for nm, (_s, f) in sysdef.items()}
    # reproduction check against run4_timesplit.csv
    ref = {r["test"]: float(r["accuracy"]) for r in csv.DictReader(open(RES / "run4_timesplit.csv", encoding="utf-8"))
           if r["analysis"] == "time split, system (group clusters)"}
    for nm, rk in (("bare | as run", "TS_bare"), ("prompt | as run", "TS_prompt"),
                   ("product | as run (local experts at 2025 shares)", "TS_product"), ("LR | as run (2025 shares)", "TS_lr")):
        acc = float(np.mean([np.mean(pp == G) for pp in preds[nm]]))
        rows_out.append({"analysis": TAG, "table": "checks", "estimate": f"reproduce {rk}", "this_run": round(acc, 5), "run4_timesplit": ref[rk]})
        print(f"  check {rk}: {acc:.5f} vs {ref[rk]:.5f}", flush=True)
    W0 = np.ones((1, n))
    Bn = a.boot
    draws = {}
    for scheme in ("group", "class"):
        cl = [it.meta["cluster"] if scheme == "group" else it.gold for it in items]
        uc, inv = np.unique(np.asarray(cl, dtype=object).astype(str), return_inverse=True)
        rng = np.random.default_rng(1501 if scheme == "group" else 1502)
        W = rng.multinomial(len(uc), [1 / len(uc)] * len(uc), size=Bn).astype(float)[:, inv]
        for nm, pp in preds.items():
            pt_ = [_metrics(x, G, K, W0) for x in pp]
            bs = [_metrics(x, G, K, W) for x in pp]
            draws[scheme, nm] = ([float(np.mean([x[m][0] for x in pt_])) for m in range(3)], [np.mean([x[m] for x in bs], 0) for m in range(3)])
    MET = ("accuracy", "macro_f1", "worst_class_recall")
    for nm, (setting, _f) in sysdef.items():
        sysn, var = nm.split(" | ")
        pt_, dg = draws["group", nm]
        _, dc = draws["class", nm]
        row = {"analysis": TAG, "table": "B. systems (2,000 2026 items; mean of 2 paraphrases)", "system": sysn, "variant": var, "setting": setting}
        for m, mn in enumerate(MET):
            row[mn] = round(pt_[m], 4)
            row[mn + "_ci90_group"] = ci_s(dg[m])
            row[mn + "_ci90_class"] = ci_s(dc[m])
        rec_ = [float(np.mean([np.mean(pp[G == cc] == cc) for pp in preds[nm]])) for cc in range(K)]
        row["recall_by_class"] = {o: round(x, 3) for o, x in zip(opts, rec_)}
        rows_out.append(row)
    contr = [("product | as run (local experts at 2025 shares)", "prompt | as run", "as run"),
             ("prompt | as run", "bare | as run", "as run"),
             ("product | local experts re-targeted to true 2026 shares", "prompt | x true 2026 shares", "oracle shares"),
             ("product | local experts uniform, x true 2026 shares once", "prompt | x true 2026 shares", "oracle shares"),
             ("prompt | x true 2026 shares", "bare | x true 2026 shares", "oracle shares"),
             ("product | local experts re-targeted to true 2026 shares", "prompt | as run", "oracle product vs uncorrected prompt"),
             ("product | local experts re-targeted to EM shares", "prompt | x EM-estimated shares", "EM shares (label-free)"),
             ("product | local experts uniform, x EM shares once", "prompt | x EM-estimated shares", "EM shares (label-free)"),
             ("prompt | x EM-estimated shares", "bare | x EM-estimated shares", "EM shares (label-free)"),
             ("product | local experts uniform (balanced), no shares", "prompt | as run", "uniform"),
             ("bare | x true 2026 shares", "bare | as run", "correction gain"),
             ("prompt | x true 2026 shares", "prompt | as run", "correction gain"),
             ("product | local experts re-targeted to true 2026 shares", "product | as run (local experts at 2025 shares)", "correction gain"),
             ("bare | x EM-estimated shares", "bare | as run", "correction gain"),
             ("product | local experts re-targeted to EM shares", "product | as run (local experts at 2025 shares)", "correction gain")]
    for x, y, setting in contr:
        row = {"analysis": TAG, "table": "B. contrasts (x minus y, accuracy points)", "x": x, "y": y, "setting": setting}
        for m, mn in enumerate(MET):
            for scheme in ("group", "class"):
                d = draws[scheme, x][1][m] - draws[scheme, y][1][m]
                if scheme == "group":
                    row[mn] = round(100 * (draws[scheme, x][0][m] - draws[scheme, y][0][m]), 2)
                row[f"{mn}_ci90_{scheme}"] = ci_s(d)
        rows_out.append(row)
    write_csv("r15_ts_prior_correction.csv", rows_out)
    print(f"ts done ({time.time() - t0:.0f}s)")
    for r in rows_out:
        if r["table"].startswith("B. systems"):
            print(f"  {r['system']:<8} {r['variant']:<58} acc {r['accuracy']:.4f} {r['accuracy_ci90_group']:<16} mF1 {r['macro_f1']:.4f} worst {r['worst_class_recall']:.4f}")
        if r["table"].startswith("B. contrasts"):
            print(f"  {r['x'][:44]:<44} - {r['y'][:34]:<34} acc {r['accuracy']:+.2f} {r['accuracy_ci90_group']}  mF1 {r['macro_f1']:+.2f} worst {r['worst_class_recall']:+.2f}")


# ================================================================================================ Run 4 extract (X1, X3)

def cmd_extract4(a):
    limit()
    t0 = time.time()
    check_freezes()
    from threadpoolctl import threadpool_limits
    import analysis_r13 as R13
    import analysis_r14 as R14
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.datasets import run3 as D3
    from jev_prompt_lab.datasets import run4 as D4
    from jev_prompt_lab.screen import Technique
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import r8_mechanism as RM
    from jev_prompt_lab.stages import run4 as R4
    from jev_prompt_lab.stages.r8_retrieval import default_embedder, make_ns
    frozen = R4.frozen_items()
    emb = default_embedder()
    bd = R4.Bundle()
    out = {"datasets": {}}
    with threadpool_limits(4):
        for k in R4.KEYS:
            fz = frozen["datasets"][k]
            sealed = D3.build_gate_key(k, unseal=False)
            s4 = D4.build_fresh(k, frozen_ids=fz["fresh_ids"], unseal=True, manifest_ok=True, sealed=sealed)
            s4.items = s4.items[: R4.n_use(k)]
            bd.sets[k] = s4
            nt = make_ns(s4.dev, "tfidf")
            nt.items = list(s4.items)
            bd.ns[k] = nt
            emb.embed([t for o in s4.dev["opts"] for t in s4.dev["pool"][o]] + [str(it.request.state) for it in s4.items])
            nd = make_ns(s4.dev, "dense", emb)
            nd.items = list(s4.items)
            bd.nsd[k] = nd
            for b_ in ("dense5", "dense100"):
                aid = R4.arm_of(k, b_)
                bd.techs[aid] = R4.build_arm(bd, R4.ARM[aid])
            for v, kk in R4.X3_VARIANTS:
                aid = R4.x3_arm(k, v, kk)
                bd.techs[aid] = R4.build_arm(bd, R4.ARM[aid])
            print(f"[{k}] {len(s4.items)} items ({time.time() - t0:.0f}s)", flush=True)
        ro = GS.ROCache(data_dir() / "cache.sqlite")
        rows = R4.rows_from_cache(bd, ro)
        ro.close()
        tabs = R4.tables(rows)
        for k in R4.KEYS:
            L = R4.local_models(bd, k)
            opts = list(L["opts"])
            oi = {o: j for j, o in enumerate(opts)}
            K = len(opts)
            items = bd.sets[k].items
            rec = {"opts": opts, "items": [{"id": it.id, "gold": oi[it.gold], "cluster": it.meta["cluster"]} for it in items],
                   "idx": L["idx"], "lr5": L["lr5"], "lr100": L["lr100"], "cen5": L["cen5"], "vote100": L["vote100"], "info": L["info"], "arms": {}}
            for b_ in ("dense5", "dense100"):
                aid = R4.arm_of(k, b_)
                tab = tabs[aid]
                order = [it.id for it in items if it.id in tab]
                rec["arms"][b_] = {"ids": order, "pc": np.array([[R13.vec(tab[i]["pc"][p], opts) for p in range(2)] for i in order]),
                                   "pt": np.array([[R13.vec(tab[i]["pt"][p], opts) for p in range(2)] for i in order]),
                                   "hc": np.array([tab[i]["hc"] for i in order], float), "ht": np.array([tab[i]["ht"] for i in order], float)}
            # X3 blocks (the r14 construction: display re-derived with stages.run4.x3_plan and checked against the builder)
            ns, ndd = bd.ns[k], bd.nsd[k]
            A_obs, ids = R4.x3_table(bd, tabs, k)
            bare = tabs[R4.arm_of(k, "dense5")]
            pool_t = ns.pool(RM.P100)
            lab_d, tx_d, m_d = ndd.pool(R4.P)
            assert list(pool_t[0]) == list(lab_d) and list(pool_t[1]) == list(tx_d)
            m_d = np.asarray(m_d, np.float32)
            itm = {it.id: it for it in items}
            Eq = np.asarray(ndd.embed([str(itm[i].request.state) for i in ids]), np.float32)
            meta3 = bd.meta[R4.x3_arm(k, "del", 3)]["x3"]
            metaR = bd.meta[R4.x3_arm(k, "dist", 3)]["x3"]
            bad = 0
            blocks = {arm: {"LB": [], "PJ": [], "gold": [], "ev": ([], [], [], []), "item": [], "hit": []} for arm in R14.ARMS9}
            arm_aid = {"D1": ("del", 1), "D2": ("del", 2), "D3": ("del", 3), "R1": ("dist", 1), "R2": ("dist", 2),
                       "R3": ("dist", 3), "S2": ("same", 2), "S3": ("same", 3)}
            for nn, i in enumerate(ids):
                it = itm[i]
                pl = R4.x3_plan(ns, it, opts)
                if pl["gold_shown"] != 3 or meta3[i]["ranks"] != sorted(pl["order"][:3]) or metaR[i]["rivals"] != pl["rivals"][:3]:
                    bad += 1
                true_idx = [oi[x] for x in pl["true"]]
                riv = [oi[x] for x in pl["rivals"]]
                sd = (m_d[pl["shown"]] @ Eq[nn]).astype(np.float64)
                g = oi[it.gold]
                for arm in R14.ARMS9:
                    keep, labs = R14.labels_for(arm, true_idx, pl["order"], riv)
                    B_ = blocks[arm]
                    for p in range(R4.PARAS):
                        r = len(B_["LB"])
                        B_["LB"].append(R13.lognorm(R13.vec(bare[i]["pc"][p], opts)))
                        if arm == "a0":
                            src = tabs[R4.x3_arm(k, "del", 1)][i]["pc"][p]
                            hit = tabs[R4.x3_arm(k, "del", 1)][i]["hc"][p]
                        else:
                            src = tabs[R4.x3_arm(k, *arm_aid[arm])][i]["pt"][p]
                            hit = tabs[R4.x3_arm(k, *arm_aid[arm])][i]["ht"][p]
                        B_["PJ"].append(R13.vec(src, opts))
                        B_["gold"].append(g)
                        B_["item"].append(i)
                        B_["hit"].append(float(hit))
                        R13.ev_append(B_["ev"], r, labs, sd[keep], None)
            rec["x3"] = {"ids": ids, "obs": A_obs, "blocks": blocks, "mismatch": bad, "K": K}
            out["datasets"][k] = rec
            print(f"[{k}] X1 arms {[len(rec['arms'][b]['ids']) for b in rec['arms']]}, X3 feasible {len(ids)} (mismatch {bad}) ({time.time() - t0:.0f}s)", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    R10.wpkl(R4_PKL, out)
    # reproduction: X1a, X1b pooled (dataset-equal) point estimates
    for nm, b_, fn in (("X1a", "dense5", lambda d, A, js, p: (A["pc"][:, p] + EPS) * (d["lr5"][js] + EPS)),
                       ("X1b", "dense100", lambda d, A, js, p: (A["pc"][:, p] + EPS) * (d["vote100"][js] + EPS) * (d["lr100"][js] + EPS))):
        est = []
        for k, d in out["datasets"].items():
            A = d["arms"][b_]
            js = np.array([d["idx"][i] for i in A["ids"]])
            g = np.array([d["items"][j]["gold"] for j in js])
            v = np.mean([(np.argmax(fn(d, A, js, p), 1) == g) - A["ht"][:, p] for p in range(2)], 0)
            est.append(v.mean())
        print(f"check {nm}: {100 * np.mean(est):+.3f} (run4_primary: X1a -0.636, X1b -0.731)")
    print(f"wrote {R4_PKL} ({time.time() - t0:.0f}s)")


# ================================================================================================ design tables (Runs 2, 3, 4)

def hitp(P, g):
    return (np.argmax(P, -1) == g).astype(float)


def design_tables() -> dict:
    """(run, dataset, budget) -> {'acc': [N, D] paraphrase-averaged hits, 'names': designs, 'gold': [N], 'cl_group': [N]}."""
    import analysis_r12 as R12
    out = {}
    # ---------------- Run 2 (Gate 2 fresh items)
    E2 = R12.load2()
    for k, d in E2.items():
        for P in (5, 100):
            try:
                t = d.arm(f"dense{P}")
            except KeyError:
                continue
            js = t["j"]
            g = d.gold[js]
            hb = np.stack([hitp(t["pc"][:, p], g) for p in range(2)], 1)
            D = {"bare": hb.mean(1), "prompt": t["ht"].mean(1)}
            if P == 100:
                D["product"] = np.mean([hitp((t["pc"][:, p] + EPS) * (d.vote100[js] + EPS) * (d.lr100[js] + EPS), g) for p in range(2)], 0)
                D["cascade"] = np.where(d.local[js][:, None], (d.lr100[js].argmax(1) == g)[:, None].astype(float), t["ht"]).mean(1)
            else:
                cen, _ = d.centroid_P(5)
                D["bare x LR5"] = np.mean([hitp((t["pc"][:, p] + EPS) * (d.lr5[js] + EPS), g) for p in range(2)], 0)
                D["bare x centroid5"] = np.mean([hitp((t["pc"][:, p] + EPS) * (cen[js] + EPS), g) for p in range(2)], 0)
            out["Run 2", k, P] = {"names": list(D), "acc": np.stack(list(D.values()), 1), "gold": g, "cl_group": d.cl[js]}
    # ---------------- Run 3
    import analysis_r13 as R13
    ex = R10.rpkl(R13.R3_PKL)
    for k in R13.R3_KEYS:
        Dd = ex["datasets"][k]
        pos = {it["id"]: j for j, it in enumerate(Dd["items"])}
        for P in (5, 100):
            A = ex["arms"].get(f"R3_{k}_dense{P}")
            if A is None:
                continue
            js = np.array([pos[i] for i in A["ids"]])
            g = np.array([Dd["items"][j]["gold"] for j in js])
            D = {"bare": np.mean([hitp(A["pc"][:, p], g) for p in range(A["paras"])], 0), "prompt": A["ht"].mean(1)}
            if P == 100:
                D["product"] = np.mean([hitp((A["pc"][:, p] + EPS) * (Dd["vote100"][js] + EPS) * (Dd["lr100"][js] + EPS), g)
                                        for p in range(A["paras"])], 0)
            else:
                D["bare x LR5"] = np.mean([hitp((A["pc"][:, p] + EPS) * (Dd["lr5"][js] + EPS), g) for p in range(A["paras"])], 0)
                D["bare x centroid5"] = np.mean([hitp((A["pc"][:, p] + EPS) * (Dd["cen5"][js] + EPS), g) for p in range(A["paras"])], 0)
            out["Run 3", k, P] = {"names": list(D), "acc": np.stack(list(D.values()), 1), "gold": g,
                                  "cl_group": np.array([Dd["items"][j]["cluster"] for j in js], dtype=object)}
    # ---------------- Run 4
    ex4 = R10.rpkl(R4_PKL)
    for k, d in ex4["datasets"].items():
        for P, b_ in ((5, "dense5"), (100, "dense100")):
            A = d["arms"][b_]
            js = np.array([d["idx"][i] for i in A["ids"]])
            g = np.array([d["items"][j]["gold"] for j in js])
            D = {"bare": np.mean([hitp(A["pc"][:, p], g) for p in range(2)], 0), "prompt": A["ht"].mean(1)}
            if P == 100:
                D["product"] = np.mean([hitp((A["pc"][:, p] + EPS) * (d["vote100"][js] + EPS) * (d["lr100"][js] + EPS), g) for p in range(2)], 0)
            else:
                D["bare x LR5"] = np.mean([hitp((A["pc"][:, p] + EPS) * (d["lr5"][js] + EPS), g) for p in range(2)], 0)
                D["bare x centroid5"] = np.mean([hitp((A["pc"][:, p] + EPS) * (d["cen5"][js] + EPS), g) for p in range(2)], 0)
            out["Run 4", k, P] = {"names": list(D), "acc": np.stack(list(D.values()), 1), "gold": g,
                                  "cl_group": np.array([d["items"][j]["cluster"] for j in js], dtype=object)}
    return out


# ================================================================================================ 2. held-out size

NS_HELD = (50, 100, 200, 400, 800)


def cmd_heldout(a):
    limit()
    t0 = time.time()
    T = design_tables()
    rows, pair_rows = [], []
    R = a.resamples
    z90 = 1.6448536
    agg = defaultdict(list)
    for (run, k, P), t in sorted(T.items()):
        A, names = t["acc"], t["names"]
        N, Dn = A.shape
        full = A.mean(0)
        best = int(np.argmax(full))
        gap = full[best] - np.sort(full)[-2]
        ok1 = full >= full[best] - 0.01
        rows.append({"analysis": TAG, "table": "full-set accuracy", "run": run, "dataset": k, "budget": P, "N_items": N,
                     **{f"acc_{nm}": round(100 * x, 2) for nm, x in zip(names, full)}, "winner": names[best],
                     "gap_to_second_pts": round(100 * gap, 2), "designs_within_1pt": "; ".join(nm for nm, o in zip(names, ok1) if o)})
        rng = np.random.default_rng(1500 + sum(map(ord, f"{run}{k}{P}")))
        for n in NS_HELD:
            if n > N:
                continue
            idx = rng.random((R, N)).argsort(1)[:, :n]
            M = A[idx].mean(1) + rng.random((R, Dn)) * 1e-9            # random tie-break
            pick = M.argmax(1)
            p_right = float((pick == best).mean())
            p_1pt = float(ok1[pick].mean())
            loss = float((full[best] - full[pick]).mean())
            rows.append({"analysis": TAG, "table": "P(pick) by held-out size", "run": run, "dataset": k, "budget": P, "N_items": N, "n_heldout": n,
                         "n_over_N": round(n / N, 3), "designs": "; ".join(names), "winner": names[best],
                         "p_pick_winner": round(p_right, 3), "p_pick_within_1pt": round(p_1pt, 3), "mean_regret_pts": round(100 * loss, 2),
                         **{f"share_pick_{nm}": round(float((pick == j).mean()), 3) for j, nm in enumerate(names)}})
            if n / N <= 0.5:
                agg[P, n].append((p_right, p_1pt))
            for x, y in (("prompt", "bare"), ("prompt", "product"), ("prompt", "cascade"), ("prompt", "bare x LR5"), ("prompt", "bare x centroid5")):
                if x not in names or y not in names:
                    continue
                d = A[:, names.index(x)] - A[:, names.index(y)]
                D_full = d.mean()
                sub = d[idx]
                mu, sd = sub.mean(1), sub.std(1, ddof=1)
                se = sd / math.sqrt(n) * math.sqrt(max(1 - n / N, 0.0) if a.fpc else 1.0)
                lo, hi = mu - z90 * se, mu + z90 * se
                sgn = np.sign(D_full)
                right_sign = float(((np.sign(mu) == sgn) & (mu != 0)).mean()) if sgn != 0 else float("nan")
                conf_right = float(((lo > 0) if sgn > 0 else (hi < 0)).mean())
                conf_wrong = float(((hi < 0) if sgn > 0 else (lo > 0)).mean())
                pair_rows.append({"analysis": TAG, "table": "paired comparison by held-out size", "run": run, "dataset": k, "budget": P,
                                  "N_items": N, "n_heldout": n, "pair": f"{x} - {y}", "full_set_diff_pts": round(100 * D_full, 2),
                                  "p_right_sign": round(right_sign, 3), "p_ci_excludes_0_right": round(conf_right, 3),
                                  "p_ci_excludes_0_wrong": round(conf_wrong, 3), "p_inconclusive": round(1 - conf_right - conf_wrong, 3),
                                  "median_ci_halfwidth_pts": round(100 * float(np.median(z90 * se)), 2)})
                agg["pair", P, f"{x} - {y}", n].append((right_sign, conf_right, conf_wrong, abs(D_full)))
        print(f"[{run} {k} P={P}] N={N} winner {names[best]} gap {100 * gap:.2f} ({time.time() - t0:.0f}s)", flush=True)
    for (P, n), v in sorted((kk, vv) for kk, vv in agg.items() if kk[0] != "pair"):
        rows.append({"analysis": TAG, "table": "P(pick), dataset-equal mean over datasets with n <= N/2", "budget": P, "n_heldout": n,
                     "n_datasets": len(v), "p_pick_winner": round(float(np.mean([x[0] for x in v])), 3),
                     "p_pick_within_1pt": round(float(np.mean([x[1] for x in v])), 3),
                     "min_p_pick_within_1pt": round(float(np.min([x[1] for x in v])), 3)})
    for kk, v in sorted((kk, vv) for kk, vv in agg.items() if kk[0] == "pair"):
        _, P, pair, n = kk
        pair_rows.append({"analysis": TAG, "table": "paired comparison, mean over datasets", "budget": P, "pair": pair, "n_heldout": n,
                          "n_datasets": len(v), "mean_abs_full_diff_pts": round(100 * float(np.mean([x[3] for x in v])), 2),
                          "p_right_sign": round(float(np.nanmean([x[0] for x in v])), 3),
                          "p_ci_excludes_0_right": round(float(np.mean([x[1] for x in v])), 3),
                          "p_ci_excludes_0_wrong": round(float(np.mean([x[2] for x in v])), 3)})
    write_csv("r15_heldout_size.csv", rows)
    write_csv("r15_heldout_pairs.csv", pair_rows)
    for r in rows:
        if r["table"].startswith("P(pick), dataset-equal"):
            print(r)


# ================================================================================================ 3. pooled 100 per class

def _study_rows():
    """(study label, run, dataset, status, per-item values (product - prompt, paraphrase-averaged), gold-class clusters, groups)."""
    import analysis_r12 as R12
    import analysis_r13 as R13
    out = []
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
        out.append(("Run 1 " + k + (" (80/class)" if k == "clinc" else ""), "Run 1", k, "exploratory (Run 1 items)", v,
                    d.class_clusters(js), d.clusters(js)))
    E2 = R12.load2()
    for k, d in E2.items():
        t = d.arm("dense100")
        js, g = t["j"], d.gold[t["j"]]
        e = np.stack([hitp((t["pc"][:, p] + EPS) * (d.vote100[js] + EPS) * (d.lr100[js] + EPS), g) for p in range(2)], 1)
        v = (e - t["ht"]).mean(1)
        st = "G5 (confirmatory, item-level)" if k in ("tweetfin", "cfpb") else "exploratory (Run 2 items)"
        out.append((f"Run 2 {k}", "Run 2", k, st, v, [f"class:{x}" for x in g], list(d.cl[js])))
    ex = R10.rpkl(R13.R3_PKL)
    for k in R13.R3_KEYS:
        Dd = ex["datasets"][k]
        pos = {it["id"]: j for j, it in enumerate(Dd["items"])}
        A = ex["arms"][f"R3_{k}_dense100"]
        js = np.array([pos[i] for i in A["ids"]])
        g = np.array([Dd["items"][j]["gold"] for j in js])
        e = np.stack([hitp((A["pc"][:, p] + EPS) * (Dd["vote100"][js] + EPS) * (Dd["lr100"][js] + EPS), g) for p in range(A["paras"])], 1)
        v = (e - A["ht"]).mean(1)
        st = "H5 (secondary)" if k in ("ledgar", "cfpb3") else "H5i (secondary)"
        out.append((f"Run 3 {k}", "Run 3", k, st, v, [f"class:{x}" for x in g], [Dd["items"][j]["cluster"] for j in js]))
    by = defaultdict(list)
    for r in csv.DictReader(open(RES / "run4_items.csv", encoding="utf-8")):
        if r["test"] == "X1b":
            by[r["dataset"]].append((float(r["value"]), r["gold"], r["group"]))
    for k, v in by.items():
        out.append((f"Run 4 {k}", "Run 4", k, "X1b (confirmatory)", np.array([x[0] for x in v]), [f"class:{x[1]}" for x in v],
                    [x[2] for x in v]))
    return out


def dl_meta(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    w = 1 / se ** 2
    mu_f = float((w * est).sum() / w.sum())
    Q = float((w * (est - mu_f) ** 2).sum())
    k = len(est)
    C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    mu = float((ws * est).sum() / ws.sum())
    se_mu = float(math.sqrt(1 / ws.sum()))
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    from scipy.stats import t as tdist
    tq = tdist.ppf(0.95, max(k - 2, 1))
    pi = (mu - tq * math.sqrt(tau2 + se_mu ** 2), mu + tq * math.sqrt(tau2 + se_mu ** 2))
    return {"k": k, "mu": mu, "ci90": (mu - 1.6448536 * se_mu, mu + 1.6448536 * se_mu), "tau": math.sqrt(tau2), "I2": I2, "Q": Q,
            "pi90": pi, "mu_fixed": mu_f, "p_mu_le_-1.5": float(__import__("scipy.stats", fromlist=["norm"]).norm.cdf((-0.015 - mu) / se_mu))}


def cmd_pool100(a):
    limit()
    S = _study_rows()
    Bn = a.boot
    rows, per = [], {}
    for j, (lab, run, k, st, v, clc, clg) in enumerate(S):
        dc = R10.boot_cols(v, clc, Bn, seed=1551 + j)[:, 0]
        dg = R10.boot_cols(v, clg, Bn, seed=1651 + j)[:, 0]
        per[lab] = {"run": run, "k": k, "st": st, "est": float(v.mean()), "dc": dc, "dg": dg, "n": len(v), "G": len(set(clc))}
        rows.append({"analysis": TAG, "table": "studies (local product minus kNN-20 prompt at 100 per class)", "study": lab, "status": st,
                     "n_items": len(v), "n_classes": len(set(clc)), "estimate_pts": pts(v.mean()),
                     "ci90_class": ci_s(dc, 2), "se_class_pts": round(100 * float(dc.std()), 2),
                     "ci90_item(group)": ci_s(dg, 2), "se_item_pts": round(100 * float(dg.std()), 2)})
    # pool-draw variance (X2: Run 2 items, the Run 2 pool and 5 redraws; per-dataset estimates; class clusters)
    sdp = {}
    for r in csv.DictReader(open(RES / "run4_x2.csv", encoding="utf-8")):
        if r["test"] == "X2 G5 product - prompt100" and r["analysis"].startswith("pool draw") and "class" in r["analysis"]:
            for kk, x in json.loads(r["per_dataset"]).items():
                sdp.setdefault(kk, []).append(float(x))
    sd_pool = {kk: float(np.std(v, ddof=1)) for kk, v in sdp.items()}
    var_pool = float(np.mean([s ** 2 for s in sd_pool.values()]))
    for kk, v in sdp.items():
        rows.append({"analysis": TAG, "table": "pool-draw variability (X2, 6 pools on the same Run 2 items)", "study": f"X2 {kk}",
                     "draws_pts": [round(100 * x, 2) for x in v], "mean_pts": round(100 * float(np.mean(v)), 2), "sd_across_pools_pts": round(100 * sd_pool[kk], 2)})
    multi = [l for l in per if "toxicchat" not in l]
    sets = {"all multi-class studies (13)": multi,
            "all studies incl. ToxicChat (15; ToxicChat at item-level SE)": list(per),
            "fresh-item runs only (Run 3 + Run 4; no selection on Run 1)": [l for l in multi if per[l]["run"] in ("Run 3", "Run 4")],
            "confirmatory/secondary only (G5, H5/H5i, X1b)": [l for l in multi if per[l]["run"] != "Run 1"],
            "Run 4 X1b only": [l for l in multi if per[l]["run"] == "Run 4"]}
    for nm, labs in sets.items():
        est = np.array([per[l]["est"] for l in labs])
        se = np.array([float((per[l]["dg"] if "toxicchat" in l else per[l]["dc"]).std()) for l in labs])
        de = np.mean([per[l]["dg"] if "toxicchat" in l else per[l]["dc"] for l in labs], 0)
        for var_lab, sev in (("class-cluster SE", se), ("class-cluster SE + pool-draw variance", np.sqrt(se ** 2 + var_pool))):
            m = dl_meta(est, sev)
            rows.append({"analysis": TAG, "table": "pooled estimates", "set": nm, "variance": var_lab, "k_studies": m["k"],
                         "dataset_equal_mean_pts": round(100 * float(est.mean()), 2),
                         "dataset_equal_ci90_class": ci_s(de, 2) if var_lab == "class-cluster SE" else "",
                         "re_mu_pts": round(100 * m["mu"], 2), "re_ci90": f"[{100 * m['ci90'][0]:+.2f}, {100 * m['ci90'][1]:+.2f}]",
                         "tau_pts": round(100 * m["tau"], 2), "I2": round(m["I2"], 3), "pi90": f"[{100 * m['pi90'][0]:+.2f}, {100 * m['pi90'][1]:+.2f}]",
                         "p(mu <= -1.5)": round(m["p_mu_le_-1.5"], 4),
                         "share_studies_below_0": round(float((est < 0).mean()), 3), "share_studies_below_-1.5": round(float((est < -0.015).mean()), 3),
                         "range_pts": f"[{100 * est.min():+.2f}, {100 * est.max():+.2f}]"})
    rows.append({"analysis": TAG, "table": "notes", "set": "pool-draw SD used (pts)", "variance": json.dumps({k: round(100 * v, 2) for k, v in sd_pool.items()})})
    write_csv("r15_pool100.csv", rows)
    for r in rows:
        if r["table"] in ("studies (local product minus kNN-20 prompt at 100 per class)", "pooled estimates"):
            print({k: v for k, v in r.items() if k not in ("analysis",)})


# ================================================================================================ 4. class-level robustness (Run 1)

def cmd_classrob(a):
    limit()
    D = R10.load_all()
    prim = {r["test"]: r for r in csv.DictReader(open(RES / "gate_primary.csv", encoding="utf-8"))}
    rows = []
    specs = []
    for tid, r in prim.items():
        comps = json.loads(r["components"])
        for c in comps:
            specs.append((tid, r["kind"], c["arm"], c["ref"], c["n"], c["estimate"], c["ci90"], c["p"], float(r["margin"])))
    for j, (tid, kind, aid, ref, n0, est0, ci0, p0, mg) in enumerate(specs):
        if ref == "vote":
            ds = next(d for d in D.values() if aid in d.arms)
            t = ds.table(aid)
            js = t["j"]
            pv = ds.vote("dense" if "dense" in aid else "tfidf")[js]
            hv = hitp(pv, ds.gold[js])
            d0, d1 = t["ht0"] - hv, t["ht1"] - hv
            avg = (d0 + d1) / 2
        else:
            r_ = None if ref == "control" else ref.replace("arm:", "")
            avg, d0, d1, js, ds = R10.comp_rows(D, aid, r_)
        clg, clc = ds.clusters(js), ds.class_clusters(js)
        m = mg                                   # the pre-registered margin (T2, T6, T7b, T8: 2 points)
        out = {"analysis": TAG, "test": tid, "kind": kind, "component": aid.replace("GATE_", ""), "ref": ref,
               "n_items": len(avg), "n_classes": len(set(clc)), "n_groups": len(set(clg)),
               "estimate_pts": pts(avg.mean()), "prereg_estimate_pts": pts(est0),
               "prereg_ci90 (item-level unit)": f"[{100 * ci0[0]:+.2f}, {100 * ci0[1]:+.2f}]",
               "prereg_cluster_unit": "gold class" if ds.K >= 50 else "near-dup group"}
        rng_seed = 20261115 + 101 * j
        dg = R10.boot_cols(avg, clg, a.boot, seed=rng_seed)[:, 0]
        dc = R10.boot_cols(avg, clc, a.boot, seed=rng_seed + 1)[:, 0]
        out["ci90_item(group)_pts"] = ci_s(dg, 2)
        out["ci90_class_pairs_pts"] = ci_s(dc, 2)
        if len(set(clc)) >= 3:
            wk = "tost" if kind == "tost" else "noninf"
            w = R10.wild_cluster(avg, clc, B=a.boot, seed=rng_seed + 2, m=m if m else 0.0, kind=wk)
            out["ci90_class_wild_pts"] = f"[{100 * w['ci90_lo']:+.2f}, {100 * w['ci90_hi']:+.2f}]"
        def pval(d):
            if kind == "tost":
                return R10.tost_p(d, 0.02)
            if kind == "noninf":
                return (1 + int((d <= -m).sum())) / (len(d) + 1)
            if kind == "harm":
                return (1 + int((d >= 0).sum())) / (len(d) + 1)
            return (1 + int((d <= 0).sum())) / (len(d) + 1)
        out["p_item(group)"] = round(pval(dg), 5)
        out["p_class_pairs"] = round(pval(dc), 5)
        out["prereg_p_component"] = round(float(p0), 5)
        for pp, dd in (("para0", d0), ("para1", d1)):
            dcp = R10.boot_cols(dd, clc, a.boot, seed=rng_seed + 3 + (pp == "para1"))[:, 0]
            out[f"{pp}_estimate_pts"] = pts(dd.mean())
            out[f"{pp}_ci90_class_pts"] = ci_s(dcp, 2)
            out[f"{pp}_p_class"] = round(pval(dcp), 5)
        rows.append(out)
        print(f"{tid:<4} {out['component']:<34} n {len(avg):>5} G {len(set(clc)):>3} est {out['estimate_pts']:+6.2f} item {out['ci90_item(group)_pts']:<18} class {out['ci90_class_pairs_pts']:<18} p_cls {out['p_class_pairs']}", flush=True)
    # test-level IUT p under class clusters
    by = defaultdict(list)
    for r in rows:
        by[r["test"]].append(r)
    for tid, rr in by.items():
        k_ = rr[0]["kind"]
        if k_ in ("tost", "noninf"):
            pi, pc = max(x["p_item(group)"] for x in rr), max(x["p_class_pairs"] for x in rr)
            ppc = max(max(x["para0_p_class"], x["para1_p_class"]) for x in rr)
        else:   # T1-T5: pooled superiority / harm per component (each test one component except T2/T6/T8)
            pi, pc = max(x["p_item(group)"] for x in rr), max(x["p_class_pairs"] for x in rr)
            ppc = max(max(x["para0_p_class"], x["para1_p_class"]) for x in rr)
        rows.append({"analysis": TAG, "test": tid, "kind": k_, "component": "TEST (intersection-union / max p)",
                     "p_item(group)": pi, "p_class_pairs": pc, "p_class_per_paraphrase_IUT": ppc,
                     "prereg_p_component": float(prim[tid]["p_raw"]), "prereg_decision": prim[tid]["decision"]})
    write_csv("r15_classrob_run1.csv", rows)


# ================================================================================================ 5. option-description matching

DM_VARIANTS = {   # name: (statistic, use bare prior)
    "DM-max (no ICL, no prior)": ("max", False),
    "DM-mean (no ICL, no prior)": ("mean", False),
    "DM-max + bare prior": ("max", True),
}


def _dm_stats(b, how):
    key = "_dm_" + how
    if not hasattr(b, key):
        R, K = b.R, b.K
        if how == "max":
            S = np.full(R * K, -np.inf)
            np.maximum.at(S, b.flat, b.ev_sd)
            has = np.isfinite(S)
            S = np.where(has, S, 0.0)
        else:
            s = np.bincount(b.flat, weights=b.ev_sd, minlength=R * K)
            c = np.bincount(b.flat, minlength=R * K)
            has = c > 0
            S = np.where(has, s / np.maximum(c, 1), 0.0)
        setattr(b, key, (S.reshape(R, K), has.reshape(R, K)))
    return getattr(b, key)


def dm_logits(th, b, var):
    how, pri = DM_VARIANTS[var]
    S, has = _dm_stats(b, how)
    z = th["beta"] * np.where(has, S, th["f"])
    if pri:
        z = z + th["a"] * b.LB
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def dm_fit(blocks, var, starts=None):
    import analysis_r13 as R13
    from scipy.optimize import minimize
    names = ("beta", "f", "a") if DM_VARIANTS[var][1] else ("beta", "f")
    bounds = {"beta": (0.0, 400.0), "f": (-1.0, 1.0), "a": (0.0, 5.0)}
    blocks = [R13.subsample(b, R13.FIT_N, 2001 + sum(map(ord, b.name))) for b in blocks]

    def f(x):
        th = dict(zip(names, x))
        return float(np.mean([-(b.PJ * dm_logits(th, b, var)).sum(1).mean() for b in blocks]))
    best = None
    for s0 in (starts or ({"beta": 20.0, "f": 0.3, "a": 0.8}, {"beta": 60.0, "f": 0.5, "a": 0.4}, {"beta": 5.0, "f": 0.0, "a": 1.0})):
        r = minimize(f, [s0[n] for n in names], method="L-BFGS-B", bounds=[bounds[n] for n in names], options={"maxiter": 500})
        if best is None or r.fun < best.fun:
            best = r
    return {"var": var, "theta": dict(zip(names, map(float, best.x))), "ce": float(best.fun)}


def cmd_dm(a):
    limit()
    t0 = time.time()
    import analysis_r13 as R13
    import analysis_r14 as R14
    rows = []
    FB = R13.build_fit_blocks()
    merged = {k: R13.merge(FB[k], k) for k in R13.FIT_KEYS}
    m7 = R10.rpkl(R13.FIT_PKL)["fits"]
    PRIM, PV = "M-log (primary)", "pure vote (a = 0)"
    fits = {}
    for var in DM_VARIANTS:
        fits[var, "all"] = dm_fit([merged[k] for k in R13.FIT_KEYS], var)
        for k in R13.FIT_KEYS:
            fits[var, k] = dm_fit([merged[x] for x in R13.FIT_KEYS if x != k], var, starts=({**{"a": 0.8}, **fits[var, "all"]["theta"]},))
        print(f"[fit] {var}: {fits[var, 'all']['theta']} ce {fits[var, 'all']['ce']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        for h in ("all",) + R13.FIT_KEYS:
            rows.append({"analysis": TAG, "table": "fitted parameters", "system": var, "fit_on": h, **{f"theta_{n}": round(v, 4) for n, v in fits[var, h]["theta"].items()},
                         "train_ce_nats": round(fits[var, h]["ce"], 4)})
    SYS = [PRIM, PV] + list(DM_VARIANTS)

    def pred(sys_, h, b):
        return R13.predict(m7[sys_, h], b) if sys_ in (PRIM, PV) else dm_logits(fits[sys_, h]["theta"], b, sys_)
    # A. LODO fit quality on the fit datasets
    for k in R13.FIT_KEYS:
        b = merged[k]
        for s_ in ["bare prior alone"] + SYS:
            lq = R13.lognorm(np.exp(b.LB)) if s_ == "bare prior alone" else pred(s_, k, b)
            q = R13.quality(lq, b)
            rows.append({"analysis": TAG, "table": "A. clean kNN-20 arms, Run 1 + Run 2 (dataset held out of the fit)", "dataset": R13.LABEL[k],
                         "system": s_, "argmax_agree_with_jev": round(q["argmax_agree_with_jev"], 4), "kl_jev_to_model": round(q["kl_jev_to_model_nats"], 4),
                         "acc_jev": round(q["acc_jev"], 4), "acc_model": round(q["acc_model"], 4), "n_requests": q["n_requests"]})
    # B. Run 3 clean dense kNN-20 arms (out of sample, no refit) and C. Run 3 H2 dose blocks
    ex = R10.rpkl(R13.R3_PKL)
    for k in R13.R3_KEYS:
        for P in (100, 5):
            b = R13.dense_blocks(ex, k, P)
            for s_ in ["bare prior alone"] + SYS:
                lq = R13.lognorm(np.exp(b.LB)) if s_ == "bare prior alone" else pred(s_, "all", b)
                q = R13.quality(lq, b)
                rows.append({"analysis": TAG, "table": f"B. Run 3 clean dense kNN-20 ({P}/class), out of sample", "dataset": R13.LABEL[k], "system": s_,
                             "argmax_agree_with_jev": round(q["argmax_agree_with_jev"], 4), "kl_jev_to_model": round(q["kl_jev_to_model_nats"], 4),
                             "acc_jev": round(q["acc_jev"], 4), "acc_model": round(q["acc_model"], 4), "n_requests": q["n_requests"]})
        ids, blocks = R13.dose_blocks(ex, k)
        for kk, b in enumerate(blocks):
            _, oa, _ = R13.item_mean(b, np.asarray(b.meta["hit"], float))
            for s_ in SYS:
                lq = pred(s_, "all", b)
                q = R13.quality(lq, b)
                _, pa, _ = R13.item_mean(b, (lq.argmax(1) == b.gold).astype(float))
                rows.append({"analysis": TAG, "table": "C. Run 3 H2 wrong-label dose (out of sample)", "dataset": R13.LABEL[k], "k_wrong": kk,
                             "system": s_, "obs_acc_pts": pts(oa.mean()), "pred_acc_pts": pts(pa.mean()), "pred_minus_obs_pts": pts(pa.mean() - oa.mean()),
                             "argmax_agree_with_jev": round(q["argmax_agree_with_jev"], 4), "kl_jev_to_model": round(q["kl_jev_to_model_nats"], 4),
                             "n_items": len(ids)})
        print(f"[Run 3] {k} done ({time.time() - t0:.0f}s)", flush=True)
    # D. Run 4 X3 arms (out of sample, no refit)
    ex4 = R10.rpkl(R4_PKL)
    per = {}
    for k, d in ex4["datasets"].items():
        X = d["x3"]
        ids = X["ids"]
        pos = {i: n for n, i in enumerate(ids)}
        A_pred = {s_: np.zeros((len(ids), 9)) for s_ in SYS}
        A_obs = np.zeros((len(ids), 9))
        agree = {s_: np.zeros(9) for s_ in SYS}
        kl = {s_: np.zeros(9) for s_ in SYS}
        for c_, arm in enumerate(R14.ARMS9):
            B_ = X["blocks"][arm]
            blk = R13.Block(f"{k} {arm}", X["K"], B_["LB"], B_["PJ"], B_["gold"], B_["ev"], {"item": B_["item"]})
            hit_o = np.asarray(B_["hit"])
            byo = defaultdict(list)
            for i, x in zip(B_["item"], hit_o):
                byo[i].append(x)
            for i in ids:
                A_obs[pos[i], c_] = np.mean(byo[i])
            for s_ in SYS:
                lq = pred(s_, "all", blk)
                q = R13.quality(lq, blk)
                agree[s_][c_], kl[s_][c_] = q["argmax_agree_with_jev"], q["kl_jev_to_model_nats"]
                hit = (lq.argmax(1) == blk.gold).astype(float)
                by = defaultdict(list)
                for i, x in zip(B_["item"], hit):
                    by[i].append(x)
                for i in ids:
                    A_pred[s_][pos[i], c_] = np.mean(by[i])
        cl = [f"class:{d['items'][d['idx'][i]]['gold']}" for i in ids]
        per[k] = {"obs": A_obs, "pred": A_pred, "agree": agree, "kl": kl, "cl": cl, "n": len(ids),
                  "obs_frozen": X["obs"]}
        print(f"[Run 4 X3] {k}: obs a0..S3 {np.round(A_obs.mean(0), 3)} (frozen {np.round(X['obs'].mean(0), 3)})", flush=True)
    CON = R14.CONTRASTS
    for k_ in ("pooled",) + tuple(per):
        ks = tuple(per) if k_ == "pooled" else (k_,)
        name = "pooled (dataset-equal)" if k_ == "pooled" else R14.LABEL.get(k_, k_)
        for c_, arm in enumerate(R14.ARMS9):
            row = {"analysis": TAG, "table": "D. Run 4 X3 arm accuracy (out of sample)", "dataset": name, "quantity": arm,
                   "obs_pts": pts(np.mean([per[x]["obs"][:, c_].mean() for x in ks]))}
            for s_ in SYS:
                row[f"pred[{s_}]"] = pts(np.mean([per[x]["pred"][s_][:, c_].mean() for x in ks]))
                row[f"agree[{s_}]"] = round(float(np.mean([per[x]["agree"][s_][c_] for x in ks])), 4)
                row[f"kl[{s_}]"] = round(float(np.mean([per[x]["kl"][s_][c_] for x in ks])), 4)
            rows.append(row)
        for cname in ("X3a: mean_k (D_k - R_k)", "X3b: mean_k=2,3 (S_k - R_k)", "X3c: (D2 - D3) - (D1 - D2)", "del 3 - clean", "dist 3 - clean", "same 3 - clean"):
            w = np.array([CON[cname].get(x, 0.0) for x in R14.ARMS9])
            row = {"analysis": TAG, "table": "D. Run 4 X3 contrasts (out of sample)", "dataset": name, "quantity": cname}
            dob = []
            for j_, x in enumerate(ks):
                dob.append(R10.boot_cols(per[x]["obs"] @ w, per[x]["cl"], a.boot, seed=1700 + j_)[:, 0])
            row["obs_pts"] = pts(np.mean([per[x]["obs"].mean(0) @ w for x in ks]))
            row["obs_ci90"] = ci_s(np.mean(dob, 0))
            for s_ in SYS:
                dpo = [R10.boot_cols(per[x]["pred"][s_] @ w - per[x]["obs"] @ w, per[x]["cl"], a.boot, seed=1700 + j_)[:, 0] for j_, x in enumerate(ks)]
                pe = np.mean([per[x]["pred"][s_].mean(0) @ w for x in ks])
                row[f"pred[{s_}]"] = pts(pe)
                row[f"pred-obs[{s_}]"] = pts(pe - np.mean([per[x]["obs"].mean(0) @ w for x in ks]))
                row[f"pred-obs ci90[{s_}]"] = ci_s(np.mean(dpo, 0))
            rows.append(row)
    write_csv("r15_dm_vs_mechanism.csv", rows)
    print(f"dm done ({time.time() - t0:.0f}s)")


# ================================================================================================ 6. open clones

def cmd_clones(a):
    import importlib
    cl_dir = HERE / "clones"
    sys.path.insert(0, str(cl_dir))
    sys.path.insert(0, str(HERE / "llm_replication"))
    AC = importlib.import_module("analyse_clones")
    tmp = WORK / "clones_out"
    tmp.mkdir(parents=True, exist_ok=True)
    AC.HERE = tmp                                    # write the module's CSVs to the work dir, never over experiments/clones/*.csv
    snap = {p.name: (p.stat().st_size, time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
                     sum(1 for _ in p.open(encoding="utf-8"))) for p in (cl_dir / "scores").glob("*.jsonl")}
    AC.main()
    for nm in ("results_arms.csv", "results_bare.csv", "results_speed.csv", "results_laya_truncation.csv"):
        p = tmp / nm
        if p.exists():
            rows = list(csv.DictReader(open(p, encoding="utf-8")))
            for r in rows:
                r["analysis"] = TAG + " (open-clone pilot, prereg experiments/clones/prereg.json)"
            write_csv("r15_clones_" + nm.replace("results_", ""), rows)
    write_csv("r15_clones_snapshot.csv", [{"file": k, "bytes": v[0], "modified": v[1], "lines": v[2]} for k, v in snap.items()])


# ================================================================================================ 7. sample sizes

def cmd_sizes(a):
    rows = []
    D = R10.load_all()
    prim1 = list(csv.DictReader(open(RES / "gate_primary.csv", encoding="utf-8")))
    for r in prim1:
        comps = json.loads(r["components"])
        uniq = set()
        for c in comps:
            ds = next(d for d in D.values() if c["arm"] in d.arms)
            uniq |= {(ds.key, i) for i in ds.table(c["arm"])["ids"]}
        rows.append({"run": "Run 1", "test": r["test"], "kind": r["kind"], "decision": r["decision"], "unique_items": len(uniq),
                     "analysis_n (as in CSV)": int(r["n_items"]), "components": len(comps),
                     "per_component_n": "; ".join(f"{c['arm'].replace('GATE_', '')} {c['n']}" for c in comps),
                     "clusters (as in CSV)": int(r["n_clusters"])})
    for run, f, fi in (("Run 2", "gate2_primary.csv", "gate2_items.csv"), ("Run 3", "run3_primary.csv", "run3_items.csv"),
                       ("Run 4", "run4_primary.csv", "run4_items.csv")):
        uniq = defaultdict(set)
        for r in csv.DictReader(open(RES / fi, encoding="utf-8")):
            t = r["test"].split("_")[0]
            dsk = r.get("dataset") or r.get("component", "").split(":")[-1]
            uniq[t].add((dsk, r["item"]))
        for r in csv.DictReader(open(RES / f, encoding="utf-8")):
            t = r["test"]
            per = r.get("per_dataset") or ""
            try:
                pd = json.loads(per) if per else {}
                per_s = "; ".join(f"{k} {v.get('n')}" for k, v in pd.items() if isinstance(v, dict) and v.get("n"))
            except Exception:
                per_s = ""
            rows.append({"run": run, "test": t, "kind": r["kind"], "decision": r["decision"], "unique_items": len(uniq.get(t, ())) or "",
                         "analysis_n (as in CSV)": int(float(r["n_items"])), "per_component_n": per_s,
                         "clusters (as in CSV)": int(float(r["n_clusters"]))})
    write_csv("r15_test_sizes.csv", rows)
    for r in rows:
        print(f"{r['run']:<6} {r['test']:<5} {r['kind']:<7} unique {r['unique_items']!s:>6} n {r['analysis_n (as in CSV)']:>6}  {r['decision'][:40]:<40} {r['per_component_n'][:90]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("ts", "extract4", "heldout", "pool100", "classrob", "dm", "clones", "sizes"))
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--fpc", action="store_true", help="heldout: finite-population correction on the paired SE")
    a = ap.parse_args()
    {"ts": cmd_ts, "extract4": cmd_extract4, "heldout": cmd_heldout, "pool100": cmd_pool100, "classrob": cmd_classrob,
     "dm": cmd_dm, "clones": cmd_clones, "sizes": cmd_sizes}[a.cmd](a)


if __name__ == "__main__":
    main()
