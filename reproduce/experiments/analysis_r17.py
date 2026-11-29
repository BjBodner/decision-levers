"""Round 17: FREE, EXPLORATORY (post hoc) statistical re-analyses requested by the v10 reviews (R1 W1/W4/W6/W7, Q3/Q5;
R2 W1/W3, E1, Q4).

NO API CALL, EVER.  The response cache is opened read-only (SQLite URI mode=ro, through stages.gate.ROCache); a miss is
recorded as missing, never fetched; no API key is loaded (config.load_env is never called); a socket guard installed before
any project import refuses every non-loopback connection (HF datasets and models are read offline).  Everything else comes
from the frozen result files in experiments/results/ and the earlier rounds' work pickles (read only).

    python experiments/analysis_r17.py extract   # verify the freeze chains; read Run 5 per-item hits for every model and
                                                 # primary cell (missing responses kept as missing), Run 2 gold labels, and
                                                 # the 15 studies of the 100-per-class pool with their item ids -> work pickle
    python experiments/analysis_r17.py stress    # 1. the round-16 class-level sign-flip stress null, re-run with p-value
                                                 #    distributions kept (null CDF by number of classes = the calibration map), for
                                                 #    the pairs class bootstrap and for the wild-cluster restricted bootstrap
    python experiments/analysis_r17.py tests     # 1. every test of Runs 1-6 with class clusters: pairs bootstrap (the paper's
                                                 #    check); wild-cluster bootstrap-t with Webb weights (WCR); and the pairs p
                                                 #    calibrated twice, against the stress null of its smallest class count
                                                 #    ('bin') and against its own centred class sign-flip null ('own');
                                                 #    Holm within each pre-registered family; Run 5 transfer recount
                                                 # 2. one family over the 29 tests of Runs 1-4 (single Holm; hierarchical
                                                 #    Bonferroni-over-runs + Holm-within), and a 64-test programme family
    python experiments/analysis_r17.py run5mm    # 3. Run 5 cross-model random-effects summary per lever: pooled vendor effect,
                                                 #    between-model SD, joint (shared-item) bootstrap and model x class
                                                 #    pigeonhole bootstrap, prediction interval for a new model
    python experiments/analysis_r17.py refusal   # 4. luna-decisions (OpenAI) refusals: bounds with refused requests scored
                                                 #    wrong / right / worst case / best case
    python experiments/analysis_r17.py pool      # 5. 100-per-class pool: five pooled sets x (DL as in round 15, HKSJ, modified
                                                 #    HKSJ, robust variance by source, joint bootstrap over shared classes and
                                                 #    pools)
    python experiments/analysis_r17.py all       # everything, in this order

Writes experiments/results/r17_*.csv and the work pickle ~/.jev-prompt-lab/r17_work/r17_extract.pkl. No existing, frozen
or src/ file is edited: the project's stages and earlier analysis modules are imported, never modified.

Conventions (as in the paper): accuracy points; paired, paraphrase-averaged item differences; dataset-equal pooling;
gold-class clusters resampled within dataset; one-sided bootstrap p = (1 + #draws on the null side) / (B + 1); Holm at
family-wise 0.05. Everything here is exploratory and cannot change a pre-registered decision.

Wild cluster restricted bootstrap-t (WCR; Cameron, Gelbach & Miller 2008; Webb 2014 six-point weights; MacKinnon & Webb
2017). Statistic theta = (1/D) sum_d mean_{i in d} v_i (a linear statistic). Under H0 theta = theta0 the fitted values
are mean_d - (theta_hat - theta0) (a common shift), restricted residuals e_i = v_i - fitted_i, and the wild sample is
v*_i = fitted_i + w_g e_i with one Webb weight per gold class g. t = (theta - theta0) / SE_CR1, where SE_CR1 is the
class-clustered SE of the dataset-equal mean with factor G_d / (G_d - 1) per dataset. One-sided p from the t* distribution.
"""
from __future__ import annotations

import os
import socket

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "4") or 4), 4))
for _v in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_v] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# ---- offline guard: refuse every non-loopback connection (installed before any project or library import)
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex


def _host(addr) -> str:
    return str(addr[0]) if isinstance(addr, tuple) else str(addr)


def _guard(self, addr):
    if _host(addr) not in _LOOPBACK:
        raise ConnectionRefusedError(f"analysis_r17.py is offline-only: connection to {_host(addr)} refused")
    return _connect(self, addr)


def _guard_ex(self, addr):
    if _host(addr) not in _LOOPBACK:
        raise ConnectionRefusedError(f"analysis_r17.py is offline-only: connection to {_host(addr)} refused")
    return _connect_ex(self, addr)


socket.socket.connect = _guard
socket.socket.connect_ex = _guard_ex

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r17.py is cache-only; --live is not supported")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
RES = ROOT / "experiments" / "results"
WORK = Path(os.environ.get("R17_WORK", Path.home() / ".jev-prompt-lab" / "r17_work"))
PKL = WORK / "r17_extract.pkl"
TAG = "EXPLORATORY (post hoc, round 17)"
ALPHA = 0.05
SEED = 20261117
B_PAIRS = 20000          # pairs class bootstrap draws per test (the pre-registered B)
B_WILD = 9999            # wild-cluster draws per test
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
VENDORS = ("d1-ultra", "decider", "decider-flash", "kev-4b", "luna-decisions", "ms-decision-1")
R5_PLAN = (("jev-1.13", "standard"), ("jev-1.14", "minimal")) + tuple((m, "standard") for m in VENDORS)
R5_FAMILY = ("jev-1.14",) + VENDORS + ("solar-decide",)
OPENAI = "luna-decisions"
SOURCE = {"b77full": "banking77", "clinc": "clinc150", "tweetfin": "tweets", "cfpb": "cfpb", "cfpb3": "cfpb",
          "toxicchat": "toxicchat", "massive": "massive", "ledgar": "ledgar", "metatool": "metatool"}
CONFIRMED16 = ("T1a", "T1b", "T1c", "T3a", "T3c", "T4a", "T4b", "T7a", "T8", "G1c", "H1", "H2", "H3", "X3a", "X3b", "X3c")


# ================================================================================================ small helpers

def log(*a):
    print(*a, flush=True)


def write_csv(name: str, rows: list[dict]) -> Path:
    path = RES / name
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else
                            json.dumps(v, default=float) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})
    log("wrote", path.relative_to(ROOT).as_posix(), len(rows), "rows")
    return path


def read_csv(name: str) -> list[dict]:
    return list(csv.DictReader(open(RES / name, encoding="utf-8")))


def seed_of(*parts) -> int:
    return SEED + zlib.crc32("/".join(map(str, parts)).encode()) % 1000003


def pts(x) -> float:
    return float("nan") if x is None or not np.isfinite(x) else round(100.0 * float(x), 2)


def ci_s(lo, hi, nd=2) -> str:
    return f"[{100 * lo:+.{nd}f}, {100 * hi:+.{nd}f}]" if np.isfinite(lo) and np.isfinite(hi) else ""


def cp95(x: int, n: int) -> tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return lo, hi


def holm(p: dict, alpha: float = ALPHA) -> dict:
    """Holm step-down (stages.gate.holm): adjusted p and reject flag per key."""
    m = len(p)
    order = sorted(p, key=lambda k: (p[k], k))
    out, run, still = {}, 0.0, True
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        still = still and p[k] <= alpha / (m - i)
        out[k] = {"p_holm": run, "reject": bool(still)}
    return out


def tq(df: int, q: float = 0.95) -> float:
    from scipy.stats import t
    return float(t.ppf(q, max(df, 1)))


def nbin(g: int) -> str:
    """Stress-calibration bin for the smallest number of gold classes in a test's datasets."""
    return "2 classes" if g <= 2 else "8 classes" if g <= 8 else "20-25 classes" if g <= 25 else ">= 49 classes"


# ================================================================================================ bootstraps

def wmat(n_clusters: int, draws: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=draws).astype(float)


def _inv(cl):
    u, inv = np.unique(np.asarray(cl, dtype=object).astype(str), return_inverse=True)
    return u, inv


def pairs_draws(blocks: list[dict], key: str, draws: int, seed_tag) -> np.ndarray:
    """The paper's rule: per-dataset cluster (pairs) bootstrap of the item mean, dataset-equal mean of the draws.
    blocks: [{'ds', 'v' (n,) or (n, R), key: clusters}]. Returns (draws,) or (draws, R)."""
    out = []
    for b in blocks:
        V = np.asarray(b["v"], float)
        V = V[:, None] if V.ndim == 1 else V
        u, inv = _inv(b[key])
        S = np.zeros((len(u), V.shape[1]))
        np.add.at(S, inv, V)
        N = np.bincount(inv, minlength=len(u)).astype(float)
        W = wmat(len(u), draws, seed_of(seed_tag, b["ds"], key))
        out.append((W @ S) / (W @ N)[:, None])
    d = np.mean(out, 0)
    return d[:, 0] if d.shape[1] == 1 else d


def p_rule(kind: str, d: np.ndarray, m: float = 0.0):
    """Bootstrap p of the frozen rules, column-wise. sup: H0 theta <= m; noninf: H0 theta <= -m; harm: H0 theta >= 0;
    tost: max of the two one-sided p at -m / +m; two: two-sided at 0."""
    n = d.shape[0]
    lo = lambda c: (1 + (d <= c).sum(0)) / (n + 1)
    hi = lambda c: (1 + (d >= c).sum(0)) / (n + 1)
    if kind == "sup":
        return lo(m)
    if kind == "noninf":
        return lo(-m)
    if kind == "harm":
        return hi(0.0)
    if kind == "tost":
        return np.maximum(lo(-m), hi(m))
    if kind == "two":
        return np.minimum(1.0, 2 * np.minimum(lo(0.0), hi(0.0)))
    raise ValueError(kind)


def wcr_t(blocks: list[dict], theta0, W_list: list[np.ndarray]):
    """Wild cluster restricted bootstrap-t for the dataset-equal mean (see the module docstring), vectorised over R columns.
    blocks: [{'v' (n,) or (n,R), 'cls'}]. theta0: scalar or (R,). W_list: per block (B, G_d) weights.
    Returns t_obs (R,), t_star (B, R)."""
    D = len(blocks)
    prep = []
    for b, W in zip(blocks, W_list):
        V = np.asarray(b["v"], float)
        V = V[:, None] if V.ndim == 1 else V
        u, inv = _inv(b["cls"])
        G = len(u)
        S = np.zeros((G, V.shape[1]))
        np.add.at(S, inv, V)
        ng = np.bincount(inv, minlength=G).astype(float)
        prep.append((V.shape[0], S, ng, G, W, V.mean(0)))
    theta = np.mean([p[5] for p in prep], 0)
    delta = theta - theta0
    se2_obs, num, se2 = 0.0, 0.0, 0.0
    for n, S, ng, G, W, yb in prep:
        U = S - ng[:, None] * yb[None, :]
        E = U + ng[:, None] * delta[None, :]
        c = G / (G - 1)
        a = 1.0 / (D * n)
        se2_obs = se2_obs + c * a * a * (U ** 2).sum(0)
        T = W @ E
        num = num + a * T
        Q1 = (W ** 2) @ (E ** 2)
        Q2 = (W * ng[None, :]) @ E
        se2 = se2 + c * a * a * (Q1 - 2.0 * T * Q2 / n + T ** 2 * (ng ** 2).sum() / n ** 2)
    t_obs = (theta - theta0) / np.sqrt(np.maximum(se2_obs, 1e-300))
    t_star = num / np.sqrt(np.maximum(se2, 1e-300))
    return t_obs, t_star


def webb_weights(blocks: list[dict], draws: int, tag) -> list[np.ndarray]:
    out = []
    for b in blocks:
        G = len(set(map(str, b["cls"])))
        rng = np.random.default_rng(seed_of("webb", tag, b["ds"]))
        out.append(WEBB[rng.integers(0, 6, size=(draws, G))])
    return out


def wcr_p(blocks: list[dict], kind: str, m: float, draws: int, tag) -> float:
    """WCR p for the frozen rule kinds (one column). NaN if a dataset has fewer than 3 classes."""
    if min(len(set(map(str, b["cls"]))) for b in blocks) < 3:
        return float("nan")
    W = webb_weights(blocks, draws, tag)

    def up(t0):   # H0 theta <= t0 (evidence theta > t0)
        to, ts = wcr_t(blocks, t0, W)
        return float((1 + (ts[:, 0] >= to[0]).sum()) / (draws + 1))

    def dn(t0):   # H0 theta >= t0
        to, ts = wcr_t(blocks, t0, W)
        return float((1 + (ts[:, 0] <= to[0]).sum()) / (draws + 1))
    if kind == "sup":
        return up(m)
    if kind == "noninf":
        return up(-m)
    if kind == "harm":
        return dn(0.0)
    if kind == "tost":
        return max(up(-m), dn(m))
    if kind == "two":
        return min(1.0, 2 * min(up(0.0), dn(0.0)))
    raise ValueError(kind)


def wcr_ci(blocks: list[dict], draws: int, tag) -> tuple[float, float]:
    """Unrestricted wild-cluster bootstrap-t 90% interval (percentile-t), Webb weights."""
    if min(len(set(map(str, b["cls"]))) for b in blocks) < 3:
        return float("nan"), float("nan")
    W = webb_weights(blocks, draws, tag)
    theta = float(np.mean([np.mean(b["v"]) for b in blocks]))
    _to, ts = wcr_t(blocks, theta, W)          # theta0 = theta_hat: restricted = unrestricted residuals
    se = cr1_se(blocks)
    q = np.quantile(ts[:, 0], [0.05, 0.95])
    return theta - q[1] * se, theta - q[0] * se


def cr1_se(blocks: list[dict]) -> float:
    """Class-clustered (CR1, G_d / (G_d - 1) per dataset) SE of the dataset-equal mean."""
    D = len(blocks)
    s2 = 0.0
    for b in blocks:
        v = np.asarray(b["v"], float)
        u, inv = _inv(b["cls"])
        U = np.bincount(inv, weights=v - v.mean(), minlength=len(u))
        s2 += len(u) / (len(u) - 1) * float((U ** 2).sum()) / (D * len(v)) ** 2
    return math.sqrt(s2)


# ================================================================================================ extract (cache reads only)

def check_freezes():
    from jev_prompt_lab.stages import run6 as R6
    ch = R6.chain_ok(log)                     # Run 4, Run 3, Gate 2 manifests and the Gate's frozen files
    if not ch["ok"]:
        raise SystemExit("REFUSED: " + "; ".join(ch["problems"]))


def extract_run5() -> dict:
    """Per model x primary cell x item x paraphrase: control and treatment hits (None = no response in the cache)."""
    from jev_prompt_lab import model_registry as MR
    from jev_prompt_lab.cache import cache_key
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import run5_crossmodel as R5

    bd = R5.assemble("analyze", log=log)
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    out = {"models": {}, "missing": [], "gold": {}, "feasible": {k: list(v) for k, v in bd.feasible.items()},
           "pos": {k: dict(v) for k, v in bd.pos.items()}, "cells": {}}
    for k, s in bd.sets.items():
        out["gold"][k] = {it.id: it.gold for it in s.items}
        out["order"] = out.get("order", {})
        out["order"][k] = [it.id for it in s.items]
    for alias, tier in R5_PLAN:
        entry = None if alias == "jev-1.13" else MR.get(alias)
        cid = "jev-1.13.0" if entry is None else entry.cache_id
        t0 = time.time()
        cells = {}
        miss = Counter()
        seen_missing = set()
        for c in R5.CELLS[tier]:
            if c.role != "primary" or (entry is not None and not R5.eligible(entry, bd, c)):
                continue
            out["cells"][(tier, c.id)] = {"dataset": c.dataset, "lever": c.lever, "extra": list(c.extra), "paras": c.paras,
                                          "n_items": len(bd.items_of[tier][c.id])}
            _t, rows = R5.cell_tasks(bd, tier, c)
            tab = {}
            for r in rows:
                rec = tab.setdefault(r["item"], {"gold": r["gold"], "hc": [None] * c.paras, "ht": [None] * c.paras})
                for side in ("c", "t"):
                    arm = r[side]
                    keys = [cache_key(cid, rq, arm.rep) for rq in arm.reqs]
                    got = [ro.get(kk) for kk in keys]
                    if any(x is None for x in got):
                        miss[(c.id, side)] += 1
                        for kk, x in zip(keys, got):
                            if x is None:
                                seen_missing.add(kk)
                        continue
                    p = arm.combine([x.probs for x in got])
                    rec["h" + side][r["para"]] = float(max(p, key=p.get) == r["gold"])
            cells[c.id] = tab
        out["models"][alias] = {"tier": tier, "cells": cells}
        for (cell, side), n in sorted(miss.items()):
            out["missing"].append({"model": alias, "tier": tier, "cell": cell, "arm": "control" if side == "c" else "treatment",
                                   "missing_item_paras": n})
        out["missing"].append({"model": alias, "tier": tier, "cell": "ALL primary cells", "arm": "unique missing requests",
                               "missing_item_paras": len(seen_missing)})
        log(f"[Run 5 {alias}] {len(cells)} primary cells read, {len(seen_missing)} unique requests missing ({time.time() - t0:.0f}s)")
    ro.close()
    return out


def extract_gold2() -> dict:
    import analysis_r12 as R12
    E2 = R12.load2()
    return {k: {it["id"]: it["gold"] for it in d.items} for k, d in E2.items()}


def extract_pool() -> list[dict]:
    """The 15 studies of round 15's pool (analysis_r15._study_rows), re-built with item ids, sources and status."""
    import analysis_r10_confirmatory as R10
    import analysis_r12 as R12
    import analysis_r13 as R13
    import analysis_r15 as R15
    hitp, EPS = R15.hitp, R15.EPS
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
        out.append({"study": "Run 1 " + k + (" (80/class)" if k == "clinc" else ""), "run": "Run 1", "ds": k,
                    "status": "exploratory (Run 1 items)", "v": v, "cls": d.class_clusters(js), "grp": d.clusters(js),
                    "ids": [d.items[j]["id"] for j in js]})
    E2 = R12.load2()
    for k, d in E2.items():
        t = d.arm("dense100")
        js, g = t["j"], d.gold[t["j"]]
        e = np.stack([hitp((t["pc"][:, p] + EPS) * (d.vote100[js] + EPS) * (d.lr100[js] + EPS), g) for p in range(2)], 1)
        v = (e - t["ht"]).mean(1)
        st = "G5 (confirmatory, item-level)" if k in ("tweetfin", "cfpb") else "exploratory (Run 2 items)"
        out.append({"study": f"Run 2 {k}", "run": "Run 2", "ds": k, "status": st, "v": v, "cls": [f"class:{d.opts[x]}" for x in g],
                    "grp": list(d.cl[js]), "ids": [d.items[j]["id"] for j in js]})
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
        out.append({"study": f"Run 3 {k}", "run": "Run 3", "ds": k, "status": st, "v": v, "cls": [f"class:{Dd['opts'][x]}" for x in g],
                    "grp": [Dd["items"][j]["cluster"] for j in js], "ids": list(A["ids"])})
    by = defaultdict(list)
    for r in read_csv("run4_items.csv"):
        if r["test"] == "X1b":
            by[r["dataset"]].append(r)
    for k, rs in by.items():
        out.append({"study": f"Run 4 {k}", "run": "Run 4", "ds": k, "status": "X1b (confirmatory)",
                    "v": np.array([float(r["value"]) for r in rs]), "cls": [f"class:{r['gold']}" for r in rs],
                    "grp": [r["group"] for r in rs], "ids": [r["item"] for r in rs]})
    return out


def cmd_extract(a):
    from threadpoolctl import threadpool_limits
    threadpool_limits(4)
    WORK.mkdir(parents=True, exist_ok=True)
    check_freezes()

    def part(name, fn):
        pp = WORK / f"part_{name}.pkl"
        if pp.exists() and not a.fresh:
            log(f"[{name}] reusing {pp}")
            with open(pp, "rb") as f:
                return pickle.load(f)
        obj = fn()
        with open(pp, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        return obj
    data = {"created": _dt.datetime.now().isoformat(timespec="seconds")}
    data["gold2"] = part("gold2", extract_gold2)
    data["pool"] = part("pool", extract_pool)
    data["run5"] = part("run5", extract_run5)
    tmp = PKL.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=4)
    tmp.replace(PKL)
    log(f"wrote {PKL}")


def load() -> dict:
    if not PKL.exists():
        raise SystemExit(f"{PKL} is missing: run 'python experiments/analysis_r17.py extract' first")
    with open(PKL, "rb") as f:
        return pickle.load(f)


# ================================================================================================ test specifications

def blk(ds, v, gold, grp) -> dict:
    return {"ds": ds, "v": np.asarray(v, float), "cls": [f"{ds}:class:{g}" for g in gold], "grp": [f"{ds}:{x}" for x in grp]}


def specs_run1() -> list[dict]:
    rows = read_csv("gate_items.csv")
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    out = []
    for p in read_csv("gate_primary.csv"):
        comps = []
        for c in json.loads(p["components"]):
            rs = by[c["arm"]]
            ds = rs[0]["dataset"]
            if c["ref"] == "control":
                v = [float(r["acc_t"]) - float(r["acc_c"]) for r in rs]
            elif c["ref"] == "vote":
                v = [float(r["acc_t"]) - float(r["pred_vote"] == r["gold"]) for r in rs]
            else:
                ref = {r["orig_idx"]: r for r in by[c["ref"].replace("arm:", "")]}
                rs = [r for r in rs if r["orig_idx"] in ref]
                v = [float(r["acc_t"]) - float(ref[r["orig_idx"]]["acc_t"]) for r in rs]
            b = blk(ds, v, [r["gold"] for r in rs], [r["cluster"] for r in rs])
            b["prereg_key"] = "cls" if len({r["gold"] for r in rs}) >= 50 else "grp"
            comps.append({"name": c["arm"].replace("GATE_", "") + ("" if c["ref"] == "control" else " vs " + c["ref"].replace("arm:GATE_", "")),
                          "kind": p["kind"], "margin": float(p["margin"]), "blocks": [b], "prereg_est": float(c["estimate"])})
        out.append({"run": "Run 1", "family": "Run 1", "test": p["test"], "kind": p["kind"], "margin": float(p["margin"]),
                    "components": comps, "p_prereg": float(p["p_raw"]), "decision_prereg": p["decision"],
                    "p_basis_source": "recomputed pairs class bootstrap (the paper's class check, Appendix I.7)"})
    return out


def specs_run2(gold2: dict) -> list[dict]:
    items = defaultdict(list)
    for r in read_csv("gate2_items.csv"):
        items[(r["test"], r["component"])].append(r)
    out = []
    for p in read_csv("gate2_primary.csv"):
        comps_meta = json.loads(p["components"])
        blocks = []
        for c in comps_meta:
            ds = next(k for k in ("tweetfin", "cfpb", "toxicchat") if k in c["comp"].split(":")[1])
            rs = items[(p["test"], c["comp"])]
            gm = gold2.get(ds, {})
            b = blk(ds, [float(r["value"]) for r in rs], [gm.get(r["item"], "?") for r in rs], [r["cluster"] for r in rs])
            b["prereg_key"] = "grp"
            b["name"] = c["comp"]
            b["prereg_est"] = float(c["estimate"])
            blocks.append(b)
        kind, m = p["kind"], float(p["margin"])
        if p["pooled"] == "True":
            comps = [{"name": "+".join(b["name"] for b in blocks), "kind": kind, "margin": m, "blocks": blocks,
                      "prereg_est": float(p["estimate"])}]
        else:
            comps = [{"name": b["name"], "kind": kind, "margin": m, "blocks": [b], "prereg_est": b["prereg_est"]} for b in blocks]
        out.append({"run": "Run 2", "family": "Run 2", "test": p["test"], "kind": kind, "margin": m, "components": comps,
                    "p_prereg": float(p["p_raw"]), "decision_prereg": p["decision"],
                    "p_basis_source": "recomputed pairs class bootstrap (gold labels from the round-12 Gate 2 extract)"})
    return out


def specs_run3() -> list[dict]:
    rows = read_csv("run3_items.csv")
    prim = {r["test"]: r for r in read_csv("run3_primary.csv")}
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["test"], r["component"])][r["dataset"]].append(r)
    mk = lambda key: [blk(ds, [float(r["value"]) for r in rs], [r["gold"] for r in rs], [r["group"] for r in rs])
                      for ds, rs in by[key].items()]
    out = []
    out.append({"run": "Run 3", "family": "Run 3", "test": "H1", "kind": "tost", "margin": 0.02,
                "components": [{"name": lv, "kind": "tost", "margin": 0.02, "blocks": mk(("H1", lv))} for lv in ("persona", "polite")],
                "note": "WCR on item means over the 5 stimuli (stimuli and paraphrases fixed); the pre-registered pigeonhole p also "
                        "resamples stimuli and paraphrases"})
    out.append({"run": "Run 3", "family": "Run 3", "test": "H2", "kind": "harm", "margin": 0.0,
                "components": [{"name": "slope", "kind": "harm", "margin": 0.0, "blocks": mk(("H2", ""))}]})
    out.append({"run": "Run 3", "family": "Run 3", "test": "H3", "kind": "iut", "margin": 0.0,
                "components": [{"name": "a: ids+defs - ids (> +10)", "kind": "sup", "margin": 0.10, "blocks": mk(("H3", "a"))},
                               {"name": "b: ids+defs - names+defs (> -2)", "kind": "noninf", "margin": 0.02, "blocks": mk(("H3", "b"))}]})
    for s in out:
        s.update({"p_prereg": float(prim[s["test"]]["p_raw"]), "decision_prereg": prim[s["test"]]["decision"],
                  "p_basis_source": "pre-registered class-cluster p (run3_primary.csv)", "est_prereg": float(prim[s["test"]]["estimate"])})
    return out


def specs_run4() -> list[dict]:
    by = defaultdict(lambda: defaultdict(list))
    for r in read_csv("run4_items.csv"):
        if r["test"] != "X3 arms":
            by[r["test"]][r["dataset"]].append(r)
    out = []
    for p in read_csv("run4_primary.csv"):
        t = p["test"]
        blocks = [blk(ds, [float(r["value"]) for r in rs], [r["gold"] for r in rs], [r["group"] for r in rs]) for ds, rs in by[t].items()]
        out.append({"run": "Run 4", "family": "Run 4", "test": t, "kind": p["kind"], "margin": float(p["margin"]),
                    "components": [{"name": t, "kind": p["kind"], "margin": float(p["margin"]), "blocks": blocks}],
                    "p_prereg": float(p["p_raw"]), "decision_prereg": p["decision"], "est_prereg": float(p["estimate"]),
                    "p_basis_source": "pre-registered class-cluster p (run4_primary.csv)"})
    return out


def specs_run6() -> list[dict]:
    r6 = read_csv("run6_items.csv")
    f = lambda x, k: float(x[k])
    pen = lambda x, P: 0.5 * (f(x, f"{P}_R2") - f(x, f"{P}_S2") + f(x, f"{P}_R3") - f(x, f"{P}_S3"))
    fns = {"P1": lambda x: f(x, "B_a0") - f(x, "bare"), "P2": lambda x: -pen(x, "B"), "P3": lambda x: pen(x, "A") - pen(x, "B")}
    out = []
    for p in read_csv("run6_primary.csv"):
        t = p["test"]
        dss = defaultdict(list)
        for x in r6:
            dss[x["dataset"]].append(x)
        blocks = [blk(ds, [fns[t](x) for x in xs], [x["gold"] for x in xs], [x["group"] for x in xs]) for ds, xs in dss.items()]
        out.append({"run": "Run 6", "family": "Run 6", "test": t, "kind": p["kind"], "margin": 0.0,
                    "components": [{"name": t, "kind": p["kind"], "margin": 0.0, "blocks": blocks}],
                    "p_prereg": float(p["p_raw"]), "decision_prereg": p["decision"], "est_prereg": float(p["estimate"]),
                    "p_basis_source": "pre-registered class-cluster p (run6_primary.csv)"})
    return out


R5_KEYS = {"R1": ("massive", "metatool"), "R2a": ("massive", "metatool", "b77full"), "R2b": ("massive", "metatool"),
           "R2c": ("massive", "metatool_c")}
R5_TIER = {"minimal": {"r1_S": 1, "r1_margin": 0.03}, "standard": {"r1_S": 5, "r1_margin": 0.02}}


def _stim(pos: int, lever: str, S: int) -> tuple[int, ...]:
    from jev_prompt_lab.stages.run5_crossmodel import stim_assignment
    return stim_assignment(pos, lever, S)


def r5_values(R5d: dict, alias: str, lever: str, k: str, impute: dict | None = None) -> dict | None:
    """Per-item values of one Run 5 lever on one dataset for one model, as the frozen analysis builds them (complete items
    only), or with missing hits imputed (impute = {'c': 0/1, 't': 0/1}). Returns {'ids', 'gold', 'Y' (n,S), 'M' (n,S), 'v'}."""
    mod = R5d["models"].get(alias)
    if mod is None:
        return None
    tier, cells = mod["tier"], mod["cells"]
    gold = R5d["gold"][k]

    def hits(rec, side):
        h = rec["h" + side]
        if impute is None:
            return None if any(x is None for x in h) else h
        return [impute[side] if x is None else x for x in h]
    if lever in ("persona", "polite"):
        S = R5_TIER[tier]["r1_S"]
        cids = [f"R5_{k}_phr_{lever}_s{s}" for s in range(S)]
        if not all(c in cells for c in cids):
            return None
        ids, Ys, Ms = [], [], []
        for i in R5d["order"][k]:
            recs = [cells[c].get(i) for c in cids]
            if any(r is None for r in recs):
                continue
            hh = [(hits(r, "c"), hits(r, "t")) for r in recs]
            if any(a_ is None or b_ is None for a_, b_ in hh):
                continue
            y, mm = np.zeros(5), np.zeros(5)
            st = _stim(R5d["pos"][k][i], lever, S)
            for slot, (hc, ht) in enumerate(hh):
                y[st[slot]] = ht[0] - hc[0]
                mm[st[slot]] = 1.0
            ids.append(i); Ys.append(y); Ms.append(mm)
        if not ids:
            return None
        Y, M = np.array(Ys), np.array(Ms)
        return {"ids": ids, "gold": [gold[i] for i in ids], "Y": Y, "M": M, "v": (Y * M).sum(1) / M.sum(1)}
    cid = {"ret": f"R5_{k}_ret", "wrong": f"R5_{k}_wrong_k3", "defs": f"R5_{k}_defs"}[lever]
    if cid not in cells:
        return None
    keep = set(R5d["feasible"][k]) if lever == "wrong" else None
    ids, v = [], []
    for i in R5d["order"][k]:
        rec = cells[cid].get(i)
        if rec is None or (keep is not None and i not in keep):
            continue
        hc, ht = hits(rec, "c"), hits(rec, "t")
        if hc is None or ht is None:
            continue
        ids.append(i)
        v.append(float(np.mean(ht) - np.mean(hc)))
    if not ids:
        return None
    v = np.array(v)
    return {"ids": ids, "gold": [gold[i] for i in ids], "Y": v[:, None], "M": np.ones((len(v), 1)), "v": v}


R5_LEVER = {"R2a": "ret", "R2b": "wrong", "R2c": "defs"}


def specs_run5(R5d: dict) -> list[dict]:
    prim = {(r["model"], r["test"]): r for r in read_csv("run5_primary.csv")}
    out = []
    for alias in R5_FAMILY:
        if alias == "solar-decide":
            for t in ("R1", "R2a", "R2b", "R2c"):
                r = prim[(alias, t)]
                out.append({"run": "Run 5", "family": f"Run 5 {alias}", "model": alias, "test": t, "kind": r["kind"],
                            "margin": float(r["margin"]), "components": [], "p_prereg": float(r["p_raw"]),
                            "decision_prereg": r["decision"], "p_basis_source": "no data (dropped at its pilot)"})
            continue
        tier = R5d["models"][alias]["tier"]
        m1 = R5_TIER[tier]["r1_margin"]
        comps = []
        for lv in ("persona", "polite"):
            bl = []
            for k in R5_KEYS["R1"]:
                x = r5_values(R5d, alias, lv, k)
                if x is not None:
                    bl.append(blk(k, x["v"], x["gold"], x["ids"]))
            comps.append({"name": lv, "kind": "tost", "margin": m1, "blocks": bl})
        specs = [("R1", "tost", m1, comps)]
        for t, kind, m in (("R2a", "sup", 0.0), ("R2b", "harm", 0.0), ("R2c", "sup", 0.10)):
            bl = []
            for k in R5_KEYS[t]:
                x = r5_values(R5d, alias, R5_LEVER[t], k)
                if x is not None:
                    bl.append(blk(k, x["v"], x["gold"], x["ids"]))
            specs.append((t, kind, m, [{"name": t, "kind": kind, "margin": m, "blocks": bl}]))
        for t, kind, m, cc in specs:
            r = prim[(alias, t)]
            out.append({"run": "Run 5", "family": f"Run 5 {alias}", "model": alias, "test": t, "kind": kind, "margin": m,
                        "components": cc, "p_prereg": float(r["p_raw"]), "decision_prereg": r["decision"],
                        "est_prereg": float(r["estimate"]), "n_prereg": int(r["n_items"]),
                        "p_basis_source": "pre-registered class-cluster p (run5_primary.csv)",
                        "note": "R1: WCR on item means over stimuli (stimuli fixed); the pre-registered p resamples stimuli" if t == "R1" else ""})
    return out


# ================================================================================================ 1. stress calibration

STRESS_LEVELS = (0.10, 0.05, 0.025, 0.01, 0.005, 0.0025, 0.001)
CDF_GRID = (5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 2.5e-2, 5e-2, 1e-1)
NULL_PKL = WORK / "r17_stress_null_p.pkl"


def stress_contrasts() -> list[tuple[str, list[dict]]]:
    """The round-16 stress contrasts: every Gate (Run 1) arm's per-item contrast and three Run 6 contrasts."""
    by = defaultdict(list)
    for r in read_csv("gate_items.csv"):
        by[r["arm"]].append(r)
    out = []
    for arm, rs in sorted(by.items()):
        ds = rs[0]["dataset"]
        out.append((f"Gate {arm}", [blk(ds, [float(r["acc_t"]) - float(r["acc_c"]) for r in rs], [r["gold"] for r in rs],
                                        [r["item"] for r in rs])]))
    r6 = read_csv("run6_items.csv")
    f = lambda x, k: float(x[k])
    for nm, fn in (("Run 6 B clean - bare (P1 values)", lambda x: f(x, "B_a0") - f(x, "bare")),
                   ("Run 6 one-rival B (P2 values)", lambda x: 0.5 * (f(x, "B_S2") - f(x, "B_R2") + f(x, "B_S3") - f(x, "B_R3"))),
                   ("Run 6 A clean - delete 3", lambda x: f(x, "A_a0") - f(x, "A_D3"))):
        dss = defaultdict(list)
        for x in r6:
            dss[x["dataset"]].append(x)
        out.append((nm, [blk(ds, [fn(x) for x in xs], [x["gold"] for x in xs], [x["item"] for x in xs]) for ds, xs in sorted(dss.items())]))
    return out


def cmd_stress(a):
    """Class-level sign-flip nulls of real contrasts (round 16's construction). The pairs class bootstrap uses B = 20,000 draws,
    the resolution of every test's p (so the null p-values sit on the same grid), in chunks of replicates; WCR uses 999 Webb
    draws. Calibrated p of a test = the share of null p-values (same bin, same sidedness) at or below the test's p."""
    R, Bp, Bw, ch = a.perm, a.draws, a.wild_draws, 250
    rng = np.random.default_rng(seed_of("stress17"))
    pv = defaultdict(list)                                     # (bin, method, side) -> null p-values
    rows = []
    t0 = time.time()
    for nm, blocks in stress_contrasts():
        gmin = min(len(set(b["cls"])) for b in blocks)
        bn = nbin(gmin)
        signs = []
        for b in blocks:
            uc, inv = _inv(b["cls"])
            signs.append(rng.choice([-1.0, 1.0], size=(len(uc), R))[inv])
        res = defaultdict(lambda: defaultdict(list))
        for s0 in range(0, R, ch):
            fl = [{**b, "v": b["v"][:, None] * sg[:, s0:s0 + ch]} for b, sg in zip(blocks, signs)]
            d = pairs_draws(fl, "cls", Bp, ("stress17", nm))
            for side, kind in (("sup", "sup"), ("harm", "harm"), ("two", "two")):
                res["pairs class bootstrap"][side].append(p_rule(kind, d, 0.0))
            if gmin >= 3:
                W = webb_weights(fl, Bw, ("stress17", nm))
                to, ts = wcr_t(fl, 0.0, W)
                up = (1 + (ts >= to[None, :]).sum(0)) / (Bw + 1)
                dn = (1 + (ts <= to[None, :]).sum(0)) / (Bw + 1)
                for side, x in (("sup", up), ("harm", dn), ("two", np.minimum(1.0, 2 * np.minimum(up, dn)))):
                    res["wild cluster (Webb, WCR)"][side].append(x)
        for meth, dd in res.items():
            pp = {k: np.concatenate(v) for k, v in dd.items()}
            pv[(bn, meth, "one-sided")] += [pp["sup"], pp["harm"]]
            pv[(bn, meth, "two-sided")].append(pp["two"])
            for al in STRESS_LEVELS:
                rows.append({"analysis": TAG + " - stress test, not A/A", "table": "per contrast", "contrast": nm,
                             "datasets": "+".join(b["ds"] for b in blocks), "min_classes_per_dataset": gmin, "bin": bn,
                             "method": meth, "alpha": al, "one_sided_size": float(((pp["sup"] <= al).mean() + (pp["harm"] <= al).mean()) / 2),
                             "two_sided_size": float((pp["two"] <= al).mean()), "replicates": R,
                             "bootstrap_draws": Bp if meth.startswith("pairs") else Bw})
        log(f"[stress] {nm:<48} G_min {gmin:>3}  pairs two-sided size at .05 {(np.concatenate(res['pairs class bootstrap']['two']) <= 0.05).mean():.3f}" +
            (f"  WCR {(np.concatenate(res['wild cluster (Webb, WCR)']['two']) <= 0.05).mean():.3f}" if gmin >= 3 else "") + f"  ({time.time() - t0:.0f}s)")
    nulls = {k: np.sort(np.concatenate(v)) for k, v in pv.items()}
    for (bn, meth, side), P in sorted(nulls.items()):
        n = len(P)
        for al in STRESS_LEVELS:
            x = int((P <= al + 1e-12).sum())
            lo, hi = cp95(x, n)
            rows.append({"analysis": TAG + " - stress test, not A/A", "table": "size by bin", "bin": bn, "method": meth, "side": side,
                         "alpha": al, "rejections": x, "trials": n, "size": x / n, "cp95_lo": lo, "cp95_hi": hi, "size_over_alpha": x / n / al})
        for g in CDF_GRID:
            x = int((P <= g + 1e-12).sum())
            rows.append({"analysis": TAG + " - stress test, not A/A", "table": "null CDF (calibration map)", "bin": bn, "method": meth,
                         "side": side, "p_nominal": g, "calibrated_p": (1 + x) / (n + 1), "trials": n,
                         "note": "calibrated p of a test = (1 + #null p-values <= its p) / (n + 1); replicates within a contrast share bootstrap draws"})
    r16 = {}
    for r in read_csv("r16_e1_stress_null.csv"):
        if r["table"] == "sign-flip null: aggregate by classes per dataset" and r["null"] == "class-level sign flips" and r["scheme"] == "class clusters":
            r16[r["min_classes_per_dataset"]] = float(r["size"])
    me = {bn: float((P <= 0.05 + 1e-12).mean()) for (bn, m_, s_), P in nulls.items() if m_ == "pairs class bootstrap" and s_ == "two-sided"}
    rows.append({"analysis": TAG, "table": "reproduction of round 16 (pairs class bootstrap, two-sided, alpha .05)",
                 "note": json.dumps({"round16": r16, "round17": me})})
    WORK.mkdir(parents=True, exist_ok=True)
    with open(NULL_PKL, "wb") as f:
        pickle.dump({"nulls": nulls, "draws": Bp, "replicates": R}, f, protocol=4)
    write_csv("r17_stress_calibration.csv", rows)


def load_null() -> dict:
    if not NULL_PKL.exists():
        raise SystemExit(f"{NULL_PKL} is missing: run 'python experiments/analysis_r17.py stress' first")
    with open(NULL_PKL, "rb") as f:
        return pickle.load(f)["nulls"]


def calibrate(nulls: dict, bn: str, side: str, p: float, method: str = "pairs class bootstrap") -> float:
    P = nulls[(bn, method, side)]
    return float((1 + np.searchsorted(P, p + 1e-12, side="right")) / (len(P) + 1))


# ================================================================================================ 1 + 2. tests

def side_ps(kind: str, d: np.ndarray, m: float) -> list[tuple[str, float]]:
    """The one-sided pieces of a frozen rule's p (TOST: both sides), or the two-sided p for 'two'."""
    n = len(d)
    lo = lambda c: float((1 + (d <= c).sum()) / (n + 1))
    hi = lambda c: float((1 + (d >= c).sum()) / (n + 1))
    return {"sup": [("one", lo(m))], "noninf": [("one", lo(-m))], "harm": [("one", hi(0.0))],
            "tost": [("one", lo(-m)), ("one", hi(m))], "two": [("two", float(p_rule("two", d)))]}[kind]


def own_null(c: dict, R: int, tag) -> dict:
    """The test's own stress null: item values centred within dataset (so the null keeps the real between-class spread around
    the estimate), then one random sign per gold class; tested with the same pairs class bootstrap (B = 20,000). Returns the
    sorted null p-values, one-sided (both directions pooled) and two-sided."""
    rng = np.random.default_rng(seed_of("own-null", tag, c["name"]))
    signs = []
    for b in c["blocks"]:
        u, inv = _inv(b["cls"])
        signs.append(rng.choice([-1.0, 1.0], size=(len(u), R))[inv])
    one, two = [], []
    for s0 in range(0, R, 250):
        fl = [{**b, "v": (b["v"] - b["v"].mean())[:, None] * sg[:, s0:s0 + 250]} for b, sg in zip(c["blocks"], signs)]
        d = pairs_draws(fl, "cls", B_PAIRS, ("own-null", tag, c["name"]))
        one += [p_rule("sup", d), p_rule("harm", d)]
        two.append(p_rule("two", d))
    return {"one": np.sort(np.concatenate(one)), "two": np.sort(np.concatenate(two))}


def comp_eval(c: dict, tag, R_own: int = 1000) -> dict:
    kind, m, bl = c["kind"], c["margin"], c["blocks"]
    est = float(np.mean([b["v"].mean() for b in bl]))
    dc = pairs_draws(bl, "cls", B_PAIRS, (tag, c["name"], "cls"))
    out = {"est": est, "n": sum(len(b["v"]) for b in bl), "G": [len(set(b["cls"])) for b in bl],
           "Gmin": min(len(set(b["cls"])) for b in bl), "ci_class": tuple(np.quantile(dc, [0.05, 0.95])),
           "p_class": float(p_rule(kind, dc, m)), "p_wcr": wcr_p(bl, kind, m, B_WILD, (tag, c["name"])),
           "ci_wcr": wcr_ci(bl, B_WILD, (tag, c["name"], "ci"))}
    if out["Gmin"] >= 3 and R_own:
        nl = own_null(c, R_own, tag)
        cal = [float((1 + np.searchsorted(nl[s], p + 1e-12, side="right")) / (len(nl[s]) + 1)) for s, p in side_ps(kind, dc, m)]
        out["p_cal_own"] = max(cal)
        out["own_null_floor"] = float(np.searchsorted(nl["one"], 1.0 / (B_PAIRS + 1) + 1e-12, side="right") / len(nl["one"]))
        out["own_null_size_05"] = float((nl["one"] <= 0.05 + 1e-12).mean())
    if all("prereg_key" in b for b in bl):          # Runs 1-2: the pre-registered cluster unit (near-dup group unless >= 50 classes)
        key = "grp" if all(b["prereg_key"] == "grp" for b in bl) else "cls"
        dg = pairs_draws(bl, key, B_PAIRS, (tag, c["name"], "prereg", key))
        out["p_prereg_recomputed"] = float(p_rule(kind, dg, m))
    return out


def cmd_tests(a):
    D = load()
    nulls = load_null()
    specs = specs_run1() + specs_run2(D["gold2"]) + specs_run3() + specs_run4() + specs_run5(D["run5"]) + specs_run6()
    comp_rows, test_rows, checks = [], [], []
    res = {}
    t0 = time.time()
    for s in specs:
        key = (s["family"], s["test"])
        if not s["components"]:
            res[key] = {"spec": s, "p_class": float("nan"), "p_wcr": float("nan"), "p_cal": float("nan"), "p_cal_own": float("nan"),
                        "Gmin": 0, "bin": "no data", "est": float("nan"), "comps": []}
            continue
        ce = [comp_eval(c, key, a.own_perm) for c in s["components"]]
        gmin = min(x["Gmin"] for x in ce)
        bn = nbin(gmin)
        side = "two-sided" if s["kind"] == "two" else "one-sided"
        two_class = gmin <= 2
        # basis p: the class-level p that the paper's 'confirmed' rests on
        p_class_re = max(x["p_class"] for x in ce)
        if s["run"] in ("Run 1", "Run 2"):
            p_basis = s["p_prereg"] if two_class else p_class_re
        else:
            p_basis = s["p_prereg"]
        p_cal = p_basis if two_class else calibrate(nulls, bn, side, p_basis)
        pw = [x["p_wcr"] for x in ce]
        p_wcr = s["p_prereg"] if two_class else max(pw)
        p_own = s["p_prereg"] if two_class else max(x["p_cal_own"] for x in ce)
        res[key] = {"spec": s, "comps": ce, "p_class_recomputed": p_class_re, "p_basis": p_basis, "p_cal": p_cal, "p_wcr": p_wcr,
                    "p_cal_own": p_own,
                    "Gmin": gmin, "bin": bn, "two_class": two_class, "side": side,
                    "est": ce[0]["est"] if len(ce) == 1 else float("nan")}
        for c, x in zip(s["components"], ce):
            comp_rows.append({"analysis": TAG, "table": "components", "run": s["run"], "family": s["family"], "test": s["test"],
                              "component": c["name"], "kind": c["kind"], "margin_pts": 100 * c["margin"], "n_items": x["n"],
                              "classes_per_dataset": x["G"], "estimate_pts": pts(x["est"]),
                              "ci90_class_pairs_pts": ci_s(*x["ci_class"]), "ci90_wild_webb_pts": ci_s(*x["ci_wcr"]),
                              "p_class_pairs": x["p_class"], "p_wild_webb_wcr": x["p_wcr"],
                              "p_calibrated_own_null": x.get("p_cal_own", ""), "own_null_share_at_p_floor": x.get("own_null_floor", ""),
                              "own_null_size_at_0.05_one_sided": x.get("own_null_size_05", ""),
                              "p_prereg_scheme_recomputed": x.get("p_prereg_recomputed", "")})
            ref = c.get("prereg_est")
            if ref is not None:
                checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"{s['family']} {s['test']} {c['name']} estimate",
                               "this_script": x["est"], "frozen": ref, "match": bool(abs(x["est"] - ref) < 1e-9)})
        if "est_prereg" in s and len(ce) == 1:
            checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"{s['family']} {s['test']} estimate",
                           "this_script": ce[0]["est"], "frozen": s["est_prereg"], "match": bool(abs(ce[0]["est"] - s["est_prereg"]) < 1e-9)})
        if s["test"] == "R1" and "est_prereg" in s:
            worst = max(range(len(ce)), key=lambda j: ce[j]["p_class"])
            checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"{s['family']} R1 estimate (component with the larger p)",
                           "this_script": [x["est"] for x in ce], "frozen": s["est_prereg"],
                           "match": bool(min(abs(x["est"] - s["est_prereg"]) for x in ce) < 1e-9)})
        if "n_prereg" in s:
            n_me = ce[0]["n"] if len(ce) == 1 else max(x["n"] for x in ce)
            checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"{s['family']} {s['test']} n items",
                           "this_script": n_me, "frozen": s["n_prereg"], "match": n_me == s["n_prereg"]})
        log(f"[tests] {s['family']:<24} {s['test']:<4} G_min {gmin:>3} p_prereg {s['p_prereg']:.2g} p_class {p_class_re:.2g} "
            f"p_cal {p_cal:.2g} p_own {p_own:.2g} p_wcr {p_wcr:.2g} ({time.time() - t0:.0f}s)")
    # ---- decisions within each pre-registered family
    fams = defaultdict(list)
    for key in res:
        fams[key[0]].append(key)
    dec = {}
    for fam, keys in fams.items():
        hp = holm({k[1]: res[k]["spec"]["p_prereg"] for k in keys})
        hb = holm({k[1]: res[k]["p_basis"] if np.isfinite(res[k].get("p_basis", np.nan)) else 1.0 for k in keys})
        hc = holm({k[1]: res[k]["p_cal"] if np.isfinite(res[k]["p_cal"]) else 1.0 for k in keys})
        hw = holm({k[1]: res[k]["p_wcr"] if np.isfinite(res[k]["p_wcr"]) else 1.0 for k in keys})
        ho = holm({k[1]: res[k]["p_cal_own"] if np.isfinite(res[k]["p_cal_own"]) else 1.0 for k in keys})
        for k in keys:
            t = k[1]
            pre = hp[t]["reject"]
            dec[k] = {"prereg_pass": pre, "basis_pass": pre and hb[t]["reject"], "cal_pass": pre and hc[t]["reject"],
                      "own_pass": pre and ho[t]["reject"], "wcr_pass": pre and hw[t]["reject"], "p_holm_prereg": hp[t]["p_holm"],
                      "p_holm_basis": hb[t]["p_holm"], "p_holm_cal": hc[t]["p_holm"], "p_holm_own": ho[t]["p_holm"],
                      "p_holm_wcr": hw[t]["p_holm"]}
    confirmed_now = {}
    for key, r in res.items():
        s, d = r["spec"], dec[key]
        if s["run"] in ("Run 1", "Run 2", "Run 3", "Run 4"):
            conf = s["test"] in CONFIRMED16
        elif s["run"] == "Run 5":
            conf = d["prereg_pass"]
        else:
            conf = d["prereg_pass"]
        confirmed_now[key] = conf
        test_rows.append({"analysis": TAG, "table": "tests", "run": s["run"], "family": s["family"], "model": s.get("model", ""),
                          "test": s["test"], "kind": s["kind"], "decision_prereg": s["decision_prereg"],
                          "counted_confirmed_in_paper": conf, "estimate_pts": pts(r.get("est", float("nan"))),
                          "min_classes_per_dataset": r["Gmin"], "stress_bin": r["bin"], "calibration_side": r.get("side", ""),
                          "p_prereg": s["p_prereg"], "p_class_basis": r.get("p_basis", ""), "p_basis_source": s["p_basis_source"],
                          "p_class_pairs_recomputed": r.get("p_class_recomputed", ""), "p_stress_calibrated_bin": r["p_cal"],
                          "p_stress_calibrated_own": r["p_cal_own"], "p_wild_webb_wcr": r["p_wcr"],
                          "p_holm_prereg": d["p_holm_prereg"], "p_holm_basis": d["p_holm_basis"], "p_holm_calibrated_bin": d["p_holm_cal"],
                          "p_holm_calibrated_own": d["p_holm_own"], "p_holm_wcr": d["p_holm_wcr"], "pass_prereg": d["prereg_pass"],
                          "pass_class_basis": d["basis_pass"], "pass_calibrated_bin": d["cal_pass"], "pass_calibrated_own": d["own_pass"],
                          "pass_wcr": d["wcr_pass"], "survives_all_three": d["cal_pass"] and d["own_pass"] and d["wcr_pass"],
                          "two_class_note": "2 classes: class check impossible; item-level p kept (stress: item flips + item bootstrap "
                                            "4.5% at 2 classes, round 16)" if r.get("two_class") else "",
                          "note": s.get("note", "")})
    # ---- confirmed tests: which survive at a true 5% size
    summ = []
    for key, r in res.items():
        if not confirmed_now[key]:
            continue
        d = dec[key]
        s = r["spec"]
        summ.append({"analysis": TAG, "table": "confirmed tests: survive at a true 5% size?", "run": s["run"], "family": s["family"],
                     "test": s["test"], "estimate_pts": pts(r.get("est", float("nan"))), "min_classes": r["Gmin"],
                     "p_class_basis": r.get("p_basis"), "stress_bin": r["bin"], "p_wild_webb_wcr": r["p_wcr"], "p_holm_wcr": d["p_holm_wcr"],
                     "p_calibrated_bin": r["p_cal"], "p_holm_calibrated_bin": d["p_holm_cal"],
                     "p_calibrated_own": r["p_cal_own"], "p_holm_calibrated_own": d["p_holm_own"],
                     "survives_wcr": d["wcr_pass"], "survives_calibrated_bin": d["cal_pass"], "survives_calibrated_own": d["own_pass"],
                     "survives_all_three": d["cal_pass"] and d["own_pass"] and d["wcr_pass"],
                     "two_class_item_level_only": bool(r.get("two_class"))})
    # ---- Run 5 transfer recount (frozen rule: >= 5 of the 7 non-Jev models, no confirmed opposite)
    tr = []
    for t in ("R1", "R2a", "R2b", "R2c"):
        row = {"analysis": TAG, "table": "Run 5 transfer recount", "test": t}
        for lab, fld in (("as frozen", "prereg_pass"), ("wild cluster (Webb)", "wcr_pass"), ("calibrated, bin", "cal_pass"),
                         ("calibrated, own null", "own_pass")):
            ok = [m for m in VENDORS + ("solar-decide",) if dec[(f"Run 5 {m}", t)][fld]]
            row[f"confirmed_on ({lab})"] = ok
            row[f"count ({lab})"] = len(ok)
            row[f"verdict ({lab})"] = "transfers" if len(ok) >= 5 else "partially transfers" if ok else "does not transfer"
        tr.append(row)
    # ---- 2. one family over the 29 tests of Runs 1-4, and a 64-test programme family
    fam29 = [k for k in res if res[k]["spec"]["run"] in ("Run 1", "Run 2", "Run 3", "Run 4")]
    assert len(fam29) == 29, len(fam29)
    allk = list(res)
    pvars = {
        "pre-registered p (as frozen)": lambda k: res[k]["spec"]["p_prereg"],
        "class-level basis p (max of pre-registered and class check)": lambda k: max(res[k]["spec"]["p_prereg"], res[k].get("p_basis", 1.0)),
        "wild cluster Webb p (max with pre-registered)": lambda k: max(res[k]["spec"]["p_prereg"], res[k]["p_wcr"]),
        "calibrated class p, bin null (max with pre-registered)": lambda k: max(res[k]["spec"]["p_prereg"], res[k]["p_cal"]),
        "calibrated class p, own null (max with pre-registered)": lambda k: max(res[k]["spec"]["p_prereg"], res[k]["p_cal_own"]),
    }
    f29 = []
    r14 = {r["test"]: r for r in read_csv("r14_holm29.csv")}
    surv = defaultdict(dict)
    for pname, pf in pvars.items():
        P = {k[1]: (pf(k) if np.isfinite(pf(k)) else 1.0) for k in fam29}
        h29 = holm(P)
        # hierarchical: alpha split equally over the four runs (Bonferroni), Holm within each run at alpha / 4
        hh = {}
        for run in ("Run 1", "Run 2", "Run 3", "Run 4"):
            hh.update(holm({k[1]: P[k[1]] for k in fam29 if res[k]["spec"]["run"] == run}, ALPHA / 4))
        Pall = {f"{k[0]}|{k[1]}": (pf(k) if np.isfinite(pf(k)) else 1.0) for k in allk}
        h64 = holm(Pall)
        for k in fam29:
            t = k[1]
            row = {"analysis": TAG, "table": "29 tests of Runs 1-4", "p_variant": pname, "run": res[k]["spec"]["run"], "test": t,
                   "counted_confirmed_in_paper": t in CONFIRMED16, "p": P[t], "p_holm_29": h29[t]["p_holm"], "reject_holm_29": h29[t]["reject"],
                   "p_holm_hierarchical": hh[t]["p_holm"] if hh[t]["p_holm"] is not None else "",
                   "reject_hierarchical (alpha/4 per run, Holm within)": hh[t]["reject"],
                   "p_holm_64": h64[f"{k[0]}|{t}"]["p_holm"], "reject_holm_64 (Runs 1-6 programme)": h64[f"{k[0]}|{t}"]["reject"]}
            if pname.startswith("pre-registered"):
                row["r14_p_holm_joint"] = float(r14[t]["p_holm_joint"])
                checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"Holm over 29, {t} (r14_holm29.csv)",
                               "this_script": h29[t]["p_holm"], "frozen": float(r14[t]["p_holm_joint"]),
                               "match": bool(abs(h29[t]["p_holm"] - float(r14[t]["p_holm_joint"])) < 1e-6)})
            f29.append(row)
            if t in CONFIRMED16:
                surv[pname][t] = (h29[t]["reject"], hh[t]["reject"], h64[f"{k[0]}|{t}"]["reject"])
        for k in allk:
            if res[k]["spec"]["run"] in ("Run 5", "Run 6"):
                f29.append({"analysis": TAG, "table": "Runs 5-6 in the 64-test programme family", "p_variant": pname,
                            "run": res[k]["spec"]["run"], "family": k[0], "test": k[1], "p": Pall[f"{k[0]}|{k[1]}"],
                            "p_holm_64": h64[f"{k[0]}|{k[1]}"]["p_holm"], "reject_holm_64 (Runs 1-6 programme)": h64[f"{k[0]}|{k[1]}"]["reject"],
                            "pass_own_family_as_frozen": dec[k]["prereg_pass"]})
    for pname, d in surv.items():
        f29.append({"analysis": TAG, "table": "summary: the 16 confirmed tests", "p_variant": pname,
                    "survive_holm_29": sum(v[0] for v in d.values()), "fail_holm_29": [t for t, v in d.items() if not v[0]],
                    "survive_hierarchical": sum(v[1] for v in d.values()), "fail_hierarchical": [t for t, v in d.items() if not v[1]],
                    "survive_holm_64": sum(v[2] for v in d.values()), "fail_holm_64": [t for t, v in d.items() if not v[2]]})
    write_csv("r17_classlevel_tests.csv", test_rows + summ + tr + comp_rows)
    write_csv("r17_family29.csv", f29)
    old = [r for r in read_csv("r17_checks.csv") if not r["quantity"].startswith(("Run ", "Holm over 29"))] if (RES / "r17_checks.csv").exists() else []
    write_csv("r17_checks.csv", old + checks)
    for r in summ:
        log(f"  {r['family']:<24} {r['test']:<4} wcr {r['survives_wcr']!s:<5} bin {r['survives_calibrated_bin']!s:<5} own {r['survives_calibrated_own']!s:<5}")
    for r in tr:
        log("  transfer", r["test"], {k: v for k, v in r.items() if k.startswith("count")})


# ================================================================================================ 3. Run 5 mixed model

def lever_data(R5d: dict, alias: str, lever: str, impute=None) -> dict:
    keys = R5_KEYS["R1"] if lever in ("persona", "polite") else R5_KEYS[{"ret": "R2a", "wrong": "R2b", "defs": "R2c"}[lever]]
    out = {}
    for k in keys:
        x = r5_values(R5d, alias, lever, k, impute)
        if x is not None:
            out[k] = x
    return out


def mm_fit(data: dict, models: list[str], B: int, tag, S: int) -> dict:
    """data: model -> dataset -> {'gold', 'Y' (n,S), 'M' (n,S)}. Joint bootstrap: gold classes (union across models) resampled
    within dataset with the SAME weights for every model, stimuli (S = 5, R1) resampled with the same weights everywhere.
    Returns theta (M,), theta_star (B, M), and a model x class (x stimulus) pigeonhole draw of the mean."""
    dss = sorted({k for m in models for k in data[m]})
    rng = np.random.default_rng(seed_of("mm", tag))
    Ws = rng.multinomial(S, np.full(S, 1.0 / S), size=B).astype(float) if S > 1 else np.ones((B, 1))
    th = np.zeros(len(models))
    ths = np.zeros((B, len(models)))
    for k in dss:
        U = sorted({g for m in models if k in data[m] for g in data[m][k]["gold"]})
        ui = {g: j for j, g in enumerate(U)}
        Wc = rng.multinomial(len(U), np.full(len(U), 1.0 / len(U)), size=B).astype(float)
        for j, m in enumerate(models):
            x = data[m][k]
            Y, Mk = x["Y"][:, :S], x["M"][:, :S]
            ci = np.array([ui[g] for g in x["gold"]])
            N = np.zeros((len(U), S)); Dn = np.zeros((len(U), S))
            np.add.at(N, ci, Y * Mk); np.add.at(Dn, ci, Mk)
            th[j] += N.sum() / Dn.sum() / len(dss)
            num = np.einsum("bc,bs,cs->b", Wc, Ws, N)
            den = np.einsum("bc,bs,cs->b", Wc, Ws, Dn)
            ths[:, j] += num / np.maximum(den, 1e-12) / len(dss)
    Wm = rng.multinomial(len(models), np.full(len(models), 1.0 / len(models)), size=B).astype(float)
    pig = (ths * Wm).sum(1) / len(models)
    return {"theta": th, "theta_star": ths, "pigeonhole": pig}


def mm_summary(fit: dict, thr: float, kind: str) -> dict:
    from scipy.stats import chi2, norm
    th, ths = fit["theta"], fit["theta_star"]
    M = len(th)
    mu = float(th.mean())
    S2 = float(th.var(ddof=1))
    noise = ths - th[None, :]
    v_noise = float(np.mean(noise.var(1, ddof=1)))              # across-model variance of the shared-item sampling error
    v_single = float(np.mean(noise.var(0, ddof=1)))             # sampling variance of one model's estimate
    tau2 = max(0.0, S2 - v_noise)
    v_shared = float(ths.mean(1).var(ddof=1))                   # sampling variance of the mean over models (items shared)
    se = math.sqrt(tau2 / M + v_shared)
    t_ = tq(M - 1)
    lo_t2 = max(0.0, (M - 1) * S2 / chi2.ppf(0.95, M - 1) - v_noise)
    hi_t2 = max(0.0, (M - 1) * S2 / chi2.ppf(0.05, M - 1) - v_noise)
    pi_sd = math.sqrt(tau2 + se ** 2)
    if kind == "tost":
        p_new = float(norm.cdf((thr - mu) / pi_sd) - norm.cdf((-thr - mu) / pi_sd)) if pi_sd > 0 else float(abs(mu) < thr)
        lab = f"P(new model's true effect within +-{100 * thr:.0f})"
    elif kind == "harm":
        p_new = float(norm.cdf((thr - mu) / pi_sd)) if pi_sd > 0 else float(mu < thr)
        lab = f"P(new model's true effect < {100 * thr:+.0f})"
    else:
        p_new = float(1 - norm.cdf((thr - mu) / pi_sd)) if pi_sd > 0 else float(mu > thr)
        lab = f"P(new model's true effect > {100 * thr:+.0f})"
    q = np.quantile(fit["pigeonhole"], [0.05, 0.95])
    qc = np.quantile(ths.mean(1), [0.05, 0.95])
    return {"M": M, "mu": mu, "ci_re": (mu - t_ * se, mu + t_ * se), "se_re": se, "ci_cond": tuple(qc), "ci_pig": tuple(q),
            "tau": math.sqrt(tau2), "tau_ci": (math.sqrt(lo_t2), math.sqrt(hi_t2)), "sd_across_models_raw": math.sqrt(S2),
            "sd_noise_single": math.sqrt(v_single), "sd_noise_across": math.sqrt(v_noise),
            "share_between_model": tau2 / (tau2 + v_single) if tau2 + v_single > 0 else float("nan"),
            "pi": (mu - t_ * pi_sd, mu + t_ * pi_sd), "p_new": p_new, "p_new_label": lab}


MM_LEVERS = (("R1 persona", "persona", "tost", 0.02, 5), ("R1 politeness", "polite", "tost", 0.02, 5),
             ("R2a retrieved examples", "ret", "sup", 0.0, 1), ("R2b three wrong labels", "wrong", "harm", 0.0, 1),
             ("R2c definitions (> +10)", "defs", "sup", 0.10, 1))


def mm_rows(R5d: dict, B: int, extra_data: dict | None = None, label_suffix: str = "") -> list[dict]:
    rows = []
    prim = {(r["model"], r["test"]): r for r in read_csv("run5_primary.csv")}
    for lab, lever, kind, thr, S in MM_LEVERS:
        data = {m: lever_data(R5d, m, lever) for m in VENDORS + ("jev-1.13",)}
        if extra_data and lever in extra_data:
            data.update(extra_data[lever])
        variants = {"6 completed vendor models": list(VENDORS), "6 vendors + Jev 1.13": list(VENDORS) + ["jev-1.13"]}
        if lever == "defs":
            variants["5 vendors (without luna-decisions, incomplete cells)"] = [m for m in VENDORS if m != OPENAI]
        for vn, models in variants.items():
            fit = mm_fit(data, models, B, (lab, vn, label_suffix), S)
            sm = mm_summary(fit, thr, kind)
            row = {"analysis": TAG, "table": "Run 5 random-effects summary" + label_suffix, "lever": lab, "models": vn,
                   "n_models": sm["M"], "per_model_pts": {m: pts(t) for m, t in zip(models, fit["theta"])},
                   "pooled_effect_pts": pts(sm["mu"]), "ci90_random_effects_pts (t, M-1 df)": ci_s(*sm["ci_re"]),
                   "ci90_items_only_these_models_pts": ci_s(*sm["ci_cond"]), "ci90_pigeonhole_models_x_classes_pts": ci_s(*sm["ci_pig"]),
                   "between_model_sd_tau_pts": pts(sm["tau"]), "tau_ci90_approx_pts": ci_s(*sm["tau_ci"]),
                   "raw_sd_of_model_estimates_pts": pts(sm["sd_across_models_raw"]),
                   "sampling_sd_one_model_pts": pts(sm["sd_noise_single"]),
                   "share_of_variance_between_models": sm["share_between_model"],
                   "pi90_new_model_true_effect_pts": ci_s(*sm["pi"]), "p_new_model": sm["p_new"], "p_new_model_is": sm["p_new_label"],
                   "threshold_pts": 100 * thr}
            if kind == "tost":
                row["re_ci_within_margin"] = bool(-thr < sm["ci_re"][0] and sm["ci_re"][1] < thr)
                row["pi_within_margin"] = bool(-thr < sm["pi"][0] and sm["pi"][1] < thr)
            elif kind == "harm":
                row["re_ci_excludes_threshold"] = bool(sm["ci_re"][1] < thr)
                row["pi_excludes_threshold"] = bool(sm["pi"][1] < thr)
            else:
                row["re_ci_excludes_threshold"] = bool(sm["ci_re"][0] > thr)
                row["pi_excludes_threshold"] = bool(sm["pi"][0] > thr)
            if vn.startswith("6 completed") and "jev-1.13" in data and data["jev-1.13"]:
                fit7 = mm_fit(data, models + ["jev-1.13"], B, (lab, vn, "jev", label_suffix), S)
                dj = fit7["theta"][-1] - fit7["theta"][:-1].mean()
                djs = fit7["theta_star"][:, -1] - fit7["theta_star"][:, :-1].mean(1)
                sdj = math.sqrt(float(djs.var(ddof=1)) + sm["tau"] ** 2 * (1 + 1 / len(models)))
                row["jev113_pts"] = pts(fit7["theta"][-1])
                row["jev113_minus_vendor_mean_pts"] = pts(dj)
                row["jev113_minus_vendor_mean_ci90_items_only_pts"] = ci_s(*np.quantile(djs, [0.05, 0.95]))
                row["jev113_z_vs_vendor_distribution"] = dj / sdj if sdj > 0 else float("nan")
            if not label_suffix and vn.startswith("6 completed"):
                test = {"persona": "R1", "polite": "R1", "ret": "R2a", "wrong": "R2b", "defs": "R2c"}[lever]
                if lever not in ("persona", "polite"):
                    row["per_model_matches_run5_primary"] = all(abs(t - float(prim[(m, test)]["estimate"])) < 1e-9 for m, t in zip(models, fit["theta"]))
            rows.append(row)
            log(f"[run5mm] {lab:<28} {vn:<52} mu {pts(sm['mu']):+7.2f} RE {ci_s(*sm['ci_re'])} tau {pts(sm['tau']):5.2f} PI {ci_s(*sm['pi'])}")
    return rows


def cmd_run5mm(a):
    D = load()
    rows = mm_rows(D["run5"], a.mm_draws)
    write_csv("r17_run5_mixed.csv", rows)


# ================================================================================================ 4. refusal bound

REF_VARIANTS = (("as frozen (complete items only)", None), ("refused scored wrong (both arms)", {"c": 0.0, "t": 0.0}),
                ("refused scored right (both arms)", {"c": 1.0, "t": 1.0}),
                ("worst case for the test (refused treatment wrong, refused control right)", {"c": 1.0, "t": 0.0}),
                ("best case for the test (refused treatment right, refused control wrong)", {"c": 0.0, "t": 1.0}))


def cmd_refusal(a):
    D = load()
    R5d = D["run5"]
    rows = []
    prim = {(r["model"], r["test"]): r for r in read_csv("run5_primary.csv")}
    # inventory of missing responses
    for r in R5d["missing"]:
        if r["model"] == OPENAI or r["cell"] == "ALL primary cells":
            rows.append({"analysis": TAG, "table": "missing responses (refused after one re-send) by cell and arm", **r})
    cells = R5d["models"][OPENAI]["cells"]
    for cid in ("R5_massive_defs", "R5_metatool_c_defs"):
        tab = cells[cid]
        n_items = len(tab)
        n_ip = sum(len(v["hc"]) for v in tab.values())
        mc = sum(x is None for v in tab.values() for x in v["hc"])
        mt = sum(x is None for v in tab.values() for x in v["ht"])
        comp = sum(all(x is not None for x in v["hc"] + v["ht"]) for v in tab.values())
        rows.append({"analysis": TAG, "table": "luna-decisions definitions cells", "cell": cid, "items": n_items, "item_paraphrases": n_ip,
                     "missing_control (ids alone)": mc, "missing_treatment (ids + definitions)": mt, "complete_items": comp})
    # missing-at-random check: other vendors' and Jev 1.13's R2c item effects on items luna refused vs answered
    for k in R5_KEYS["R2c"]:
        tab = cells[f"R5_{k}_defs"]
        refused = {i for i, v in tab.items() if any(x is None for x in v["hc"] + v["ht"])}
        for m in [x for x in VENDORS if x != OPENAI] + ["jev-1.13"]:
            x = r5_values(R5d, m, "defs", k)
            if x is None:
                continue
            msk = np.array([i in refused for i in x["ids"]])
            rows.append({"analysis": TAG, "table": "missing-at-random check (R2c item effect of another model)", "dataset": k,
                         "model": m, "n_refused_by_luna": int(msk.sum()), "n_answered_by_luna": int((~msk).sum()),
                         "effect_on_refused_pts": pts(x["v"][msk].mean()) if msk.any() else "",
                         "effect_on_answered_pts": pts(x["v"][~msk].mean()) if (~msk).any() else ""})
    # bounds
    fam = {t: float(prim[(OPENAI, t)]["p_raw"]) for t in ("R1", "R2a", "R2b", "R2c")}
    others_r2c = [m for m in VENDORS if m != OPENAI and prim[(m, "R2c")]["reject"] == "True"]
    for vn, imp in REF_VARIANTS:
        for t, lever, kind, m in (("R2c", "defs", "sup", 0.10), ("R2a", "ret", "sup", 0.0), ("R2b", "wrong", "harm", 0.0)):
            bl = []
            for k in R5_KEYS[t]:
                x = r5_values(R5d, OPENAI, lever, k, imp)
                bl.append(blk(k, x["v"], x["gold"], x["ids"]))
            d = pairs_draws(bl, "cls", B_PAIRS, ("refusal", vn, t))
            p = float(p_rule(kind, d, m))
            pf = dict(fam)
            pf[t] = p
            h = holm(pf)
            row = {"analysis": TAG, "table": "bounds (luna-decisions, OpenAI)", "test": t, "variant": vn,
                   "n_items": sum(len(b["v"]) for b in bl), "estimate_pts": pts(np.mean([b["v"].mean() for b in bl])),
                   "per_dataset_pts": {b["ds"]: pts(b["v"].mean()) for b in bl}, "ci90_class_pts": ci_s(*np.quantile(d, [0.05, 0.95])),
                   "margin_pts": 100 * m, "p_raw": p, "p_holm_luna_family": h[t]["p_holm"], "reject": h[t]["reject"],
                   "p_wild_webb_wcr": wcr_p(bl, kind, m, B_WILD, ("refusal", vn, t))}
            if t == "R2c":
                cnt = len(others_r2c) + int(h[t]["reject"])
                row["R2c_confirmed_on_of_7"] = cnt
                row["R2c_verdict"] = "transfers" if cnt >= 5 else "partially transfers"
            if vn.startswith("as frozen"):
                row["frozen_estimate_pts"] = pts(float(prim[(OPENAI, t)]["estimate"]))
                row["frozen_n_items"] = int(prim[(OPENAI, t)]["n_items"])
            rows.append(row)
            log(f"[refusal] {t} {vn:<78} n {row['n_items']:>5} est {row['estimate_pts']:+7.2f} {row['ci90_class_pts']} p {p:.2g} reject {h[t]['reject']}")
        # R1 (equivalence): both extremes of each side
        comps = []
        for lv in ("persona", "polite"):
            bl = []
            for k in R5_KEYS["R1"]:
                x = r5_values(R5d, OPENAI, lv, k, imp)
                bl.append(blk(k, x["v"], x["gold"], x["ids"]))
            d = pairs_draws(bl, "cls", B_PAIRS, ("refusal", vn, "R1", lv))
            comps.append((lv, bl, d))
        p = max(float(p_rule("tost", d, 0.02)) for _, _, d in comps)
        rows.append({"analysis": TAG, "table": "bounds (luna-decisions, OpenAI)", "test": "R1", "variant": vn,
                     "n_items": max(sum(len(b["v"]) for b in bl) for _, bl, _ in comps),
                     "estimate_pts": {lv: pts(np.mean([b["v"].mean() for b in bl])) for lv, bl, _ in comps},
                     "ci90_class_pts": {lv: ci_s(*np.quantile(d, [0.05, 0.95])) for lv, _, d in comps}, "margin_pts": 2.0, "p_raw": p,
                     "note": "pre-registered R1 p resamples stimuli as well; here stimuli are fixed"})
    old = [r for r in read_csv("r17_checks.csv") if not r["quantity"].startswith("luna")] if (RES / "r17_checks.csv").exists() else []
    fr = next(r for r in rows if r.get("test") == "R2c" and str(r.get("variant", "")).startswith("as frozen"))
    old.append({"analysis": TAG, "table": "reproduction check", "quantity": "luna R2c as frozen (estimate, n)",
                "this_script": [fr["estimate_pts"], fr["n_items"]], "frozen": [fr["frozen_estimate_pts"], fr["frozen_n_items"]],
                "match": fr["estimate_pts"] == fr["frozen_estimate_pts"] and fr["n_items"] == fr["frozen_n_items"]})
    tot = next(r for r in R5d["missing"] if r["model"] == OPENAI and r["cell"] == "ALL primary cells")
    old.append({"analysis": TAG, "table": "reproduction check", "quantity": "luna unique missing requests in the primary cells (worker log: 210 over all cells)",
                "this_script": tot["missing_item_paras"], "frozen": 210, "match": tot["missing_item_paras"] <= 210})
    write_csv("r17_checks.csv", old)
    write_csv("r17_refusal_bound.csv", rows)
    # the mixed model with luna's R2c worst case
    imp = {"c": 1.0, "t": 0.0}
    extra = {"defs": {OPENAI: lever_data(R5d, OPENAI, "defs", imp)}}
    mmr = [r for r in mm_rows(R5d, a.mm_draws, extra, " (luna R2c worst case)") if r["lever"].startswith("R2c")]
    path = RES / "r17_run5_mixed.csv"
    base = [r for r in read_csv("r17_run5_mixed.csv") if "worst case" not in r["table"]] if path.exists() else []
    write_csv("r17_run5_mixed.csv", base + mmr)


# ================================================================================================ 5. the 100-per-class pool

SETS = {"all multi-class studies (13)": lambda s: "toxicchat" not in s["ds"],
        "all studies incl. ToxicChat (15; ToxicChat at item-level SE)": lambda s: True,
        "fresh-item runs only (Run 3 + Run 4; no selection on Run 1)": lambda s: "toxicchat" not in s["ds"] and s["run"] in ("Run 3", "Run 4"),
        "confirmatory/secondary only (G5, H5/H5i, X1b) - the 'nine pre-registered'": lambda s: "toxicchat" not in s["ds"] and s["run"] != "Run 1",
        "Run 4 X1b only": lambda s: s["run"] == "Run 4"}


def dl(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    w = 1 / se ** 2
    mu_f = float((w * est).sum() / w.sum())
    Q = float((w * (est - mu_f) ** 2).sum())
    k = len(est)
    C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    mu = float((ws * est).sum() / ws.sum())
    se_mu = math.sqrt(1 / ws.sum())
    q = float((ws * (est - mu) ** 2).sum() / (k - 1)) if k > 1 else float("nan")
    return {"k": k, "mu": mu, "se": se_mu, "tau2": tau2, "w": ws, "q_hk": q,
            "ci_dl": (mu - 1.6448536 * se_mu, mu + 1.6448536 * se_mu),
            "ci_hk": (mu - tq(k - 1) * math.sqrt(q / ws.sum()), mu + tq(k - 1) * math.sqrt(q / ws.sum())),
            "ci_hk_mod": (mu - tq(k - 1) * math.sqrt(max(q, 1.0) / ws.sum()), mu + tq(k - 1) * math.sqrt(max(q, 1.0) / ws.sum()))}


def cmd_pool(a):
    import analysis_r10_confirmatory as R10
    D = load()
    S = D["pool"]
    rows_s, rows = [], []
    Bj = a.pool_draws
    # per-study SEs exactly as round 15 (R10.boot_cols, B = 4000, seeds 1551 + j / 1651 + j)
    r15 = {r["study"]: r for r in read_csv("r15_pool100.csv") if r["table"].startswith("studies")}
    for j, s in enumerate(S):
        dc = R10.boot_cols(s["v"], s["cls"], 4000, seed=1551 + j)[:, 0]
        dg = R10.boot_cols(s["v"], s["grp"], 4000, seed=1651 + j)[:, 0]
        s["est"] = float(s["v"].mean())
        s["se"] = float((dg if "toxicchat" in s["ds"] else dc).std())
        s["src"] = SOURCE[s["ds"]]
        ref = r15.get(s["study"])
        rows_s.append({"analysis": TAG, "table": "studies", "study": s["study"], "status": s["status"], "source": s["src"],
                       "n_items": len(s["v"]), "n_classes": len(set(s["cls"])), "estimate_pts": pts(s["est"]),
                       "se_used_pts": round(100 * s["se"], 2), "se_basis": "item (near-dup group)" if "toxicchat" in s["ds"] else "class",
                       "r15_estimate_pts": float(ref["estimate_pts"]) if ref else "",
                       "match_r15": bool(ref and abs(pts(s["est"]) - float(ref["estimate_pts"])) < 0.006)})
    # overlap diagnostics: shared item ids and shared gold classes between studies of the same source
    by_src = defaultdict(list)
    for s in S:
        by_src[s["src"]].append(s)
    for src, ss in sorted(by_src.items()):
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                a_, b_ = ss[i], ss[j]
                ia, ib = set(a_["ids"]), set(b_["ids"])
                ca, cb = {c.split("class:", 1)[1] for c in a_["cls"]}, {c.split("class:", 1)[1] for c in b_["cls"]}
                rows_s.append({"analysis": TAG, "table": "overlap between studies of one source", "source": src,
                               "study": f"{a_['study']} | {b_['study']}", "shared_item_ids": len(ia & ib),
                               "shared_gold_classes": len(ca & cb), "classes_a": len(ca), "classes_b": len(cb),
                               "pool_assumption": "the same labelled pool family (source); pool draws treated as shared in J3"})
    # pool-draw SD (X2, as round 15)
    sdp = {}
    for r in read_csv("run4_x2.csv"):
        if r["test"] == "X2 G5 product - prompt100" and r["analysis"].startswith("pool draw") and "class" in r["analysis"]:
            for kk, x in json.loads(r["per_dataset"]).items():
                sdp.setdefault(kk, []).append(float(x))
    sd_pool = {SOURCE[kk]: float(np.std(v, ddof=1)) for kk, v in sdp.items()}
    var_pool = float(np.mean([v ** 2 for v in sd_pool.values()]))
    sd_of = lambda src: sd_pool.get(src, math.sqrt(var_pool))
    rows_s.append({"analysis": TAG, "table": "pool-draw SD used (points; X2, six pools on Run 2 items)",
                   "study": json.dumps({k: round(100 * v, 2) for k, v in sd_pool.items()}),
                   "status": f"other sources: sqrt(mean variance) = {100 * math.sqrt(var_pool):.2f}"})
    # joint bootstrap weights: one multinomial draw per (source, gold class) union; ToxicChat by near-dup group per study
    rng = np.random.default_rng(seed_of("pool-joint"))
    star = {}
    for src, ss in sorted(by_src.items()):
        if src == "toxicchat":
            for s in ss:
                u, inv = _inv(s["grp"])
                W = wmat(len(u), Bj, seed_of("pool-grp", s["study"]))
                Sg = np.bincount(inv, weights=s["v"], minlength=len(u)); Ng = np.bincount(inv, minlength=len(u)).astype(float)
                star[s["study"]] = (W @ Sg) / (W @ Ng)
            continue
        U = sorted({c.split("class:", 1)[1] for s in ss for c in s["cls"]})
        ui = {c: j for j, c in enumerate(U)}
        W = rng.multinomial(len(U), np.full(len(U), 1.0 / len(U)), size=Bj).astype(float)
        for s in ss:
            ci = np.array([ui[c.split("class:", 1)[1]] for c in s["cls"]])
            Sc = np.bincount(ci, weights=s["v"], minlength=len(U)); Nc = np.bincount(ci, minlength=len(U)).astype(float)
            den = W @ Nc
            star[s["study"]] = (W @ Sc) / np.where(den > 0, den, np.nan)
    z_src = {src: rng.normal(0.0, sd_of(src), size=Bj) for src in by_src}
    z_study = {s["study"]: rng.normal(0.0, sd_of(s["src"]), size=Bj) for s in S}
    wide = []
    for nm, f in SETS.items():
        ss = [s for s in S if f(s)]
        est = np.array([s["est"] for s in ss]); se = np.array([s["se"] for s in ss])
        out = {"set": nm, "k": len(ss), "studies": [s["study"] for s in ss], "sources": sorted({s["src"] for s in ss})}
        for vlab, sev in (("class-cluster SE", se), ("class-cluster SE + pool-draw variance", np.sqrt(se ** 2 + var_pool))):
            m = dl(est, sev)
            w = m["w"]
            # robust variance, clustered by source (CR1, t with J-1 df)
            srcs = sorted({s["src"] for s in ss})
            J = len(srcs)
            e = est - m["mu"]
            sc = np.array([sum(w[i] * e[i] for i in range(len(ss)) if ss[i]["src"] == sj) for sj in srcs])
            v_rve = (J / (J - 1)) * float((sc ** 2).sum()) / float(w.sum()) ** 2 if J > 1 else float("nan")
            ci_rve = (m["mu"] - tq(J - 1) * math.sqrt(v_rve), m["mu"] + tq(J - 1) * math.sqrt(v_rve)) if J > 1 else (float("nan"),) * 2
            # joint bootstrap (weights fixed at the DL weights)
            T = np.stack([star[s["study"]] for s in ss], 1)
            ok = np.isfinite(T).all(1)
            mj = lambda X: (X[ok] * w[None, :]).sum(1) / w.sum()
            J1 = mj(T)
            J2 = mj(T + np.stack([z_study[s["study"]] for s in ss], 1))
            J3 = mj(T + np.stack([z_src[s["src"]] for s in ss], 1))
            cen = lambda Jd: (m["mu"] - np.quantile(Jd - Jd.mean(), 0.95), m["mu"] - np.quantile(Jd - Jd.mean(), 0.05))
            r = {"analysis": TAG, "table": "pooled estimates (long)", "set": nm, "variance": vlab, "k_studies": m["k"],
                 "n_sources": J, "mu_pts": pts(m["mu"]), "tau_pts": pts(math.sqrt(m["tau2"])), "hk_q": m["q_hk"],
                 "ci90_DL_pts": ci_s(*m["ci_dl"]), "ci90_HKSJ_pts": ci_s(*m["ci_hk"]), "ci90_HKSJ_modified_max(q,1)_pts": ci_s(*m["ci_hk_mod"]),
                 "ci90_RVE_by_source_pts": ci_s(*ci_rve), "se_DL_pts": pts(m["se"])}
            if vlab == "class-cluster SE":
                r.update({"ci90_joint_J1_shared_classes_pts": ci_s(*cen(J1)),
                          "ci90_joint_J2_plus_pool_draws_per_study_pts": ci_s(*cen(J2)),
                          "ci90_joint_J3_plus_pool_draws_shared_by_source_pts": ci_s(*cen(J3)),
                          "se_J1_pts": pts(J1.std()), "se_J3_pts": pts(J3.std()),
                          "share_J3_draws_below_-1.5 (centred)": float(((J3 - J3.mean() + m["mu"]) <= -0.015).mean()),
                          "share_J3_draws_above_0 (centred)": float(((J3 - J3.mean() + m["mu"]) > 0).mean())})
                out.update({"mu": m["mu"], "dl": m["ci_dl"], "hk": m["ci_hk"], "hkm": m["ci_hk_mod"], "rve": ci_rve, "j1": cen(J1), "j3": cen(J3)})
            else:
                out.update({"mu_pool": m["mu"], "dl_pool": m["ci_dl"], "hkm_pool": m["ci_hk_mod"]})
            rows.append(r)
        wide.append(out)
        log(f"[pool] {nm[:60]:<60} mu {pts(out['mu']):+6.2f} DL {ci_s(*out['dl'])} HKSJ {ci_s(*out['hk'])} J3 {ci_s(*out['j3'])}")
    for o in wide:
        rows.append({"analysis": TAG, "table": "side by side (class-cluster SE weights unless stated)", "set": o["set"], "k_studies": o["k"],
                     "sources": o["sources"], "mu_pts": pts(o["mu"]), "DL_round15_pts": ci_s(*o["dl"]), "HKSJ_pts": ci_s(*o["hk"]),
                     "HKSJ_modified_pts": ci_s(*o["hkm"]), "RVE_by_source_pts": ci_s(*o["rve"]),
                     "joint_bootstrap_classes_pts": ci_s(*o["j1"]), "joint_bootstrap_classes_and_shared_pools_pts": ci_s(*o["j3"]),
                     "mu_with_pool_variance_weights_pts": pts(o["mu_pool"]), "DL_with_pool_variance_pts": ci_s(*o["dl_pool"]),
                     "HKSJ_modified_with_pool_variance_pts": ci_s(*o["hkm_pool"]), "studies": o["studies"]})
    # reproduction against round 15's pooled rows
    r15p = {(r["set"], r["variance"]): r for r in read_csv("r15_pool100.csv") if r["table"] == "pooled estimates"}
    chk = []
    for r in rows:
        if r["table"] != "pooled estimates (long)":
            continue
        k15 = (r["set"].replace(" - the 'nine pre-registered'", ""), r["variance"])
        if k15 in r15p:
            chk.append({"analysis": TAG, "table": "reproduction check", "quantity": f"pool DL mu: {k15[0]} / {k15[1]}",
                        "this_script": r["mu_pts"], "frozen": float(r15p[k15]["re_mu_pts"]),
                        "match": abs(r["mu_pts"] - float(r15p[k15]["re_mu_pts"])) < 0.006})
    old = [r for r in read_csv("r17_checks.csv") if not r["quantity"].startswith("pool")] if (RES / "r17_checks.csv").exists() else []
    write_csv("r17_checks.csv", old + chk)
    write_csv("r17_pool100_studies.csv", rows_s)
    write_csv("r17_pool100_variants.csv", rows)


# ================================================================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("extract", "stress", "tests", "run5mm", "refusal", "pool", "all"))
    ap.add_argument("--fresh", action="store_true", help="extract: redo every part instead of reusing the work pickles")
    ap.add_argument("--perm", type=int, default=2000, help="stress: class sign-flip replicates per contrast")
    ap.add_argument("--draws", type=int, default=20000, help="stress: pairs bootstrap draws per replicate (= the tests' B)")
    ap.add_argument("--wild-draws", type=int, default=999, help="stress: wild bootstrap draws per replicate")
    ap.add_argument("--own-perm", type=int, default=1000, help="tests: replicates of each test's own class sign-flip null")
    ap.add_argument("--mm-draws", type=int, default=10000, help="run5mm / refusal: joint bootstrap draws")
    ap.add_argument("--pool-draws", type=int, default=20000, help="pool: joint bootstrap draws")
    a = ap.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(4)
    except Exception:  # noqa: BLE001
        pass
    if a.cmd in ("extract", "all"):
        cmd_extract(a)
    if a.cmd in ("stress", "all"):
        cmd_stress(a)
    if a.cmd in ("tests", "all"):
        cmd_tests(a)
    if a.cmd in ("run5mm", "all"):
        cmd_run5mm(a)
    if a.cmd in ("refusal", "all"):
        cmd_refusal(a)
    if a.cmd in ("pool", "all"):
        cmd_pool(a)


if __name__ == "__main__":
    main()
