"""Round 18: FREE, EXPLORATORY (post hoc) re-analyses for v19 of the paper.

NO API CALL, EVER.  The response cache is opened read-only (SQLite URI mode=ro, through stages.gate.ROCache); no API key is
loaded (config.load_env is never called); a socket guard installed before any project import refuses every non-loopback
connection (HF datasets and models are read offline). Everything else comes from the frozen result files in
experiments/results/ (read only). The methods are round 17's (experiments/analysis_r17.py, imported, never modified).

    python experiments/analysis_r18.py extract    # verify the Run 7 and Run 8 freeze chains; rebuild both bundles exactly as
                                                  # their --analyze paths do; read the cache read-only; per-item values of every
                                                  # Run 7 primary test and every Run 8 primary / addendum test -> work pickle;
                                                  # reproduce every frozen estimate and raw p with the stages' own code
    python experiments/analysis_r18.py wcr        # 1. every Run 7 and Run 8 primary test with the wild cluster restricted
                                                  #    bootstrap-t (Webb weights; round 17), Holm within each run's own families,
                                                  #    the Run 8 joint corrections and transfer rules recounted
    python experiments/analysis_r18.py re         # 2. Run 8 cross-vendor random-effects summaries of N1, T2 and T3 (round 17's
                                                  #    Run 5 method: joint bootstrap over shared gold classes, t on M - 1 df)
    python experiments/analysis_r18.py families   # 3. model lineage and family-collapsed cross-vendor counts
    python experiments/analysis_r18.py all        # everything, in this order

Writes experiments/results/r18_*.csv and the work pickle ~/.jev-prompt-lab/r18_work/r18_extract.pkl. No existing, frozen or
src/ file is edited. Everything here is exploratory and cannot change a pre-registered decision.

WCR conventions (round 17): one Webb six-point weight per gold class within each dataset; restricted residuals under
H0 theta = theta0; t with the CR1 class-clustered SE of the dataset-equal mean; one-sided p = (1 + #t* at or beyond t) /
(B + 1); TOST = the larger of the two one-sided p; IUT = the larger over components. Tests whose frozen rule also resamples
a factor (Run 8 L1-L3 pool draws, W1/W2 wordings, W5/W stimuli) use WCR on item means over the factor (factor fixed), as
round 17 did for Run 5 R1. The frozen rule doubles the p of the 8-class tests (Run 7 E7, Run 8 H2) because the pairs class
bootstrap ran about 2x liberal; WCR runs at nominal size with 8 classes (r17_stress_calibration.csv: 5.2% one-sided at
.05, 1.9% at .025), so the WCR p is used undoubled, with the doubled WCR p as a sensitivity column.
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
        raise ConnectionRefusedError(f"analysis_r18.py is offline-only: connection to {_host(addr)} refused")
    return _connect(self, addr)


def _guard_ex(self, addr):
    if _host(addr) not in _LOOPBACK:
        raise ConnectionRefusedError(f"analysis_r18.py is offline-only: connection to {_host(addr)} refused")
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
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if any(a.startswith("--live") for a in sys.argv):
    raise SystemExit("analysis_r18.py is cache-only; --live is not supported")
for _k in [k for k in os.environ if k.endswith("_API_KEY") or k in ("CLOUDFLARE_API_TOKEN",)]:
    os.environ.pop(_k, None)          # no key in this process, even if the shell has one

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import analysis_r17 as R17  # noqa: E402  (methods reused; its own socket guard is installed too)

RES = ROOT / "experiments" / "results"
WORK = Path(os.environ.get("R18_WORK", Path.home() / ".jev-prompt-lab" / "r18_work"))
PKL = WORK / "r18_extract.pkl"
TAG = "EXPLORATORY (post hoc, round 18)"
ALPHA = 0.05
B_WILD = 9999
VENDORS = ("decider", "decider-flash", "luna-decisions", "ms-decision-1", "d1-ultra", "kev-4b")
REF, CHAT = "jev-1.13", "luna-logprob"
NAME = {"decider": "Decider", "decider-flash": "Decider Flash", "luna-decisions": "OpenAI Decisions",
        "ms-decision-1": "Microsoft-Decision-1", "d1-ultra": "d1-ultra", "kev-4b": "Kev-4B", "jev-1.13": "Jev 1.13",
        "luna-logprob": "gpt-6-luna chat", "solar-decide": "Solar Decide", "jev-1.14": "Jev 1.14"}

log = R17.log
pts = R17.pts
ci_s = R17.ci_s
holm = R17.holm


def write_csv(name: str, rows: list[dict]) -> Path:
    return R17.write_csv(name, rows)


def read_csv(name: str) -> list[dict]:
    return list(csv.DictReader(open(RES / name, encoding="utf-8")))


def fl(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def tf(x) -> bool:
    return str(x).strip() == "True"


# ================================================================================================ extract (cache reads only)

def _blk(ds, v, cls, ids, gold=None) -> dict:
    b = {"ds": ds, "v": np.asarray(v, float), "cls": list(cls), "ids": list(ids)}
    if gold is not None:
        b["gold"] = list(gold)
    return b


def extract_run7() -> dict:
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import run7 as R7
    ch = R7.chain_ok(log)
    if not ch["ok"]:
        raise SystemExit("REFUSED: " + "; ".join(ch["problems"]))
    ok7, pr7, man7 = R7._fm7().verify(None)
    log(f"Run 7 manifest: {'OK ' + Path(man7.get('_path', '')).name if ok7 else 'NOT VERIFIED'}")
    if not ok7:
        raise SystemExit("REFUSED: the Run 7 freeze manifest does not verify: " + "; ".join(pr7[:10]))
    b7 = R7.assemble(log=log)
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    guards = R7.live_guards(b7, ro)
    R = R7.fetch(b7, ro)
    ro.db.close()
    frozen = {r["test"]: r for r in read_csv("run7_primary.csv")}
    specs, checks = [], []
    for tid, kind, margin, desc in R7.TESTS:
        comps = []
        if kind == "iut_tost":
            metric = "acc" if tid == "E5a" else "lp"
            for lev in ("persona", "polite"):
                bl = []
                for k in R7.E5_KEYS:
                    v, ids = R7.e5_values(b7, R, k, lev, metric)
                    bl.append(_blk(k, v, R7.clusters(b7, "E5", k, ids, "class"), ids))
                comps.append({"name": lev, "kind": "tost", "margin": margin, "blocks": bl})
        else:
            exp, cc = R7.comps_for(b7, R, tid)
            bl = [_blk(k, v, R7.clusters(b7, exp, k, ids, "class"), ids) for k, (v, ids) in cc.items()]
            comps.append({"name": tid, "kind": kind, "margin": margin, "blocks": bl})
        sc = R7.score(b7, R, tid, kind, margin)                 # the frozen code path (class clusters, B = 20,000)
        fz = frozen[tid]
        for q, mine, ref, tol in (("estimate", sc["estimate"], fl(fz["estimate"]), 1e-9), ("p_raw", sc["p_raw"], fl(fz["p_raw"]), 1e-12),
                                  ("n_items", sc["n_items"], int(fz["n_items"]), 0)):
            checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"Run 7 {tid} {q} (stage code)",
                           "this_script": mine, "frozen": ref, "match": bool(abs(mine - ref) <= tol)})
        dc = next(c for c in comps if c["name"] == sc.get("deciding_lever", tid))
        est_me = float(np.mean([b["v"].mean() for b in dc["blocks"] if len(b["v"])]))
        checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"Run 7 {tid} estimate (r18 item values)",
                       "this_script": est_me, "frozen": fl(fz["estimate"]), "match": bool(abs(est_me - fl(fz["estimate"])) < 1e-9)})
        specs.append({"run": "Run 7", "family": "Run 7 (Holm over 7)", "model": REF, "test": tid, "kind": kind, "margin": margin,
                      "desc": desc, "components": comps, "p_factor": R7.E7_SMALL_CLUSTER_FACTOR if tid.startswith("E7") else 1.0,
                      "frozen": {"estimate": fl(fz["estimate"]), "ci90": [fl(fz["ci90_lo"]), fl(fz["ci90_hi"])], "p_raw": fl(fz["p_raw"]),
                                 "p_used": fl(fz["p_used"]), "p_holm": fl(fz["p_holm"]), "reject": tf(fz["reject"]),
                                 "decision": fz["decision"], "n_items": int(fz["n_items"])}})
        log(f"[Run 7] {tid} est {pts(sc['estimate']):+.2f} p_raw {sc['p_raw']:.3g} (frozen {fl(fz['p_raw']):.3g})")
    return {"specs": specs, "checks": checks, "guards": guards}


def _r8_comp(R8, bd, tabs, m, t) -> list[dict]:
    keys = [k for k in t.keys if k in bd.ds]
    sp = t.spec

    def gold_of(k, ids):
        g = R8._gold(bd, k)
        return [g[i] for i in ids]

    def mk(k, v, ids):
        return _blk(k, v, R8.clusters(bd, k, ids, "class"), ids, gold_of(k, ids))
    if sp[0] == "iut":
        comps = []
        for lever in sp[1]:
            tc = [f"{lever}_s{j}" for j in range(5)]
            cc = [f"pad_{lever}_s{j}" for j in range(5)] if sp[2] == "pad" else "bare"
            bl = []
            for k in keys:
                Y, _M, ids = R8.stim_comp(bd, tabs, m, k, tc, cc)
                bl.append(mk(k, Y.mean(1) if len(ids) else np.zeros(0), ids))
            comps.append({"name": lever, "kind": "tost", "margin": t.margin, "blocks": bl, "factor": "5 stimuli fixed (item means)"})
        return comps
    bl, factor = [], ""
    for k in keys:
        if sp[0] == "diff":
            v, ids = R8.diff(bd, tabs, m, k, sp[1], sp[2])
        elif sp[0] == "penalty":
            v, ids = R8.penalty_vals(bd, tabs, m, k)
        elif sp[0] == "h1pen":
            v, ids = R8.h1_pen_vals(bd, tabs, m, k, sp[1], sp[2])
        elif sp[0] == "draws":
            Y, _M, ids = R8.draws_comp(bd, tabs, k, sp[1], sp[2])
            v, factor = (Y.mean(1) if len(ids) else np.zeros(0)), "3 pool draws fixed (item means)"
        elif sp[0] == "stim":
            Y, _M, ids = R8.stim_comp(bd, tabs, m, k, sp[1], sp[2])
            v, factor = (Y.mean(1) if len(ids) else np.zeros(0)), f"{Y.shape[1]} wording(s) fixed (item means)"
        else:
            raise ValueError(sp)
        bl.append(mk(k, v, ids))
    return [{"name": t.id, "kind": t.kind if t.kind != "iut" else "tost", "margin": t.margin, "blocks": bl, "factor": factor}]


def extract_run8() -> dict:
    from jev_prompt_lab.config import data_dir
    from jev_prompt_lab.stages import gate as GS
    from jev_prompt_lab.stages import r8_retrieval as RR
    from jev_prompt_lab.stages import run8 as R8
    ok, probs = R8._fm8().verify_chain()
    log(f"Run 8 freeze chain: {'OK' if ok else 'NOT VERIFIED'}")
    if not ok:
        raise SystemExit("REFUSED: the Run 8 freeze chain does not verify: " + "; ".join(probs[:10]))
    t0 = time.time()
    bd = R8.assemble("analyze", keys=R8.KEYS + (R8.H2K,), log=log)     # arm 6 (cfpb2) feeds no primary test: not rebuilt
    emb_calls = RR.default_embedder().calls
    ro = GS.ROCache(data_dir() / "cache.sqlite")
    try:
        tabs = R8.load_tabs(bd, ro)
    finally:
        ro.close()
    log(f"[Run 8] bundle and cache tables read ({time.time() - t0:.0f}s; embedding cache misses {emb_calls})")
    frozen = {}
    for r in read_csv("run8_primary.csv"):
        frozen[(r["model"], r["family"], r["test"])] = r
    plan = [("J", REF, R8.J_TESTS, "Run 8 J (Jev 1.13; Holm over 12)"), ("W", REF, R8.W_TESTS, "Run 8 W (Jev 1.13 small controls; Holm over 6)")]
    plan += [("V", m, R8.V_TESTS, f"Run 8 V {m} (Holm over 4)") for m in VENDORS]
    plan += [("C", CHAT, R8.C_TESTS, "Run 8 C (chat model; Holm over 6)")]
    plan += [("A", REF, R8.A_TESTS[:1], "Run 8 A jev-1.13 (H1 alone)"), ("Aref", REF, R8.A_TESTS[1:], "Run 8 A jev-1.13 H2 (reference, no decision)")]
    plan += [("A", m, R8.A_TESTS, f"Run 8 A {m} (Holm over 2)") for m in VENDORS]
    plan += [("A", CHAT, R8.A_TESTS, "Run 8 A chat model (Holm over 2)")]
    specs, checks = [], []
    for fam, m, tests, flab in plan:
        for t in tests:
            comps = _r8_comp(R8, bd, tabs, m, t)
            res = R8.compute(bd, tabs, m, t)                  # the frozen code path (class clusters, B = 20,000)
            fz = frozen[(m, "A" if fam == "Aref" else fam, t.id)]
            lab = f"Run 8 {fam} {m} {t.id}"
            for q, mine, ref, tol in (("estimate", res["estimate"], fl(fz["estimate"]), 1e-9), ("p_raw", float(res["p"]), fl(fz["p_raw"]), 1e-12),
                                      ("n_items", res["n"], int(fz["n_items"]), 0)):
                checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"{lab} {q} (stage code)",
                               "this_script": mine, "frozen": ref, "match": bool(abs(mine - ref) <= tol)})
            cm = lambda c: float(np.mean([b["v"].mean() for b in c["blocks"] if len(b["v"])]))  # noqa: E731
            if len(comps) == 1:
                est_me = cm(comps[0])
            else:                                             # IUT: the frozen estimate is the deciding component's
                est_me = min((cm(c) for c in comps), key=lambda e: abs(e - fl(fz["estimate"])))
            checks.append({"analysis": TAG, "table": "reproduction check", "quantity": f"{lab} estimate (r18 item values)",
                           "this_script": est_me, "frozen": fl(fz["estimate"]), "match": bool(abs(est_me - fl(fz["estimate"])) < 1e-9)})
            specs.append({"run": "Run 8", "family": flab, "fam": fam, "model": m, "test": t.id, "kind": t.kind, "margin": t.margin,
                          "desc": t.desc, "components": comps, "p_factor": R8.H2_P_FACTOR if t.id == "H2" else 1.0,
                          "frozen": {"estimate": fl(fz["estimate"]), "ci90": [fl(fz["ci90_lo"]), fl(fz["ci90_hi"])], "p_raw": fl(fz["p_raw"]),
                                     "p_holm": fl(fz["p_holm"]), "reject": tf(fz["reject"]), "decision": fz["decision"],
                                     "opposite": tf(fz["opposite"]), "p_holm_joint": fl(fz.get("p_holm_joint")),
                                     "reject_joint": tf(fz.get("reject_joint")), "n_items": int(fz["n_items"])}})
            log(f"[Run 8] {fam:<4} {m:<15} {t.id:<3} est {pts(res['estimate']):+7.2f} p {float(res['p']):.3g} (frozen {fl(fz['p_raw']):.3g}) "
                f"({time.time() - t0:.0f}s)")
    meta = json.loads((RES / "run8_run_meta.json").read_text(encoding="utf-8"))
    dropped = {k: len(v) for k, v in bd.dropped.items()}
    checks.append({"analysis": TAG, "table": "reproduction check", "quantity": "Run 8 items dropped (sent by another stage after the freeze)",
                   "this_script": dropped, "frozen": {k: v for k, v in meta.get("dropped", {}).items() if k in dropped},
                   "match": all(dropped[k] == meta.get("dropped", {}).get(k, 0) for k in dropped)})
    checks.append({"analysis": TAG, "table": "reproduction check", "quantity": "Run 8 local embedding cache misses (CPU, not an API call)",
                   "this_script": emb_calls, "frozen": 0, "match": emb_calls == 0})
    return {"specs": specs, "checks": checks}


def cmd_extract(a):
    WORK.mkdir(parents=True, exist_ok=True)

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
    data["run7"] = part("run7", extract_run7)
    data["run8"] = part("run8", extract_run8)
    tmp = PKL.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=4)
    tmp.replace(PKL)
    chk = data["run7"]["checks"] + data["run8"]["checks"]
    write_csv("r18_checks.csv", chk)
    bad = [c for c in chk if not c["match"]]
    log(f"wrote {PKL}; reproduction checks {len(chk) - len(bad)}/{len(chk)} match" + ("" if not bad else ": MISMATCH " + "; ".join(c["quantity"] for c in bad[:10])))
    if data["run7"]["guards"]:
        log("Run 7 guard warnings: " + "; ".join(data["run7"]["guards"]))


def load() -> dict:
    if not PKL.exists():
        raise SystemExit(f"{PKL} is missing: run 'python experiments/analysis_r18.py extract' first")
    with open(PKL, "rb") as f:
        return pickle.load(f)


# ================================================================================================ 1. WCR re-decision

def word(kind: str, rej: bool, lo: float = float("nan"), hi: float = float("nan"), margin: float = 0.0) -> str:
    if kind in ("tost", "iut", "iut_tost"):
        return "equivalent" if rej else "not shown equivalent"
    if kind == "noninf":
        return "non-inferior" if rej else "not shown non-inferior"
    if kind == "harm":
        return "confirmed (harm)" if rej else "not confirmed"
    if kind == "two":
        return ("shown: higher" if lo > 0 else "shown: lower") if rej else "not separated"
    return "confirmed" if rej else "not confirmed"


def opposite(kind: str, lo: float, hi: float, margin: float) -> bool:
    """Run 8's rule (stages/run8.opposite), applied to an interval."""
    if kind == "harm":
        return lo > 0
    if kind == "noninf":
        return hi < -margin
    if kind == "sup":
        return hi < 0
    return False


def eval_spec(s: dict) -> dict:
    tag = ("r18", s["family"], s["model"], s["test"])
    ce = []
    for c in s["components"]:
        bl = [b for b in c["blocks"] if len(b["v"])]
        est = float(np.mean([b["v"].mean() for b in bl]))
        G = [len(set(b["cls"])) for b in bl]
        p = R17.wcr_p(bl, c["kind"], c["margin"], B_WILD, tag + (c["name"],))
        lo, hi = R17.wcr_ci(bl, B_WILD, tag + (c["name"], "ci"))
        ce.append({"name": c["name"], "est": est, "n": sum(len(b["v"]) for b in bl), "G": G, "p_wcr": p, "ci_wcr": (lo, hi),
                   "se_cr1": R17.cr1_se(bl), "factor": c.get("factor", "")})
    j = max(range(len(ce)), key=lambda i: ce[i]["p_wcr"])          # IUT: the component with the larger p decides
    p1 = ce[j]["p_wcr"]
    return {"comps": ce, "decider": ce[j]["name"], "p_wcr": p1, "p_wcr_x_factor": min(1.0, s["p_factor"] * p1),
            "est": ce[j]["est"], "ci_wcr": ce[j]["ci_wcr"], "Gmin": min(min(x["G"]) for x in ce)}


def cmd_wcr(a):
    D = load()
    specs = D["run7"]["specs"] + D["run8"]["specs"]
    t0 = time.time()
    ev = {}
    for s in specs:
        ev[(s["family"], s["model"], s["test"])] = eval_spec(s)
        e = ev[(s["family"], s["model"], s["test"])]
        log(f"[wcr] {s['family'][:34]:<34} {s['model']:<15} {s['test']:<4} est {pts(e['est']):+7.2f} p_wcr {e['p_wcr']:.4f} "
            f"frozen p {s['frozen']['p_raw']:.4f} ({time.time() - t0:.0f}s)")
    key = lambda s: (s["family"], s["model"], s["test"])  # noqa: E731
    fams = defaultdict(list)
    for s in specs:
        if s.get("fam") != "Aref":
            fams[s["family"]].append(s)
    dec = {}
    for fam, ss in fams.items():
        hw = holm({s["test"]: ev[key(s)]["p_wcr"] for s in ss})
        hd = holm({s["test"]: ev[key(s)]["p_wcr_x_factor"] for s in ss})
        for s in ss:
            dec[key(s)] = {"p_holm_wcr": hw[s["test"]]["p_holm"], "reject_wcr": hw[s["test"]]["reject"],
                           "p_holm_wcr_x_factor": hd[s["test"]]["p_holm"], "reject_wcr_x_factor": hd[s["test"]]["reject"]}
    # ---- Run 8 joint corrections: 24 vendor tests (V) and 12 vendor addendum tests (A)
    for fam, n in (("V", 24), ("A", 12)):
        ss = [s for s in specs if s["run"] == "Run 8" and s.get("fam") == fam and s["model"] in VENDORS]
        assert len(ss) == n, (fam, len(ss))
        hw = holm({f"{s['model']}:{s['test']}": ev[key(s)]["p_wcr"] for s in ss})
        hd = holm({f"{s['model']}:{s['test']}": ev[key(s)]["p_wcr_x_factor"] for s in ss})
        hf = holm({f"{s['model']}:{s['test']}": s["frozen"]["p_raw"] for s in ss})
        for s in ss:
            k = f"{s['model']}:{s['test']}"
            dec[key(s)].update({"p_holm_joint_wcr": hw[k]["p_holm"], "reject_joint_wcr": hw[k]["reject"],
                                "p_holm_joint_wcr_x_factor": hd[k]["p_holm"], "reject_joint_wcr_x_factor": hd[k]["reject"],
                                "joint_reproduced": bool(hf[k]["reject"] == s["frozen"]["reject_joint"])})
    rows, changes = [], []
    for s in specs:
        e, d, fz = ev[key(s)], dec.get(key(s), {}), s["frozen"]
        lo, hi = e["ci_wcr"]
        opp_w = opposite(s["kind"], lo, hi, s["margin"]) if s["run"] == "Run 8" else ""
        row = {"analysis": TAG, "table": "tests", "run": s["run"], "family": s["family"], "model": s["model"], "test": s["test"],
               "kind": s["kind"], "margin_pts": 100 * s["margin"] if s["test"] != "E5b" else s["margin"],
               "units": "nats" if s["test"] == "E5b" else "points", "desc": s["desc"],
               "n_items": fz["n_items"], "min_classes_per_dataset": e["Gmin"],
               "estimate": e["est"] if s["test"] == "E5b" else pts(e["est"]),
               "deciding_component": e["decider"], "factor_note": "; ".join(sorted({x["factor"] for x in e["comps"] if x["factor"]})),
               "frozen_p_raw": fz["p_raw"], "frozen_p_factor": s["p_factor"],
               "frozen_p_used (after the 8-class doubling)": fz.get("p_used", fz["p_raw"]), "frozen_p_holm": fz["p_holm"],
               "frozen_reject": fz["reject"], "frozen_decision": fz["decision"],
               "frozen_ci90_class_pairs": ci_s(*fz["ci90"]) if s["test"] != "E5b" else str([round(x, 4) for x in fz["ci90"]]),
               "p_wcr": e["p_wcr"], "p_wcr_x_factor": e["p_wcr_x_factor"],
               "ci90_wcr": ci_s(lo, hi) if s["test"] != "E5b" else str([round(float(lo), 4), round(float(hi), 4)]),
               "p_holm_wcr": d.get("p_holm_wcr", ""), "reject_wcr": d.get("reject_wcr", ""),
               "decision_wcr": word(s["kind"], d.get("reject_wcr", False), lo, hi) if d else "reference only (no decision)",
               "p_holm_wcr_x_factor": d.get("p_holm_wcr_x_factor", ""), "reject_wcr_x_factor": d.get("reject_wcr_x_factor", "")}
        if s["run"] == "Run 8":
            row.update({"frozen_opposite": fz["opposite"], "opposite_wcr_ci": opp_w})
            if s["model"] in VENDORS and s.get("fam") in ("V", "A"):
                row.update({"frozen_p_holm_joint": fz["p_holm_joint"], "frozen_reject_joint": fz["reject_joint"],
                            "p_holm_joint_wcr": d["p_holm_joint_wcr"], "reject_joint_wcr": d["reject_joint_wcr"],
                            "p_holm_joint_wcr_x_factor": d["p_holm_joint_wcr_x_factor"],
                            "reject_joint_wcr_x_factor": d["reject_joint_wcr_x_factor"], "joint_holm_reproduced": d["joint_reproduced"]})
        if d:
            ch = []
            if d["reject_wcr"] != fz["reject"]:
                ch.append(f"own family: {'pass -> fail' if fz['reject'] else 'fail -> pass'}")
            if "reject_joint_wcr" in row and row["reject_joint_wcr"] != fz["reject_joint"]:
                ch.append(f"joint Holm: {'pass -> fail' if fz['reject_joint'] else 'fail -> pass'}")
            if s["run"] == "Run 8" and opp_w != fz["opposite"]:
                ch.append(f"opposite: {fz['opposite']} -> {opp_w}")
            if s["p_factor"] != 1.0 and d["reject_wcr_x_factor"] != fz["reject"]:
                ch.append(f"(doubled WCR p: own family {'pass -> fail' if fz['reject'] else 'fail -> pass'})")
            row["decision_changes"] = "; ".join(ch)
            if ch:
                changes.append(row)
        rows.append(row)
    comp_rows = []
    for s in specs:
        for x in ev[key(s)]["comps"]:
            comp_rows.append({"analysis": TAG, "table": "components", "run": s["run"], "family": s["family"], "model": s["model"],
                              "test": s["test"], "component": x["name"], "n_items": x["n"], "classes_per_dataset": x["G"],
                              "estimate": x["est"] if s["test"] == "E5b" else pts(x["est"]),
                              "se_cr1": x["se_cr1"] if s["test"] == "E5b" else pts(x["se_cr1"]),
                              "ci90_wcr": ci_s(*x["ci_wcr"]) if s["test"] != "E5b" else str([round(float(v), 4) for v in x["ci_wcr"]]),
                              "p_wcr": x["p_wcr"], "factor_note": x["factor"]})
    # ---- transfer recount (Run 8 rule: jointly confirmed on >= 4 of 6, no model opposite)
    tr = []
    frozen_tr = {r["claim"]: r for r in read_csv("run8_transfer.csv") + read_csv("run8_addendum_transfer.csv")}
    for fam, claims in (("V", ("T1", "T2", "T3", "N1")), ("A", ("H1", "H2"))):
        for c in claims:
            rs = [r for r in rows if r["run"] == "Run 8" and r["test"] == c and r["model"] in VENDORS and r["family"].startswith(f"Run 8 {fam} ")]
            assert len(rs) == 6, (c, len(rs))
            fz = frozen_tr[c]
            out = {"analysis": TAG, "table": "transfer recount", "claim": c, "addendum": fam == "A",
                   "frozen_confirmed_joint": json.loads(fz["confirmed_joint"]), "frozen_count_joint": len(json.loads(fz["confirmed_joint"])),
                   "frozen_confirmed_per_model": json.loads(fz["confirmed_per_model_holm"]),
                   "frozen_count_per_model": len(json.loads(fz["confirmed_per_model_holm"])),
                   "frozen_opposite": json.loads(fz["opposite"]), "frozen_verdict": fz["verdict"],
                   "frozen_verdict_per_model": fz["verdict_per_model_holm"]}
            for lab, fj, fp in (("wcr", "reject_joint_wcr", "reject_wcr"), ("wcr_x_factor", "reject_joint_wcr_x_factor", "reject_wcr_x_factor")):
                if lab == "wcr_x_factor" and c != "H2":
                    continue
                cj = [r["model"] for r in rs if r[fj]]
                cp = [r["model"] for r in rs if r[fp]]
                op = [r["model"] for r in rs if r["opposite_wcr_ci"]]
                out.update({f"confirmed_joint_{lab}": cj, f"count_joint_{lab}": len(cj), f"confirmed_per_model_{lab}": cp,
                            f"count_per_model_{lab}": len(cp), f"opposite_{lab}": op,
                            f"verdict_joint_{lab}": "transfers" if len(cj) >= 4 and not op else "partially transfers" if cj else "does not transfer",
                            f"verdict_per_model_{lab}": "transfers" if len(cp) >= 4 and not op else "partially transfers" if cp else "does not transfer"})
            out["count_changed"] = out["count_joint_wcr"] != out["frozen_count_joint"] or out["count_per_model_wcr"] != out["frozen_count_per_model"]
            tr.append(out)
            log(f"[transfer] {c}: joint {out['frozen_count_joint']} -> {out['count_joint_wcr']}; per-model {out['frozen_count_per_model']} -> "
                f"{out['count_per_model_wcr']}; opposite {out['frozen_opposite']} -> {out['opposite_wcr']}")
    # ---- Run 7 family summary
    r7 = [r for r in rows if r["run"] == "Run 7"]
    summ = [{"analysis": TAG, "table": "family summary", "family": fam,
             "tests": len(rs), "frozen_pass": sum(bool(r["frozen_reject"]) for r in rs),
             "wcr_pass": sum(bool(r["reject_wcr"]) for r in rs if r["reject_wcr"] != ""),
             "changed": [f"{r['model']} {r['test']}" for r in rs if r.get("decision_changes")]}
            for fam, rs in sorted({r["family"]: [x for x in rows if x["family"] == r["family"]] for r in rows}.items())]
    # ---- Monte Carlo check of the borderline decisions: any Holm-adjusted WCR p (own family or joint) in [0.02, 0.10]
    mc = []
    sk = {key(s): s for s in specs}
    for r in rows:
        if r["run"] not in ("Run 7", "Run 8") or r.get("reject_wcr", "") == "":
            continue
        adj = [x for x in (r.get("p_holm_wcr"), r.get("p_holm_joint_wcr")) if isinstance(x, float)]
        if not any(0.02 <= x <= 0.10 for x in adj):
            continue
        s = sk[(r["family"], r["model"], r["test"])]
        own = {x["test"]: ev[key(x)]["p_wcr"] for x in fams[s["family"]]}
        joint = None
        if "p_holm_joint_wcr" in r:
            fam = s["fam"]
            joint = {f"{x['model']}:{x['test']}": ev[key(x)]["p_wcr"] for x in specs
                     if x["run"] == "Run 8" and x.get("fam") == fam and x["model"] in VENDORS}
        reps = []
        for seed in range(1, a.mc_seeds + 1):
            ps = []
            for c in s["components"]:
                bl = [b for b in c["blocks"] if len(b["v"])]
                ps.append(R17.wcr_p(bl, c["kind"], c["margin"], a.mc_draws, ("r18-mc", seed, s["family"], s["model"], s["test"], c["name"])))
            p = max(ps)
            o = dict(own); o[s["test"]] = p
            ho = holm(o)[s["test"]]
            rep = {"p": p, "p_holm_own": ho["p_holm"], "reject_own": ho["reject"]}
            if joint is not None:
                j = dict(joint); j[f"{s['model']}:{s['test']}"] = p
                hj = holm(j)[f"{s['model']}:{s['test']}"]
                rep.update({"p_holm_joint": hj["p_holm"], "reject_joint": hj["reject"]})
            reps.append(rep)
        out = {"analysis": TAG, "table": f"Monte Carlo check of borderline decisions ({a.mc_seeds} seeds x {a.mc_draws} Webb draws)",
               "family": s["family"], "model": s["model"], "test": s["test"], "p_wcr_main (9,999 draws)": r["p_wcr"],
               "p_holm_wcr_main": r["p_holm_wcr"], "p_wcr_range": [min(x["p"] for x in reps), max(x["p"] for x in reps)],
               "p_holm_own_range": [min(x["p_holm_own"] for x in reps), max(x["p_holm_own"] for x in reps)],
               "reject_own_replicates": f"{sum(x['reject_own'] for x in reps)} of {len(reps)}"}
        if joint is not None:
            out.update({"p_holm_joint_wcr_main": r["p_holm_joint_wcr"],
                        "p_holm_joint_range": [min(x["p_holm_joint"] for x in reps), max(x["p_holm_joint"] for x in reps)],
                        "reject_joint_replicates": f"{sum(x['reject_joint'] for x in reps)} of {len(reps)}"})
        mc.append(out)
        log(f"[mc] {s['family'][:30]:<30} {s['model']:<15} {s['test']:<3} p {out['p_wcr_range']} own Holm {out['p_holm_own_range']} "
            f"({out['reject_own_replicates']})" + (f" joint {out['p_holm_joint_range']} ({out['reject_joint_replicates']})" if joint else ""))
    write_csv("r18_wcr_tests.csv", rows + summ + tr + mc)
    write_csv("r18_wcr_components.csv", comp_rows)
    log(f"decision changes ({len(changes)}):")
    for r in changes:
        log(f"  {r['family'][:40]:<40} {r['model']:<15} {r['test']:<4} frozen p {r['frozen_p_raw']:.4f} -> WCR {r['p_wcr']:.4f}: {r['decision_changes']}")
    log(f"Run 7: frozen pass {sum(bool(r['frozen_reject']) for r in r7)}, WCR pass {sum(bool(r['reject_wcr']) for r in r7)}")


# ================================================================================================ 2. random effects (Run 8)

RE_TESTS = (("N1", "30% confusable pool noise - clean pool", "harm", 0.0), ("T2", "one rival - distinct rivals (one-rival penalty)", "harm", 0.0),
            ("T3", "dense kNN-20 (100 per class) - bare (fresh-item retrieval)", "sup", 0.0))
PERPLEXITY = ("decider", "decider-flash")


def collapse(fit: dict, models: list[str], groups: list[tuple[str, ...]], tag) -> tuple[dict, list[str]]:
    idx = {m: j for j, m in enumerate(models)}
    th = np.array([np.mean([fit["theta"][idx[m]] for m in g]) for g in groups])
    ths = np.stack([np.mean([fit["theta_star"][:, idx[m]] for m in g], 0) for g in groups], 1)
    rng = np.random.default_rng(R17.seed_of("r18-collapse", tag))
    F = len(groups)
    Wm = rng.multinomial(F, np.full(F, 1.0 / F), size=ths.shape[0]).astype(float)
    return {"theta": th, "theta_star": ths, "pigeonhole": (ths * Wm).sum(1) / F}, ["+".join(g) for g in groups]


def cmd_re(a):
    D = load()
    by = {(s["fam"], s["model"], s["test"]): s for s in D["run8"]["specs"] if s["run"] == "Run 8"}
    rows = []
    B = a.mm_draws
    for t, lab, kind, thr in RE_TESTS:
        data = {}
        for m in VENDORS + (REF,):
            s = by[("V" if m in VENDORS else "J", m, t)]
            data[m] = {b["ds"]: {"gold": b["gold"], "Y": b["v"][:, None], "M": np.ones((len(b["v"]), 1))} for b in s["components"][0]["blocks"]}
        variants = [("6 vendor models (Run 8)", list(VENDORS), None),
                     ("6 vendors + Jev 1.13", list(VENDORS) + [REF], None),
                     ("5 vendor families (Decider + Decider Flash averaged)", list(VENDORS),
                      [PERPLEXITY] + [(m,) for m in VENDORS if m not in PERPLEXITY]),
                     ("4 backbone groups (Qwen3.8: Perplexity pair; Qwen3.5: Microsoft + Kev; OpenAI; LFM)", list(VENDORS),
                      [PERPLEXITY, ("ms-decision-1", "kev-4b"), ("luna-decisions",), ("d1-ultra",)]),
                     ("5 vendors without Kev-4B (a Jev clone)", [m for m in VENDORS if m != "kev-4b"], None)]
        if t == "T3":
            variants.append(("5 vendors without Decider Flash (LEDGAR collapse)", [m for m in VENDORS if m != "decider-flash"], None))
        for vn, models, groups in variants:
            fit = R17.mm_fit(data, models, B, ("r18", t, vn), 1)
            names = models
            if groups:
                fit, names = collapse(fit, models, groups, (t, vn))
            sm = R17.mm_summary(fit, thr, kind)
            se_m = fit["theta_star"].std(0, ddof=1)
            dl = R17.dl(fit["theta"], se_m)
            row = {"analysis": TAG, "table": "Run 8 cross-vendor random-effects summary", "test": t, "contrast": lab, "models": vn,
                   "n_units": sm["M"], "per_unit_pts": {NAME.get(m, m): pts(x) for m, x in zip(names, fit["theta"])},
                   "per_unit_se_items_pts": {NAME.get(m, m): pts(x) for m, x in zip(names, se_m)},
                   "pooled_effect_pts": pts(sm["mu"]), "ci90_random_effects_pts (t, M-1 df)": ci_s(*sm["ci_re"]),
                   "se_random_effects_pts": pts(sm["se_re"]),
                   "ci90_items_only_these_models_pts": ci_s(*sm["ci_cond"]), "ci90_pigeonhole_models_x_classes_pts": ci_s(*sm["ci_pig"]),
                   "between_model_sd_tau_pts": pts(sm["tau"]), "tau_ci90_approx_pts": ci_s(*sm["tau_ci"]),
                   "raw_sd_of_model_estimates_pts": pts(sm["sd_across_models_raw"]), "sampling_sd_one_model_pts": pts(sm["sd_noise_single"]),
                   "share_of_variance_between_models": sm["share_between_model"],
                   "pi90_new_model_true_effect_pts": ci_s(*sm["pi"]), "p_new_model": sm["p_new"], "p_new_model_is": sm["p_new_label"],
                   "re_ci_excludes_0": bool(sm["ci_re"][1] < 0) if kind == "harm" else bool(sm["ci_re"][0] > 0),
                   "pi_excludes_0": bool(sm["pi"][1] < 0) if kind == "harm" else bool(sm["pi"][0] > 0),
                   "sensitivity_DL_mu_pts (inverse-variance weights)": pts(dl["mu"]), "sensitivity_DL_tau_pts": pts(math.sqrt(dl["tau2"])),
                   "sensitivity_ci90_HKSJ_modified_pts": ci_s(*dl["ci_hk_mod"]),
                   "sensitivity_note": "DL / modified HKSJ treats the model estimates as independent; they share items and classes"}
            if vn.startswith("6 vendor models"):
                prim = {r["model"]: fl(r["estimate"]) for r in read_csv("run8_primary.csv") if r["family"] == "V" and r["test"] == t}
                row["per_model_matches_run8_primary"] = all(abs(x - prim[m]) < 1e-9 for m, x in zip(models, fit["theta"]))
                fit7 = R17.mm_fit(data, models + [REF], B, ("r18", t, vn, "jev"), 1)
                dj = fit7["theta"][-1] - fit7["theta"][:-1].mean()
                djs = fit7["theta_star"][:, -1] - fit7["theta_star"][:, :-1].mean(1)
                sdj = math.sqrt(float(djs.var(ddof=1)) + sm["tau"] ** 2 * (1 + 1 / len(models)))
                row.update({"jev113_pts": pts(fit7["theta"][-1]), "jev113_minus_vendor_mean_pts": pts(dj),
                            "jev113_minus_vendor_mean_ci90_items_only_pts": ci_s(*np.quantile(djs, [0.05, 0.95])),
                            "jev113_z_vs_vendor_distribution": dj / sdj if sdj > 0 else float("nan")})
                ch = by.get(("C", CHAT, t))
                if ch:
                    row["chat_model_metatool_only_pts (not pooled)"] = pts(float(np.mean([b["v"].mean() for b in ch["components"][0]["blocks"]])))
            rows.append(row)
            log(f"[re] {t} {vn[:58]:<58} mu {pts(sm['mu']):+7.2f} RE {ci_s(*sm['ci_re'])} tau {pts(sm['tau']):5.2f} PI {ci_s(*sm['pi'])}")
    # Run 5 R2a (retrieval on re-used items; round 17) beside Run 8 T3 (fresh items), for the figure
    for r in read_csv("r17_run5_mixed.csv"):
        if r["lever"].startswith("R2a") and r["models"].startswith("6 completed") and "worst" not in r["table"]:
            rows.append({"analysis": TAG, "table": "for comparison: Run 5 R2a retrieval (round 17, r17_run5_mixed.csv; items re-used from Runs 1 and 3)",
                         "test": "Run 5 R2a", "models": r["models"], "pooled_effect_pts": fl(r["pooled_effect_pts"]),
                         "ci90_random_effects_pts (t, M-1 df)": r["ci90_random_effects_pts (t, M-1 df)"],
                         "between_model_sd_tau_pts": fl(r["between_model_sd_tau_pts"]),
                         "pi90_new_model_true_effect_pts": r["pi90_new_model_true_effect_pts"], "per_unit_pts": r["per_model_pts"]})
    write_csv("r18_random_effects.csv", rows)


# ================================================================================================ 3. families

LINEAGE = (
    # alias, vendor family, backbone group, note, source
    ("jev-1.13", "TypeSafe", "undisclosed (TypeSafe)", "reference model; Jev 1.14 is the same vendor's next version",
     "research_notes/Prior work comparison table/decision_model_papers.md (architecture and backbone undisclosed)"),
    ("decider", "Perplexity", "Qwen3.8-27B", "pplx-decider-v1.2, 26B, Qwen3.8-27B base; Decider Flash is its smaller sibling",
     "research_notes/Decision model benchmark candidates/landscape_popularity.md; src/jev_prompt_lab/model_registry.py"),
    ("decider-flash", "Perplexity", "Qwen3.8-27B (assumed; reported as a 4B flash variant, base not stated)",
     "pplx-decider-flash-v1.2; same vendor, same endpoint, shared rate limit with v1.2",
     "model_registry.py; research_notes/Prompt component anatomy/prompt_components.md (secondary, unverified)"),
    ("luna-decisions", "OpenAI", "gpt-6-luna", "OpenAI Decisions API on gpt-6-luna (the only snapshot)", "model_registry.py"),
    ("luna-logprob", "OpenAI", "gpt-6-luna", "THE SAME wire model as OpenAI Decisions (gpt-6-luna), read through chat letter "
     "log-probabilities: a different readout of one model, not a second model", "model_registry.py (cache_id gpt-6-luna#chat-lp20-none)"),
    ("ms-decision-1", "Microsoft", "Qwen3.5-9B", "post-trained by Microsoft from Qwen3.5-9B (search snippet and JevBench board)",
     "research_notes/Decision model benchmark candidates/dataiku_catalogue.md; landscape_popularity.md"),
    ("d1-ultra", "Liquid", "LFM (non-Qwen)", "Liquid's own LFM backbone", "landscape_popularity.md"),
    ("kev-4b", "Kev (jaredpalmer, open weights)", "Qwen3.5-4B", "open-weights Jev clone: Qwen3.5 + rank-16 LoRA + pointer head, built to follow "
     "a description of Jev's architecture and to speak Jev's API; training data not read in full (whether it includes Jev outputs is "
     "unknown); OpenJev-4B continues from it (not tested)",
     "model_registry.py; research_notes/Why decision model levers work/open_decision_models.md"),
    ("solar-decide", "Upstage", "Solar Mini 4", "dropped at its Run 5 pilot (counts as not confirmed)", "model_registry.py"),
)
FAM = {a: f for a, f, _b, _n, _s in LINEAGE}
BACK = {a: ("Qwen3.8-27B" if a in PERPLEXITY else "Qwen3.5" if a in ("ms-decision-1", "kev-4b") else "gpt-6-luna" if a.startswith("luna")
            else b) for a, _f, b, _n, _s in LINEAGE}


def votes(status: dict, opp: dict, groups: dict) -> dict:
    """status / opp: model -> bool. groups: name -> members present. Family votes: any member confirmed; all members confirmed;
    any member opposite."""
    out = {"any": [], "all": [], "opposite": [], "mixed": []}
    for g, ms in groups.items():
        c = [status.get(m, False) for m in ms]
        o = [opp.get(m, False) for m in ms]
        if any(c):
            out["any"].append(g)
        if c and all(c):
            out["all"].append(g)
        if any(o):
            out["opposite"].append(g)
        if any(c) and any(o):
            out["mixed"].append(g)
    return out


def cmd_families(a):
    rows = []
    for al, f, b, n, s in LINEAGE:
        rows.append({"analysis": TAG, "table": "model lineage", "model": al, "name": NAME.get(al, al), "vendor_family": f,
                     "backbone_group": BACK[al], "backbone_detail": b, "note": n, "source": s})
    rows.append({"analysis": TAG, "table": "model lineage", "model": "(summary)",
                 "note": "Same family: OpenAI Decisions and the gpt-6-luna chat model are one model (gpt-6-luna) read two ways; Decider and "
                         "Decider Flash are one vendor's pair. Same backbone generation: Microsoft-Decision-1 and Kev-4B (Qwen3.5); Decider "
                         "(Qwen3.8). Kev-4B is a Jev clone (architecture and API imitate Jev). Only d1-ultra (LFM) and OpenAI are non-Qwen "
                         "among the six vendors."})
    # ---- decisions per model: Run 5 (r17_classlevel_tests.csv) and Run 8 (r18_wcr_tests.csv)
    r5 = {(r["model"], r["test"]): r for r in read_csv("r17_classlevel_tests.csv") if r["table"] == "tests" and r["run"] == "Run 5"}
    r8 = [r for r in read_csv("r18_wcr_tests.csv") if r["table"] == "tests" and r["run"] == "Run 8"]
    r8v = {(r["model"], r["test"]): r for r in r8 if r["model"] in VENDORS and (" V " in r["family"] or " A " in r["family"])}
    r8c = {r["test"]: r for r in r8 if r["model"] == CHAT}
    claims = (("retrieval, Run 5 R2a (re-used items)", "Run 5", "R2a"), ("retrieval, Run 8 T3 (fresh items)", "Run 8", "T3"),
              ("pool noise, Run 8 N1", "Run 8", "N1"), ("one-rival penalty, Run 8 T2", "Run 8", "T2"),
              ("placement, Run 8 H1", "Run 8", "H1"), ("definitions rescue ids, Run 5 R2c", "Run 5", "R2c"),
              ("ids + definitions NI to names + definitions, Run 8 T1", "Run 8", "T1"), ("wrappers, Run 5 R1", "Run 5", "R1"),
              ("wrong labels, Run 5 R2b", "Run 5", "R2b"), ("stale shares, Run 8 H2", "Run 8", "H2"))
    for lab, run, t in claims:
        models = list(VENDORS) + (["solar-decide"] if run == "Run 5" else [])
        for basis in ("as frozen", "WCR"):
            if run == "Run 5":
                st = {m: tf(r5[(m, t)]["pass_prereg" if basis == "as frozen" else "pass_wcr"]) for m in models}
                op = {m: False for m in models}              # Run 5: no model confirmed opposite on any test (run5_primary.csv)
                rule = "per-model Holm (Run 5 rule: >= 5 of 7, none opposite)"
            else:
                st = {m: tf(r8v[(m, t)]["frozen_reject_joint" if basis == "as frozen" else "reject_joint_wcr"]) for m in models}
                op = {m: tf(r8v[(m, t)]["frozen_opposite" if basis == "as frozen" else "opposite_wcr_ci"]) for m in models}
                rule = "joint Holm (Run 8 rule: >= 4 of 6, none opposite)"
            fam = defaultdict(list)
            back = defaultdict(list)
            for m in models:
                fam[FAM[m]].append(m)
                back[BACK[m]].append(m)
            vf, vb = votes(st, op, fam), votes(st, op, back)
            nokev = {g: [m for m in ms if m != "kev-4b"] for g, ms in fam.items() if [m for m in ms if m != "kev-4b"]}
            vk = votes(st, op, nokev)
            row = {"analysis": TAG, "table": "family-collapsed counts", "claim": lab, "run": run, "test": t, "basis": basis, "rule": rule,
                   "models_confirmed": [m for m in models if st[m]], "count_models": f"{sum(st.values())} of {len(models)}",
                   "models_opposite": [m for m in models if op[m]],
                   "vendor_families": len(fam), "families_any_member": vf["any"], "count_families_any": f"{len(vf['any'])} of {len(fam)}",
                   "families_all_members": vf["all"], "count_families_all": f"{len(vf['all'])} of {len(fam)}",
                   "families_opposite": vf["opposite"], "families_mixed (one member confirmed, one opposite)": vf["mixed"],
                   "backbone_groups": len(back), "count_backbones_any": f"{len(vb['any'])} of {len(back)}",
                   "count_backbones_all": f"{len(vb['all'])} of {len(back)}", "backbones_opposite": vb["opposite"],
                   "count_families_any_without_kev": f"{len(vk['any'])} of {len(nokev)}"}
            if run == "Run 8" and t in r8c:
                c = r8c[t]
                cs = tf(c["frozen_reject"] if basis == "as frozen" else c["reject_wcr"])
                co = tf(c["frozen_opposite"] if basis == "as frozen" else c["opposite_wcr_ci"])
                row["chat_model (OpenAI family, same model as OpenAI Decisions)"] = "confirmed" if cs else "opposite" if co else "not confirmed"
                ost = st["luna-decisions"]
                row["openai_family_with_chat"] = ("both confirmed" if ost and cs else "one confirmed" if ost or cs else
                                                  "opposite" if (op["luna-decisions"] or co) else "neither")
            if run == "Run 5":
                row["note"] = "Run 5 sent every model the same re-used items; Solar Decide (Upstage) failed its pilot and counts as not confirmed"
            rows.append(row)
            log(f"[families] {lab[:52]:<52} {basis:<9} models {row['count_models']:<7} families any {row['count_families_any']:<7} "
                f"all {row['count_families_all']:<7} backbones any {row['count_backbones_any']} opp {vf['opposite']}")
    write_csv("r18_families.csv", rows)


# ================================================================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("extract", "wcr", "re", "families", "all"))
    ap.add_argument("--fresh", action="store_true", help="extract: redo every part instead of reusing the work pickles")
    ap.add_argument("--mm-draws", type=int, default=10000, help="re: joint bootstrap draws")
    ap.add_argument("--mc-draws", type=int, default=99999, help="wcr: Webb draws per seed in the borderline Monte Carlo check")
    ap.add_argument("--mc-seeds", type=int, default=5, help="wcr: seeds in the borderline Monte Carlo check")
    a = ap.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(4)
    except Exception:  # noqa: BLE001
        pass
    if a.cmd in ("extract", "all"):
        cmd_extract(a)
    if a.cmd in ("wcr", "all"):
        cmd_wcr(a)
    if a.cmd in ("re", "all"):
        cmd_re(a)
    if a.cmd in ("families", "all"):
        cmd_families(a)


if __name__ == "__main__":
    main()
