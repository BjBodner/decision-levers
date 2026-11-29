"""Run 10: Run 9's battery (8 techniques + the names experiment) on the SIX OTHER decision models, open vs CLOSED datasets.
LOCAL pre-registration: reports/preregistration_run10.md.

Every request is Run 9's own request (stages/run9.arm_of on run9.bundle's datasets), so an arm is the same definition as on
Jev 1.13, and every open request a vendor model already answered in Run 8 is a cache hit (cost 0). Items per dataset follow
Run 8's vendor rule (CLINC-V 600, LEDGAR 400, MetaTool 399) and the first 600 test items of each closed dataset; wrapper
cells use the first 400 items, paraphrase 0.

Sending reuses Run 8's vendor sender (run8.send_model: 20-request pilot per model, billed / estimated token ratio check,
vendor-reported cost, OpenRouter pins and balance, Perplexity rate limit), re-pointed at stage RUN10. All six models run
at once in one event loop; datasets are sent one after another within each model, so results arrive dataset by dataset.

    python -m jev_prompt_lab.stages.run10 --dry            # build every request; cached vs new; cost per model; manifest
    python -m jev_prompt_lab.stages.run10 --live           # PAID; refuses unless the manifest verifies
    python -m jev_prompt_lab.stages.run10 --analyze        # cache only: per model effects, open vs closed, tables, plots
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env
from . import run9 as R9

STAGE, TAG = "RUN10", "RUN10_"
N_MODEL = {"clinc_v": 600, "ledgar": 400, "metatool": 400, "kitchen80": 600, "opsdeck24": 600, "scotlease25": 600,
           "beamdesk14": 600}
# send order within a model: small datasets first, open and closed alternating, so pairs complete early
ORDER = ("metatool", "opsdeck24", "ledgar", "scotlease25", "beamdesk14", "clinc_v", "kitchen80")
POST = ROOT / "registry_post" / "run10"
MANIFEST = POST / "run10_manifest.json"
RESULTS = ROOT / "experiments" / "results"
REPORT = ROOT / "reports" / "run10"
FIG = ROOT / "experiments" / "figures" / "run10"
CAP_FACTOR, CAP_MIN = 2.0, 0.5           # per-model cap = max(CAP_MIN, CAP_FACTOR x estimate)
TARGET_USD = 30.0
LABEL_M = {"decider": "Decider", "decider-flash": "Decider Flash", "luna-decisions": "OpenAI Decisions",
           "ms-decision-1": "Microsoft-Decision-1", "d1-ultra": "d1-ultra", "kev-4b": "Kev-4B", "jev-1.13": "Jev 1.13", "jev-1.14-or": "Jev 1.14"}
CHUNK_ITEMS = 50
log = R9.log


EXTRA = ("jev-1.14-or",)          # addendum 2026-11-11: the newest Jev, through OpenRouter (api.typesafe.ai unreachable)


def models():
    from . import run8 as R8
    return R8.VENDORS + EXTRA


# ============================================================================================ datasets and requests
def bundle():
    bd = R9.bundle(log)
    for k, d in bd.ds.items():
        d.items = d.items[: N_MODEL[k]]
    return bd


def build_arms(bd) -> dict:
    """key -> list of (request, rep, cond, item id, para, arm, gold, k index). Model-independent."""
    out = {}
    for k in R9.OPEN + R9.CLOSED:
        if k not in bd.ds:
            continue
        d = bd.ds[k]
        rows = []
        for cond, which, paras in R9.conds_of(k):
            if cond == "names_defs" and not d.defs:
                continue
            if cond == "shares_true" and not d.prior:
                continue
            for it in R9.items_of(bd, k, which):
                for para in range(paras):
                    arm = R9.arm_of(d, cond, it, para)
                    for j, rq in enumerate(arm.reqs):
                        rows.append((rq, arm.rep, cond, it.id, para, arm, it.gold, j))
        out[k] = rows
        log(f"[{k}] {len(d.items)} items; {len(rows):,} requests per model")
    return out


def tasks_for(arms: dict, m: str) -> dict:
    """Run 9's row format per model: (cache key, request, rep, tag, cond, item id, para, arm)."""
    from . import run8 as R8
    cid = R8._entry(m).cache_id
    out = {}
    for k, rows in arms.items():
        out[k] = [(cache_key(cid, rq, rep),
                   rq, rep, {"tech": f"{TAG}{k}_{cond}", "arm": "t", "k": j, "r9_item": iid, "item_id": None, "para": para,
                             "gold": gold, "rep": rep, "model": m}, cond, iid, para, arm)
                  for rq, rep, cond, iid, para, arm, gold, j in rows]
    return out


def chunks_for(tasks: dict, m: str):
    """Datasets in ORDER; within a dataset, items in a seeded order cut into chunks of CHUNK_ITEMS items, every condition of
    a chunk's items together (send_model shuffles within a chunk)."""
    from . import run8 as R8
    for k in ORDER:
        if k not in tasks:
            continue
        by = defaultdict(list)
        for r in tasks[k]:
            by[r[5]].append(R8.Task8(request=r[1], tag=r[3], rep=r[2], ds=k))
        ids = sorted(by, key=lambda i: R9.sha("r10order", m, k, i))
        for i in range(0, len(ids), CHUNK_ITEMS):
            yield [t for iid in ids[i:i + CHUNK_ITEMS] for t in by[iid]]


def est_usd(m: str, rq) -> float:
    """Jev formula tokens x 1.55 (Run 9's measured billed / formula ratio) x Run 8's vendor ratio (incl. its 1.25 margin)."""
    from . import run8 as R8
    from ..budget import estimate_tokens
    e = R8._entry(m)
    tok = estimate_tokens(rq, "jev-1.13.0") * 1.55 * R8.VRATIO.get(m, 1.25)
    return e.cost(int(tok), 0)


# ============================================================================================ manifest
CODE = ("src/jev_prompt_lab/stages/run10.py", "src/jev_prompt_lab/stages/run9.py", "src/jev_prompt_lab/stages/run8.py",
        "src/jev_prompt_lab/stages/run9_specs.py")


def manifest_of(bd, arms) -> dict:
    m = {"stage": STAGE, "models": list(models()), "techniques": {k: list(v[:3]) for k, v in R9.TECH.items()},
         "exp2": {k: {t: list(v) for t, v in d.items()} for k, d in R9.EXP2_TECH.items()},
         "code": {p: R9.fhash(ROOT / p) for p in CODE}, "closed_items_sha256": R9.fhash(R9.CLOSED_DIR / "items.jsonl"),
         "blind_defs_sha256": R9.fhash(R9.BLIND_DEFS), "datasets": {}}
    for k, rows in arms.items():
        d = bd.ds[k]
        m["datasets"][k] = {"items": len(d.items), "item_ids_sha256": R9.sha(*[it.id for it in d.items]),
                            "requests_per_model": len(rows),
                            "requests_sha256": R9.sha(*sorted(cache_key("x", r[0], r[1]) for r in rows))}
    return m


def verify_manifest(m_now: dict) -> list[str]:
    if not MANIFEST.exists():
        return ["no manifest: run --dry first"]
    fz = json.loads(MANIFEST.read_text(encoding="utf-8"))
    probs = [f"code changed since the freeze: {p}" for p, h in fz["code"].items() if m_now["code"].get(p) != h]
    probs += [f"{k} changed" for k in ("closed_items_sha256", "blind_defs_sha256") if fz[k] != m_now[k]]
    for k, v in fz["datasets"].items():
        for f in ("item_ids_sha256", "requests_sha256"):
            if m_now["datasets"].get(k, {}).get(f) != v[f]:
                probs.append(f"{k}: {f} differs")
    return probs


# ============================================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--models", default="", help="comma list (default: all six)")
    ap.add_argument("--cap", type=float, default=TARGET_USD)
    ap.add_argument("--skip-pilot", action="store_true",
                    help="no 20-request pilot (OpenAI Decisions: its pilot stops on refusals, which Run 8 documented as a "
                         "property of the ids cells); the per-model cap and the session ceiling still apply per request")
    a = ap.parse_args(argv)
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    load_env()
    ms = [x for x in a.models.split(",") if x] or list(models())
    bd = bundle()
    arms = build_arms(bd)
    man = manifest_of(bd, arms)
    cache = Cache(data_dir() / "cache.sqlite")
    try:
        if a.dry:
            man["dry"] = {}
            tot = 0.0
            for m in models():
                tk = tasks_for(arms, m)
                from . import run8 as R8
                e = R8._entry(m)
                if e.provider == "perplexity":          # Run 8's grounding check: no web search in any request body
                    from ..backends.checks import perplexity_body_ok
                    from ..backends.perplexity import PerplexityBackend
                    fake = type("_B", (), {"spec": e.spec})()
                    bad = sum(not perplexity_body_ok(PerplexityBackend.body(fake, r[1])) for rows in tk.values() for r in rows)
                    log(f"{m}: grounding check: {bad} bad bodies")
                    if bad:
                        raise SystemExit(f"{m}: REFUSED: {bad} request bodies fail the grounding check")
                seen, per, n_new, usd = set(), Counter(), 0, 0.0
                for k, rows in tk.items():
                    for r in rows:
                        if r[0] in seen:
                            continue
                        seen.add(r[0])
                        if cache.get(r[0]) is None:
                            n_new += 1
                            usd += est_usd(m, r[1])
                            per[k] += 1
                cap = max(CAP_MIN, CAP_FACTOR * usd)
                man["dry"][m] = {"unique": len(seen), "new": n_new, "new_by_dataset": dict(per), "estimate_usd": usd,
                                 "cap_usd": cap}
                tot += usd
                log(f"{m}: unique {len(seen):,}; new {n_new:,} {dict(per)}; estimate ${usd:.3f}; cap ${cap:.3f}")
            man["dry_total_usd"] = tot
            man["ledger_usd"] = cache.total_spend()
            log(f"TOTAL estimate ${tot:.3f}; ledger ${man['ledger_usd']:.3f}")
            from ..backends.decision_vendors import openrouter_balance
            bal, how = openrouter_balance()
            log(f"OpenRouter credit {bal} ({how})")
            POST.mkdir(parents=True, exist_ok=True)
            man["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            MANIFEST.write_text(json.dumps(man, indent=1), encoding="utf-8")
            log(f"manifest frozen: {MANIFEST.relative_to(ROOT).as_posix()}")
            return 0
        if a.live:
            return live(bd, arms, man, cache, ms, a.cap, a.skip_pilot)
        if a.analyze:
            from .run10_analysis import analyse
            analyse(bd, arms, cache, ms)
        return 0
    finally:
        cache.close()


def live(bd, arms, man, cache, ms, cap_total, skip_pilot: bool = False) -> int:
    from . import run8 as R8
    probs = verify_manifest(man)
    if probs:
        raise SystemExit("REFUSED: manifest does not verify: " + "; ".join(probs))
    fz = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if fz["dry_total_usd"] > cap_total:
        raise SystemExit(f"REFUSED: estimate ${fz['dry_total_usd']:.2f} > cap ${cap_total:.2f}")
    if not os.environ.get("JPL_SPEND_CEILING_USD"):
        raise SystemExit("REFUSED: set JPL_SPEND_CEILING_USD (ledger + $30)")
    orx = [R8._entry(m) for m in ms if R8._entry(m).provider == "openrouter"]
    if orx:
        from ..backends.decision_vendors import check_pins, openrouter_catalogue
        badp = check_pins(orx, openrouter_catalogue())
        if badp:
            raise SystemExit("REFUSED: OpenRouter catalogue differs from the pins:\n  " + "\n  ".join(badp))
    # re-point Run 8's sender at this stage (module globals are read at call time)
    R8.STAGE = STAGE
    R8.SPEND_LOG = RESULTS / "run10_spend.jsonl"
    R8.FAIL_LOG = RESULTS / "run10_failures.jsonl"
    R8.VRATIO = dict(R8.VRATIO, **{m: 1.25 for m in EXTRA})     # Jev itself: billed / Jev estimate = 1, with Run 8's margin
    # OpenRouter-wide cap: what Run 10 already spent there + the remaining caps of this launch's OpenRouter models
    R8.OPENROUTER_CAP_USD = R8.openrouter_spent(cache) + sum(fz["dry"][m]["cap_usd"] for m in ms
                                                            if m in fz["dry"] and R8._entry(m).provider == "openrouter") + 0.5
    REPORT.mkdir(parents=True, exist_ok=True)

    async def one_model(m):
        tk = tasks_for(arms, m)
        fm = fz["dry"][m]
        t0 = time.time()
        try:
            res = await R8.send_model(m, chunks_for(tk, m), cache, float(fm["estimate_usd"]), float(fm["cap_usd"]),
                                      mock=False, log=log, seed=10,
                                      phase="nopilot" if skip_pilot else "main")
            log(f"MODEL DONE {m}: {res['sent']:,} sent, ${res['usd']:.4f}, {time.time() - t0:.0f} s")
            return m, None
        except SystemExit as ex:
            log(f"MODEL FAILED {m}: {ex}")
            return m, str(ex)
        except Exception as ex:  # noqa: BLE001
            log(f"MODEL FAILED {m}: {type(ex).__name__}: {ex}")
            return m, f"{type(ex).__name__}: {ex}"

    async def run_all():
        return await asyncio.gather(*(one_model(m) for m in ms))
    out = asyncio.run(run_all())
    bad = [m for m, err in out if err]
    log(f"live done; ledger ${cache.total_spend():.3f}" + (f"; failed: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
