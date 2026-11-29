"""Run 5 parallel launcher: one worker process per VENDOR, all at once; models of one vendor run one after another.

    python scripts/launch_run5.py --plan          # print the plan, ceilings and checks; launches nothing (no API call)
    python scripts/launch_run5.py                 # PAID: launch every vendor worker of the frozen bundle, then --analyze

Workers (from registry_post/run5/run5_requests.json, i.e. the frozen bundle):
  typesafe   -> jev-1.14                                    (concurrency 24)
  perplexity -> decider, decider-flash                       (one after the other; <= 8 requests started per second, the
                                                              org limit is 10 rps shared by both models; concurrency 6)
  openai     -> luna-decisions                               (concurrency 8)
  openrouter -> ms-decision-1, d1-ultra, kev-4b, clef-flash  (one after the other; concurrency 8; OpenRouter-wide cap $8;
                                                              credit checked before each pilot and each full send)
Each worker is `stages.run5_crossmodel --live --models <its models>`, which verifies the local freeze and the request digests,
then for each model: 20-request pilot -> checks -> full send -> one re-send of failures. 429s are retried with backoff
(backends.base.post). The shared SQLite cache runs in WAL mode with retry on 'database is locked', which every earlier run used
with parallel processes, so all workers write to the one cache (no shards needed).

Spend guards: per model 1.5 x its frozen estimate (counted on the model's own spend, so parallel vendors do not eat each
other's caps); OpenRouter-wide $8; the GLOBAL JPL_SPEND_CEILING_USD = ledger at launch + 1.5 x the bundle estimate, checked by
every worker against the shared ledger on every send; the project's $137 freeze and $150 hard stop.

One worker failing does not stop the others. At the end: --analyze over every model (cache only), and a combined summary
experiments/results/run5_launch_summary.json (worker exit codes, failed models, per-model estimate / ledger / vendor-billed).
Threads stay modest: BLAS / tokenizer threads are pinned to 1 in every worker; the workers are network-bound.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from jev_prompt_lab import model_registry as MR  # noqa: E402
from jev_prompt_lab.config import data_dir  # noqa: E402

STAGE = "jev_prompt_lab.stages.run5_crossmodel"
REQS = ROOT / "registry_post" / "run5" / "run5_requests.json"
RESULTS = ROOT / "experiments" / "results"
SPEND_LOG = RESULTS / "run5_spend.jsonl"
VENDOR_ORDER = ("typesafe", "perplexity", "openai", "openrouter")
OPENROUTER_CAP = 8.0


def ledger() -> float:
    db = sqlite3.connect((data_dir() / "cache.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        return float(db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0])
    finally:
        db.close()


def others_live() -> list[str]:
    """Other jev_prompt_lab stages running --live (they share the ledger)."""
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return []
    return [l.strip()[:120] for l in out.splitlines()
            if "jev_prompt_lab.stages." in l and "--live" in l and "run5_crossmodel" not in l]


def plan_workers(fr: dict) -> dict[str, list[str]]:
    w: dict[str, list[str]] = {}
    for a in fr["models"]:
        w.setdefault(MR.get(a).provider, []).append(a)
    return {v: w[v] for v in VENDOR_ORDER if v in w} | {v: m for v, m in w.items() if v not in VENDOR_ORDER}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true", help="print the plan and checks; launch nothing")
    ap.add_argument("--stagger", type=float, default=20.0, help="seconds between worker starts (spreads the start-up CPU)")
    ap.add_argument("--openrouter-credit", type=float, default=20.0,
                    help="the OpenRouter account's credit in USD (used unless OPENROUTER_CREDIT_USD is set)")
    a = ap.parse_args(argv)
    if not REQS.exists():
        raise SystemExit(f"{REQS} is missing: run the dry run with --write-requests, then freeze")
    fr = json.loads(REQS.read_text(encoding="utf-8"))
    workers = plan_workers(fr)
    est = {m: float(v["estimate_usd"]) for m, v in fr["models"].items()}
    caps = {m: MR.CAP_MULT * e for m, e in est.items()}
    problems = []

    import freeze_manifest_run5 as FM5
    ok, probs, man = FM5.verify(None)
    if not ok:
        problems.append("Run 5 manifest does not verify: " + (probs[0] if probs else "?"))
    live = others_live()
    if live:
        problems.append(f"{len(live)} other stage(s) running --live: " + "; ".join(live[:3]))
    or_models = workers.get("openrouter", [])
    or_caps = sum(caps[m] for m in or_models)
    if or_caps > OPENROUTER_CAP:
        problems.append(f"OpenRouter 1.5x caps ${or_caps:.4f} exceed the OpenRouter-wide cap ${OPENROUTER_CAP}")
    if any(v != v for v in est.values()):
        problems.append("a model has no frozen estimate (re-run --dry --write-requests before the freeze)")
    l0 = ledger()
    total = sum(est.values())
    global_ceiling = round(l0 + MR.CAP_MULT * total, 4)

    print(f"bundle {fr.get('bundle')}: {len(est)} models, estimate ${total:.4f}, 1.5x caps ${sum(caps.values()):.4f}")
    print(f"ledger now ${l0:.4f}; GLOBAL JPL_SPEND_CEILING_USD = ${global_ceiling:.4f} (ledger + 1.5 x bundle estimate)")
    for v, ms in workers.items():
        print(f"  worker {v:<11} " + ", ".join(f"{m} (est ${est[m]:.4f}, cap ${caps[m]:.4f})" for m in ms)
              + ("  [sequential; <= 8 rps]" if v == "perplexity" else "")
              + (f"  [sequential; OpenRouter caps ${or_caps:.4f} <= ${OPENROUTER_CAP}; credit >= cap + $2 before each pilot"
                 " and full send]" if v == "openrouter" else ""))
    print(f"cross-model rule (frozen): {fr.get('transfer_rule')}")
    for p in problems:
        print("PROBLEM: " + p)
    if a.plan:
        print("PLAN ONLY: nothing launched" + (" (the problems above would refuse a launch)" if problems else ""))
        return 0
    if problems:
        raise SystemExit("REFUSED: " + " | ".join(problems))

    # The OpenRouter key's own spending limit ($50) is above the account's credit ($20, per the author): the balance check
    # takes min(key limit remaining, OPENROUTER_CREDIT_USD - key usage). Override with OPENROUTER_CREDIT_USD if the credit changes.
    env = dict(os.environ, OPENROUTER_CREDIT_USD=os.environ.get("OPENROUTER_CREDIT_USD", str(a.openrouter_credit)),
               JPL_SPEND_CEILING_USD=str(global_ceiling), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               HF_HUB_DISABLE_SYMLINKS_WARNING="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    started = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    RESULTS.mkdir(parents=True, exist_ok=True)
    procs = {}
    for i, (v, ms) in enumerate(workers.items()):
        if i:
            time.sleep(a.stagger)
        logf = (RESULTS / f"run5_worker_{v}.log").open("a", encoding="utf-8")
        cmd = [sys.executable, "-m", STAGE, "--live", "--bundle", fr["bundle"], "--models", ",".join(ms)]
        procs[v] = (subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT), logf, ms)
        print(f"started worker {v} (pid {procs[v][0].pid}): {', '.join(ms)} -> experiments/results/run5_worker_{v}.log", flush=True)
    rcs = {}
    while procs:
        for v in list(procs):
            p, logf, ms = procs[v]
            if p.poll() is not None:
                logf.close()
                rcs[v] = p.returncode
                print(f"worker {v} finished, exit {p.returncode}", flush=True)
                del procs[v]
        time.sleep(5)

    all_models = ",".join(fr["models"])
    an = subprocess.run([sys.executable, "-m", STAGE, "--analyze", "--bundle", fr["bundle"], "--models", all_models],
                        cwd=str(ROOT), env=env, capture_output=True, text=True)
    (RESULTS / "run5_run.log").write_text(an.stdout + an.stderr, encoding="utf-8", newline="\n")
    spend = {}
    if SPEND_LOG.exists():
        for line in SPEND_LOG.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("ts", "") >= started:
                    s = spend.setdefault(d["model"], {"estimate_usd": d["estimate_usd"], "cap_usd": d["cap_usd"], "ledger_usd": 0.0,
                                                      "vendor_reported_usd": None, "stopped": None, "failures_after_resend": 0,
                                                      "openrouter_balance_before": d.get("openrouter_balance_before"),
                                                      "openrouter_balance_after": None})
                    s["ledger_usd"] += d["ledger_usd"]
                    if d.get("vendor_reported_usd") is not None:
                        s["vendor_reported_usd"] = (s["vendor_reported_usd"] or 0.0) + d["vendor_reported_usd"]
                    s["stopped"] = d.get("stopped") or s["stopped"]
                    s["failures_after_resend"] += d.get("failures_after_resend") or 0
                    s["openrouter_balance_after"] = d.get("openrouter_balance_after")
    failed = {}
    for v in workers:
        txt = (RESULTS / f"run5_worker_{v}.log").read_text(encoding="utf-8", errors="replace")
        failed[v] = [l.split("MODEL FAILED: ", 1)[1][:200] for l in txt.splitlines() if "MODEL FAILED: " in l]
    summ = {"started_utc": started, "finished_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bundle": fr["bundle"], "ledger_before": l0, "ledger_after": ledger(), "global_ceiling": global_ceiling,
            "worker_exit_codes": rcs, "failed_models": failed, "per_model_spend": spend, "analyze_exit_code": an.returncode}
    (RESULTS / "run5_launch_summary.json").write_text(json.dumps(summ, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summ, indent=1, default=str))
    return 0 if all(r == 0 for r in rcs.values()) and an.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
