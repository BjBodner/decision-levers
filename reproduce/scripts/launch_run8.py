"""Run 8 parallel launcher: one worker process per VENDOR, all at once; models of one vendor run one after another.

    python scripts/launch_run8.py --plan          # print the plan, ceilings and checks; launches nothing (no API call)
    python scripts/launch_run8.py                 # PAID: launch every vendor worker, then --analyze

Workers (models from registry_post/run8/run8_items.json):
  typesafe   -> jev-1.13 (then the latency block, arm 8)
  perplexity -> decider, decider-flash                    (one after the other; <= 8 requests started per second)
  openai     -> luna-decisions, luna-logprob              (one after the other; luna-logprob capped at $5)
  openrouter -> d1-ultra, ms-decision-1, kev-4b           (one after the other; OpenRouter-wide cap $8; credit >= remaining
                                                           cap + $2 checked before each pilot and each full send)
Each worker is `stages.run8 --live --models <its models>`: it verifies the Run 8 freeze chain and every per-item digest, then
per model: 20-request pilot -> checks -> full send -> one re-send of failures.

Refuses unless: the Run 8 chain verifies; Run 7 has finished (no run_run7.sh / stages.run7 process, and at least one
experiments/results/run7_* analysis output exists); no other stage is --live; the frozen total estimate is <= $25; the
OpenRouter caps fit $8. GLOBAL JPL_SPEND_CEILING_USD = ledger at launch + 30 (the hard ceiling), checked on every send.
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

STAGE = "jev_prompt_lab.stages.run8"
ITEMS = ROOT / "registry_post" / "run8" / "run8_items.json"
RESULTS = ROOT / "experiments" / "results"
SPEND_LOG = RESULTS / "run8_spend.jsonl"
WORKERS = {"typesafe": ["jev-1.13"], "perplexity": ["decider", "decider-flash"], "openai": ["luna-decisions", "luna-logprob"],
           "openrouter": ["d1-ultra", "ms-decision-1", "kev-4b"]}
HEADROOM = 30.0
OPENROUTER_CAP = 8.0
TARGET = 25.0


def ledger() -> float:
    db = sqlite3.connect((data_dir() / "cache.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        return float(db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0])
    finally:
        db.close()


def procs() -> list[str]:
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90).stdout or ""
    except Exception:  # noqa: BLE001
        return []
    return [l.strip()[:160] for l in out.splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--stagger", type=float, default=15.0)
    ap.add_argument("--openrouter-credit", type=float, default=20.0,
                    help="the OpenRouter account's credit in USD before any run (balance = this - the key's usage)")
    ap.add_argument("--only", default="", help="comma list of workers to start (default: all)")
    a = ap.parse_args(argv)
    if not ITEMS.exists():
        raise SystemExit(f"{ITEMS} is missing: run the dry run with --write-items, then freeze")
    fz = json.loads(ITEMS.read_text(encoding="utf-8"))
    est = {m: float(v["estimate_usd"]) for m, v in fz["models"].items()}
    caps = {m: float(v["cap_usd"]) for m, v in fz["models"].items()}
    workers = {v: ms for v, ms in WORKERS.items() if (not a.only or v in a.only.split(","))}
    problems = []
    import freeze_manifest_run8 as FM8
    ok, probs = FM8.verify_chain()
    if not ok:
        problems.append("Run 8 freeze chain does not verify: " + "; ".join(probs[:3]))
    pl = procs()
    r7 = [p for p in pl if "run_run7" in p or "stages.run7" in p]
    if r7:
        problems.append(f"Run 7 is still running ({len(r7)} processes): " + "; ".join(r7[:2]))
    if not list(RESULTS.glob("run7_*")):
        problems.append("no experiments/results/run7_* analysis output yet (Run 7 not finished)")
    live = [p for p in pl if "jev_prompt_lab.stages." in p and "--live" in p and "stages.run8" not in p]
    if live:
        problems.append(f"{len(live)} other stage(s) running --live: " + "; ".join(live[:2]))
    run_models = [m for ms in workers.values() for m in ms]
    db = sqlite3.connect((data_dir() / "cache.sqlite").as_uri() + "?mode=ro", uri=True)
    spent8 = float(db.execute("SELECT COALESCE(SUM(usd),0) FROM spend WHERE stage='RUN8'").fetchone()[0])
    db.close()
    tot = sum(est.values())
    proj = spent8 + sum(est.get(m, 0.0) for m in run_models)
    print(f"Run 8 spent so far ${spent8:.4f}; + frozen estimates of this launch's models = ${proj:.4f} (target ${TARGET:.0f})")
    if proj > TARGET:
        problems.append(f"Run 8 spent ${spent8:.2f} + this launch's estimates = ${proj:.2f} > ${TARGET:.0f}")
    orc = sum(caps[m] for m in WORKERS["openrouter"] if m in caps and "openrouter" in workers)
    if orc > OPENROUTER_CAP:
        problems.append(f"OpenRouter caps ${orc:.4f} > ${OPENROUTER_CAP}")
    l0 = ledger()
    ceiling = round(l0 + HEADROOM, 4)
    print(f"Run 8: {len(est)} models, frozen estimate ${tot:.4f}, caps ${sum(caps.values()):.4f}")
    print(f"ledger now ${l0:.4f}; GLOBAL JPL_SPEND_CEILING_USD = ${ceiling:.4f} (ledger + {HEADROOM:.0f})")
    for v, ms in workers.items():
        print(f"  worker {v:<11} " + ", ".join(f"{m} (est ${est.get(m, 0):.4f}, cap ${caps.get(m, 0):.4f})" for m in ms))
    print(f"transfer rule (frozen): {fz.get('transfer_rule')}")
    for p in problems:
        print("PROBLEM: " + p)
    if a.plan:
        print("PLAN ONLY: nothing launched" + (" (the problems above would refuse a launch)" if problems else ""))
        return 0
    if problems:
        raise SystemExit("REFUSED: " + " | ".join(problems))
    env = dict(os.environ, OPENROUTER_CREDIT_USD=os.environ.get("OPENROUTER_CREDIT_USD", str(a.openrouter_credit)),
               JPL_SPEND_CEILING_USD=str(ceiling), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               HF_HUB_DISABLE_SYMLINKS_WARNING="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    started = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    RESULTS.mkdir(parents=True, exist_ok=True)
    running = {}
    for i, (v, ms) in enumerate(workers.items()):
        if i:
            time.sleep(a.stagger)
        logf = (RESULTS / f"run8_worker_{v}.log").open("a", encoding="utf-8")
        cmd = [sys.executable, "-m", STAGE, "--live", "--models", ",".join(ms)]
        running[v] = (subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT), logf, ms)
        print(f"started worker {v} (pid {running[v][0].pid}): {', '.join(ms)} -> experiments/results/run8_worker_{v}.log", flush=True)
    rcs = {}
    while running:
        for v in list(running):
            p, logf, _ms = running[v]
            if p.poll() is not None:
                logf.close()
                rcs[v] = p.returncode
                print(f"worker {v} finished, exit {p.returncode}", flush=True)
                del running[v]
        time.sleep(5)
    an = subprocess.run([sys.executable, "-m", STAGE, "--analyze"], cwd=str(ROOT), env=env, capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    (RESULTS / "run8_run.log").write_text(an.stdout + an.stderr, encoding="utf-8", newline="\n")
    spend = {}
    if SPEND_LOG.exists():
        for line in SPEND_LOG.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("ts", "") >= started:
                    s = spend.setdefault(d["model"], {"ledger_usd": 0.0, "sent": 0, "stopped": None, "phases": []})
                    s["ledger_usd"] += d["ledger_usd"]
                    s["sent"] += d["sent"]
                    s["stopped"] = d.get("stopped") or s["stopped"]
                    s["phases"].append(d.get("phase"))
                    s["openrouter_balance_after"] = d.get("openrouter_balance_after")
    summ = {"started_utc": started, "finished_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ledger_before": l0, "ledger_after": ledger(), "global_ceiling": ceiling, "worker_exit_codes": rcs,
            "per_model_spend": spend, "analyze_exit_code": an.returncode}
    (RESULTS / "run8_launch_summary.json").write_text(json.dumps(summ, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summ, indent=1, default=str))
    return 0 if all(r == 0 for r in rcs.values()) and an.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
