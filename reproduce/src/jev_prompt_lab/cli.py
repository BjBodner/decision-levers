"""jpl: check-keys | s0 | spend. Nothing here ever prints a key."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from .cache import Cache
from .config import data_dir, load_env, models
from .types import Request


def _cache() -> Cache:
    return Cache(data_dir() / "cache.sqlite")


async def _check_keys() -> int:
    from .backends import make_backend
    from .backends.base import LogprobsUnavailable
    specs = models()
    tiny = Request(state="Our invoice was charged twice this month.", qtype="choice",
                   instructions="Which team should handle this?", criteria={"billing": None, "technical": None})
    rc = 0

    def line(name: str, ok: bool | None, msg: str) -> None:
        mark = {True: "OK  ", False: "FAIL", None: "skip"}[ok]
        print(f"[{mark}] {name:<22} {msg}")

    # TypeSafe: free auth check, then one tiny pinned call per version (checks the returned model ID).
    if os.environ.get("TYPESAFE_API_KEY"):
        for alias in ("jev-1.13", "jev-1.14"):
            b = make_backend(specs[alias])
            try:
                if alias == "jev-1.13":
                    ok, msg = await b.auth_check()
                    line("TypeSafe key", ok, msg)
                    rc |= not ok
                rec = await b.send(tiny)
                line(f"{alias} pinned call", True, f"returned model={rec.model_returned}, {rec.input_tokens} tokens")
            except Exception as e:  # noqa: BLE001
                line(f"{alias} pinned call", False, str(e)[:160]); rc = 1
            finally:
                await b.aclose()
    else:
        line("TypeSafe", None, "TYPESAFE_API_KEY not set")

    if os.environ.get("PERPLEXITY_API_KEY"):
        for alias in ("decider", "decider-flash"):
            b = make_backend(specs[alias])
            try:
                rec = await b.send(tiny)
                line(alias, True, f"{rec.input_tokens} tokens")
            except Exception as e:  # noqa: BLE001
                line(alias, False, str(e)[:160]); rc = 1
            finally:
                await b.aclose()
    else:
        line("Perplexity", None, "PERPLEXITY_API_KEY not set (needed from S4)")

    for alias, label in (("llm", "LLM baseline"), ("vlm", "VLM baseline")):
        sp = specs[alias]
        if not os.environ.get(sp.key_env or "") or not sp.model_id:
            line(label, None, f"{sp.key_env}/model not set (needed from S2b/S4)")
            continue
        b = make_backend(sp)
        try:
            rec = await b.send(tiny)
            line(label, True, f"logprobs OK via {sp.model_id}, P(billing)={rec.probs['billing']:.2f}")
        except LogprobsUnavailable as e:
            line(label, False, f"{e} -> plan fallback: local open-weights model"); rc = 1
        except Exception as e:  # noqa: BLE001
            line(label, False, str(e)[:160]); rc = 1
        finally:
            await b.aclose()
    return rc


def main(argv: list[str] | None = None) -> int:
    load_env()
    ap = argparse.ArgumentParser(prog="jpl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-keys", help="verify each configured key with a ~free tiny request")
    s0 = sub.add_parser("s0", help="S0 smoke test (dry run unless --live or --mock)")
    s0.add_argument("--n", type=int, default=100)
    s0.add_argument("--seed", type=int, default=0)
    s0.add_argument("--models", default="jev-1.13,jev-1.14")
    s0.add_argument("--datasets", default="all", help="comma list, or all | synthetic | public")
    s0.add_argument("--live", action="store_true", help="actually call the APIs (spends money)")
    s0.add_argument("--mock", action="store_true", help="offline mock backend; costs nothing")
    sub.add_parser("spend", help="show cumulative spend by stage and model")
    args = ap.parse_args(argv)

    if args.cmd == "check-keys":
        return asyncio.run(_check_keys())

    cache = Cache(data_dir() / ("cache_mock.sqlite" if getattr(args, "mock", False) else "cache.sqlite"))
    if args.cmd == "spend":
        print(f"total ${cache.total_spend():.4f}  (freeze $137, hard stop $150)")
        for col in ("stage", "alias"):
            for k, tok, usd in cache.spend_by(col):
                print(f"  {col}={k:<12} {tok or 0:>12,} in-tokens  ${usd:.4f}")
        return 0

    from .stages import s0_smoke as S0
    ds = {"all": S0.SYNTHETIC + S0.PUBLIC, "synthetic": S0.SYNTHETIC, "public": S0.PUBLIC}.get(
        args.datasets, tuple(args.datasets.split(",")))
    report = S0.run_sync(cache, args.models.split(","), list(ds), args.n, args.seed, args.mock, args.live)
    if not (args.live or args.mock):
        tot = sum(r.est_usd for r in report.values())
        print("DRY RUN (no API calls). Estimated cost of uncached work:")
        for (alias, d), r in report.items():
            print(f"  {alias:<9} {d:<10} calls={r.total - r.cached:>5} est_tokens={r.est_tokens:>9,} est=${r.est_usd:.4f}")
        print(f"TOTAL estimate ${tot:.4f}  (plan: $0.19). Re-run with --live to spend it.")
        return 0
    rows = S0.summarize(cache)
    print(f"{'model':<9}{'dataset':<10}{'n':>4}{'acc':>7}{'A/A flip':>10}{'SD(gold p)':>12}{'tok/call':>10}")
    for r in rows:
        print(f"{r['model']:<9}{r['dataset']:<10}{r['n']:>4}{r['acc']:>7.1%}{r['aa_flip']:>10.1%}"
              f"{r['aa_sd_gold_p']:>12.3f}{r['mean_in_tokens']:>10.0f}")
    flags = S0.go_no_go(rows)
    print("\nGO/NO-GO:", "all thresholds met" if not flags else "")
    for f in flags:
        print("  -", f)
    print(f"spent so far ${cache.total_spend():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
