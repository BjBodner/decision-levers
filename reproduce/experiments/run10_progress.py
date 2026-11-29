"""Run 10 progress watcher (cache only, read-only use): builds the bundle once, then every 10 minutes appends a block to
reports/run10/progress.md for each (model, dataset) that has become >= 99% complete, and prints one line per block.
Exits when every (model, dataset) is done or after 10 hours."""
import sys
import time

from jev_prompt_lab.cache import Cache
from jev_prompt_lab.config import data_dir, load_env
from jev_prompt_lab.stages import run9 as R9
from jev_prompt_lab.stages import run10 as R10

load_env()
bd = R10.bundle()
arms = R10.build_arms(bd)
ms = list(R10.models())
tasks = {m: R10.tasks_for(arms, m) for m in ms}
keys = {(m, k): {r[0] for r in rows} for m in ms for k, rows in tasks[m].items()}
prog = R10.REPORT / "progress.md"
R10.REPORT.mkdir(parents=True, exist_ok=True)
if not prog.exists():
    prog.write_text("# Run 10 progress (six other decision models, open vs closed)\n\nOne block per model and dataset as its "
                    "responses come in. Effects in accuracy points, 90% wild-cluster (class) intervals.\n\n", encoding="utf-8")
done = set()
t_end = time.time() + 10 * 3600
print("watcher ready", flush=True)
while time.time() < t_end and len(done) < len(keys):
    cache = Cache(data_dir() / "cache.sqlite")
    try:
        for (m, k), ks in keys.items():
            if (m, k) in done:
                continue
            n_in = sum(1 for x in ks if cache.get(x) is not None)
            if n_in >= 0.99 * len(ks):
                rows, _b = R9.dataset_rows(bd, tasks[m], cache, k)
                blk = R9.progress_block(k, rows).replace("### ", f"### {R10.LABEL_M[m]}: ", 1)
                with open(prog, "a", encoding="utf-8") as f:
                    f.write(blk)
                done.add((m, k))
                r = {x["technique"]: x for x in rows}
                brief = ", ".join(f"{t} {r[t]['effect_pts']:+.1f}" for t in R9.TECH if t in r and r[t]["n_items"])
                print(f"BLOCK {R10.LABEL_M[m]} / {R9.LABEL[k]}: bare {r['BARE']['effect_pts']:.1f}%; {brief}", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"watcher error: {type(ex).__name__}: {ex}", flush=True)
    finally:
        cache.close()
    time.sleep(600)
print(f"watcher exit: {len(done)} of {len(keys)} blocks", flush=True)
sys.exit(0)
