#!/usr/bin/env bash
# Round 10, batch 4 (exploratory, post-confirmatory, Gate test items, jev-1.13): random-rank relabel control, stated
# shares, non-source definitions, labels-only shortlist at scale, related multi-question packing, phrasing levers as a
# random factor. Dry estimate (2026-11-08): see reports/audit_notes/round10/batch4_stage_notes.md.
# Session ceiling: JPL_SPEND_CEILING_USD defaults to the CURRENT ledger total + 2.6 (read from the cache's spend table).
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LEDGER_NOW=$("$PY" - <<'EOF'
import sqlite3
from jev_prompt_lab.config import data_dir
p = data_dir() / "cache.sqlite"
db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
print(f"{db.execute('SELECT COALESCE(SUM(usd),0) FROM spend').fetchone()[0]:.4f}")
EOF
)
if [ -z "$LEDGER_NOW" ]; then echo "could not read the spend ledger; refusing to start" >&2; exit 1; fi
export JPL_SPEND_CEILING_USD=${JPL_SPEND_CEILING_USD:-$("$PY" -c "print(round($LEDGER_NOW + 2.6, 4))")}
LOG=experiments/results/round10_batch4.log
: > "$LOG"
echo "ledger now \$$LEDGER_NOW; session ceiling JPL_SPEND_CEILING_USD=\$$JPL_SPEND_CEILING_USD" | tee -a "$LOG"
run() { echo "=== $*" | tee -a "$LOG"; "$PY" -m "$@" 2>&1 | grep -v -i "warn\|symlink\|Repo card\|Generating\|check_class" | tee -a "$LOG"; }
S=jev_prompt_lab.stages.r10_batch4
run $S b5 --live --items 5 --max-usd 0.01      # smoke test: the multi-answer parser on 5 items (~25 requests)
run $S b5 --live --max-usd 0.08
run $S b1 --live --max-usd 0.15
run $S b2 --live --max-usd 0.30
run $S b4 --live --max-usd 0.35
run $S b3 --live --max-usd 0.90
run $S b6 --live --max-usd 0.55
echo "BATCH4 DONE" | tee -a "$LOG"
