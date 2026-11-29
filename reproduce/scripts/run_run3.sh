#!/usr/bin/env bash
# Run 3: the third pre-registered confirmatory run on FRESH items of four datasets, jev-1.13, plus an OPTIONAL jev-1.14 block.
# Pre-registration: reports/preregistration_run3.md. Code: src/jev_prompt_lab/stages/run3.py, datasets/run3.py.
#
#   bash scripts/run_run3.sh            # main block only (jev-1.13)
#   bash scripts/run_run3.sh --with-v14 # main block, then the optional block (jev-1.14 + its 1.13 counterparts)
#
# Order (the run stops at the first failure; nothing is paid before step 5):
#   1. read the spend ledger (read-only) and set JPL_SPEND_CEILING_USD = ledger now + 4.5 (main block)
#   2. verify the Run 3 freeze manifest (registry_post/freeze/manifest_run3_*.json)
#   3. verify the Gate 2 freeze manifest (registry_post/freeze/manifest_gate2_*.json)
#   4. verify that no frozen file of the first Gate changed (scripts/freeze_manifest.py, unchanged)
#   5. stages.run3 --live --block main --max-usd 4.0: re-checks the three manifests and the fresh-item list, prices, sends
#   6. stages.run3 --analyze --block main: cache-only re-score (read-only), the numbers the paper quotes
#   7. (only with --with-v14) re-read the ledger, JPL_SPEND_CEILING_USD = ledger now + 1.6, re-verify the three manifests,
#      stages.run3 --live --block v14 --max-usd 1.5, then --analyze --block v14
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LOG=experiments/results/run3_run.log
WITH_V14=0
[ "${1:-}" = "--with-v14" ] && WITH_V14=1
: > "$LOG"

ledger() {
"$PY" - <<'EOF'
import sqlite3
from jev_prompt_lab.config import data_dir
p = data_dir() / "cache.sqlite"
db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
print(f"{db.execute('SELECT COALESCE(SUM(usd),0) FROM spend').fetchone()[0]:.4f}")
EOF
}

set_ceiling() {   # $1 = headroom in USD
  LEDGER_NOW=$(ledger)
  if [ -z "$LEDGER_NOW" ]; then echo "could not read the spend ledger; refusing to start" | tee -a "$LOG" >&2; exit 1; fi
  export JPL_SPEND_CEILING_USD=$("$PY" -c "print(round($LEDGER_NOW + $1, 4))")
  echo "ledger now \$$LEDGER_NOW; session ceiling JPL_SPEND_CEILING_USD=\$$JPL_SPEND_CEILING_USD" | tee -a "$LOG"
}

verify_all() {
  echo "=== verify the Run 3 manifest" | tee -a "$LOG"
  "$PY" scripts/freeze_manifest_run3.py --verify 2>&1 | tee -a "$LOG"
  if ! "$PY" scripts/freeze_manifest_run3.py --verify | grep -q ": OK ("; then
    echo "REFUSED: the Run 3 freeze manifest does not verify" | tee -a "$LOG" >&2; exit 1
  fi
  echo "=== verify the Gate 2 manifest" | tee -a "$LOG"
  "$PY" scripts/freeze_manifest_gate2.py --verify 2>&1 | tee -a "$LOG"
  if ! "$PY" scripts/freeze_manifest_gate2.py --verify | grep -q ": OK ("; then
    echo "REFUSED: the Gate 2 freeze manifest does not verify" | tee -a "$LOG" >&2; exit 1
  fi
  echo "=== verify the first Gate's frozen files" | tee -a "$LOG"
  "$PY" scripts/freeze_manifest.py --verify 2>&1 | tee -a "$LOG"
  GATE_BAD=$("$PY" scripts/freeze_manifest.py --verify | grep -E "^  (changed|missing):" | head -5)
  if [ -n "$GATE_BAD" ]; then
    echo "REFUSED: a frozen file of the first Gate changed or is missing" | tee -a "$LOG" >&2; exit 1
  fi
}

run() { echo "=== $*" | tee -a "$LOG"; "$PY" -m "$@" 2>&1 | grep -v -i "warn\|symlink\|Repo card\|Generating\|check_class" | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }
S=jev_prompt_lab.stages.run3

set_ceiling 4.5
verify_all
run $S --live --block main --max-usd 4.0 || { echo "run3 --live (main) failed (see above); NOT running --analyze" | tee -a "$LOG" >&2; exit 1; }
run $S --analyze --block main
echo "RUN3 MAIN DONE" | tee -a "$LOG"

if [ "$WITH_V14" = "1" ]; then
  echo "=== optional block: jev-1.14 (+ 1.13 counterparts)" | tee -a "$LOG"
  set_ceiling 1.6
  verify_all
  run $S --live --block v14 --max-usd 1.5 || { echo "run3 --live (v14) failed (see above); NOT running --analyze" | tee -a "$LOG" >&2; exit 1; }
  run $S --analyze --block v14
  echo "RUN3 V14 DONE" | tee -a "$LOG"
fi
