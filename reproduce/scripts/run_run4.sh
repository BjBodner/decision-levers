#!/usr/bin/env bash
# Run 4: the fourth pre-registered confirmatory run (X1, X3 confirmatory; SuperICL, CFPB time split, X2 secondary), jev-1.13.
# Pre-registration: reports/preregistration_run4.md. Code: src/jev_prompt_lab/stages/run4.py, datasets/run4.py.
#
#   bash scripts/run_run4.sh
#
# Order (the run stops at the first failure; nothing is paid before step 7):
#   1. read the spend ledger (read-only) and set JPL_SPEND_CEILING_USD = ledger now + 7.5
#   2. verify the Run 4 freeze manifest (registry_post/freeze/manifest_run4_*.json)
#   3. verify the Run 3 freeze manifest (registry_post/freeze/manifest_run3_*.json)
#   4. verify the Gate 2 freeze manifest (registry_post/freeze/manifest_gate2_*.json)
#   5. verify that no frozen file of the first Gate changed (scripts/freeze_manifest.py, unchanged)
#   6. (inside step 7) stages.run4 re-checks the four manifests and the fresh-item lists, prices the run on the unsealed
#      items and refuses above --max-usd 7.0
#   7. stages.run4 --live --max-usd 7.0: sends
#   8. stages.run4 --analyze: cache-only re-score (read-only), the numbers the paper quotes
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LOG=experiments/results/run4_run.log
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

verify_one() {   # $1 = script, $2 = label
  echo "=== verify the $2 manifest" | tee -a "$LOG"
  "$PY" "$1" --verify 2>&1 | tee -a "$LOG"
  if ! "$PY" "$1" --verify | grep -q ": OK ("; then
    echo "REFUSED: the $2 freeze manifest does not verify" | tee -a "$LOG" >&2; exit 1
  fi
}

verify_all() {
  verify_one scripts/freeze_manifest_run4.py "Run 4"
  verify_one scripts/freeze_manifest_run3.py "Run 3"
  verify_one scripts/freeze_manifest_gate2.py "Gate 2"
  echo "=== verify the first Gate's frozen files" | tee -a "$LOG"
  "$PY" scripts/freeze_manifest.py --verify 2>&1 | tee -a "$LOG"
  GATE_BAD=$("$PY" scripts/freeze_manifest.py --verify | grep -E "^  (changed|missing):" | head -5)
  if [ -n "$GATE_BAD" ]; then
    echo "REFUSED: a frozen file of the first Gate changed or is missing" | tee -a "$LOG" >&2; exit 1
  fi
}

run() { echo "=== $*" | tee -a "$LOG"; "$PY" -m "$@" 2>&1 | grep -v -i "warn\|symlink\|Repo card\|Generating\|check_class" | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }
S=jev_prompt_lab.stages.run4

set_ceiling 7.5
verify_all
run $S --live --max-usd 7.0 || { echo "run4 --live failed (see above); NOT running --analyze" | tee -a "$LOG" >&2; exit 1; }
run $S --analyze
echo "RUN4 DONE" | tee -a "$LOG"
