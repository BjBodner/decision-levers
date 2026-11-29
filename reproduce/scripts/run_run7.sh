#!/usr/bin/env bash
# Run 7: E5 (wrappers on hard items), E6 (placement confounds), E7 (realistic share mismatch), jev-1.13. Internal freeze only.
# Pre-registration: reports/preregistration_run7.md. Code: src/jev_prompt_lab/stages/run7.py.
#
#   bash scripts/run_run7.sh
#
# Order (the run stops at the first failure; nothing is paid before step 4):
#   1. read the spend ledger (read-only) and set JPL_SPEND_CEILING_USD = ledger now + 6
#   2. verify the Run 7 freeze manifest (registry_post/freeze/manifest_run7_*.json)
#   3. verify the Run 6, Run 4, Run 3 and Gate 2 manifests and the first Gate's frozen files (the items' labels are
#      unsealed only through Runs 4 and 6)
#   4. stages.run7 --live --max-usd 5.0: re-checks every manifest, the item lists and the request digests, refuses if any
#      cached cell (Run 4 / Run 6 A, B, bare) is not cached, refuses if the ceiling exceeds ledger + 6, prices the new
#      requests and refuses above $5.0, sends the 20-request PILOT (stops if any pilot request fails, misses an option or
#      returns another model id; re-prices with the pilot's billed / formula ratios), then the full send and up to 3
#      retry passes
#   5. stages.run7 --analyze: cache-only re-score (read-only), the numbers to quote
# Do not run while another stage is --live: the ceiling is computed from the shared ledger.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LOG=experiments/results/run7_run.log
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
  verify_one scripts/freeze_manifest_run7.py "Run 7"
  verify_one scripts/freeze_manifest_run6.py "Run 6"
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
S=jev_prompt_lab.stages.run7

set_ceiling 6
verify_all
run $S --live --max-usd 5.0 || { echo "run7 --live failed (see above); NOT running --analyze" | tee -a "$LOG" >&2; exit 1; }
run $S --analyze
echo "RUN7 DONE" | tee -a "$LOG"
