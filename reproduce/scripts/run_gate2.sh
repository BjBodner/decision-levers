#!/usr/bin/env bash
# Gate 2: the second pre-registered confirmatory batch on FRESH test items (never sent in any request), jev-1.13.
# Pre-registration: reports/preregistration_gate2.md. Code: src/jev_prompt_lab/stages/gate2.py, datasets/gate2.py.
#
# Order (the run stops at the first failure; nothing is paid before step 4):
#   1. read the spend ledger (read-only) and set the session ceiling JPL_SPEND_CEILING_USD = ledger now + 2.2
#   2. verify the NEW Gate 2 freeze manifest (registry_post/freeze/manifest_gate2_*.json): exit on any change
#   3. verify that no frozen file of the first Gate changed (scripts/freeze_manifest.py, unchanged)
#   4. stages.gate2 --live --max-usd 2.0: re-checks both manifests and the fresh-item list, prices the run, refuses above $2.0
#   5. stages.gate2 --analyze: re-scores from the cache only (read-only), the numbers the paper quotes
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LOG=experiments/results/gate2_run.log
: > "$LOG"

LEDGER_NOW=$("$PY" - <<'EOF'
import sqlite3
from jev_prompt_lab.config import data_dir
p = data_dir() / "cache.sqlite"
db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
print(f"{db.execute('SELECT COALESCE(SUM(usd),0) FROM spend').fetchone()[0]:.4f}")
EOF
)
if [ -z "$LEDGER_NOW" ]; then echo "could not read the spend ledger; refusing to start" | tee -a "$LOG" >&2; exit 1; fi
export JPL_SPEND_CEILING_USD=$("$PY" -c "print(round($LEDGER_NOW + 2.2, 4))")
echo "ledger now \$$LEDGER_NOW; session ceiling JPL_SPEND_CEILING_USD=\$$JPL_SPEND_CEILING_USD" | tee -a "$LOG"

echo "=== verify Gate 2 manifest" | tee -a "$LOG"
if ! "$PY" scripts/freeze_manifest_gate2.py --verify 2>&1 | tee -a "$LOG"; then
  echo "REFUSED: the Gate 2 freeze manifest does not verify" | tee -a "$LOG" >&2; exit 1
fi
if ! "$PY" scripts/freeze_manifest_gate2.py --verify | grep -q ": OK ("; then
  echo "REFUSED: the Gate 2 freeze manifest does not verify" | tee -a "$LOG" >&2; exit 1
fi

echo "=== verify the first Gate's frozen files" | tee -a "$LOG"
"$PY" scripts/freeze_manifest.py --verify 2>&1 | tee -a "$LOG"
GATE_BAD=$("$PY" scripts/freeze_manifest.py --verify | grep -E "^  (changed|missing):" | head -5)
if [ -n "$GATE_BAD" ]; then
  echo "REFUSED: a frozen file of the first Gate changed or is missing" | tee -a "$LOG" >&2; exit 1
fi

run() { echo "=== $*" | tee -a "$LOG"; "$PY" -m "$@" 2>&1 | grep -v -i "warn\|symlink\|Repo card\|Generating\|check_class" | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }
S=jev_prompt_lab.stages.gate2
run $S --live --max-usd 2.0 || { echo "gate2 --live failed (see above); NOT running --analyze" | tee -a "$LOG" >&2; exit 1; }
run $S --analyze
echo "GATE2 DONE" | tee -a "$LOG"
