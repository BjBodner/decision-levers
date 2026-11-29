#!/usr/bin/env bash
# Round 8, batch 2: light battery on the highest-value new datasets + multi-question isolation (tweetfin).
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 JPL_SPEND_CEILING_USD=${JPL_SPEND_CEILING_USD:-22.6}
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LOG=experiments/results/round8_batch2.log
: > "$LOG"
run() { echo "=== $*" | tee -a "$LOG"; "$PY" -m "$@" 2>&1 | grep -v -i "warn\|symlink\|Repo card\|Generating\|check_class" | tee -a "$LOG"; }
for d in w2c bfclgate metatool fomc unfairtos nvdsev fpb50 nlbse oaimod_v pubmedqa; do
  run jev_prompt_lab.stages.newdata --datasets $d --live
done
run jev_prompt_lab.stages.r8_mechanism --exp n104 --datasets tweetfin --items 200 --live --max-total 0.4
echo "BATCH2 DONE" | tee -a "$LOG"
