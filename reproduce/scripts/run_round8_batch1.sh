#!/usr/bin/env bash
# Round 8, batch 1: priors controls, de-duplicated splits, dense retriever, mechanism experiments.
# Each stage prints its own cost table and aborts above --max-usd; the session ceiling is absolute (ledger total).
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 JPL_SPEND_CEILING_USD=${JPL_SPEND_CEILING_USD:-21.5}
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LOG=experiments/results/round8_batch1.log
: > "$LOG"
run() { echo "=== $*" | tee -a "$LOG"; "$PY" -m "$@" 2>&1 | grep -v -i "warn\|symlink\|Repo card\|Generating\|check_class" | tee -a "$LOG"; }
run jev_prompt_lab.stages.r8_retrieval --stage priors --live --max-usd 1.5
run jev_prompt_lab.stages.r8_retrieval --stage nd --live --max-usd 1.0
run jev_prompt_lab.stages.r8_retrieval --stage dense --live --max-usd 1.5
D=b77_20,tweetfin,cfpb
run jev_prompt_lab.stages.r8_mechanism --exp n101 --datasets $D --live --max-total 1.0
run jev_prompt_lab.stages.r8_mechanism --exp n102 --datasets $D --live --max-total 1.0
run jev_prompt_lab.stages.r8_mechanism --exp n110 --datasets $D --live --max-total 1.2
run jev_prompt_lab.stages.r8_mechanism --exp n103 --datasets b77_20,tweetfin --live --max-total 0.6
run jev_prompt_lab.stages.r8_mechanism --exp n103b --live --max-total 0.4
run jev_prompt_lab.stages.r8_mechanism --exp n104 --datasets tweetfin --items 5 --live --max-total 0.1
echo "BATCH1 DONE" | tee -a "$LOG"
