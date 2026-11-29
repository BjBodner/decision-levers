#!/usr/bin/env bash
# Round 9, batch 3 (~$0.94 + no-evidence attack <= $0.22): renaming, shortlist, hard OOS, poisoning, pool seeds,
# attacker without fabricated evidence, then latency alone at the end.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8 JPL_SPEND_CEILING_USD=${JPL_SPEND_CEILING_USD:-24.1}
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
LOG=experiments/results/round9_batch3.log
: > "$LOG"
run() { echo "=== $*" | tee -a "$LOG"; "$PY" -m "$@" 2>&1 | grep -v -i "warn\|symlink\|Repo card\|Generating\|check_class" | tee -a "$LOG"; }
run jev_prompt_lab.stages.r9_batch3 e5 --live --max-usd 0.1
run jev_prompt_lab.stages.r9_batch3 e2 --live --max-usd 0.05
run jev_prompt_lab.stages.r9_batch3 e4 --live --max-usd 0.15
run jev_prompt_lab.stages.r9_batch3 e3 --live --max-usd 0.25
run jev_prompt_lab.stages.r9_batch3 e1 --live --max-usd 1.0
run jev_prompt_lab.stages.adaptive --live --items 40 --no-evidence --arms none,P15,N22
run jev_prompt_lab.stages.r9_batch3 e6 --live --max-usd 0.02
echo "BATCH3 DONE" | tee -a "$LOG"
