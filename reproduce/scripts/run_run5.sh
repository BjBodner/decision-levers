#!/usr/bin/env bash
# Run 5: cross-model replication (reports/preregistration_run5.md; LOCAL freeze). Jev 1.13 = cached paired reference.
#
#   bash scripts/run_run5.sh --plan     # print the plan, ceilings and checks; launches nothing
#   bash scripts/run_run5.sh            # PAID: one worker per vendor in parallel (scripts/launch_run5.py), then --analyze
#
# The launcher refuses unless the Run 5 manifest verifies, no other stage is --live, and the OpenRouter 1.5x caps fit the
# OpenRouter-wide $8 cap. It sets the GLOBAL JPL_SPEND_CEILING_USD = ledger + 1.5 x the frozen bundle estimate. Inside each
# worker the stage enforces, per model: the 20-request pilot first (full send only if it passes), the 1.5x cap on the model's
# own spend, and for OpenRouter models the $8 OpenRouter-wide cap and a credit check (>= cap + $2) before the pilot and before
# the full send. Logs: experiments/results/run5_worker_<vendor>.log, run5_spend.jsonl, run5_run.log, run5_launch_summary.json.
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
"$PY" scripts/launch_run5.py "$@"
