#!/usr/bin/env bash
# Run 8: review-round-3 experiments on fresh items (reports/preregistration_run8.md; LOCAL freeze). Jev 1.13 + six vendor
# decision models + gpt-6-luna via chat (letter log-probabilities).
#
#   bash scripts/run_run8.sh --plan     # print the plan, ceilings and checks; launches nothing
#   bash scripts/run_run8.sh            # PAID: one worker per vendor in parallel (scripts/launch_run8.py), then --analyze
#
# The launcher refuses unless the Run 8 freeze chain verifies, Run 7 has finished, no other stage is --live, the frozen
# estimate is <= $25 and the OpenRouter caps fit $8. It sets JPL_SPEND_CEILING_USD = ledger + 30. Inside each worker the
# stage enforces, per model: a 20-request pilot, the frozen cap (1.5 x estimate; luna-logprob at most $5) on the model's own
# spend, and for OpenRouter models the $8 OpenRouter-wide cap and a credit check (>= remaining cap + $2) before the pilot and
# before the full send. Logs: experiments/results/run8_worker_<vendor>.log, run8_spend.jsonl, run8_failures.jsonl,
# run8_run.log, run8_launch_summary.json.
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY="$HOME/.jev-prompt-lab/venv/Scripts/python.exe"
"$PY" scripts/launch_run8.py "$@"
