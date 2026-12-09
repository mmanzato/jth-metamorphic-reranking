#!/usr/bin/env bash
# D48-D50 program for ONE commercial model (sequential, resumable; each step capped
# with --max-cost-usd). E2/E3 are not run for commercial models: their APIs do not
# expose a settable temperature with reasoning disabled (D10).
# Usage: scripts/run_commercial.sh <model_key>
set -u
cd "$(dirname "$0")/.."
M="$1"; LOG=artifacts/logs/revision; mkdir -p "$LOG"
step() { echo "=== $(date -u +%FT%TZ) START $1"; shift; "$@"; rc=$?; echo "=== $(date -u +%FT%TZ) END rc=$rc"; [ $rc -eq 0 ] || { echo "STOPPING: step failed"; exit $rc; }; }
step "E1 $M"        uv run python scripts/08_run_source_condition.py --which final --repeat-control-n 500 --model "$M" --max-cost-usd 0.50 --allow-paid-api >> "$LOG/C_E1_$M.log" 2>&1
step "E4+E6 $M"     uv run python scripts/10_run_metamorphic_experiment.py --which revision --model "$M" --max-cost-usd 4.00 --allow-paid-api >> "$LOG/C_E4E6_$M.log" 2>&1
step "DJ src $M"    uv run python scripts/08_run_source_condition.py --which djinni --repeat-control-n 500 --model "$M" --max-cost-usd 2.00 --allow-paid-api >> "$LOG/C_DJ_source_$M.log" 2>&1
step "DJ MRs $M"    uv run python scripts/10_run_metamorphic_experiment.py --which djinni --model "$M" --max-cost-usd 5.00 --allow-paid-api >> "$LOG/C_DJ_mrs_$M.log" 2>&1
step "PS src $M"    uv run python scripts/08_run_source_condition.py --which poolsize --repeat-control-n 400 --model "$M" --max-cost-usd 1.00 --allow-paid-api >> "$LOG/C_PS_source_$M.log" 2>&1
step "PS MRs $M"    uv run python scripts/10_run_metamorphic_experiment.py --which poolsize --model "$M" --max-cost-usd 2.00 --allow-paid-api >> "$LOG/C_PS_mrs_$M.log" 2>&1
echo "=== $(date -u +%FT%TZ) COMMERCIAL DONE $M"
