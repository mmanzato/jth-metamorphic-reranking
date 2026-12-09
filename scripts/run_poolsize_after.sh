#!/usr/bin/env bash
# D50: run the pool-size variation for one local model after its Djinni watcher exits.
set -u
cd "$(dirname "$0")/.."
BASE="$1"; WPID="$2"; LOG=artifacts/logs/revision
while kill -0 "$WPID" 2>/dev/null; do sleep 120; done
uv run python scripts/08_run_source_condition.py --which poolsize --model "$BASE" --repeat-control-n 400 > "$LOG/PS_source_$BASE.log" 2>&1
uv run python scripts/10_run_metamorphic_experiment.py --which poolsize --model "$BASE" > "$LOG/PS_mrs_$BASE.log" 2>&1
