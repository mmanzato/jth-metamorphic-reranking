#!/usr/bin/env bash
# D49: run the Djinni replication for one local model after its D48 queue finishes.
set -u
cd "$(dirname "$0")/.."
BASE="$1"; QPID="$2"; LOG=artifacts/logs/revision
while kill -0 "$QPID" 2>/dev/null; do sleep 120; done
echo "=== $(date -u +%FT%TZ) START djinni $BASE"
uv run python scripts/08_run_source_condition.py --which djinni --model "$BASE" --repeat-control-n 500 > "$LOG/DJ_source_$BASE.log" 2>&1
uv run python scripts/10_run_metamorphic_experiment.py --which djinni --model "$BASE" > "$LOG/DJ_mrs_$BASE.log" 2>&1
echo "=== $(date -u +%FT%TZ) DJINNI DONE $BASE"
